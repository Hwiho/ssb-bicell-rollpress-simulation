"""Component checkpoint and assembly workflow regressions (synthetic L0 data)."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json

import numpy as np
import pytest

from rollpress_sim.cli import main
from rollpress_sim.config import load_config
from rollpress_sim.prepress import assemble_components, load_component, prepress_component, run_prepress
from rollpress_sim.stack import StackSpec, StackState
from rollpress_sim.synthetic import STACK, TRUE_VALUES, true_params


def roll(load):
    return {'stage_type':'roll', 'machine_id':'M1', 'roll_diameter_mm':200.,
            'control_mode':'force', 'speed_m_min':1., 'temp_C':25., 'line_load_set_N_mm':load}


def block_spec():
    return StackSpec.from_dict({'stack_id':'anode_block', 'layers':deepcopy(STACK['layers'][2:5])})


def save(path, payload):
    path.write_text(json.dumps(payload,allow_nan=False,indent=2),encoding='utf-8')


def assert_same_state(left, right):
    np.testing.assert_allclose(left.D(),right.D(),rtol=1e-9,atol=1e-12)
    np.testing.assert_allclose(left.hU(),right.hU(),rtol=1e-9,atol=1e-9)
    np.testing.assert_allclose(left.pc,right.pc,rtol=1e-8,atol=1e-7)


@pytest.fixture
def params():
    return true_params().with_values({'glob.psi_td':.03})


@pytest.fixture
def components(params):
    specs={
        'cathode':StackSpec.from_dict({'stack_id':'cathode_sheet','layers':[deepcopy(STACK['layers'][0])]}),
        'electrolyte':StackSpec.from_dict({'stack_id':'se_sheet','layers':[deepcopy(STACK['layers'][1])]}),
        'anode_block':block_spec(),
    }
    return {name:prepress_component(name,spec,[],params,100.) for name,spec in specs.items()}


def assembly():
    return {'stack_id':'bicell','width_mm':90.,'blocks':[
        {'component':'cathode','instance_id':'top_cat'},
        {'component':'electrolyte','instance_id':'top_se'},
        {'component':'anode_block','instance_id':'center'},
        {'component':'electrolyte','instance_id':'bottom_se','flip':True},
        {'component':'cathode','instance_id':'bottom_cat','flip':True},
    ]}


def test_checkpoint_save_load_preserves_state_and_stretch(tmp_path,params):
    artifact=prepress_component('block',block_spec(),[roll(600.)],params,100.)
    path=tmp_path/'block_state.json'
    save(path,artifact)
    restored=load_component(path,params)
    assert restored==artifact
    assert restored['parent_state_sha256'] is None
    assert restored['prepress_summary']['elong_md_increment']>0
    assert restored['width_current_mm']>100.
    state=StackState(StackSpec.from_dict(restored['stack']),params)
    assert state.lam_md==state.lam_td==1.
    assert state.snapshot()==restored['unloaded_snapshot']


def test_checkpoint_changed_payload_rejected(tmp_path,params):
    artifact=prepress_component('block',block_spec(),[],params,100.)
    artifact['stack']['layers'][0]['D_in']+=.001
    path=tmp_path/'changed_state.json'
    save(path,artifact)
    with pytest.raises(ValueError,match='checksum'):
        load_component(path,params)


@pytest.mark.parametrize('parameter,value', [('mat.anode.K',.003),('mat.anode.M_dense',20000.),
                                             ('foil.nicuni.M',190000.)])
def test_material_contract_change_rejected(tmp_path,params,parameter,value):
    artifact=prepress_component('block',block_spec(),[],params,100.)
    path=tmp_path/'block_state.json'
    save(path,artifact)
    with pytest.raises(ValueError,match='material law/reference changed'):
        load_component(path,params.with_values({parameter:value}))


def test_complete_anode_foil_anode_block_appears_once(components,params):
    spec,state,mapping=assemble_components(components,assembly(),params)
    assert [layer.material for layer in spec.layers]==['cathode','se','anode','nicuni','anode','se','cathode']
    assert sum(layer.kind=='foil' for layer in spec.layers)==1
    assert spec.names==['top_cat__cat_t','top_se__se_t','center__an_t','center__foil','center__an_b','bottom_se__se_t','bottom_cat__cat_t']
    assert [row['source_layer'] for row in mapping if row['component']=='anode_block']==['an_t','foil','an_b']
    assert state.lam_md==state.lam_td==1.
    assert state.HU()==pytest.approx(sum(row['thickness_in_um'] for row in mapping))


def test_flip_reverses_entire_block_without_dropping_foil(components,params):
    a={'width_mm':90.,'blocks':[{'component':'anode_block','instance_id':'center','flip':True}]}
    spec,_,mapping=assemble_components(components,a,params)
    assert spec.names==['center__an_b','center__foil','center__an_t']
    assert len(mapping)==3 and sum(layer.kind=='foil' for layer in spec.layers)==1


def test_duplicate_instance_rejected(components,params):
    a=assembly();a['blocks'][-1]['instance_id']='top_cat'
    with pytest.raises(ValueError,match='instance_id.*unique'):
        assemble_components(components,a,params)


def test_duplicate_renamed_layers_rejected(components,params):
    a=assembly()
    a['blocks'][0]['rename']={'cat_t':'duplicate'}
    a['blocks'][-1]['rename']={'cat_t':'duplicate'}
    with pytest.raises(ValueError,match='duplicate layer names'):
        assemble_components(components,a,params)


def test_partial_block_rename_rejected(components,params):
    a=assembly();a['blocks'][2]['rename']={'an_t':'top_anode'}
    with pytest.raises(ValueError,match='every layer'):
        assemble_components(components,a,params)


def test_assembly_wider_than_component_rejected(components,params):
    a=assembly();a['width_mm']=101.
    with pytest.raises(ValueError,match='width exceeds component'):
        assemble_components(components,a,params)


def test_checkpoint_cannot_be_widened_on_resume(params):
    prior=prepress_component('block',block_spec(),[roll(600.)],params,100.)
    with pytest.raises(ValueError,match='cannot be widened'):
        prepress_component('block',StackSpec.from_dict(prior['stack']),[],params,prior['width_current_mm']+1.,prior)


def test_checkpoint_resume_equals_one_shot_including_origin_strain(tmp_path,params):
    stages=[roll(600.),roll(900.)]
    one=prepress_component('block',block_spec(),stages,params,100.)
    first=prepress_component('block',block_spec(),stages[:1],params,100.)
    path=tmp_path/'checkpoint.json';save(path,first)
    restored=load_component(path,params)
    resumed=prepress_component('block',StackSpec.from_dict(restored['stack']),stages[1:],params,restored['width_current_mm'],restored)
    assert resumed['parent_state_sha256']==first['sha256']
    assert_same_state(StackState(StackSpec.from_dict(resumed['stack']),params),StackState(StackSpec.from_dict(one['stack']),params))
    assert resumed['width_current_mm']==pytest.approx(one['width_current_mm'],rel=1e-10)
    for name in block_spec().names:
        assert resumed['layer_history'][name]['origin']==one['layer_history'][name]['origin']
        for axis in ('md','td'):
            assert resumed['layer_history'][name][f'lambda_{axis}_from_origin']==pytest.approx(one['layer_history'][name][f'lambda_{axis}_from_origin'],rel=1e-10)


def config_raw(output,components_def,assembly_def=None):
    raw={'output':{'dir':output},'params':{**TRUE_VALUES,'glob.psi_td':.03},'components':components_def}
    if assembly_def is not None: raw['assembly']=assembly_def
    return raw


def test_run_prepress_resolves_state_file_relative_to_config_and_writes_manifest(tmp_path,monkeypatch):
    project=tmp_path/'project';project.mkdir()
    first_path=project/'first.json'
    save(first_path,config_raw('first_out',{'block':{'stack':asdict(block_spec()),'width_mm':100.,'stages':[roll(600.)]}}))
    first=run_prepress(load_config(first_path))
    resume_path=project/'resume.json'
    a={'stack_id':'reassembled','width_mm':90.,'blocks':[{'component':'block','instance_id':'piece'}], 'stages':[roll(800.)]}
    save(resume_path,config_raw('second_out',{'block':{'state_file':'first_out/block_state.json','stages':[roll(900.)]}},a))
    elsewhere=tmp_path/'elsewhere';elsewhere.mkdir();monkeypatch.chdir(elsewhere)
    result=run_prepress(load_config(resume_path))
    assert result['components']['block']['parent_state_sha256']==first['components']['block']['sha256']
    manifest=json.loads((project/'second_out'/'prepress_manifest.json').read_text(encoding='utf-8'))
    assert manifest['status']=='ready'
    for name,digest in manifest['files'].items():
        assert hashlib.sha256((project/'second_out'/name).read_bytes()).hexdigest()==digest
    assert len(result['assembly']['layers'])==3
    for row in result['assembly']['layers']:
        assert row['material_origin_elong_md']==pytest.approx((1+row['prior_elong_md'])*(1+row['bicell_elong_md_increment'])-1)


def test_cli_prepress_uses_relative_output_path(tmp_path,monkeypatch,capsys):
    config_path=tmp_path/'workflow.json'
    save(config_path,config_raw('cli_out',{'block':{'stack':asdict(block_spec()),'width_mm':100.,'stages':[]}}))
    elsewhere=tmp_path/'elsewhere';elsewhere.mkdir();monkeypatch.chdir(elsewhere)
    main(['prepress','--config',str(config_path)])
    assert (tmp_path/'cli_out'/'block_state.json').is_file()
    assert (tmp_path/'cli_out'/'prepress_result.json').is_file()
    assert 'prepress_result.json' in capsys.readouterr().out


def test_invalid_workflow_records_failed_manifest(tmp_path):
    config_path=tmp_path/'invalid.json'
    save(config_path,config_raw('failed_out',{'block':{'stack':asdict(block_spec()),'width_mm':100.}},
                               {'width_mm':101.,'blocks':[{'component':'block','instance_id':'too_wide'}]}))
    with pytest.raises(ValueError,match='width exceeds component'):
        run_prepress(load_config(config_path))
    manifest=json.loads((tmp_path/'failed_out'/'prepress_manifest.json').read_text(encoding='utf-8'))
    assert manifest['status']=='failed' and 'width exceeds component' in manifest['error']
    assert not (tmp_path/'failed_out'/'prepress_result.json').exists()


def test_component_overrides_preserve_declared_parameter_bounds(tmp_path):
    raw=config_raw('out',{'block':{'stack':asdict(block_spec()),'width_mm':100.,
                                  'parameter_overrides':{'glob.psi_md':.8}}})
    raw['params']['glob.psi_md']={'value':.08,'lo':0.,'hi':.2}
    path=tmp_path/'bounded.json';save(path,raw)
    with pytest.raises(ValueError,match='outside finite'):
        run_prepress(load_config(path))


def test_checkpoint_records_inputs_for_reproduction(params):
    spec=block_spec()
    artifact=prepress_component('block',spec,[roll(600.)],params,100.)
    assert artifact['input_stack']==asdict(spec)
    assert artifact['input_width_mm']==100.
    assert artifact['parameter_values']==params.values()
    assert artifact['stack']['layers'][0]['D_in']>artifact['input_stack']['layers'][0]['D_in']
