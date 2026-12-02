import importlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rollpress_sim.optimize import _objective, belt_map, constraint_report, optimize
from rollpress_sim.report import write_report


class Config:
    def __init__(self, **sections):
        self.sections = sections

    def section(self, name):
        return self.sections[name]


def prediction(ood=False, failed=False):
    return pd.DataFrame({'stage_index':[1,2], 'stage_type':'roll', 'sim_ok':True,
                         'x__mean':[.8,.9], 'x__sd':0., 'x__ood':ood,
                         'x__n_valid':[2,1 if failed else 2], 'posterior_draws':2})


def test_objective_does_not_skip_missing_rows():
    p = prediction()
    p.loc[0,'x__mean'] = np.nan
    assert np.isinf(_objective(p, {}, [{'output':'x','stage':'all'}]))


def test_incomplete_posterior_cannot_pass_constraint():
    r = constraint_report(prediction(failed=True), [{'output':'x','ge':.5}], [{},{}])
    assert not r[0]['ok']


@pytest.mark.parametrize('ood,failed,converged,status,feasible', [
    (True,False,True,'out_of_domain',True),
    (False,False,False,'optimizer_not_converged',True),
    (False,True,True,'invalid_prediction',False),
])
def test_optimizer_exposes_candidate_quality(monkeypatch,ood,failed,converged,status,feasible):
    module=importlib.import_module('rollpress_sim.optimize')
    def fake_de(fun,bounds,**kwargs):
        return SimpleNamespace(x=np.array([.5]),fun=fun([.5]),success=converged,message='test termination',nfev=1)
    monkeypatch.setattr(module,'differential_evolution',fake_de)
    class Model:
        def predict_stages(self,*args,**kwargs):
            return prediction(ood,failed)
    cfg=Config(optimize={'vars':{'p':[0,1]},'stages':[{'stage_type':'roll'}],
                         'stack_id':'A','width_mm':1.,'objective':[{'var':'p'}]})
    r=optimize(cfg,Model(),verbose=False)
    assert r['candidate_status']==status
    assert r['feasible'] is feasible
    assert r['optimizer_converged'] is converged
    assert r['requires_validation'] is True


class BeltModel:
    def __init__(self, fail_high=False, ood=False):
        self.fail_high=fail_high
        self.ood=ood
        self.pressures=[]
    def predict_stages(self,stack_id,width_mm,stages,**kwargs):
        assert stages
        p=stages[-1].get('belt_pressure_MPa',0.)
        self.pressures.append(p)
        if p>1 and self.fail_high:
            raise ValueError('high pressure invalid')
        return pd.DataFrame({'sim_ok':[True], 'D_se__mean':[.5+.1*p], 'D_se__sd':[0.],
                             'D_se__ood':[self.ood], 'max_pc_MPa__mean':[.1], 'rate_factor__mean':[1+p]})


def belt_config(target=.55, pre=None):
    return Config(belt_map={'stack_id':'A','width_mm':1.,'targets':{'D_se':target},
                            'preroll':[] if pre is None else pre,'times_s':[1.],'temps_C':[25.],'p_max':2.})


def test_belt_only_and_zero_pressure_skip_high_pressure():
    model=BeltModel(fail_high=True)
    r=belt_map(belt_config(.5),model,verbose=False).iloc[0]
    assert r['p_required_MPa']==0
    assert model.pressures==[0.]
    assert r['target_met']
    assert not r['has_preroll']
    assert np.isnan(r['preroll_max_pc_MPa'])
    assert r['incoming_belt_max_pc_MPa']==.1
    assert r['scenario'].startswith('zero-pressure')


def test_belt_accepted_pressure_meets_target_and_uses_own_rate():
    r=belt_map(belt_config(.553),BeltModel(ood=True),verbose=False).iloc[0]
    assert .5+.1*r['p_required_MPa']>=.553
    assert r['p_required_MPa'] == pytest.approx(.53,abs=.01)
    assert r['rate_factor']==pytest.approx(1+r['p_required_MPa'])
    assert r['candidate_status']=='out_of_domain'
    assert r['target_met']


def test_belt_negative_uncertainty_is_invalid():
    class Invalid(BeltModel):
        def predict_stages(self,*args,**kwargs):
            p=super().predict_stages(*args,**kwargs)
            p['D_se__sd']=-.1
            return p
    with pytest.raises(ValueError,match='invalid'):
        belt_map(belt_config(),Invalid(),verbose=False)


def test_report_shows_failed_calibration_conditional_cv_and_nonconvergence(tmp_path):
    (tmp_path/'calibration_failed.json').write_text('{}',encoding='utf-8')
    (tmp_path/'calibration.json').write_text(json.dumps({'diagnostics':{'n_observations':1,'n_free':1,
        'chi2_per_obs':None,'posterior':'laplace','success':False,'message':'budget exhausted'},
        'identifiability':{'parameters':[]},'table':[]}),encoding='utf-8')
    (tmp_path/'validation.json').write_text(json.dumps({'group_by':'lot_id','n_splits':2,
        'refit':False,'validation_complete':False,'metrics':{}}),encoding='utf-8')
    (tmp_path/'optimize.json').write_text(json.dumps({'feasible':True,'objective':None,'best':{},
        'constraints':[],'optimizer_converged':False,'optimizer_message':'budget exhausted',
        'candidate_status':'optimizer_not_converged'}),encoding='utf-8')
    text=write_report(tmp_path).read_text(encoding='utf-8')
    assert '보정 실패' in text
    assert '보정 성공: 아니오' in text
    assert '조건부 진단' in text
    assert '실패 또는 누락' in text
    assert 'optimizer_not_converged' in text
    assert '최적화 수렴: 아니오' in text


def test_preroll_rule_does_not_ignore_failed_draws_or_ood():
    p=pd.DataFrame({'stage_index':[1,2], 'stage_type':['roll','belt'], 'sim_ok':True,
                    'posterior_draws':2, 'max_pc_MPa__mean':.1, 'max_pc_MPa__n_valid':[1,2],
                    'max_pc_MPa__ood':True, 'peak_pressure_MPa__mean':1., 'peak_pressure_MPa__n_valid':2,
                    'peak_pressure_MPa__ood':False, 'rate_factor__mean':1., 'rate_factor__n_valid':2,
                    'rate_factor__ood':False})
    result=constraint_report(p,[{'rule':'preroll_below_belt'}],[{},{}])[0]
    assert not result['ok']
    assert result['ood']


@pytest.mark.parametrize('status', ['failed', 'calibrating'])
def test_report_does_not_mix_stale_success_when_manifest_is_not_ready(tmp_path, status):
    (tmp_path/'model_manifest.json').write_text(json.dumps({'status':status,'error':'new fit interrupted'}),encoding='utf-8')
    # Deliberately incomplete old files also prove they are not parsed as current results.
    for name in ('calibration.json','validation.json','optimize.json','discrepancy_summary.json'):
        (tmp_path/name).write_text('{"old_success": true}',encoding='utf-8')
    (tmp_path/'calibration_failed.json').write_text(json.dumps({'diagnostics':{
        'message':'optimizer exhausted','n_observations':3,'n_free':1,'failed_records_at_map':2}}),encoding='utf-8')
    text=write_report(tmp_path).read_text(encoding='utf-8')
    assert f'`{status}`' in text
    assert 'new fit interrupted' in text
    assert '보정 성공: 예' not in text
    assert '## 6. 최적화' not in text
    assert ('optimizer exhausted' in text) == (status == 'failed')
