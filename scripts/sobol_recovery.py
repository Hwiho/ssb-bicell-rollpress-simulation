"""Two-parameter inverse sanity check; synthetic observations use the same L0 equations.
This is not an independent constitutive validation, plant validation, or a sensitivity index.

Run from any working directory:
    python path/to/repository/scripts/sobol_recovery.py --out OUTPUT_DIRECTORY --jobs 1

The script calls Python calibration/prediction APIs directly. It does not create the
CLI model provenance manifest; its outputs are diagnostic artifacts, not a registered
model for CLI prediction, optimisation, or deployment.
"""
from __future__ import annotations
import argparse
import json
import os
# Limit BLAS threads in this process and its worker processes only.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from rollpress_sim.synthetic import STACK, TRUE_VALUES, true_params
from rollpress_sim.stack import StackSpec
from rollpress_sim.process import RollStage, simulate
from rollpress_sim.config import load_config
from rollpress_sim.data import load_dataset, obs_to_sim_key
from rollpress_sim.calibrate import calibrate, simulate_frame
from rollpress_sim.hybrid import HybridModel

OUT=None
JOBS=1
LAYERS=[l for l in STACK['layers'] if l['kind']=='porous']
FREE=['mat.se.K','glob.psi_md']
STATUS={'status':'started','purpose':'same-equation two-parameter inverse sanity check; not independent material or plant validation',
        'noise_added':False,'hidden_effect':False,'gp_discrepancy':False,'failures':[],
        'free_parameters':FREE,'all_other_parameters':'fixed at true_params()',
        'sampling':{'method':'scipy.stats.qmc.Sobol(scramble=True).random_base2',
                    'train':{'seed':61733,'m':5,'records':32},'holdout':{'seed':982451653,'m':4,'records':16}},
        'input_bounds':{'line_load_stage_1_N_mm':[120,360],'line_load_stage_2_N_mm':[400,800],
                        'line_load_stage_3_N_mm':[850,1300],'speed_m_min':[.8,4.],'temp_C':[25.,90.],
                        'D_in':{l['name']:[l['D_in']-.025,l['D_in']+.025] for l in LAYERS}},
        'provenance':'Direct Python API diagnostic; no CLI model_manifest.json is created. Not a registered CLI/deployment model.',
        'source_commit':None,'runtime_notes':'exact synthetic observations; likelihood scales remain finite; uncertainty is not zero merely because no noise was injected'}


def dump(name,value):
    def safe(v):
        if isinstance(v,dict): return {str(k):safe(x) for k,x in v.items()}
        if isinstance(v,(list,tuple,np.ndarray)): return [safe(x) for x in v]
        if isinstance(v,np.generic): return safe(v.item())
        if isinstance(v,float) and not np.isfinite(v): return None
        return v
    (OUT/name).write_text(json.dumps(safe(value),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def generate(label,m,seed):
    points=qmc.Sobol(d=5+len(LAYERS),scramble=True,seed=seed).random_base2(m=m)
    points_df=pd.DataFrame(points,columns=['load_1','load_2','load_3','speed','temperature']+[f'D_in_{l["name"]}' for l in LAYERS])
    points_df.to_csv(OUT/f'{label}_sobol_unit.csv',index=False)
    records=[]
    spec=StackSpec.from_dict(STACK)
    truth=true_params()
    for j,u in enumerate(points):
        record_id=f'{label}_{j:03d}'
        loads=[120+240*u[0],400+400*u[1],850+450*u[2]]
        speed,temp=.8+3.2*u[3],25+65*u[4]
        inlet={l['name']:l['D_in']-.025+.05*u[5+i] for i,l in enumerate(LAYERS)}
        stages=[RollStage('M1',200.,'force',float(speed),float(temp),100.,line_load_set_N_mm=float(load)) for load in loads]
        outputs=None
        try:
            outputs=simulate(spec,stages,truth,D_in_override=inlet)
            if len(outputs)!=3 or not all(o.get('ok',True) for o in outputs):
                raise ValueError('three stage simulation did not complete')
        except Exception as exc:
            STATUS['failures'].append({'phase':'generate','split':label,'record_id':record_id,'error':repr(exc)})
        for i,stage in enumerate(stages):
            row={'record_id':record_id,'stage_index':i+1,'stage_type':'roll','stack_id':STACK['stack_id'],
                 'width_mm':100.,'lot_id':f'{label}_lot_{j%4}','machine_id':'M1','roll_diameter_mm':200.,
                 'control_mode':'force','speed_m_min':float(speed),'temp_C':float(temp),
                 'line_load_set_N_mm':float(loads[i])}
            if i==0:
                row.update({f'D_in_{name}':float(value) for name,value in inlet.items()})
            if outputs is not None:
                o=outputs[i]
                row.update({'thickness_out_um':o['thickness_out_um'],'elong_md_cum':o['elong_md_cum'],
                            'loaded_gap_um':o['H_min_um']})
                row.update({f'D_out_{l["name"]}':o[f'D_{l["name"]}'] for l in LAYERS})
                if i==0: row['thickness_in_um']=o['inlet_HU']
            records.append(row)
    frame=pd.DataFrame(records)
    frame.to_csv(OUT/f'{label}_records.csv',index=False)
    return frame


def metrics(frame,pred,kind):
    cols=['thickness_out_um','elong_md_cum','loaded_gap_um']+[f'D_out_{l["name"]}' for l in LAYERS]
    result={}
    for col in cols:
        key=obs_to_sim_key(col)
        pcol=f'sim_{key}' if kind=='MAP' else f'{key}__mean'
        pred_rows=pred[['record_id','stage_index',pcol]]
        joined=frame[['record_id','stage_index',col]].merge(pred_rows,on=['record_id','stage_index'],validate='one_to_one')
        y,p=joined[col].to_numpy(),joined[pcol].to_numpy()
        finite=np.isfinite(y)&np.isfinite(p)
        result[col]={'n_expected':len(y),'n_finite':int(finite.sum()),'n_failed':int((~finite).sum()),
                     'mae':float(np.mean(np.abs(p-y))) if finite.all() else None,
                     'rmse':float(np.sqrt(np.mean((p-y)**2))) if finite.all() else None,
                     'max_abs_error':float(np.max(np.abs(p-y))) if finite.all() else None,
                     'observation_min':float(np.min(y)),'observation_max':float(np.max(y))}
        if not finite.all():
            STATUS['failures'].append({'phase':'holdout','predictor':kind,'output':col,'n_failed':int((~finite).sum())})
    return result


def main():
    start=time.monotonic()
    # Record the checkout when Git is available, without requiring Git to run the test.
    import subprocess
    try:
        revision=subprocess.run(['git','-C',str(REPO),'rev-parse','HEAD'],capture_output=True,text=True,check=True)
        STATUS['source_commit']=revision.stdout.strip()
    except (OSError,subprocess.CalledProcessError):
        pass
    dump('recovery_result.json',STATUS)
    dump('stacks.json',{'stacks':[STACK]})
    train=generate('train',5,61733)
    holdout=generate('holdout',4,982451653)
    STATUS['generation']={'train_rows':len(train),'holdout_rows':len(holdout),'failed_records':len(STATUS['failures'])}
    dump('recovery_result.json',STATUS)
    if STATUS['failures']:
        raise RuntimeError('Generation failed; all input rows retained, calibration deliberately not run')
    params={k:{'value':v,'free':False} for k,v in TRUE_VALUES.items()}
    params[FREE[0]]={'value':TRUE_VALUES[FREE[0]]*1.25,'free':True,'transform':'lin','prior':'none','lo':.001,'hi':.004}
    params[FREE[1]]={'value':TRUE_VALUES[FREE[1]]*.75,'free':True,'transform':'lin','prior':'none','lo':.02,'hi':.14}
    raw={'data':{'records':'train_records.csv','stacks':'stacks.json','infer_D_in_from_thickness':False},
         'output':{'dir':'fit'},'params':params,
         'calibration':{'posterior':'laplace','n_samples':8,'max_nfev':35,'n_jobs':JOBS},
         'discrepancy':{'outputs':[]},
         'noise':{'thickness_out_um':{'abs':1.},'elong_md_cum':{'abs':.0005},'D_out':{'abs':.01},'loaded_gap_um':{'abs':2.}}}
    dump('recovery_config.json',raw)
    cfg=load_config(OUT/'recovery_config.json')
    ds=load_dataset(OUT/'train_records.csv',OUT/'stacks.json',False)
    test_ds=load_dataset(OUT/'holdout_records.csv',OUT/'stacks.json',False)
    assert len(ds.records)==32 and len(test_ds.records)==16
    assert all(len(r.D_in_override)==len(LAYERS) for r in ds.records+test_ds.records)
    STATUS['loader']={'passed':True,'train_records':len(ds.records),'holdout_records':len(test_ds.records),
                      'every_porous_layer_D_in_explicit':True,'infer_D_in_from_thickness':False,'observation_columns':ds.obs_columns}
    STATUS['status']='calibrating'
    dump('recovery_result.json',STATUS)
    print('generation and CSV loader passed; calibrating two coefficients',flush=True)
    result=calibrate(cfg,ds,n_jobs=JOBS,posterior='laplace',max_nfev=35,verbose=False,seed=104729)
    result.save(OUT/'calibration_result.json',cfg.params)
    STATUS['calibration']=result.diagnostics
    STATUS['identifiability']=result.identifiability
    fitted=result.params(cfg.params)
    STATUS['parameter_recovery']={name:{'truth':TRUE_VALUES[name],'initial':params[name]['value'],'recovered':fitted.get(name),
                                      'relative_error':(fitted.get(name)-TRUE_VALUES[name])/TRUE_VALUES[name]} for name in FREE}
    if result.diagnostics.get('success') is not True or result.diagnostics.get('failed_records_at_map',0):
        STATUS['failures'].append({'phase':'calibration','diagnostics':result.diagnostics})
        raise RuntimeError('Calibration did not converge with valid MAP; no success prediction report')
    print('calibration converged; evaluating separate-seed holdout',flush=True)
    map_predictions=simulate_frame(test_ds,fitted)
    map_predictions.to_csv(OUT/'holdout_MAP_predictions.csv',index=False)
    STATUS['holdout_MAP']=metrics(holdout,map_predictions,'MAP')
    hybrid=HybridModel(cfg,result,None,ds.stacks)
    mean_predictions=hybrid.predict(test_ds,n_samples=8,seed=13007)
    mean_predictions.to_csv(OUT/'holdout_noGP_predictions.csv',index=False)
    STATUS['holdout_noGP_posterior_mean']=metrics(holdout,mean_predictions,'posterior')
    STATUS['prediction_uncertainty']={'requested_draws':8,'posterior_draws':sorted(mean_predictions['posterior_draws'].unique().tolist()),
                                    'MAP_simulation_failures':int((~mean_predictions['sim_ok']).sum()),
                                    'all_output_draws_complete':all((mean_predictions[c]==mean_predictions['posterior_draws']).all() for c in mean_predictions if c.endswith('__n_valid')),
                                    'note':'posterior spread is produced by specified likelihood scales; MAP recovery is the inverse sanity criterion'}
    STATUS['acceptance_criteria']={'max_parameter_relative_error':1e-6,'max_holdout_thickness_gap_abs_error_um':1e-5,
                                   'max_holdout_MD_abs_error':1e-8,'max_holdout_layer_density_abs_error':1e-8}
    recovery_ok=all(abs(r['relative_error']) <= 1e-6 for r in STATUS['parameter_recovery'].values())
    holdout_ok=all(r['n_failed']==0 and r['max_abs_error'] <= (1e-5 if col in ('thickness_out_um','loaded_gap_um') else 1e-8)
                   for col,r in STATUS['holdout_MAP'].items())
    STATUS['acceptance']={'two_parameter_recovery':recovery_ok,'separate_seed_MAP_holdout':holdout_ok}
    if not (recovery_ok and holdout_ok):
        STATUS['failures'].append({'phase':'acceptance','checks':STATUS['acceptance']})
    STATUS['status']='passed' if not STATUS['failures'] else 'failed'
    STATUS['elapsed_s']=time.monotonic()-start
    dump('recovery_result.json',STATUS)
    print(json.dumps({'status':STATUS['status'],'parameter_recovery':STATUS['parameter_recovery'],'elapsed_s':STATUS['elapsed_s']},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out',type=Path,required=True,help='Directory for generated CSV, JSON and prediction artifacts')
    parser.add_argument('--jobs',type=int,default=1,help='Calibration worker processes (default: 1)')
    args=parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be a positive integer')
    OUT=args.out.expanduser().resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    JOBS=args.jobs
    try:
        main()
        if STATUS['status'] != 'passed':
            raise SystemExit(1)
    except Exception as exc:
        STATUS['status']='failed'
        STATUS['failures'].append({'phase':'top_level','error':repr(exc),'traceback':traceback.format_exc()})
        dump('recovery_result.json',STATUS)
        print(traceback.format_exc(),flush=True)
        raise
