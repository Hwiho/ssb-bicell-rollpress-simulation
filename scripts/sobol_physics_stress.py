"""Independent 256-point Sobol arithmetic/physics consistency audit.
All values are artificial numerical test ranges, not validated material/process windows.
No production code writes. Run from any working directory with --out PATH.
The default design is 256 scrambled Sobol points with seed 20261202.
"""
import argparse
import copy,json,math,sys,time,warnings
from pathlib import Path
import numpy as np
from scipy.stats import qmc
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from rollpress_sim.params import ParamSet,ParamSpec
from rollpress_sim.stack import LayerSpec,StackSpec,StackState
from rollpress_sim.process import RollStage,BeltStage,Options,solve_roll,solve_belt,rate_factor,hitchcock_C



def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Independent 256-point Sobol physics consistency stress test (synthetic numerical ranges).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--out", type=Path, required=True, help="Directory for results.json and summary.json")
    parser.add_argument("--seed", type=int, default=20261202, help="Scrambled Sobol seed")
    args = parser.parse_args(argv)
    OUT = args.out.expanduser().resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    N=256
    SEED=args.seed
    U=qmc.Sobol(d=24,scramble=True,seed=SEED).random_base2(8)
    records=[]
    metrics={}
    def metric(name,value):
        value=float(value)
        metrics[name]=max(metrics.get(name,0),value)
        return value

    def check(ok,message):
        if not ok: raise AssertionError(message)

    def setup(u):
        ps=ParamSet()
        values={
           'mat.a.K':.0008+.0022*u[0],'mat.a.pc_in':50+250*u[1],
           'mat.a.M_dense':15000+45000*u[2],'mat.a.n_el':2+2*u[3],
           'mat.b.K':.001+.003*u[4],'mat.b.pc_in':30+200*u[5],
           'mat.b.M_dense':20000+40000*u[6],'mat.b.n_el':2+2*u[7],
           'glob.alpha':.12*u[8],'glob.Q':60*u[9],
           'glob.psi_md':.2*u[10],'glob.psi_td':.025*u[11],
           'glob.psi_md_belt':.05*u[10],'glob.psi_td_belt':.01*u[11],
           'mach.m.M_mill':1000+9000*u[12],'mach.m.gap_offset':-5+10*u[13],
           'foil.f.M':150000+70000*u[14]}
        for k,v in values.items():ps.add(ParamSpec(k,float(v)))
        layers=[LayerSpec('a','porous','a',100+300*u[15],2.8,.55+.3*u[16]),
                LayerSpec('f','foil','f',thickness_um=5+15*u[17]),
                LayerSpec('b','porous','b',50+150*u[18],1.9,.55+.3*u[19])]
        spec=StackSpec('toy',layers)
        settings={'machine_id':'m','roll_diameter_mm':150+250*u[20],
                  'speed_m_min':.5+4.5*u[21],'temp_C':25+95*u[22],'width_mm':50+150*u[23]}
        return spec,ps,settings,values

    start=time.perf_counter()
    for i,u in enumerate(U):
        spec,ps,settings,values=setup(u)
        state=StackState(spec,ps)
        row={'case':i,'point':u.tolist(),'kind':'unsupported' if i%8==7 else 'nominal',
             'parameters':values,'settings':settings,'checks':[]}
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',RuntimeWarning)
                if row['kind']=='unsupported':
                    before=state.snapshot()
                    kind=(i//8)%3
                    try:
                        if kind==0:
                            solve_roll(state,RollStage(**settings,control_mode='force',line_load_set_N_mm=1e9),ps,Options(p_grid=np.array([0.,1.,2.])))
                        elif kind==1:
                            solve_belt(state,BeltStage('isochoric',60,settings['temp_C'],belt_gap_um=1),ps,Options(p_grid=np.array([0.,1.,2.])))
                        else:
                            solve_belt(state,BeltStage('isobaric',60,settings['temp_C'],belt_pressure_MPa=1e8),ps,Options())
                    except ValueError as e:
                        row['expected_exception']=str(e)
                        check(state.snapshot()==before,'failed solver changed state')
                        row['checks'].append('unsupported_is_explicit_and_atomic')
                    else:
                        raise AssertionError('unsupported state returned success')
                else:
                    incoming=state.snapshot()
                    # Exact zero/open-contact paths must leave memory and stretches intact.
                    zero=solve_roll(state,RollStage(**settings,control_mode='force',line_load_set_N_mm=0),ps,Options())
                    check(not zero['contact'] and state.snapshot()==incoming,'zero-force state changed')
                    opened=solve_belt(state,BeltStage('isochoric',60,25,belt_gap_um=state.HU()+1),ps,Options())
                    check(not opened['contact'] and state.snapshot()==incoming,'open-belt state changed')
                    row['checks'].append('zero_and_open_contact_identity')
                    target=250+1000*u[0]
                    for j,mult in enumerate((.5,1.,.6)):
                        before=copy.deepcopy(state)
                        oldD=state.D().copy();oldpc=state.pc.copy();oldHU=state.HU()
                        st=RollStage(**settings,control_mode='force',line_load_set_N_mm=target*mult)
                        o=solve_roll(state,st,ps,Options())
                        ferror=metric('force_relative_residual',abs(o['line_load_N_mm']-st.line_load_set_N_mm)/st.line_load_set_N_mm)
                        check(ferror<1e-6,'force target residual')
                        mass=metric('mass_relative_residual',np.max(np.abs(state.D()*state.hU()*state.lam_md*state.lam_td/state.b-1)))
                        check(mass<5e-13,'layer mass conservation')
                        check(np.all(state.pc>=oldpc),'history pc decreased')
                        check(np.all(state.D()>=oldD-2e-15),'unloaded density decreased')
                        check(np.all((state.D()>0)&(state.D()<=1)),'unloaded density out of range')
                        check(o['H_min_um']<=o['HU']+1e-8 and o['HU']<=oldHU+1e-8,'loaded/unloaded thickness order')
                        g=ps.glob()
                        expected_r=rate_factor(o['dwell_s'],settings['temp_C'],g['alpha'],g['Q'],g['t_ref'],g['T_ref'])
                        rerr=metric('rate_fixedpoint_relative_residual',abs(expected_r/o['rate_factor']-1))
                        check(rerr<=1.001e-4 and o['rate_converged'],'rate fixed point')
                        mach=ps.machine('m');R=settings['roll_diameter_mm']/2
                        Rp=R*(1+hitchcock_C(mach['E_roll'],mach['nu_roll'])*o['line_load_N_mm']/((oldHU-o['H_min_um'])/1000))
                        herr=metric('hitchcock_relative_residual',abs(o['R_eff_mm']/Rp-1))
                        check(herr<1e-12,'Hitchcock radius consistency')
                        average=o['line_load_N_mm']/(o['contact_in_mm']+o['contact_out_mm'])
                        check(0<=average<=o['peak_pressure_MPa']*(1+1e-12),'mean pressure exceeds peak')
                        # Independently invert force control to the corresponding gap setting.
                        gap=o['H_min_um']-mach['gap_offset']-o['line_load_N_mm']*settings['width_mm']/mach['M_mill']
                        go=solve_roll(before,RollStage(**settings,control_mode='gap',gap_set_um=gap),ps,Options())
                        gauge=metric('gauge_meter_abs_um',abs(go['H_min_um']-(gap+mach['gap_offset']+go['line_load_N_mm']*settings['width_mm']/mach['M_mill'])))
                        reverse=metric('force_gap_roundtrip_relative',abs(go['line_load_N_mm']/o['line_load_N_mm']-1))
                        check(gauge<1e-6,'gauge-meter residual')
                        if reverse>=1e-5:
                            row.setdefault('rate_tolerance_diagnostics',[]).append({'stage':j+1,'relative_roundtrip':reverse,'force_rate':o['rate_factor'],'gap_rate':go['rate_factor']})
                    row['checks'].append('three_roll_mass_history_equilibrium_rate_roundtrip')
                    first=copy.deepcopy(state);second=copy.deepcopy(state)
                    p=100+700*u[4]
                    bo=solve_belt(first,BeltStage('isobaric',5+295*u[5],settings['temp_C'],belt_pressure_MPa=p),ps,Options())
                    bc=solve_belt(second,BeltStage('isochoric',5+295*u[5],settings['temp_C'],belt_gap_um=bo['H_min_um']),ps,Options())
                    berr=metric('belt_pressure_gap_roundtrip_relative',abs(bc['peak_pressure_MPa']/p-1))
                    check(berr<1e-8,'belt inverse mismatch')
                    check(np.allclose(first.pc,second.pc,rtol=1e-9,atol=1e-9),'belt equivalent state mismatch')
                    row['checks'].append('belt_pressure_gap_state_roundtrip')
                row['runtime_warnings']=[str(w.message) for w in caught]
                check(not row['runtime_warnings'],'runtime warning in supported arithmetic')
            row['status']='pass'
        except Exception as exc:
            row['status']='failure';row['exception_type']=type(exc).__name__;row['exception']=str(exc)
        records.append(row)
        if (i+1)%32==0: print(f'{i+1}/{N}, failures={sum(r["status"]=="failure" for r in records)}',flush=True)
    summary={'seed':SEED,'n_sobol_points':N,'dimension':24,'scrambled':True,
             'nominal_cases':sum(r['kind']=='nominal' for r in records),'unsupported_cases':sum(r['kind']=='unsupported' for r in records),
             'roundtrip_diagnostic_cases':sum(bool(r.get('rate_tolerance_diagnostics')) for r in records),
             'design_partition_note':'224 nominal cases are a subset of the 256-point Sobol set, not a complete balanced Sobol design on their own.',
             'failures':[{'case':r['case'],'kind':r['kind'],'type':r.get('exception_type'),'message':r.get('exception')} for r in records if r['status']=='failure'],
             'max_residuals':metrics,'seconds':time.perf_counter()-start,
             'scope':'Synthetic numerical checks only; ranges and solver residual thresholds are not experimental operating limits.'}
    (OUT/'results.json').write_text(json.dumps({'summary':summary,'cases':records},ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
