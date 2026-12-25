import sys,importlib.util
sys.path.insert(0,'/Users/adityasengupta/picaso/scripts/free_rcb')
part=int(sys.argv[1]);names=sys.argv[2].split(',');which=sys.argv[3];sys.argv=sys.argv[:1]
import numpy as np, pandas as pd, sweep_diamondback as sd, picaso.climate as climate, picaso.rcb_nlp as rn
climate.JACOBIAN_METHOD,climate.FLUX_METHOD='analytic','fused'
S='/private/tmp/claude-501/s/984325798269/scratchpad/'
V=dict(unified=dict(HOLD=0.,STICKY=0,FLOOR=20,PLANCK=1),noplanck=dict(HOLD=0.,STICKY=0,FLOOR=20,PLANCK=0),hold=dict(HOLD=5e-3,STICKY=0,FLOOR=20,PLANCK=1),
  old=dict(HOLD=5e-3,STICKY=1,FLOOR=35,PLANCK=0),floor35=dict(HOLD=0.,STICKY=0,FLOOR=35,PLANCK=1),ponly=dict(HOLD=5e-3,STICKY=1,FLOOR=35,PLANCK=1))
def load(v):
    sp=importlib.util.spec_from_file_location('picaso.fz_'+v,S+'fz_exp.py');m=importlib.util.module_from_spec(sp);sys.modules['picaso.fz_'+v]=m;sp.loader.exec_module(m)
    for k,x in V[v].items(): setattr(m,k,x)
    return m
mods={v:load(v) for v in names};rn.RCBPressureSystem.on_iterate=None
D=pd.read_csv('figures/cloudy/sweep_diamondback/summary_m0.0.csv').set_index('model');rng=np.random.default_rng(1225)
rand=[m for t in range(900,2401,100) for m in rng.choice(sorted(D.index[D.teff==t]),2 if t%200 else 1,replace=False)]
near=D[(D.new_steps<40)&(D.new_converged==0)].index;near=[m for m in rng.permutation(sorted(near)) if m not in rand][:12]
models=[('rand',m) for m in rand]+[('near',m) for m in near] if which=='both' else [('rand',m) for m in rand]
for g,mo in models[part::4]:
    T0,rcb=sd.cloudless(mo)
    for v in names:
        b=sd.setup(mo,T0,rcb);cl=rn.VirgaClouds(b,sd.AdiabatBundle)
        try:
            o=mods[v].solve(b,sd.opacity_ck,np.array(T0,float),rcb,sd.cd.adiabat,cl,verbose=False);s=sd.score(b,o['pressure'],o['temperature'],o['nstr'],False)
        except (ArithmeticError,ValueError,np.linalg.LinAlgError) as e: print('CLD',g,mo,v,'ERR',type(e).__name__,flush=True);continue
        w=s['worst'] if s else np.inf
        print('CLD',g,mo,v,int(o['converged']),int(w<=1),f"{w:.2g}",f"{o['max_abs_G']:.0e}",o['newton_its'],o['jacobians'],f"{o['wall']:.1f}",*o['nstr'][1:5],int(D.new_ok[mo]),flush=True)
