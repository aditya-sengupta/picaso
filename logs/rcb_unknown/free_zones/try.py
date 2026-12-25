import sys,importlib.util,os
S='/private/tmp/claude-501/s/984325798269/scratchpad/'; R='/Users/adityasengupta/picaso/'; sys.path[:0]=[S+'mz',R+'scripts/free_rcb']
import numpy as np, picaso
sp=importlib.util.spec_from_file_location('picaso.rcb_nlp',S+'fast/rcb_nlp_it3.py'); rn=importlib.util.module_from_spec(sp); sys.modules['picaso.rcb_nlp']=picaso.rcb_nlp=rn; sp.loader.exec_module(rn)
import benchmark_cloudy as bc, cloudy_diamondback as cd, condensation_limiter as cn, mz
from reference_models import opacity_ck, AdiabatBundle
model=sys.argv[1]; T0,k0=bc.cloudless_start(model)[:2]; cn.setup(model)
import inspect
bundle=bc.setup(model,int(k0),T0=T0)[0]
N=len(T0); import cloudy, cz
def fresh(kind='cloudy'):
    global fr,system
    fr=(cloudy.Residual(bundle,opacity_ck,T0,clouds=cloudy.CloudyKzz(bundle,AdiabatBundle)) if kind=='cloudy' else rn.CoupledFluxResidual(bundle,opacity_ck,T0,clouds=rn.VirgaClouds(bundle,AdiabatBundle))); system=rn.RCBPressureSystem(fr,cd.adiabat)
fresh('clear')
def variant(name,K=0.,start=None,kind='cloudy',**kw):
    fresh('clear' if kind=='cz' else kind)
    c=np.arange(N-1)>=(int(k0) if start is None else start)
    fr._T=None
    print(f'== {model} {name}: start zones from {np.argmax(c)}',flush=True)
    try:
     if kind=='cz':
        M=cz.Model(fr,cd.adiabat); say=lambda s:print(s,flush=True)
        q=cz.solve(M,np.log(T0),c,cn.limiter(K),system.lnT_bounds,say=say,**kw); print(f'   time: {M.nev} evaluations {M.te:.1f} s, {M.njac} Jacobians {M.tj:.1f} s')
     else: q=mz.solve(system,np.log(T0),c,cn.limiter(K),say=lambda s:print(s,flush=True),**kw)
    except Exception as e: print('   FAILED',type(e).__name__,e,flush=True); return
    ref={}
    p=f'{R}figures/cloudy/iterations/matched/{model}_picaso_cl.npz'; p=p if os.path.exists(p) else f'{R}figures/cloudy/benchmark/{model}_picaso_cl.npz'
    if os.path.exists(p): z=np.load(p,allow_pickle=True); print(f'   vs PICASO: max dT/T {np.abs(q["T"]/z["T"]-1).max():.1e} (zones {[int(x) for x in z["nstr"][1:5]]}, converged {int(z["converged"])}, {float(z["wall"]):.0f} s, {len(z["t"])} updates)')
    np.savez(f'{S}mz/{model}_{name}.npz',T=q['T'],nstr=q['nstr'])
    for f in ('iterations/matched','benchmark_cond_search','benchmark_cond','benchmark'):
        p=f'{R}figures/cloudy/{f}/{model}_two_cl.npz'
        if os.path.exists(p):
            z=np.load(p,allow_pickle=True); print(f'   vs {f}: max dT/T {np.abs(q["T"]/z["T"]-1).max():.1e} (zones {list(z["nstr"][1:5])}, converged {int(z["converged"])}, {float(z["wall"]):.0f} s, {len(z["t"])} iterates)'); break
    print(f'RESULT {model} {name}: ok {q["ok"]} its {q["its"]} jac {q["jac"]} wall {q["wall"]:.1f} zones {q["nstr"][1:5]} G {q["m"]:.1e} unstable {q["u"]:.1e} conv r {q["q"]:.1e}',flush=True)
exec(sys.argv[2] if len(sys.argv)>2 else "variant('tanh .1')\nvariant('tanh .3',t_limit=.3)\nvariant('cond .1',K=1.)")
