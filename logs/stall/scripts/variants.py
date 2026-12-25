"""Causes of the stalls: one change at a time to copies of rce_free_zones, and the residual's jumps between consecutive nearly equal iterates."""
import sys,os,types,time
sys.path.insert(0,'/Users/adityasengupta/picaso/scripts/free_rcb')
models=sys.argv[1:];sys.argv=sys.argv[:1]
import numpy as np, sweep_diamondback as sd, benchmark_cloudy as bc, picaso.climate as climate, picaso.rce_free_zones as fz, picaso.rcb_nlp as rn, pandas as pd
climate.JACOBIAN_METHOD,climate.FLUX_METHOD='analytic','fused'
SRC=open(fz.__file__).read()
def sub(s,a,b):
    assert s.count(a)==1,(s.count(a),a);return s.replace(a,b)
free='free = not final and (not settled or m < SETTLE)'
new_x='        x_new = clip(limit_lnT(y, x, delta))\n'
LS='''        x_new = clip(limit_lnT(y, x, np.full(N, t_limit)))
        if (c == conv).all():
            def merit(a):
                xa = clip(x + a * (x_new - x)); wa = np.where(conv, flux_loop(r, JT, Jw, w, xa - x, conv, wm), w); wa = w + a * (wa - w)
                try:
                    ra = M(np.exp(xa), wa, conv)
                except (ArithmeticError, ValueError):
                    return np.inf
                da = np.diff(xa) / M.dlnP - adiabat.layer(np.exp(xa), M.P)[0]
                v = np.sqrt(np.mean(np.r_[ra[:1], np.where(conv, da, ra[1:]), np.where(conv, np.minimum(ra[1:], R_MAX) + wa ** 3, 0)] ** 2))
                return v if np.isfinite(v) else np.inf
            Ft = M.at['Ftop']; al = []
            for a in (1, .5, .25, .1, .03, .01):
                M.Ftop = Ft; al.append((merit(a), a))
            a = min(al)[1]; x_new = clip(x + a * (x_new - x))
'''
V=dict(base=SRC,
  nofreeze=sub(SRC,'REPEATS = 2 ','REPEATS = 10**9 '),
  movable=sub(SRC,free,'free = not final'),
  linesearch=sub(SRC,new_x,LS),
  ls_nofreeze=sub(sub(SRC,new_x,LS),'REPEATS = 2 ','REPEATS = 10**9 '))
mods={}
for k,s in V.items():
    m=types.ModuleType('picaso.fz_'+k);m.__package__='picaso';exec(compile(s,k,'exec'),m.__dict__);mods[k]=m
D=pd.read_csv('figures/cloudy/sweep_diamondback/summary_m0.0.csv').set_index('model')
def go(mod,mo,T,rcb,rec=None):
    b=sd.setup(mo,T,rcb);cl=rn.VirgaClouds(b,sd.AdiabatBundle)
    rn.RCBPressureSystem.on_iterate=None
    if rec is not None:
        cj=mod.CloudyModel.jacobian;cc=mod.CloudyModel.__call__
        def call(self,T,w,conv):
            r=cc(self,T,w,conv);rec.append(dict(x=np.log(T),w=np.array(w),conv=conv.copy(),r=np.array(r),J=None,kz=np.array(self.at['kz']),opd=np.array(self.at['cld']['opd_per_layer']).sum(1)));return r
        def jac(self):
            J=cj(self);rec[-1]['J']=J;return J
        mod.CloudyModel.jacobian,mod.CloudyModel.__call__=jac,call
    try:
        o=mod.solve(b,sd.opacity_ck,np.array(T,float),rcb,sd.cd.adiabat,cl,verbose=False)
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as e: return f'{type(e).__name__}'
    finally:
        if rec is not None: mod.CloudyModel.jacobian,mod.CloudyModel.__call__=cj,cc
    s=sd.score(b,o['pressure'],o['temperature'],o['nstr'],False)
    return f"{'CONV' if o['converged'] else 'no'} {'PASS' if s and s['worst']<=1 else 'fail'} worst {s['worst'] if s else np.nan:8.2g} m {o['max_abs_G']:.1e} its {o['newton_its']} zones {o['nstr'][1:5]} {o['wall']:.0f}s"
for mo in models:
    T0,rcb=sd.cloudless(mo);t,g,f=sd.split(mo)
    print('\n=====',mo,flush=True)
    rec=[]
    print('VAR base       ',go(mods['base'],mo,T0,rcb,rec),flush=True)
    if rec:
        q=[]
        for a,b in zip(rec[-14:-1],rec[-13:]):
            if a['J'] is None or (a['conv']!=b['conv']).any(): continue
            dx,dw=b['x']-a['x'],b['w']-a['w'];pr=a['J'][0]@dx+a['J'][1]@dw;ac=b['r']-a['r'];e=np.abs(ac-pr);j=e.argmax();o=np.abs(b['opd']/np.maximum(a['opd'],1e-300)-1);oo=np.where(np.maximum(a['opd'],b['opd'])>1e-3,o,0)
            q.append(f"JUMP dx {np.abs(dx).max():.1e} dw {np.abs(dw).max():.1e} | dr actual {np.abs(ac).max():.1e} linear {np.abs(pr).max():.1e} unexplained {e[j]:.1e} at {j} | cloud depth change {oo.max():.1e} at layer {oo.argmax()}")
        print('\n'.join(q),flush=True)
    for k in ('nofreeze','movable','linesearch','ls_nofreeze'): print(f'VAR {k:11s}',go(mods[k],mo,T0,rcb),flush=True)
    for f2 in [c for c in (2,3,4,8) if c>f]:
        n=f't{t}g{g}f{f2}'
        if D.new_ok[n] and D.new_converged[n]==1:
            z=np.load(f'figures/cloudy/sweep_diamondback/{n}_m0.0.npz');ns=z['new_nstr']
            P,_=sd.cd.load_pt(mo+'_m0.0_co1.0');Tn=np.exp(np.interp(np.log(P),np.log(z['P']),np.log(z['new_T'])))
            print(f'VAR from f{f2}    ',go(mods['base'],mo,Tn,int(ns[4] or ns[1])),flush=True);break
    else: print('VAR no converged thinner cloud')
