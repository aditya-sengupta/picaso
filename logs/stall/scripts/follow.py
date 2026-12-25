"""Follow the solution in fsed from a converged thinner cloud toward the failing model."""
import sys,os,time
sys.path.insert(0,'/Users/adityasengupta/picaso/scripts/free_rcb')
args=sys.argv[1:];sys.argv=sys.argv[:1]
import numpy as np, pandas as pd, sweep_diamondback as sd, picaso.climate as climate, picaso.rce_free_zones as fz, picaso.rcb_nlp as rn
climate.JACOBIAN_METHOD,climate.FLUX_METHOD='analytic','fused'
D=pd.read_csv('figures/cloudy/sweep_diamondback/summary_m0.0.csv').set_index('model')
S=os.path.dirname(os.path.abspath(__file__))
def solve(t,g,f,P,T,rcb):
    sd.fast_virga.install();b=sd.make_bundle(t,g,P,np.array(T,float),rcb)
    b.virga(condensates=sd.cd.CONDENSATES,directory=sd.cd.VIRGA_DIR,fsed=f,mh=1,verbose=False)
    rn.RCBPressureSystem.on_iterate=None
    return b,fz.solve(b,sd.opacity_ck,np.array(T,float),rcb,sd.cd.adiabat,rn.VirgaClouds(b,sd.AdiabatBundle),verbose=False)
for mo in args:
    t0=time.time();t,g,ft=sd.split(mo);P,_=sd.cd.load_pt(mo+'_m0.0_co1.0')
    f0=next(f for f in (2,3,4,8) if f>ft and D.new_ok[f't{t}g{g}f{f}'] and D.new_converged[f't{t}g{g}f{f}']==1)
    z=np.load(f'figures/cloudy/sweep_diamondback/t{t}g{g}f{f0}_m0.0.npz');T=np.exp(np.interp(np.log(P),np.log(z['P']),np.log(z['new_T'])));n=z['new_nstr'];rcb=int(n[4] or n[1]);f=float(f0)
    print('\n=====',mo,'from f',f0,flush=True);step=np.log(1.25);path=[]
    while f>ft*1.0001 and time.time()-t0<200:
        f1=max(ft,f*np.exp(-step))
        try: b,o=solve(t,g,f1,P,T,rcb);ok=o['converged'] or (o['max_abs_G']<1e-4 and o['max_dnabla_rad']<1e-2 and o['max_r_conv']<5e-3);m=o['max_abs_G']
        except (ArithmeticError,ValueError,np.linalg.LinAlgError) as e: ok,m,o=False,np.nan,None
        if ok:
            x0,x1=np.log(T),np.log(o['temperature']);k=P[1:-1]<.1
            print(f"FOL fsed {f1:.3f} ok   m {m:.0e} its {o['newton_its']:2d} zones {o['nstr'][1:5]} dT/T {np.abs(x1-x0).max():.3f} per dlnf {np.abs(x1-x0).max()/np.log(f/f1):.2f} at {P[np.abs(x1-x0).argmax()]:.1e} bar rough {np.abs(np.diff(x1,2))[k].max():.3f}",flush=True)
            T,f=o['temperature'],f1;rcb=int(o['nstr'][4] or o['nstr'][1]);path.append((f,T));step=min(step*1.4,np.log(1.25))
        else:
            print(f"FOL fsed {f1:.3f} FAIL m {m:.0e} zones {o['nstr'][1:5] if o else None}",flush=True);step/=2.5
            if step<.008: print(f'FOL stuck at fsed {f:.3f}');break
    print('FOL end at fsed %.3f, %.0f s'%(f,time.time()-t0),flush=True)
    if path: np.savez(f'{S}/follow_{mo}.npz',P=P,f=[p[0] for p in path],T=[p[1] for p in path])
