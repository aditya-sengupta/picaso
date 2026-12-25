# how far each level's ln T can move alone before the linear prediction of r is off by >50%, vs distance to a condensation curve
import sys,json,numpy as np
sys.path.insert(0,'/Users/adityasengupta/picaso/scripts/free_rcb')
import picaso.rcb_nlp as rn, benchmark_cloudy as bc, quick_limiters as q, condensation_limiter as cn
part=int(sys.argv[1]); cn.setup(q.MODEL)
T_cl,rcb=bc.cloudless_start(q.MODEL); bundle,P,_=bc.setup(q.MODEL,rcb,T0=T_cl)
z=np.load('/Users/adityasengupta/picaso/figures/cloudy/benchmark/t2400g316f4_two_cl.npz'); th=np.log(z['T']); v=z['T']
fr=rn.CoupledFluxResidual(bundle,bc.opacity_ck,v,clouds=rn.VirgaClouds(bundle,bc.AdiabatBundle)); fr.set_rcb_layer(58)
r0=fr(v,exact=True).copy(); J=fr.jacobian(v).copy()
zz,_=cn.nearest(th); amps=[.003,.01,.03,.1]
for k in range(10+part*3,75,9):
    e=[]
    for sg in (-1,1):
        row=[]
        for a in amps:
            t=th.copy(); t[k]+=sg*a; vv=np.exp(t); d=fr(vv,exact=True)-r0; p=J@(vv-v)
            row.append(float(np.abs(d-p).max()/np.abs(p).max()))
        e.append(row)
    print(json.dumps(dict(k=k,z=float(zz[k]),T=float(v[k]),dn=e[0],up=e[1])),flush=True)
