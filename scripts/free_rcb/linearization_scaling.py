import sys,numpy as np
sys.path.insert(0,'/Users/adityasengupta/picaso/scripts/free_rcb')
import picaso.rcb_nlp as rn, benchmark_cloudy as bc, quick_limiters as q
ks=[int(a) for a in sys.argv[1:]]
T_cl,rcb=bc.cloudless_start(q.MODEL); bundle,P,_=bc.setup(q.MODEL,rcb,T0=T_cl)
z=np.load('/Users/adityasengupta/picaso/figures/cloudy/benchmark/t2400g316f4_two_cl.npz'); v=z['T']; th=np.log(v)
fr=rn.CoupledFluxResidual(bundle,bc.opacity_ck,v,clouds=rn.VirgaClouds(bundle,bc.AdiabatBundle)); fr.set_rcb_layer(58)
ev=lambda T:(fr(T,exact=True).copy(),fr.clouds.anchor['cld']['opd_per_layer'].sum() if 'cld' in fr.clouds.anchor else np.asarray(fr.clouds.last[3]['opd_per_layer']).sum(axis=0).max())
r0,c0=ev(v); J=fr.jacobian(v).copy()
S=[('level %d'%k,np.eye(91)[k]) for k in ks]
if len(ks)==1: S.append(('smooth bump, 10 levels wide',np.exp(-((np.arange(91)-ks[0])/10.)**2)))
for n,d in S:
    p=J@(v*d); i=np.argmax(np.abs(p))
    for sg in (-1,1):
        out=[]
        for a in (1e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2):
            r,c=ev(v*np.exp(sg*a*d)); D=(r-r0); out.append('%.2f/%.1e'%(np.abs(D-sg*a*p).max()/np.abs(a*p).max(),np.abs(D-sg*a*p).max()))
        print(f'{n:28s} {"cooler" if sg<0 else "hotter"}  rel/abs error at 1e-5 1e-4 3e-4 1e-3 3e-3 1e-2 3e-2:',' '.join(out),flush=True)
