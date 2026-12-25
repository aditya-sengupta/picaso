import sys,time
sys.path.insert(0,'/Users/adityasengupta/picaso/scripts/free_rcb')
stage=sys.argv[1];tints=[int(x) for x in sys.argv[2].split(',')];sys.argv=sys.argv[:1]
import numpy as np, irradiated_cloudy as ic, cloudy_diamondback as cd, picaso.rcb_nlp as rn, picaso.rce_free_zones as fz, picaso.climate as climate
climate.JACOBIAN_METHOD,climate.FLUX_METHOD='analytic','fused'
for t in tints:
    z=np.load(f'figures/cloudy/irradiated/tint{t}_g316_a0.04_cloudless.npz');P=z['P']
    if stage=='clear': T0=z['T_picaso'];k=int(z['rcb_picaso'])
    else: T0=z['T'];k=int(z['rcb_layer'])
    b=ic.make_bundle(t,316,.04,P,T0,k,fsed=None if stage=='clear' else 2)
    cl=None if stage=='clear' else rn.VirgaClouds(b,ic.AdiabatBundle)
    M=fz.Model(b,ic.opacity_ck,T0,cl,cd.adiabat)
    if t==tints[0]:                       # Jacobian against central differences at a few levels
        x=np.log(T0);c=fz.two_zones(np.arange(M.N-1)>=k);w=fz._w(M.clear_r(T0)[1:])
        for _ in range(4): M(T0,w,c)
        J=M.jacobian()[0]
        for j in (5,30,45,60,80):
            h=1e-4;e=np.eye(M.N)[j]*h
            def f(y):
                for _ in range(4): r=M(np.exp(y),w,c)
                return r
            D=(f(x+e)-f(x-e))/(2*h);print('JAC',stage,t,'level',j,'rel err %.1e'%(np.abs(D-J[:,j]).max()/np.abs(D).max()),flush=True)
    try: o=rn.solve_rce(b,ic.opacity_ck,T0,k,cd.adiabat,clouds=cl)
    except Exception as e: print('IRR',stage,t,'ERR',type(e).__name__,e,flush=True);continue
    ref=z if stage=='clear' else np.load(f'figures/cloudy/irradiated/tint{t}_g316_a0.04_f2_two.npz')
    print(f"IRR {stage} tint{t} {'CONV' if o['converged'] else 'no'} m {o['max_abs_G']:.0e} off {max(o['max_dnabla_rad'],o['max_r_conv'],0):.1e} its {o['newton_its']} zones {o['nstr'][1:5]} old search {tuple(int(i) for i in ref['nstr'][1:5])} dT {np.abs(o['temperature']/ref['T']-1).max():.1e} {o['wall']:.0f}s",flush=True)
