import sys,os,itertools
sys.path.insert(0,'/Users/adityasengupta/picaso/scripts/free_rcb')
part,start,tag=int(sys.argv[1]),sys.argv[2],sys.argv[3];opts=dict(a.split('=') for a in sys.argv[4:]);sys.argv=sys.argv[:1]
import numpy as np, sweep_diamondback as sd, picaso.rcb_nlp as rn, importlib.util
sp=importlib.util.spec_from_file_location('picaso.fz_exp','/private/tmp/claude-501/s/984325798269/scratchpad/fz_exp.py');fz=importlib.util.module_from_spec(sp);sys.modules['picaso.fz_exp']=fz;sp.loader.exec_module(fz)
for k,v in opts.items(): setattr(fz,k,v if isinstance(getattr(fz,k),str) else type(getattr(fz,k))(float(v)))
rn.RCBPressureSystem.on_iterate=None
grid=[(t,g) for t in range(900,2401,100) for g in (31,100,316,1000,3160)]
if start=='iso3': grid=grid[::3]
if start=='isoF': grid=[(1000,316),(1000,1000),(1000,3160),(1100,3160),(1200,1000),(1300,3160),(1600,3160),(1700,3160),(1900,3160),(2100,316),(2200,100),(2300,100),(2400,31),(2400,316),(2400,1000),(2400,3160),(900,100),(1500,100),(1700,31),(2000,31),(1800,1000)];part=0
for t,g in (grid if start=='isoF' else grid[part::4]):
    z=np.load(f'figures/cloudy/benchmark/t{t}g{g}_cloudless.npz');P=z['P'];N=len(P)
    if start.startswith('iso'): T0,rcb=np.full(N,float(t)),80
    else:
        T0=sd.cd.load_pt(f't{t}g{g}nc_m0.0_co1.0')[1];rcb=sd.egp_rcb(f't{t}g{g}nc',P)
    b=sd.make_bundle(t,g,P,T0,rcb)
    try: o=fz.solve(b,sd.opacity_ck,T0,rcb,sd.cd.adiabat,None,verbose='v' in tag)
    except Exception as e: print('CLR',tag,start,t,g,'ERR',type(e).__name__,e,flush=True);continue
    n=tuple(o['nstr'][1:5]);ref=tuple(int(k) for k in z['nstr'][1:5])
    print(f"CLR {tag} {start} t{t}g{g} {'CONV' if o['converged'] else 'no'} m {o['max_abs_G']:.0e} off {max(o['max_dnabla_rad'],o['max_r_conv'],0):.1e} its {o['newton_its']} jac {o['jacobians']} zones {n} stored {ref} {'same' if n==ref else 'DIFF'} dT {np.abs(o['temperature']/z['T']-1).max():.1e} {o['wall']:.1f}s",flush=True)
