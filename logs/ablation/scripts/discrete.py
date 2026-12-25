"""Whole-layer zones found with T (rce_free_zones.lcp), without clouds, from isothermal starts; against the continuous-P_RCB solutions."""
import sys,os,time
sys.path.insert(0,'/Users/adityasengupta/picaso/scripts/free_rcb')
part=int(sys.argv[1]);sys.argv=sys.argv[:1]
import numpy as np, sweep_diamondback as sd, picaso.rcb_nlp as rn, picaso.rce_free_zones as fz
grid=[(t,g) for t in range(900,2401,300) for g in (31,100,1000,3160)]+[(1000,1000),(2000,100)]
def run(t,g,start,rcb0,maxit=40):
    z=np.load(f'figures/cloudy/benchmark/t{t}g{g}_cloudless.npz');P=z['P'];N=len(P)
    T0=np.full(N,float(t)) if start=='iso' else z['T']
    b=sd.make_bundle(t,g,P,T0,rcb0);fr=rn.CoupledFluxResidual(b,sd.opacity_ck,T0);ad=sd.cd.adiabat
    x=np.log(T0);i=np.arange(N-1);dl=np.diff(np.log(P));conv=fz.two_zones(i>=rcb0);seen=[];delta=np.full(N,.3);t0=time.time()
    for it in range(maxit+1):
        T=np.exp(x);r=np.asarray(fr(T));gd,lo,hi=ad.layer(T,P);d=np.diff(x)/dl-gd
        m=max(np.abs(np.r_[r[:1],np.where(conv,d,r[1:])]).max(),0);off=max(d[~conv].max(),r[1:][conv].max(),0);seen.append(fz.nstr_of(conv)[1:5])
        if m<1e-8 and off<1e-6 and len(seen)>1 and seen[-1]==seen[-2]: break
        if it==maxit: break
        J=np.asarray(fr.jacobian(T))*T[None,:]
        Ad=np.zeros((N-1,N));Ad[i,i]=-1/dl-lo*T[:-1];Ad[i,i+1]=1/dl-hi*T[1:]
        y,c=fz.lcp(J,r-J@x,Ad,d-Ad@x,conv);c=fz.two_zones(c);y=fz._newton(J,r-J@x,Ad,d-Ad@x,c)
        x=np.clip(fz.limit_lnT(y,x,delta*0+.15),np.log(80),np.log(5199.));conv=c
    n=z['nstr'];ref=tuple(int(k) for k in n[1:5])
    return m,off,it,seen,ref,np.abs(np.exp(x)/z['T']-1).max(),len(dict.fromkeys(seen)),time.time()-t0
if part==0: pass
for k,(t,g) in enumerate(grid):
    if k%4!=part: continue
    for st,r0 in (('iso',80),('iso',45)):
        try: m,off,it,seen,ref,dT,nl,w=run(t,g,st,r0)
        except (ArithmeticError,ValueError,np.linalg.LinAlgError) as e: print('DIS',t,g,st,r0,'ERR',type(e).__name__,e,flush=True);continue
        print(f"DIS {t} {g} {st} rcb0 {r0}: {'OK ' if m<1e-8 and off<1e-6 else 'no '} m {m:.0e} off {off:.1e} its {it} layouts tried {nl} zones {seen[-1]} stored {ref} dT {dT:.1e} {w:.0f}s",flush=True)
