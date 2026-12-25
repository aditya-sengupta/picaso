"""Newton with free convective zones and PICASO's Kzz (cloudy fluxes); unknowns: T, and the radiative flux y of the convective layers that drives Kzz."""
import time, numpy as np
import picaso.rcb_nlp as rn, picaso.virga_tangent as vt
from picaso.flux_jacobian import thermal_flux_jacobian_cloud
from mz import lcp,two_zones,nstr_of,shift,runs
YMAX=-1e-5

class Model:
    def __init__(s,fr,adiabat):
        s.fr,s.cl,s.adiabat=fr,fr.clouds,adiabat; s.P=np.asarray(fr.pressure,float); s.N=len(s.P); s.dl=np.diff(np.log(s.P)); s.Ft=None; s.nev=s.njac=0; s.te=s.tj=0.
    def kz_args(s,clear,y,conv,ns):
        N=s.N; tid=np.asarray(clear.tidal,float); norm=np.broadcast_to(np.asarray(clear.norm,float),(N,)); yy=np.where(conv,np.minimum(y,YMAX),0.)     # radiative layers: balance
        Fk=np.zeros(N); Fk[:N-1]=(yy*norm[1:]-tid[1:])/clear.rfaci; Fk[-1]=Fk[-2]
        if s.Ft is None:
            Fl,_,Ft=clear._thermal_fluxes(s.T,with_top=True); s.Ft=Ft*(1-(clear.rfaci*Fl[0]+tid[0])/np.sum(Ft))
        return Fk,s.Ft,norm
    def eval(s,T,y,conv):
        t=time.perf_counter(); cl=s.cl; N=s.N; s.T=T=np.array(T,float); s.conv=conv; s.y=y; s.ns=np.array([int(q) for q in nstr_of(conv)])
        clear=s.fr._clear_at(T); s.clear=clear; A=clear.Atmosphere; s.mmw=float(np.mean(A.mmw_layer)); s.Fk,Fd,s.norm=s.kz_args(clear,y,conv,s.ns); s.Fd=Fd
        s.kz=cl._get_kzz(cl.grav,clear.tidal,clear.rfaci*s.Fk,Fd,cl.adiabat_bundle,s.ns,A)
        o=vt.eddysed_tangent(cl.tangent_setup,T,s.P,s.kz,cl.grav_cgs,s.mmw,np.zeros((N,0)),np.zeros((N,0)))
        s.cld=dict(opd_per_layer=o['opd'],single_scattering=o['w0'],asymmetry=o['g0'],pressure=o['pressure'],wave=o['wave'])
        s.f=cl.attach(clear,s.cld); Fl,Fm,Ft=s.f._thermal_fluxes(T,with_top=True); r=(clear.rfaci*np.r_[Fl[0],Fm[:-1]]+np.asarray(clear.tidal,float))/s.norm
        s.Ft=Ft*(1-r[0]*s.norm[0]/np.sum(Ft)); s.nev+=1; s.te+=time.perf_counter()-t; return r
    def jac(s):
        """dr/dlnT at fixed y, dr/dy"""
        t=time.perf_counter(); cl,N,T,clear,f=s.cl,s.N,s.T,s.clear,s.f; A=clear.Atmosphere; I=np.eye(N); Z=np.zeros((N,N))
        dclear=s.fr.optical_derivatives(T); dprops=s.fr._mix_cloud(dclear,f,clear)
        dF=np.zeros((N,N)); k=np.flatnonzero(s.conv); dF[k,k]=s.norm[k+1]
        kz2,dkz=vt.kzz_tangent(cl.grav,clear.tidal,clear.rfaci*s.Fk,np.sum(s.Fd),cl.adiabat_bundle,s.ns,T,s.P,A.mmw_layer,A.dtdp,np.hstack([I,Z]),np.hstack([Z,dF]),np.zeros(2*N),cl._grad)
        o=vt.eddysed_tangent(cl.tangent_setup,T,s.P,s.kz,cl.grav_cgs,s.mmw,np.hstack([I,Z]),dkz); coef=vt.coefficients(o).reshape(N-1,-1,2*N)
        rg=cl.on_grid(s.cld,f.Opagrid.wno); bg=rg(o['basis']); bg=bg.reshape(N-1,-1,3,bg.shape[-1])
        sc=np.array([(np.abs(coef[:,:,:N]).max()+1e-30)/(np.abs(coef[:,:,N:]).max()+1e-30)])[0]
        def J(c):
            Jl,Jm=thermal_flux_jacobian_cloud(f.Atmosphere,f.OpacityWEd,f.OpacityNoEd,f.ScatteringPhase,f.Disco,f.Opagrid,*dprops,bg,np.ascontiguousarray(c),rg(s.cld['opd_per_layer']),rg(s.cld['single_scattering']),T=T)[:2]
            return clear.rfaci*rn._assemble(Jl,Jm)/s.norm[:,None]
        JT=J(coef[:,:,:N]); Jy=(J(coef[:,:,:N]+sc*coef[:,:,N:])-JT)/sc if len(k) else np.zeros((N,N))
        s.njac+=1; s.tj+=time.perf_counter()-t; return JT*T[None,:],Jy[:,:N-1]

WMIN=(-YMAX)**(1/3)
cbrt=lambda y: np.maximum(-y,-YMAX)**(1/3)

def inner(r,JT,Jw,w0,dv,on,w):
    """w on the convective layers with -w^3 = r + JT dv + Jw (w - w0) (w >= WMIN): the flux-mixing loop in the linear model"""
    k=np.flatnonzero(on); w=w.copy(); w[~on]=w0[~on]; b=(r+JT@dv)[1:]
    if not len(k): return w
    A=Jw[1:][np.ix_(k,k)]
    for _ in range(40):
        wk=w[k]; c=b[k]+A@(wk-w0[k])+wk**3; at=(wk<=WMIN)&(c>0)            # at the floor and wanting less: stays
        M_=A+np.diag(3*wk**2); f=~at
        if not f.any(): break
        dw=np.zeros(len(k)); dw[f]=np.linalg.solve(M_[np.ix_(f,f)],-c[f]); wn=np.maximum(np.clip(wk+dw,wk-.3,wk+.3),WMIN); w[k]=wn
        if np.abs(wn-wk).max()<1e-13: break
    return w

def solve(M,lnT0,conv0,limit,bounds,tol=1e-8,max_iter=30,t_limit=0.1,floor=35,reuse=0.25,settle_m=1e-2,repeats=2,passes=4,cons=5e-3,say=print):
    P,dl,N=M.P,M.dl,M.N; i=np.arange(N-1); clip=lambda x:np.clip(x,*bounds)
    v=np.array(lnT0,float); conv=two_zones(conv0); delta=np.full(N,t_limit); dv_prev=np.zeros(N); t0=time.time(); hist=[]; count={}; settled=final=False; tried={}; lastc=~conv
    w=cbrt(np.asarray(M.fr._clear_at(np.exp(v))(np.exp(v)))[1:]); J=None; mprev=np.inf; prev=None
    def newton(Ar,br,Ad,bd,c): rad=~c; return np.linalg.solve(np.concatenate([Ar[:1],np.where(rad[:,None],Ar[1:],Ad)]),-np.concatenate([br[:1],np.where(rad,br[1:],bd)]))
    for it in range(max_iter+1):
        ns=tuple(int(q) for q in nstr_of(conv)); T=np.exp(v); r=np.asarray(M.eval(T,-w**3,conv)); g,dlo,dhi=M.adiabat.layer(T,P); d=np.diff(v)/dl-g
        e=np.where(conv,np.minimum(r[1:],YMAX)+w**3,0.); m=max(float(np.abs(np.r_[r[:1],np.where(conv,d,r[1:])]).max()),float(np.abs(e).max()))
        u=max(d[~conv].max(),0.); q=max(r[1:][conv].max(),0.); same=prev==ns; hist.append(dict(v=v,w=w,conv=conv,T=T,nstr=ns,m=m,u=u,q=q,t=time.time()-t0))
        if not same: count[ns]=count.get(ns,0)+1
        if not final and ((m<tol and same and (lastc==conv).all()) or (m<settle_m and max(u,q)<cons)): final=True
        done=m<tol and same and (max(u,q)<=1e-6 or final); note=''
        if not settled and count[ns]>=repeats:
            settled=True; k=min(range(it+1),key=lambda k:hist[k]['m']); note=f' -- zones repeat: settling from iterate {k}'
            if k!=it: h=hist[k]; say(f'  it {it:2d} {time.time()-t0:5.1f}s: zones {ns[1:5]} max|G| {m:.1e}{note}'); v,w,conv=h['v'],h['w'],h['conv']; J=None; prev=None; mprev=np.inf; delta[:]=t_limit; dv_prev[:]=0; continue
        z=np.r_[v,w]; fresh=True
        if J is not None and (same or settled) and m<=reuse*mprev:
            dz=z-zp; nn=dz@dz
            if nn>0: J=J+np.outer(r-rp-J@dz,dz)/nn
            fresh=False
        if not done and it<max_iter:
            if fresh: JT,Jy=M.jac(); J=np.hstack([JT,Jy*(-3*w**2)[None,:]])
            JT,Jw=J[:,:N],J[:,N:]; Ad=np.zeros((N-1,N)); Ad[i,i]=-1/dl-dlo*T[:-1]; Ad[i,i+1]=1/dl-dhi*T[1:]; bd=d-Ad@v; c=conv; n=0; x=v.copy(); wm=w.copy(); free=not final and (not settled or m<settle_m)
            for p in range(passes):                                        # the flux-mixing loop is nonlinear in the model: relinearize it at the model's own solution
                wm=inner(r,JT,Jw,w,x-v,conv,wm); act=conv&(wm>WMIN); k=np.flatnonzero(act); SR=np.zeros((N-1,N))
                if len(k): SR[k]=-np.linalg.solve(Jw[1:][np.ix_(k,k)]+np.diag(3*wm[k]**2),JT[1:][k])       # dw/dlnT
                Ar=JT+Jw@SR; br=r+JT@(x-v)+Jw@(wm-w)-Ar@x; xo=x
                if free: x,c,n,ok=lcp(Ar,br,Ad,bd,c,floor=floor); c=two_zones(c)
                x=clip(newton(Ar,br,Ad,bd,c)); x=v+np.clip(x-v,-.5,.5)
                if np.abs(x-xo).max()<1e-10: break
            if free and settled and not (c==conv).all():
                tried[ns]=(max(u,q),conv.copy(),v.copy(),w.copy()); c=shift(conv,c); ks=list(tried.values()); best=min(ks,key=lambda k:k[0]); n2=tuple(int(q) for q in nstr_of(c))
                if n2 in tried or n2==ns or (len(ks)>=3 and ks[-1][0]>best[0] and ks[-2][0]>best[0]):
                    final=True; c=best[1]; note=f' -- no whole-layer zones fully consistent: least inconsistent {nstr_of(c)[1:5]}'
                    if not (c==conv).all(): v,w,conv=best[2],best[3],c; J=None; prev=None; mprev=np.inf; say(note); continue
                x=clip(newton(Ar,br,Ad,bd,c))
            dx=x-v; rev=(dx*dv_prev<0)&(np.abs(dx)>1e-12); delta=np.where(rev,.5*delta,np.minimum(1.5*delta,t_limit)); vn=clip(limit(x,v,delta)); lim=int((vn!=x).sum())
        say(f'  it {it:2d} {time.time()-t0:5.1f}s: zones {ns[1:5]} max|G| {m:.1e} flux loop {np.abs(e).max():.0e} unstable {u:.1e} conv r {q:.1e}'+('' if done or it==max_iter else f' | next {tuple(int(q) for q in nstr_of(c)[1:5])} (lcp {n}) step {np.abs(dx).max():.2f} limited {lim}{"" if fresh else " broyden"}{note}'))
        if done or it==max_iter: break
        dv=vn-v; wn=inner(r,JT,Jw,w,dv,conv,wm); ro=(r+JT@dv+Jw@(wn-w))[1:]; wn=np.where(conv,wn,cbrt(ro))      # newly convective layers start from their predicted flux
        lastc=c; zp,rp,mprev,prev=z,r,m,ns; dv_prev=dv; v=vn; w=wn; conv=c
    return dict(T=T,nstr=ns,m=m,u=u,q=q,its=it,jac=M.njac,ok=done,hist=hist,wall=time.time()-t0,final=final,te=M.te,tj=M.tj)

def check(M,T,y,conv):
    """Jacobians against central differences"""
    M.eval(T,y,conv); JT,Jy=M.jac(); rng=np.random.default_rng(0)
    for name,dT,dy in (('T',rng.normal(size=M.N),0*y),('y',0*T,rng.normal(size=M.N-1)*conv*np.abs(y))):
        for h in (1e-4,1e-5):
            a=np.asarray(M.eval(T*np.exp(h*dT),y+h*dy,conv))-np.asarray(M.eval(T*np.exp(-h*dT),y-h*dy,conv)); a/=2*h; b=JT@dT+Jy@dy; print(f'CHECK d/d{name} h {h}: error {np.abs(a-b).max():.1e} of {np.abs(a).max():.1e}',flush=True)
