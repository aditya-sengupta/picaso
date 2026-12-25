"""Prototype: Newton on radiative-convective equilibrium with the convective zones free (linearized complementarity problem per iterate)."""
import time
import numpy as np

def runs(c):
    e=np.flatnonzero(np.diff(np.r_[False,c,False].astype(int))); return [(a,b) for a,b in zip(e[::2],e[1::2])]     # [a,b)

def two_zones(conv):
    """At most two zones, the lower one reaching the bottom: drop detached zones other than the thickest."""
    c=conv.copy(); c[-1]=True
    z=runs(c)
    if len(z)>2:
        # merge across the thinnest gap until two are left
        while len(z)>2:
            gaps=[z[i+1][0]-z[i][1] for i in range(len(z)-1)]; i=int(np.argmin(gaps)); c[z[i][1]:z[i+1][0]]=True; z=runs(c)
    return c

def nstr_of(c):
    z=runs(c); N1=len(c)-1
    return (0,z[0][0],N1,0,0,0) if len(z)==1 else (0,z[0][0],z[0][1],z[0][1],z[1][0],N1)

def lcp(A_r,b_r,A_d,b_d,conv,maxit=60,floor=0):
    """x with, per layer, either r=0 & d<=0 (radiative) or d=0 & r<=0 (convective), r=A_r x+b_r, d=A_d x+b_d. Row 0 of r is always radiative."""
    c=conv.copy(); seen=set(); n=0; single=False
    while True:
        rad=~c
        A=np.concatenate([A_r[:1],np.where(rad[:,None],A_r[1:],A_d)]); b=np.concatenate([b_r[:1],np.where(rad,b_r[1:],b_d)])
        x=np.linalg.solve(A,-b); r=A_r@x+b_r; d=A_d@x+b_d
        bad=np.where(rad,d>1e-9,r[1:]>1e-9); bad[-1]=False; bad[:floor]&=c[:floor]
        n+=1
        if not bad.any() or n>=maxit: return x,c,n,not bad.any()
        k=c.tobytes(); single=single or k in seen; seen.add(k)
        if single:                              # Murty's rule: only the deepest violator
            i=np.flatnonzero(bad)[-1]; c[i]=~c[i]
        else: c=np.where(bad,~c,c)

def shift(c0,c1):
    """Each boundary of c0 moved one layer toward c1 (same number of zones), else c1."""
    a,b=runs(c0),runs(c1)
    if len(a)!=len(b): return c1.copy()
    c=np.zeros(len(c0),bool)
    for (p,q),(x,y) in zip(a,b): c[p+int(np.sign(x-p)):q+int(np.sign(y-q))]=True
    return two_zones(c)

def solve(system,lnT0,conv0,limit,tol=1e-8,max_iter=30,t_limit=0.1,floor=35,reuse=0.25,settle_m=1e-3,repeats=3,say=print):
    fr,P,dl,N=system.fr,system.P,system.dlnP,system.N; i=np.arange(N-1)
    v=np.array(lnT0,float); conv=two_zones(conv0); delta=np.full(N,t_limit); dv_prev=np.zeros(N)
    J=None; hist=[]; t0=time.time(); mprev=np.inf; nj=0; prev=None; count={}; settled=final=False; tried={}; lastc=~conv
    def newton(A_r,b_r,A_d,b_d,c):
        rad=~c; return np.linalg.solve(np.concatenate([A_r[:1],np.where(rad[:,None],A_r[1:],A_d)]),-np.concatenate([b_r[:1],np.where(rad,b_r[1:],b_d)]))
    for it in range(max_iter+1):
        ns=tuple(int(q) for q in nstr_of(conv)); system.set_zones(ns); system._rcb_hint(0.)
        T=np.exp(v); r=fr(T,exact=True); g,dlo,dhi=system.adiabat.layer(T,P); d=np.diff(v)/dl-g
        G=np.concatenate([r[:1],np.where(conv,d,r[1:])]); m=float(np.abs(G).max())
        u=max(d[~conv].max(),0.); q=max(r[1:][conv].max(),0.); same=prev==ns
        hist.append(dict(v=v,conv=conv,T=T,nstr=ns,m=m,u=u,q=q,t=time.time()-t0,r=r,d=d))
        if m<tol and same and not final and (two_zones(lastc)==conv).all() and it: final=True
        done=m<tol and same and (max(u,q)<=1e-6 or final)
        note=''
        if not same: count[ns]=count.get(ns,0)+1
        if not settled and count[ns]>=repeats:
            settled=True; k=min(range(it+1),key=lambda k:hist[k]['m']); note=f' -- zones repeat: settling from iterate {k}'
            if k!=it:                             # restart there, zones held
                h=hist[k]; say(f'  it {it:2d} {time.time()-t0:5.1f}s: zones {ns[1:5]} max|G| {m:.1e}{note}')
                v,conv=h['v'],h['conv']; J=None; prev=None; mprev=np.inf; delta[:]=t_limit; dv_prev[:]=0; continue
        fresh=True
        if J is not None and (same or settled) and m<=reuse*mprev:
            dT=T-Tp; nn=dT@dT
            if nn>0: J=J+np.outer(r-rp-J@dT,dT)/nn
            fresh=False
        if not done and it<max_iter:
            if fresh: J=fr.jacobian(T,method=system.jacobian_method); nj+=1
            A_r=J*T[None,:]; b_r=r-A_r@v
            A_d=np.zeros((N-1,N)); A_d[i,i]=-1/dl-dlo*T[:-1]; A_d[i,i+1]=1/dl-dhi*T[1:]; b_d=d-A_d@v
            c=conv; n=0
            if not final and (not settled or m<settle_m):
                x,c,n,ok=lcp(A_r,b_r,A_d,b_d,conv,floor=floor); c=two_zones(c)
                if (c==conv).all() and m<tol and same: final=True
                if settled:
                    if not (c==conv).all():
                        tried[ns]=(max(u,q),conv.copy(),v.copy()); c=shift(conv,c); ks=list(tried.values()); best=min(ks,key=lambda k:k[0])
                        n2=tuple(int(q) for q in nstr_of(c))
                        if n2 in tried or n2==ns or (len(ks)>=3 and ks[-1][0]>best[0] and ks[-2][0]>best[0]):
                            final=True; c=best[1]; note=f' -- no whole-layer zones are fully consistent: least inconsistent {nstr_of(c)[1:5]}'
                            if not (c==conv).all(): v=best[2]; conv=c; J=None; prev=None; mprev=np.inf; say(note); continue
            x=system.clip(newton(A_r,b_r,A_d,b_d,c)); dx=x-v
            rev=(dx*dv_prev<0)&(np.abs(dx)>1e-12); delta=np.where(rev,.5*delta,np.minimum(1.5*delta,t_limit))
            vn=system.clip(limit(x,v,delta)); lim=int((vn!=x).sum())
        say(f'  it {it:2d} {time.time()-t0:5.1f}s: zones {ns[1:5]} max|G| {m:.1e} unstable {u:.1e} conv r {q:.1e}'+('' if done or it==max_iter else f' | next {tuple(int(q) for q in nstr_of(c)[1:5])} (lcp {n}) step {np.abs(dx).max():.2f} limited {lim}{"" if fresh else " broyden"}{note}')+(f' inner {fr.clouds.n_inner} ({fr.clouds.mismatch:.0e})' if hasattr(fr.clouds,'n_inner') else ''))
        if done or it==max_iter: break
        lastc=c; Tp,rp,mprev,prev=T,r,m,ns; dv_prev=vn-v; v=vn; conv=c
    return dict(T=T,nstr=ns,m=m,u=u,q=q,its=it,jac=nj,ok=done,hist=hist,wall=time.time()-t0,final=final)
