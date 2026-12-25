"""Trace zigzag runs: every iterate, clouds, and the singular directions of the zone-held Newton matrix with and without the clouds' response."""
import sys,os
sys.path.insert(0,'/Users/adityasengupta/picaso/scripts/free_rcb')
models=sys.argv[1:];sys.argv=sys.argv[:1]
import numpy as np, sweep_diamondback as sd, picaso.climate as climate, picaso.rce_free_zones as fz, picaso.rcb_nlp as rn, picaso.virga_tangent as vt
climate.JACOBIAN_METHOD,climate.FLUX_METHOD='analytic','fused'
S=os.path.dirname(os.path.abspath(__file__)); rec=[];cc,cj,coef=fz.CloudyModel.__call__,fz.CloudyModel.jacobian,vt.coefficients
def call(self,T,w,conv):
    r=cc(self,T,w,conv);a=self.at['cld'];rec.append(dict(T=np.array(T),w=np.array(w),conv=conv.copy(),r=np.array(r),opd=np.array(a['opd_per_layer']),ssa=np.array(a['single_scattering']),kz=np.array(self.at['kz'])));return r
def jac(self):
    J=cj(self)
    vt.coefficients=lambda o:np.zeros_like(coef(o))
    try: J0=cj(self)                              # cloud held fixed
    finally: vt.coefficients=coef
    rec[-1]|=dict(JT=J[0],Jw=J[1],JT0=J0[0]);return J
def mat(M,T,w,conv,JT,Jw):
    N=M.N;i=np.arange(N-1);_,lo,hi=M.adiabat.layer(T,M.P);Ad=np.zeros((N-1,N));Ad[i,i]=-1/M.dlnP-lo*T[:-1];Ad[i,i+1]=1/M.dlnP-hi*T[1:];k=np.flatnonzero(conv)
    # eliminate w: -w^3=r there
    Aw=Jw[1:][np.ix_(k,k)]+np.diag(3*np.maximum(w[k],fz.W_MIN)**2);JJ=JT-Jw[:,k]@np.linalg.solve(Aw,JT[1:][k])
    return np.concatenate([JJ[:1],np.where(conv[:,None],Ad,JJ[1:])])
for mo in models:
    rec.clear();T0,rcb=sd.cloudless(mo);b=sd.setup(mo,T0,rcb)
    fz.CloudyModel.__call__,fz.CloudyModel.jacobian=call,jac
    rn.RCBPressureSystem.on_iterate=None
    o=fz.solve(b,sd.opacity_ck,np.array(T0,float),rcb,sd.cd.adiabat,rn.VirgaClouds(b,sd.AdiabatBundle),verbose=True)
    fz.CloudyModel.__call__,fz.CloudyModel.jacobian=cc,cj
    M=o['model'];P=M.P;top=P<.1;saw=(-1.)**np.arange(M.N)
    print('\n=====',mo,'levels above 0.1 bar',top.sum())
    out=[]
    for n,q in enumerate(rec):
        rough=np.abs(np.diff(np.log(q['T']),2));kk=np.flatnonzero(P[1:-1]<.1);j=kk[rough[kk].argmax()]
        t=q['opd'][:,q['opd'].shape[1]//2]; s=''
        if 'JT' in q:
            A=mat(M,q['T'],q['w'],q['conv'],q['JT'],q['Jw']);A0=mat(M,q['T'],q['w'],q['conv'],q['JT0'],0*q['Jw']);u,sv,vh=np.linalg.svd(A);sv0,vh0=np.linalg.svd(A0)[1:]
            v=vh[-1];sgn=np.mean(np.sign(v[1:]*v[:-1])[np.abs(v[1:])>.1*np.abs(v).max()]<0) if (np.abs(v[1:])>.1*np.abs(v).max()).any() else 0
            q['v']=v;q['sv']=sv;q['sv0']=sv0
            diag=np.diag(q['JT']-q['JT0'])
            s=f"| sv {sv[-1]:.1e} fixed cloud {sv0[-1]:.1e} | weakest dir peak lvl {np.abs(v).argmax()} ({P[np.abs(v).argmax()]:.1e} bar) alternating {sgn:.2f} frac above .1 bar {(v[top]**2).sum():.2f}"
        print(f"{n:2d} rough {rough[j]:.3f} at lvl {j+1} ({P[j+1]:.1e} bar) max|r| rad {np.abs(q['r'][1:][~q['conv']]).max():.1e} tau>.1bar {t[top[1:]].sum():.2g} cloudy layers above .1: {(t[top[1:]]>1e-4).sum()} {s}")
    keys=('T','r','conv','kz','w');np.savez(f'{S}/spiky_{mo}.npz',P=P,T0=T0,**{k:np.array([q[k] for q in rec]) for k in keys},tau=np.array([q['opd'][:,q['opd'].shape[1]//2] for q in rec]),jn=np.array([n for n,q in enumerate(rec) if 'v' in q]),v=np.array([q['v'] for q in rec if 'v' in q]),sv=np.array([q['sv'] for q in rec if 'v' in q]),sv0=np.array([q['sv0'] for q in rec if 'v' in q]),JT=np.array([q['JT'] for q in rec if 'v' in q]),JT0=np.array([q['JT0'] for q in rec if 'v' in q]))
    sys.stdout.flush()
