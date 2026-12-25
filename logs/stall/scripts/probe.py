"""Rerun capped solves, then probe the stalled states: Jacobian vs finite differences, and max|G| along the Newton direction with zones held."""
import sys,os
sys.path.insert(0,'/Users/adityasengupta/picaso/scripts/free_rcb')
models=sys.argv[1:];sys.argv=sys.argv[:1]
import numpy as np, sweep_diamondback as sd, benchmark_cloudy as bc, picaso.climate as climate, picaso.rce_free_zones as fz
np.set_printoptions(linewidth=200,precision=3)
climate.JACOBIAN_METHOD,climate.FLUX_METHOD='analytic','fused'
rec=[];orig=fz.CloudyModel.jacobian
def jac(self):
    J=orig(self);rec.append((self,self.at['T'],self.at['w'],self.at['conv'],self.at['Ftop'],J));return J
fz.CloudyModel.jacobian=jac
def G(M,x,w,conv,Ftop):
    M.Ftop=Ftop;T=np.exp(x);r=M(T,w,conv);g=M.adiabat.layer(T,M.P)[0];d=np.diff(x)/M.dlnP-g
    base=tuple(int(np.flatnonzero(np.asarray(M.at['cld']['opd_per_layer']).max(1)>0).max(initial=-1)) for _ in [0])
    return np.r_[r[:1],np.where(conv,d,r[1:]),np.where(conv,r[1:]+w**3,0)],r,base
for mo in models:
    T0,rcb=sd.cloudless(mo);t,g,f=sd.split(mo);P,_=sd.cd.load_pt(mo+'_m0.0_co1.0')
    b=sd.setup(mo,T0,rcb);rec.clear();out=bc.run_new(b,np.array(T0,float),rcb,two_zones=True)
    print('\n=====',mo,'converged',out['converged'],'jacs',len(rec))
    R=list(rec);n=len(R)
    for q in sorted({n//2,3*n//4,n-1}):
        M,T,w,conv,Ft,(JT,Jw)=R[q];N=M.N;x=np.log(T)
        G0,r0,b0=G(M,x,w,conv,Ft);_,glo,ghi=M.adiabat.layer(T,M.P);i=np.arange(N-1)
        Ad=np.zeros((N-1,N));Ad[i,i]=-1/M.dlnP-glo*T[:-1];Ad[i,i+1]=1/M.dlnP-ghi*T[1:]
        k=np.flatnonzero(conv)
        A=np.zeros((N+len(k),)*2);A[0,:N]=JT[0];A[0,N:]=Jw[0][k]
        A[1:N,:N]=np.where(conv[:,None],Ad,JT[1:]);A[1:N,N:]=np.where(conv[:,None],0,Jw[1:][:,k])
        A[N:,:N]=JT[1:][k];A[N:,N:]=Jw[1:][np.ix_(k,k)]+np.diag(3*w[k]**2)
        rhs=np.r_[G0[:N],G0[N:][k]];dz=-np.linalg.solve(A,rhs);sv=np.linalg.svd(A,compute_uv=False)
        dx=dz[:N];dw=np.zeros(N-1);dw[k]=dz[N:]
        print(f'-- iterate {q}: zones {fz.nstr_of(conv)[1:5]} max|G| {np.abs(G0).max():.2e} at row {np.abs(G0).argmax()} | Newton |dx| {np.abs(dx).max():.2e} at level {np.abs(dx).argmax()}, |dw| {np.abs(dw).max():.2e} | smallest sv {sv[-3:]}, w<=min {int((w[k]<=fz.W_MIN*1.001).sum())}')
        for a in (1e-6,1e-5,1e-4,1e-3,1e-2,.03,.1,.3,1.):
            Ga,ra,ba=G(M,np.clip(x+a*dx,*M.lnT_bounds),w+a*dw,conv,Ft)
            D=Ga-G0; lin=-a*G0; e=D-lin; j=np.abs(e).argmax()
            print(f'   a {a:.0e}: max|G| {np.abs(Ga).max():.3e} rms {np.sqrt((Ga**2).mean()):.3e} (0: {np.sqrt((G0**2).mean()):.3e})  nonlinear part/linear {np.abs(e).max()/max(np.abs(lin).max(),1e-300):.2e} at row {j}')
        # Jacobian against differences for random smooth and single-level directions
        for nm,v in (('smooth',np.sin(np.linspace(0,9,N))),('level60',np.eye(N)[60]),('level45',np.eye(N)[45])):
            pr=JT@v;s=[]
            for h in (1e-3,1e-4,1e-5,-1e-5):
                M.Ftop=Ft;ra=M(np.exp(x+h*v),w,conv);s.append(np.abs((ra-r0)/h-pr).max()/np.abs(pr).max())
            print('   Jacobian error',nm,'h=1e-3,1e-4,1e-5,-1e-5:',np.array(s))
    sys.stdout.flush()
