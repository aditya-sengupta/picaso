import sys,os
sys.path.insert(0,'/Users/adityasengupta/picaso/scripts/free_rcb')
args=sys.argv[1:];sys.argv=sys.argv[:1]
import numpy as np, sweep_diamondback as sd, picaso.climate as climate, picaso.rce_free_zones as fz, picaso.rcb_nlp as rn, picaso.virga_tangent as vt
S=os.path.dirname(os.path.abspath(__file__));coef=vt.coefficients
ALL=dict(t2300g316f2=61,t1900g100f1=59,t2400g100f1=46,t1600g1000f1=66,t2100g31f1=48)
for mo in args:
    z=np.load(f'{S}/follow_{mo}.npz');P=z['P'];t,g,_=sd.split(mo);rcb=ALL[mo];conv=fz.conv_of((0,rcb,89,0,0,0),len(P)-1);xo=None
    for f,T in zip(z['f'],z['T']):
        sd.fast_virga.install();b=sd.make_bundle(t,g,P,T,rcb);b.virga(condensates=sd.cd.CONDENSATES,directory=sd.cd.VIRGA_DIR,fsed=float(f),mh=1,verbose=False)
        M=fz.CloudyModel(b,sd.opacity_ck,T,rn.VirgaClouds(b,sd.AdiabatBundle),sd.cd.adiabat)
        w=fz._w(M.clear_r(T)[1:])
        for _ in range(25):
            r=M(T,w,conv);e=np.abs(np.where(conv,np.minimum(r[1:],fz.R_MAX)+w**3,0)).max();JT,Jw=M.jacobian()
            if e<1e-10:break
            w=fz.flux_loop(r,JT,Jw,w,np.zeros(len(P)),conv,w)
        def mat(JT,Jw):
            N=len(P);i=np.arange(N-1);_,lo,hi=M.adiabat.layer(T,P);Ad=np.zeros((N-1,N));Ad[i,i]=-1/M.dlnP-lo*T[:-1];Ad[i,i+1]=1/M.dlnP-hi*T[1:];k=np.flatnonzero(conv)
            JJ=JT-Jw[:,k]@np.linalg.solve(Jw[1:][np.ix_(k,k)]+np.diag(3*w[k]**2),JT[1:][k]);return np.concatenate([JJ[:1],np.where(conv[:,None],Ad,JJ[1:])])
        A=mat(JT,Jw);vt.coefficients=lambda o:np.zeros_like(coef(o));J0=M.jacobian()[0];vt.coefficients=coef;A0=mat(J0,0*Jw)
        # feedback matrix: I - A0^-1 (A0 - A); eigenvalue of A0^-1 A nearest zero = 1 - gain
        ev=np.linalg.eigvals(np.linalg.solve(A0,A));ii=np.abs(ev).argsort()[:3]
        s,ld=np.linalg.slogdet(A);s0=np.linalg.slogdet(A0)[0];sv=np.linalg.svd(A,compute_uv=False)[-1]
        amp=np.abs(np.linalg.inv(A)).sum(1).max()/np.abs(np.linalg.inv(A0)).sum(1).max()
        print(f"FOLD {mo} fsed {f:.3f}: max|r| {np.abs(r[np.r_[True,~conv]]).max():.0e} smallest sv {sv:.2e} det sign vs fixed cloud {s*s0:+.0f} | 1-gain nearest 0: {np.round(ev[ii],3)} | max gain {np.max(1-ev.real):.2f} | min Re(1-gain) {ev.real.min():.2f} largest |.| {np.abs(ev).max():.1f} | error amplification vs fixed cloud {amp:.1f}",flush=True)
