"""VirgaClouds with PICASO's Kzz: the convective flux from the net flux of the cloudy atmosphere, not the clear one."""
import time, numpy as np
import picaso.rcb_nlp as rn, picaso.flux_jacobian as fj, picaso.virga_tangent as vt

_full=fj.thermal_flux_jacobian_cloud
STASH={}
def _cloud(*a,**k):
    out=_full(*a,**k); STASH['Jmid']=out[1]; return out
fj.thermal_flux_jacobian_cloud=_cloud

class CloudyKzz(rn.VirgaClouds):
    INNER,INNER_TOL=6,1e-7
    def conv_layers(self,N):
        n=self.rcb_layer if isinstance(self.rcb_layer,tuple) else (0,self.rcb_layer,N-2,0,0,0)
        n=tuple(int(q) for q in n); c=np.zeros(N-1,bool); c[n[1]:(n[3] if n[3] else N-1)]=True
        if n[3]: c[n[4]:]=True
        return c,np.array(n)
    def update(self,bundle,opacityclass,T):
        t0=time.perf_counter(); clear=self.clear_at(bundle,opacityclass,T); A=clear.Atmosphere; N=len(T); P=clear.pressure
        
        if self.rcb_layer is None: self.rcb_layer=tuple(int(q) for q in self._nstr(A,T,P))
        conv,nstr=self.conv_layers(N); mmw=float(np.mean(A.mmw_layer)); tid=np.asarray(clear.tidal)
        last=getattr(self,'flux',None)
        if last is None:
            Fl,Fm,Ft=clear._thermal_fluxes(T,with_top=True)
        else:
            Fm=last['Fm'] if last.get('D') is None else last['Fm']+last['D']@(T-last['T']); Fl,Ft=last['Fl'],last['Ft']
        kz_old=None; self.n_inner=0
        while True:
            Fk=np.array(Fm); Fk[:N-1][~conv]=-tid[1:N][~conv]/clear.rfaci              # radiative layers carry the whole flux
            Fk[:N-1][conv]=np.minimum(Fk[:N-1][conv],-tid[1:N][conv]/clear.rfaci)       # and convection carries none downward
            Fd=np.array(Ft); Fd=Fd*((np.sum(Ft)-(clear.rfaci*Fl[0]+tid[0]))/np.sum(Ft))  # net flux at the top balanced
            kz=self._get_kzz(self.grav,clear.tidal,clear.rfaci*Fk,Fd,self.adiabat_bundle,nstr,A)
            if kz_old is not None and (np.max(np.abs(np.log(kz/kz_old)))<self.INNER_TOL or self.n_inner>=self.INNER): break
            out=vt.eddysed_tangent(self.tangent_setup,T,P,kz,self.grav_cgs,mmw,np.zeros((N,0)),np.zeros((N,0)))
            cld=dict(opd_per_layer=out['opd'],single_scattering=out['w0'],asymmetry=out['g0'],pressure=out['pressure'],wave=out['wave'])
            used=(kz,Fk,Fd); f=self.attach(clear,cld); Fl,Fm,Ft=f._thermal_fluxes(T,with_top=True); kz_old=kz; self.n_inner+=1
        self.mismatch=float(np.max(np.abs(np.log(kz/kz_old))))
        kz,Fk,Fd=used; T=np.array(T,float)
        self.flux=dict(T=T,Fm=Fm,Fl=Fl,Ft=Ft,D=(last or {}).get('D'),conv=conv)
        self.anchor=dict(T=T,clear=clear,cld=cld,kz=kz,nstr=nstr,Fmid=Fk,Ftop=Fd,mmw=mmw); self.last=(T,kz,nstr,cld); self.aux=(clear,Fk,Fd,mmw)
        self.n_calls+=1; self.time+=time.perf_counter()-t0
        return clear,cld

class Residual(rn.CoupledFluxResidual):
    def _cloud_tangent(self):
        cl=self.clouds; a=cl.anchor; v,clear=a['T'],a['clear']; N=len(v); I=np.eye(N); t0=time.perf_counter()
        dclear=self.optical_derivatives(v); D=cl.flux.get('D'); conv=cl.flux['conv']; dF=np.zeros((len(a['Fmid']),N))
        if D is not None:
            on=np.zeros(len(a['Fmid']),bool); on[:N-1]=conv; on&=np.asarray(a['Fmid'])>-np.r_[np.asarray(clear.tidal)[1:N],np.inf][:len(on)]/clear.rfaci-np.inf
            dF[on]=D[on]
        A=clear.Atmosphere
        kz2,dkz=vt.kzz_tangent(cl.grav,clear.tidal,clear.rfaci*a['Fmid'],np.sum(a['Ftop']),cl.adiabat_bundle,a['nstr'],v,clear.pressure,A.mmw_layer,A.dtdp,I,clear.rfaci*dF,np.zeros(N),cl._grad)
        assert np.allclose(kz2,a['kz'],rtol=1e-9)
        out=vt.eddysed_tangent(cl.tangent_setup,v,clear.pressure,a['kz'],cl.grav_cgs,a['mmw'],I,dkz); coef=vt.coefficients(out)
        bg=cl.on_grid(out,clear.Opagrid.wno)(out['basis']); nz=N-1
        cl.tangent=dict(T=v.copy(),basis=out['basis'],coef=coef,basis_grid=bg.reshape(nz,-1,3,bg.shape[-1]),coef_flat=coef.reshape(nz,-1,N)); cl.n_tangents+=1; cl.tangent_time+=time.perf_counter()-t0
        return dclear
    def jacobian(self,T,method='full'):
        J=super().jacobian(T,method); self.clouds.flux['D']=STASH['Jmid']; return J
