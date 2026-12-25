import sys; sys.argv=['x',sys.argv[1],'pass']+sys.argv[2:]
exec(open('/private/tmp/claude-501/s/984325798269/scratchpad/mz/try.py').read())
from picaso.virga_tangent import eddysed_tangent
cl=fr.clouds
def cloud(T,kz,clear):
    out=eddysed_tangent(cl.tangent_setup,T,clear.pressure,kz,cl.grav_cgs,float(np.mean(clear.Atmosphere.mmw_layer)),np.zeros((N,0)),np.zeros((N,0)))
    return dict(opd_per_layer=out['opd'],single_scattering=out['w0'],asymmetry=out['g0'],pressure=out['pressure'],wave=out['wave'])
def res(T,ns,mode,its=60):
    """max|r| in the radiative levels; Kzz from clear-sky fluxes (ours) or from the cloudy atmosphere's (PICASO's), iterated to a fixed point with averaging as PICASO does"""
    clear=cl.clear_at(bundle,opacity_ck,T); A=clear.Atmosphere; f=clear; h=[]; opd0=None
    rad=np.zeros(N,bool); rad[:ns[1]+1]=1
    if ns[3]: rad[ns[3]+1:ns[4]+1]=1
    for k in range(1 if mode=='clear' else its):
        Fl,Fm,Ft=f._thermal_fluxes(T,with_top=True)
        kz=cl._get_kzz(cl.grav,clear.tidal,clear.rfaci*Fm,Ft,cl.adiabat_bundle,np.array(ns),A); c=cloud(T,kz,clear); h=(h+[c])[-4:]
        tau=sum(x['opd_per_layer'] for x in h)/len(h); w=np.divide(sum(x['opd_per_layer']*x['single_scattering'] for x in h)/len(h),tau,out=np.zeros_like(tau),where=tau>0); g=np.divide(sum(x['opd_per_layer']*x['asymmetry'] for x in h)/len(h),tau,out=np.zeros_like(tau),where=tau>0)
        f=cl.attach(clear,dict(c,opd_per_layer=tau,single_scattering=w,asymmetry=g)); r=f(T); ch=0 if opd0 is None else abs(tau-opd0).max(); opd0=tau
    r=np.asarray(r); return np.abs(r[rad]).max(),np.median(np.abs(r[rad])),tau.mean(1).sum(),ch,kz
print()
fz=R+'figures/cloudy/iterations/'
m=sys.argv[1]
for name,p in (('PICASO',f'{fz}{'matched' if m=='t900g316f4' else 'quiet'}/{m}_picaso_cl.npz'),('PICASO tight x100',f'{fz}tight/final100/{m}_picaso_cl.npz'),('old search',f'{fz}matched/{m}_two_cl.npz'),('free zones',f'{S}mz/{m}_q.npz')):
    if not os.path.exists(p): continue
    z=np.load(p); ns=tuple(int(q) for q in z['nstr'][:6])
    for mode in ('clear','cloudy'):
        a=res(z['T'],ns,mode); print(f'KZZ {m} {name:18s} Kzz from {mode:6s} fluxes: max|r| {a[0]:.1e} median {a[1]:.1e}, cloud opd {a[2]:.1f}, last change {a[3]:.0e}',flush=True)
