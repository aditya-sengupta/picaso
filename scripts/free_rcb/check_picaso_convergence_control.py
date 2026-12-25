import sys,glob,re,os; sys.path.insert(0,'scripts/free_rcb')
from check_picaso_convergence import *
import pandas as pd
R=[]
for f in sorted(glob.glob('figures/cloudy/benchmark/t*g*_cloudless.npz')):
    z=np.load(f); t,g=map(int,re.match(r't(\d+)g(\d+)',os.path.basename(f)).groups()); T,P=z['T'],z['P']
    b=jdi.inputs(calculation='browndwarf',climate=True); b.gravity(gravity=g,gravity_unit=u.Unit('m/(s**2)')); b.effective_temp(t)
    b.inputs_climate(temp_guess=T.copy(),pressure=P,rcb_guess=50,rfacv=0.0); b.atmosphere(mh=1,cto_relative=1,chem_method='visscher')
    r=FluxResidual.from_bundle(b,opacity_ck,temperature=T)(T); R.append(dict(model=f'{t}_{g}',tint=t,**metrics(T,P,r,z['nstr'])))
d=pd.DataFrame(R); print(len(d)); print(d[['flux_max','super_max','conv_down','rcb_deep_kink','rcb_deep_flux']].describe().round(5))
print('fail flux',(d.flux_max>5e-3).sum(),'super',(d.super_max>.02).sum(),'conv',(d.conv_down>5e-3).sum(),'any',((d.flux_max>5e-3)|(d.super_max>.02)|(d.conv_down>5e-3)).sum())
print(d[(d.super_max>.02)|(d.conv_down>5e-3)][['model','super_max','super_layer','conv_down','conv_layer','n1','n3','n4']])
a=pd.read_pickle('logs/picaso_audit/all.pkl'); m=a[(a.kind=='ns')&(a.cl=='cloudless')&(a.tint>=900)]; print('PICASO ns cloudless Tint>=900',len(m),m[['F','S','C5','any']].mean())
