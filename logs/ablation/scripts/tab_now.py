import sys,pandas as pd
R=[l.split() for f in sys.argv[1:] for l in open(f) if l.startswith('CLD')]
print('errors',[r[1:6] for r in R if r[4]=='ERR'])
d=pd.DataFrame([r[1:11] for r in R if r[4]!='ERR'],columns='set model v conv ok worst m its jac wall'.split())
for c in 'conv ok its jac wall'.split(): d[c]=d[c].astype(float)
nv=d.v.nunique();d=d[d.groupby('model').v.transform('nunique')==nv]
print(d.groupby(['set','v']).agg(n=('ok','size'),conv=('conv','sum'),ok=('ok','sum'),its=('its','median'),jac=('jac','mean'),wall=('wall','mean')).round(2))
d['s']=[f'{int(a)}/{int(b)}/{int(c)}' for a,b,c in zip(d.ok,d.conv,d.its)]
print('within limits/converged/steps');print(d.pivot(index=['set','model'],columns='v',values='s').to_string())
