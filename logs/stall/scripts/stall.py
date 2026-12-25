import re,glob,numpy as np,pandas as pd
rows=[]
for f in glob.glob('logs/sweep_diamondback/solar_?.log'):
    its=None;settle=None;taking=0
    for l in open(f):
        if l.startswith('free zones: from'): its=[];settle=None;taking=0;res=None
        m=re.match(r'\s+it\s+(\d+)\s+([\d.]+) s: zones \((\d+), (\d+), (\d+), (\d+)\), max\|G\| (\S+?), zones off by ([\d.e+-]+)(.*)',l)
        if m and its is not None:
            n=re.search(r'(\d+) levels limited',m[9]);s=re.search(r'step ([\d.]+)',m[9])
            its.append((int(m[1]),tuple(map(int,m.groups()[2:6])),float(m[7]),float(m[8]),int(n[1]) if n else -1,float(s[1]) if s else np.nan))
            if 'zones repeat' in m[9]: settle=int(m[1])
            if 'taking' in m[9]: taking+=1
        if l.startswith('RESULT') and ' new:' in l:
            mo=l.split()[1]
            if not its: rows.append(dict(model=mo));continue
            z=[i[1] for i in its]; tail=its[-15:]
            k=len(z)-1
            while k>0 and z[k-1]==z[-1]:k-=1
            rows.append(dict(model=mo,flag=int(l.split('flag ')[1][0]),ok='PASS' in l,n=its[-1][0],settle=settle,taking=taking,frozen_from=k,layouts=len(set(z)),
               z=z[-1],thin=(z[-1][2]>0 and z[-1][1]-z[-1][0]<=2),m=its[-1][2],mmin=min(i[2] for i in its),mmed=np.median([i[2] for i in tail]),off=its[-1][3],offs=its[settle][3] if settle else np.nan,lim=np.median([i[4] for i in tail]),step=np.nanmedian([i[5] for i in tail])))
D=pd.DataFrame(rows).drop_duplicates('model',keep='last');D.to_pickle('/private/tmp/claude-501/s/984325798269/scratchpad/stall.pkl')
