"""Spiky unconverged runs of the sweep: how the spikes start, the smooth solution, and the cloud feedback gain. Run from the repo root.
Data: spiky_cases_data.npz, from logs/stall/scripts/{spiky,follow,fold}.py."""
import numpy as np,re,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b5b5b5'})
B,O,I,G='#257de0','#f47230','#191919','#a0a0a0'
fig,ax=plt.subplots(1,3,figsize=(15,5.6),layout='constrained')
m='t2400g100f1';q=np.load('figures/cloudy/sweep_diamondback/spiky_cases_data.npz');d=np.load('figures/cloudy/sweep_diamondback/%s_m0.0.npz'%m);P=q['P']
a=ax[0]
for n,c in ((0,'#c8c8c8'),(1,'#a9cdf5'),(2,'#6aa7ec'),(4,B)): a.semilogy(q['T_iterates'][n],P,color=c,lw=1.8,label='start (cloudless)' if n==0 else f'after {n} step'+'s'*(n>1))
a.set(ylim=(1,P[0]),xlim=(0,3200),xlabel='temperature (K)',ylabel='pressure (bar)');a.set_title(m+': spikes appear in the first steps',loc='left',fontsize=11);a.legend(frameon=False,loc='lower left')
a=ax[1];a.semilogy(q['T_iterates'][-1],P,color=O,lw=1.6,label='from the cloudless start, 40 steps');a.semilogy(q['T_followed'],P,color=B,lw=2.2,label='stepped down from fsed 4');a.semilogy(d['T_db'],P,color=I,lw=1,ls='--',label='Sonora Diamondback')
a.set(ylim=(1,P[0]),xlim=(0,3200),xlabel='temperature (K)');a.set_title(m+': a smooth solution exists',loc='left',fontsize=11);a.legend(frameon=False,loc='lower left')
print('solution vs DB max',abs(q['T_followed']/d['T_db']-1).max(),'rough P<.1',abs(np.diff(np.log(q['T_followed']),2))[P[1:-1]<.1].max())
a=ax[2]
R={k[5:]:q[k] for k in q.files if k.startswith('gain_')}
for k,c,mk in (('t2300g316f2',O,'o'),('t1900g100f1',B,'s'),('t1600g1000f1','#7a5bc7','^'),('t2400g100f1',I,'D')):
    v=np.array(R[k]);a.plot(v[:,0],v[:,1],'-',marker=mk,color=c,ms=6,lw=1.8,label=k)
    if k in('t2300g316f2','t1900g100f1'):
        (f1,g1),(f2,g2)=v[-2:];fs=f2-(1-g2)**2*(f1-f2)/((1-g1)**2-(1-g2)**2);print(k,'fold at',fs);a.plot([v[-1,0],fs],[v[-1,1],1],':',color=c,lw=1.4);a.plot(fs,1,'x',color=c,ms=9,mew=2)
a.axhline(1,color=G,lw=1);a.text(6.35,1.015,'solution branch ends',color='#666666',ha='left',va='bottom',fontsize=9)
a.set(xlim=(6.6,.9),ylim=(-.05,1.12),xlabel='fsed (clouds thicken to the right)',ylabel='cloud feedback gain');a.set_title('Feedback grows as clouds thicken (x: extrapolated)',loc='left',fontsize=11);a.legend(frameon=False,loc='center left',bbox_to_anchor=(.4,.6))
for e in('pdf','png'):fig.savefig('figures/cloudy/sweep_diamondback/spiky_cases.'+e,dpi=110)
