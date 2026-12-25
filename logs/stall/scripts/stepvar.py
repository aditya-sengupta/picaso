import sys,os
sys.path.insert(0,'/Users/adityasengupta/picaso/scripts/free_rcb')
args=sys.argv[1:];sys.argv=sys.argv[:1]
src=open('/private/tmp/claude-501/s/984325798269/scratchpad/variants.py').read()
i=src.index("LS='''");j=src.index("V=dict(");k=src.index("mods={}");e=src.index("for mo in models:\n    T0")
head=src[:i].replace("models=sys.argv[1:];sys.argv=sys.argv[:1]","")
exec(head)
UNI="        big = np.abs(y - x).max(); x_new = clip(x + (y - x) * min(1, 2 * t_limit / max(big, 1e-300)))\n"
SM="        x_new = clip(smooth_step(Ar, br, Ad, bd, c, x, y, 2 * t_limit))\n"
FN='''
def smooth_step(Ar, br, Ad, bd, c, x, y, cap):
    """the Newton step, damped just enough (penalty on its curvature and size) that no level moves by more than cap"""
    if np.abs(y - x).max() <= cap:
        return y
    rad = ~c
    A = np.concatenate([Ar[:1], np.where(rad[:, None], Ar[1:], Ad)])
    b = -(A @ x + np.concatenate([br[:1], np.where(rad, br[1:], bd)]))
    N = len(x)
    L = np.vstack([np.diff(np.eye(N), 2, axis=0) * 10, 0.1 * np.eye(N)])
    for lam in np.geomspace(1e-5, 1e2, 43):
        s = np.linalg.lstsq(np.vstack([A, lam * L]), np.r_[b, np.zeros(len(L))], rcond=None)[0]
        if np.abs(s).max() <= cap:
            break
    return x + s


def solve('''
free2=lambda s:sub(s,free,'free = not final')
sm=sub(sub(SRC,new_x,SM),'\ndef solve(',FN)
V=dict(uniform=sub(SRC,new_x,UNI),smooth=sm,smooth_mov=free2(sm))
exec(src[k:e])
def run(mo,names):
    T0,rcb=sd.cloudless(mo)
    print('\n=====',mo,flush=True)
    for n in names:
        rec=[];res=go(mods[n],mo,T0,rcb,rec);P,_=sd.cd.load_pt(mo+'_m0.0_co1.0');ro=[np.abs(np.diff(q['x'],2))[P[1:-1]<.1].max() for q in rec]
        print(f'VAR {n:11s}',res,'| roughness max %.3f last %.3f'%(max(ro),ro[-1]) if ro else '',flush=True)
if __name__=='__main__':
    for mo in args: run(mo,list(V))
