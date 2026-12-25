"""The fsed = 2 sweep with the condensation limiter (benchmark_cond/) against the pnjlim one (benchmark/)."""
import glob
import os
import re

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
B = os.path.join(ROOT, 'figures', 'cloudy')


def load(kind, log, m):
    f, L = os.path.join(B, kind, f'{m}_two_cl.npz'), os.path.join(ROOT, 'logs', log, f'{m}.log')
    txt = open(L).read() if os.path.exists(L) else ''
    d = dict(nc=txt.count('NOT conv'), new='unknown' in txt or 'cond' in kind, unres='RCB UNRESOLVED' in txt)
    if not os.path.exists(f):
        return dict(d, ok=False, err=txt.strip().splitlines()[-1][:110] if txt else 'no log')
    z = np.load(f, allow_pickle=True)
    n, P, T = z['nstr'], z['P'], z['T']
    conv = np.zeros(len(P) - 1, bool)
    conv[n[1]:(n[3] if n[3] else n[2] + 1)] = True
    if n[3]:
        conv[n[4]:n[5] + 1] = True
    rad = np.zeros(len(P), bool)
    rad[:n[1] + 1] = True
    if n[3]:
        rad[n[3] + 1:n[4] + 1] = True
    return dict(d, ok=True, conv=int(z['converged']), T=T, P=P, n=n.tolist(), its=int(z['newton_its']), jac=int(z['jacobians']),
                wall=float(z['wall']), rc=float(z['r'][1:][conv].max()), rr=float(np.abs(z['r'][rad]).max()))


def cls(r):
    if not r['ok']:
        return 'failed'
    if not r['conv']:
        return 'unresolved'
    if r['rc'] > 1e-6:
        return 'r>0 >5%' if r['rc'] > 0.05 else 'r>0'
    return 'jump' if r['rr'] > 1e-4 else 'clean'


ms = sorted((os.path.basename(f)[:-4] for f in glob.glob(os.path.join(ROOT, 'logs', 'cloudy_sweep_f2', 't*f2.log'))),
            key=lambda m: tuple(map(int, re.findall(r'\d+', m))))
R = {m: (load('benchmark', 'cloudy_sweep_f2', m), load('benchmark_cond', 'cloudy_sweep_cond', m)) for m in ms}
for m, (a, b) in R.items():
    s = f'{m:14s}'
    for r in (a, b):
        s += (f" | {cls(r):10s} J{r['jac']:4d} nc{r['nc']:3d} {r['wall']:5.0f}s rc {r['rc']:+.0e} {str(r['n'][1:5]):17s}" if r['ok'] else f" | FAILED nc{r['nc']} {r['err']}")
    if a['ok'] and b['ok']:
        s += f" | dT {100 * np.abs(b['T'] / a['T'] - 1).max():.2g}%" + (' UNRES' if b['unres'] else '')
    print(s)
for k, name in enumerate(('pnjlim', 'cond')):
    c = [cls(r[k]) for r in R.values()]
    print(name, {x: c.count(x) for x in sorted(set(c))}, 'failed solves', sum(r[k]['nc'] for r in R.values()))
both = [(a, b) for a, b in R.values() if a['ok'] and b['ok']]
J = np.array([(a['jac'], b['jac'], a['wall'], b['wall'], a['nc'], b['nc']) for a, b in both])


def show(tag, s):
    if s.any():
        q = J[s, 1] / J[s, 0]
        print(f"{tag}: {s.sum()} models, Jacobians {J[s, 0].sum():.0f} -> {J[s, 1].sum():.0f}, median ratio {np.median(q):.2f}, "
              f"cond cheaper {np.sum(q < 1)}, dearer {np.sum(q > 1)}; wall {J[s, 2].sum():.0f} -> {J[s, 3].sum():.0f} s")


show('both finished', np.ones(len(J), bool))
show('no failed solves in either', (J[:, 4] == 0) & (J[:, 5] == 0))
show('pnjlim had failures', J[:, 4] > 0)
show('pnjlim none, cond some', (J[:, 4] == 0) & (J[:, 5] > 0))
show('pnjlim < 60 Jacobians', J[:, 0] < 60)
show('pnjlim 60-200', (J[:, 0] >= 60) & (J[:, 0] < 200))
show('pnjlim >= 200', J[:, 0] >= 200)
same = [a['n'] == b['n'] for a, b in both]
print('same zones', sum(same), 'of', len(both), '; T within 0.1%:', sum(np.abs(b['T'] / a['T'] - 1).max() < 1e-3 for a, b in both))
teff = np.array([int(re.match(r't(\d+)', m)[1]) for m, (a, b) in R.items() if a['ok'] and b['ok']])
for lo, hi in ((900, 1300), (1400, 1800), (1900, 2400)):
    show(f'Teff {lo}-{hi}', (teff >= lo) & (teff <= hi))
