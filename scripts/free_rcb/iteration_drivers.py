"""
What the Newton iterations of a sweep are spent on, from its verbose logs.

    python iteration_drivers.py [logs/cloudy_sweep_cond]
"""
import collections
import glob
import os
import re
import sys

import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else 'logs/cloudy_sweep_cond'
IT = re.compile(r'      it +(\d+): max\|G\| (\S+) \(row (\d+)\), limiting (active on (\d+) levels \(max\|ln T - ln v\| ([\d.]+)\)|inactive)(, \d+ frozen)?(?:, min limit (\S+?),)?')
rows, models = [], {}
for f in sorted(glob.glob(os.path.join(d, 't*f2.log'))):
    m = os.path.basename(f)[:-4]
    stage, cur, direct = 'first solve', None, False
    ntot = 0
    for l in open(f):
        if 'limited Newton at' in l:
            cur = dict(m=m, stage=stage, tol=float(l.split('tolerance')[1]), G=[], act=[], lag=[], lim=[], froz=False, end='?')
            rows.append(cur)
        elif cur is not None and (q := IT.match(l)):
            cur['G'].append(float(q[2])); cur['act'].append(int(q[5] or 0)); cur['lag'].append(float(q[6] or 0))
            cur['lim'].append(float(q[8]) if q[8] else 0.1); cur['froz'] |= q[7] is not None
            ntot += 1
        elif 'NOT converged' in l and cur:
            cur['end'] = 'failed'
        elif 'converged on a discontinuity' in l and cur:
            cur['end'] = 'jump'
        elif l.startswith('      converged') and cur:
            cur['end'] = 'ok'
        elif 'failed at the starting level' in l: stage = 'first solve'
        elif re.match(r'    level \d+ \(P', l) and stage == 'first solve': stage = 'RCB bracket'
        elif 'step 1 leaves' in l: stage = 'deep check'
        elif re.match(r'  window: ', l): stage = 'window'
        elif 'final solve at' in l and stage == 'RCB bracket': stage = 'RCB bracket'
        elif 'solving there from the start profile' in l and cur: pass
        if 'bisecting in ln P' in l: stage = 'inside-layer bisection'
    models[m] = ntot
n = lambda s: sum(len(r['G']) for r in s)
tot = n(rows)
print(f'{d}: {len(models)} models, {len(rows)} solves, {tot} iterates')
for key in ('stage', 'end'):
    print(f'by {key}:')
    for k in sorted({r[key] for r in rows}, key=lambda k: -n([r for r in rows if r[key] == k])):
        s = [r for r in rows if r[key] == k]
        print(f'  {k:24s} solves {len(s):5d}  iterates {n(s):6d} ({100 * n(s) / tot:3.0f}%)  per solve {n(s) / len(s):5.1f}')
print('solve length and share, converged solves:')
ok = [r for r in rows if r['end'] in ('ok', 'jump')]
for a, b in ((1, 5), (6, 10), (11, 20), (21, 200)):
    s = [r for r in ok if a <= len(r['G']) <= b]
    print(f'  {a}-{b} iterates: {len(s)} solves, {100 * n(s) / tot:.0f}% of iterates')
act = sum(sum(x > 0 for x in r['act']) for r in rows)
print(f'iterates with limiting active: {100 * act / tot:.0f}%')
G = np.concatenate([r['G'] for r in rows]); A = np.concatenate([r['act'] for r in rows]); L = np.concatenate([r['lim'] for r in rows]); lag = np.concatenate([r['lag'] for r in rows])
print(f'of the active ones: smallest limit < 0.01: {100 * np.mean(L[A > 0] < .01):.0f}%, |G| < 1e-2: {100 * np.mean(G[A > 0] < 1e-2):.0f}%, |G| < 1e-3: {100 * np.mean(G[A > 0] < 1e-3):.0f}%, <= 5 levels: {100 * np.mean(A[A > 0] <= 5):.0f}%')
prog = np.concatenate([np.diff(np.log10(np.maximum(r['G'], 1e-14))) for r in rows if len(r['G']) > 1])
Ap = np.concatenate([np.array(r['act'][:-1]) for r in rows if len(r['G']) > 1])
print(f'median change of log10|G| per iterate: limiting {np.median(prog[Ap > 0]):+.2f}, not limiting {np.median(prog[Ap == 0]):+.2f}; |G| rose in {100 * np.mean(prog[Ap > 0] > 0):.0f}% / {100 * np.mean(prog[Ap == 0] > 0):.0f}%')
sv = collections.Counter(r['m'] for r in rows)
ms = np.array([(sv[m], models[m]) for m in models])
two = {m for m in models if any(r['m'] == m and r['stage'] in ('window', 'deep check') for r in rows)}
for name, s in (('one zone', [m for m in models if m not in two]), ('two-zone search', [m for m in models if m in two])):
    print(f"{name}: {len(s)} models, median solves {np.median([sv[m] for m in s]):.0f}, median iterates {np.median([models[m] for m in s]):.0f}, share {100 * sum(models[m] for m in s) / tot:.0f}%")
print(f"correlation of iterates with solves {np.corrcoef(ms.T)[0, 1]:.2f}; with iterates per solve {np.corrcoef(ms[:, 1], ms[:, 1] / ms[:, 0])[0, 1]:.2f}")
