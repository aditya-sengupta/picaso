"""
Quick screen of the limiting functions (compare_limiters.py) on the hard fixed-RCB solves of one saved
two-zone run. Each solve restarts from exactly the profile the saved run started it from, so every
limiter sees the same problems. Counts are deterministic; wall times are not used.

    taskpolicy -b python -u quick_limiters.py --workers 5       # -b: efficiency cores
    ... --modes direct corrected --variants sqrt:0.1 clip:0.1   # Jacobians consistent with the limiter
    python quick_limiters.py --table

Modes are consistent_limiters': spice (the solver's scheme), direct, corrected. A solve that stops on a cloud
discontinuity counts as converged only if the exact residual there meets the tolerance.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODEL = 't2400g316f4'
# (label, how many solves into the saved run)
SOLVES = [('65 from 40', 1), ('52.5 from 40', 2), ('52 from 40', 4), ('43 from 40', 6), ('52 direct', 9)]
VARIANTS = ['pnjlim:0.1', 'none', 'clip:0.1', 'tanh:0.1', 'pade:0.1', 'sqrt:0.1', 'scale:0.1', 'cool:0.1', 'heat:0.1',
            'pnjlim:0.05', 'pnjlim:0.2', 'pnjlim:0.4', 'clip:0.2', 'tanh:0.2']
_state = {}


def saved_solves():
    z = np.load(os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'benchmark', f'{MODEL}_two_cl.npz'))
    s = z['s_hist']
    first = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]
    n = np.diff(np.r_[first, len(s)])
    return [(float(s[i]), np.log(z['T_hist'][i]), int(k)) for i, k in zip(first, n)]


def work(task):
    mode, variant, (label, idx) = task
    t0 = time.time()
    # each worker's verbose solver output goes to its own log
    log = os.path.join(HERE, '..', '..', 'logs', 'limiters', f'quick_worker{os.getpid()}.log')
    with open(log, 'a', buffering=1) as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
        import picaso.rcb_nlp as rn
        import benchmark_cloudy as bc
        import consistent_limiters as con
        if not _state:
            T_cl, rcb = bc.cloudless_start(MODEL)
            _state.update(T0=T_cl, rcb=rcb, solves=saved_solves())
            import condensation_limiter
            condensation_limiter.setup(MODEL)
        bundle, P, T0 = bc.setup(MODEL, _state['rcb'], T0=_state['T0'])
        s, lnT, n_saved = _state['solves'][idx]
        name, lim = variant.split(':') if ':' in variant else (variant, '0.1')
        con.install(mode, name, float(lim))
        con.stats.update(singular=0, extra_jac=0)
        hist, Tmax = [], []

        def on_iterate(system, x, s_, G):
            hist.append(G)
            Tmax.append(float(np.exp(x).max()))
        rn.RCBPressureSystem.on_iterate = staticmethod(on_iterate)
        print(f'\n##### {mode} {variant} | {label}', flush=True)
        system = rn.RCBPressureSystem(rn.CoupledFluxResidual(bundle, bc.opacity_ck, np.exp(lnT),
                                                             clouds=rn.VirgaClouds(bundle, bc.AdiabatBundle)),
                                      bc.cd.adiabat)
        system.verbose = True
        res = dict(mode=mode, variant=variant, solve=label, saved_iterates=n_saved)
        try:
            x, info = system.solve(s, lnT, tol=rn.TRIAL_FACTOR * rn.WALK_TOL, max_iter=80, broyden=True)
            res.update(ok=bool(info['max_abs_G'] < rn.WALK_TOL), G=float(info['max_abs_G']), stop=info['stalled'],
                       disc=info['discontinuity'] and info['discontinuity']['at_v'], T=np.exp(x).tolist())
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
            res.update(ok=False, G=float('inf'), stop=f'{type(e).__name__}', disc=None)
        res.update(iterates=len(hist), jac=system.n_jac, best=float(min(hist)), Tmax=max(Tmax), wall=time.time() - t0,
                   **con.stats)
    return res


def outcome(r):
    if not r['ok']:
        return 'F'
    return 'J' if r['disc'] and r['disc'] > 1e-4 else 'C'


def table(paths):
    runs = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            runs.setdefault((r.get('mode', 'spice'), r['variant']), {})[r['solve']] = r
    print('C converged, J stopped on a cloud jump, F failed; with the number of iterates')
    rows = []
    for (mode, v), d in runs.items():
        o = [outcome(r) for r in d.values()]
        rows.append((mode, -o.count('C'), -o.count('J'), v, d))
    for mode, c, j, v, d in sorted(rows, key=lambda x: x[:4]):
        cells = ' '.join(f"{outcome(d[k])}{d[k]['iterates']:<3d}" if k in d else '.   ' for k, _ in SOLVES)
        print(f"{mode:10s} {v:12s} C {-c} J {-j} F {len(d) + c + j}  {cells}  iterates "
              f"{sum(r['iterates'] for r in d.values()):4d} Jacobians {sum(r['jac'] for r in d.values()):4d} "
              f"singular {sum(r.get('singular', 0) for r in d.values())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--modes', nargs='+', default=['spice'])
    ap.add_argument('--variants', nargs='+', default=VARIANTS)
    ap.add_argument('--solves', nargs='+', default=[k for k, _ in SOLVES], choices=[k for k, _ in SOLVES])
    ap.add_argument('--table', action='store_true')
    ap.add_argument('--out', default=os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'limiters', 'quick.jsonl'))
    a = ap.parse_args()
    if a.table:
        return table(sorted(glob.glob(os.path.join(os.path.dirname(a.out), 'quick*.jsonl'))))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tasks = [(m, v, sv) for v in a.variants for m in a.modes for sv in SOLVES if sv[0] in a.solves]
    import consistent_limiters as con
    for m, v, _ in tasks:                    # every patched solver must build before anything runs
        con.install(m, *((v.split(':') + ['0.1'])[:2]))
    with mp.get_context('spawn').Pool(a.workers) as pool, open(a.out, 'w', buffering=1) as f:
        for r in pool.imap_unordered(work, tasks):
            f.write(json.dumps(r) + '\n')
            print(f"{r['mode']:9s} {r['variant']:12s} {r['solve']:13s} {'ok ' if r['ok'] else 'FAIL'} iterates {r['iterates']:3d} (saved run "
                  f"{r['saved_iterates']}) jac {r['jac']:3d} |G| {r['G']:.1e} best {r['best']:.1e} Tmax {r['Tmax']:.0f} "
                  f"{r['stop'] or ''} {'jump %.1e' % r['disc'] if r['disc'] else ''} [{r['wall']:.0f}s]", flush=True)


if __name__ == '__main__':
    main()
