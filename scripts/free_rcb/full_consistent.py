"""
Full two-zone solves (compare_limiters.run) with consistent_limiters' Jacobians.

    python -u full_consistent.py --model t1800g316f4 --mode corrected --variant pnjlim:0.05
    python full_consistent.py --table          # every full run, against the saved solution of the solver itself
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_limiters as cl               # noqa: E402
import consistent_limiters as con           # noqa: E402


def table():
    runs = [json.load(open(f)) for f in glob.glob(os.path.join(cl.OUT, 't*.json')) + glob.glob(os.path.join(cl.OUT, 'full_*.json'))]
    for m in sorted({r['model'] for r in runs}):
        z = np.load(os.path.join(cl.OUT, '..', 'benchmark', f'{m}_two_cl.npz'))
        print(f"\n{m}   saved solution: zones {z['nstr'].tolist()}, {int(z['newton_its'])} iterations, {int(z['jacobians'])} Jacobians")
        for r in sorted((r for r in runs if r['model'] == m), key=lambda r: (r.get('mode', 'spice') != 'spice', r.get('mode', ''), r['variant'])):
            ok = 'T' in r
            print(f"  {r.get('mode', 'spice'):9s} {r['variant']:12s} {r['status'][:40]:13s} iterates {r['iterates']:4d} "
                  + (f"its {r['its']:4d} Jacobians {r['jac']:4d} zones {r['nstr']} r_rad {r['r_rad']:.0e} r_conv {r['r_conv']:+.1e} "
                     f"dn_rad {r['dn_rad']:+.1e} max|dT/T| {np.abs(np.array(r['T']) / z['T'] - 1).max():.0e}" if ok else '')
                  + f" [{r['wall']:.0f} s]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model')
    ap.add_argument('--mode', choices=con.MODES, default='corrected')
    ap.add_argument('--variant', default='pnjlim:0.1')
    ap.add_argument('--cap', type=float, default=1500.0)
    ap.add_argument('--table', action='store_true')
    a = ap.parse_args()
    if a.table:
        return table()
    name, _, lim = a.variant.partition(':')
    if name.startswith('cond'):
        import condensation_limiter
        condensation_limiter.setup(a.model)
    con.install(a.mode, name, lim)
    con.stats.update(singular=0, extra_jac=0)
    res = dict(cl.run(a.model, a.variant, a.cap), mode=a.mode, **con.stats)
    with open(os.path.join(cl.OUT, f"full_{a.mode}_{a.model}_{a.variant.replace(':', '_')}.json"), 'w') as f:
        json.dump(res, f)


if __name__ == '__main__':
    main()
