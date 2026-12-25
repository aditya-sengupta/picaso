"""
benchmark_cond.py's solve with every Newton iterate recorded in full, for animate_iterations.py.

    python -u record_iterations.py --model t1200g3160f2 --out iterations --warm-only

The usual output keeps only the limited temperature v (what the clouds and opacities see) and a count of limited levels. This
also saves, per iterate, the unlimited Newton iterate exp(x), the mask of limited levels (v != x), the radiative
fraction of each layer, and which search the solve belongs to: <model>_iterates.npz beside the usual output. The solve is unchanged.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_cloudy as bc               # noqa: E402
import benchmark_cond                       # noqa: E402

STAGES = {'cold_solve': 'first solve', '_root_in_layer': 'inside a layer', '_bracket_boundary': 'window edges',
          '_deep_one_zone': 'deep check', 'solve_rcb_pressure': 'RCB search', 'solve_rcb_two_zones': 'two-zone solve'}


def _stage():
    f = sys._getframe(2)
    while f is not None:                     # innermost first
        if f.f_code.co_name in STAGES:
            return STAGES[f.f_code.co_name]
        f = f.f_back
    return ''


def main():
    import picaso.rcb_nlp as rn
    rows, last = [], {}
    solve_rce, run_new = rn.solve_rce, bc.run_new

    def recorded(*a, **k):                   # run_new and benchmark_cond have set their hooks by now
        S = rn.RCBPressureSystem
        limit, hook = S.limit_lnT, S.on_iterate

        def limit_lnT(self, x, v, delta):
            last['x'] = np.array(x)
            return limit(self, x, v, delta)

        def on_iterate(system, lnv, s, G):
            n = system.iter_info['limited']
            x = last['x'] if n else np.array(lnv)
            mask = x != lnv
            assert mask.sum() == n, (mask.sum(), n)
            rows.append(dict(T=np.exp(x), v=np.exp(lnv), limited=mask, f=np.array(system.fraction(s)[0]), stage=_stage()))
            hook(system, lnv, s, G)
        S.limit_lnT, S.on_iterate = limit_lnT, staticmethod(on_iterate)
        return solve_rce(*a, **k)

    def run(*a, **k):
        res = run_new(*a, **k)
        model = sys.argv[sys.argv.index('--model') + 1]
        np.savez_compressed(os.path.join(bc.OUT, f'{model}_iterates.npz'), s=res['s_hist'], G=res['G_hist'], v_hist=res['T_hist'],
                            bounds=res['bounds_hist'], **{q: np.array([r[q] for r in rows]) for q in rows[0]})
        return res
    rn.solve_rce, bc.run_new = recorded, run
    benchmark_cond.main()


if __name__ == '__main__':
    main()
