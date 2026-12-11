# %%
# Phase-1 test: does RCNLP find PICASO's RCB exactly when it doesn't start there?
#
# The NLP is always the same one: opacities/chemistry frozen at the PICASO-converged
# profile from data/unified_restart, whose RCB (nstr[1]) is the target. Only the starting
# point changes:
#   --c-rcb J      indicators start as a hard step at layer J (c=0 above, 1 from J down)
#   --T-start S    'picaso' (the converged profile) or 'diamondback' (Sonora Diamondback
#                  cloud-free profile for the same Teff/g, interpolated in ln P)
#   --binary EPS   add c(1-c) <= EPS (omit for continuous indicators)
#
# usage: python nlp_rcb_recovery.py --tint 1000 --grav 1000 --c-rcb 83 --T-start picaso [--binary 1e-4]
#        [--max-iter 200] [--out result.json]
import os
import sys
import json
import time
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from nlp_fixed_point import load_restart, build, violations, adiabat
from load_diamondback import diamondback_pt
from picaso.rcb_nlp import RCNLP


def start_temperature(kind, tint, grav, P, T_picaso):
    if kind == 'picaso':
        return T_picaso.copy()
    if kind == 'diamondback':
        Pd, Td = diamondback_pt(tint, grav, "nc")
        return np.exp(np.interp(np.log(P), np.log(Pd), np.log(Td)))
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tint', type=int, default=1000)
    ap.add_argument('--grav', type=int, default=1000)
    ap.add_argument('--c-rcb', type=int, required=True)
    ap.add_argument('--T-start', default='picaso', choices=['picaso', 'diamondback'])
    ap.add_argument('--binary', type=float, default=None)
    ap.add_argument('--max-iter', type=int, default=200)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    P, T_picaso, cvz, converged = load_restart(a.tint, a.grav)
    target = int(cvz[1])
    fr = build(a.tint, a.grav, P, T_picaso, target)   # opacities frozen at the PICASO solution
    nlp = RCNLP(fr, adiabat, schwarzschild_slack=3e-3, binary_tol=a.binary, verbose=False)

    T0 = start_temperature(a.T_start, a.tint, a.grav, P, T_picaso)
    c0 = np.zeros(nlp.N - 1)
    c0[a.c_rcb:] = 1.0
    x0 = np.concatenate([np.log(T0), c0])
    lb, ub = nlp.variable_bounds()
    x0 = np.clip(x0, lb, ub)
    start_viol = violations(nlp, x0)

    opts = dict(max_iter=a.max_iter, print_level=0)
    t0 = time.time()
    res = nlp.solve(T0, c0=c0, ipopt_options=opts)
    wall = time.time() - t0

    T, c = res['temperature'], res['convective_indicators']
    msg = res['status_msg'].decode() if isinstance(res['status_msg'], bytes) else res['status_msg']
    summary = dict(
        tint=a.tint, grav=a.grav, T_start=a.T_start, c_rcb_start=a.c_rcb, binary_tol=a.binary,
        target_rcb=target, found_rcb=res['rcb_index'], exact=res['rcb_index'] == target,
        status=int(res['status']), status_msg=msg, iterations=len(res['history']) - 1, wall_s=round(wall, 1),
        n_fuzzy=int(np.sum((c > 0.05) & (c < 0.95))),
        c_near_rcb={int(i): round(float(c[i]), 5) for i in range(max(target - 4, 0), min(target + 5, nlp.N - 1))},
        max_c_radiative=float(c[:res['rcb_index']].max()) if res['rcb_index'] > 0 else None,
        min_c_convective=float(c[res['rcb_index']:].min()),
        start_violation={k: v[0] for k, v in start_viol.items()},
        max_constraint_violation=res['constraint_violation'],
        max_flux_residual_radiative=res['max_flux_residual_radiative'],
        max_superadiabaticity=res['max_superadiabaticity'],
        max_dT_over_T_picaso_deep=float(np.max(np.abs(T / T_picaso - 1)[P > 1.0])),
        objective=res['objective'], objective_at_picaso=float(nlp.objective(
            np.concatenate([np.log(T_picaso), (np.arange(nlp.N - 1) >= target).astype(float)]))),
    )
    print(json.dumps(summary, indent=1))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(dict(summary, temperature=T.tolist(), c=c.tolist(), T_start=T0.tolist(),
                           T_picaso=T_picaso.tolist(), pressure=P.tolist()), f)


if __name__ == "__main__":
    main()
