"""
Shallow start: begin the RCB search above the true RCB and let it deepen. At a shallow RCB the
radiative zone is small and the convective zone follows the adiabat, so the starting solve is
feasible (moderate temperatures, within T_MAX); the search then brackets the deepest level whose
next layer would still carry positive convective flux (r >= 0).

Prints the trial levels and their verdicts, the hottest temperature at the start, and the
final RCB; compares the answer with the previous (deep-start, uncapped) run from --reference.

The search brackets the RCB level between the start and the bottom (solve_rcb_pressure);
--start sets one shallow start level for every model (e.g. 40).

Usage: python check_shallow_start.py [--reference rce_new.npz] [--start 40]
       [--models 1000,1000 ...]
"""
import argparse
import time

import numpy as np

from reference_models import load_initial_guess, load_restart, make_bundle, opacity_ck, adiabat
from picaso.rcb_nlp import LazyCoupledFluxResidual, RCBPressureSystem, solve_rcb_pressure, T_MAX

ap = argparse.ArgumentParser()
ap.add_argument('--reference', default=None, help='npz from plot_rce_comparison.py --cache')
ap.add_argument('--start', type=int, default=None)
ap.add_argument('--models', nargs='+', default=None)
ap.add_argument('--no-isothermal', action='store_true')
args = ap.parse_args()
ref = np.load(args.reference) if args.reference else None

CASES = [(1000, 1000, 65), (1500, 100, 50), (2000, 100, 45)]   # (Teff, g, shallow RCB guess)
if args.models:
    CASES = [tuple(int(v) for v in m.split(',')) + (args.start or 40,) for m in args.models]
if args.start is not None:
    CASES = [(t, g, args.start) for t, g, _ in CASES]

for tint, grav, k0 in CASES:
    P, Tg, _ = load_initial_guess(tint, grav)
    _, T_picaso, cvz, _ = load_restart(tint, grav)
    starts = [('stored T guess', Tg)] + ([] if args.no_isothermal else
                                         [(f'isothermal {tint} K', np.full(len(P), float(tint)))])
    for label, T0 in starts:
        t0 = time.perf_counter()
        fr = LazyCoupledFluxResidual(make_bundle(tint, grav, P, T0, k0), opacity_ck, T0, nblocks=4)
        system = RCBPressureSystem(fr, adiabat)
        try:
            lnT, s, info = solve_rcb_pressure(system, np.log(T0), np.log(P[k0]), G_tol=1e-7,
                                              newton_max_iter=80, broyden=True)
        except Exception as e:
            print(f'{tint} K, g {grav}, {label}, RCB guess {k0}: FAILED: {type(e).__name__}: {e}', flush=True)
            continue
        T = np.exp(lnT)
        path = info['path']
        first = path[0]
        steps = ' -> '.join(f'{k}(r {rk:+.3f})' for k, _, rk in path)
        if 'bracket' in info:
            steps = 'start ' + steps.split(' -> ')[0] + '; trials ' + ', '.join(f'{m}:{v}' for m, v in info['bracket'])
        extra = ''
        if ref is not None and f'T_{tint}_{grav}' in ref:
            extra = f'; max|dT/T| vs deep-start run {np.max(np.abs(T / ref[f"T_{tint}_{grav}"] - 1)):.1e}'
        print(f'{tint} K, g {grav}, {label}: guess {k0}, true (PICASO) {int(cvz[1])} -> found layer '
              f'{info["rcb_layer"]} (P {info["P_rcb"]:.4g} bar), |G| {info["max_abs_G"]:.1e}, '
              f'{time.perf_counter() - t0:.1f} s, {info["newton_solves"]} solves, {info["newton_its"]} its, '
              f'{info["halvings"]} halvings, {fr.n_rebuilds} rebuilds; '
              f'max T {T.max():.0f} K (cap {T_MAX:.1f}){extra}', flush=True)
        print(f'   levels visited (r in the next layer): {steps}', flush=True)
