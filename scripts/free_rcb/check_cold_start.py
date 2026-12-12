"""
Cold start: run rcb_nlp.solve_rce from an isothermal profile (bracketing from SHALLOW_START)
and compare with the run from PICASO's stored initial guess and with PICASO's converged run.

Usage: python check_cold_start.py [--tiso-factor 1.0 ...] [--models 1000,1000 ...]
"""
import argparse
import time

import numpy as np

from reference_models import load_initial_guess, load_restart, make_bundle, opacity_ck, adiabat
from picaso.rcb_nlp import CoupledFluxResidual, solve_rce, SHALLOW_START

ap = argparse.ArgumentParser()
ap.add_argument('--models', nargs='+', default=['400,1000', '700,316', '1000,1000', '1500,100', '2000,100'])
ap.add_argument('--tiso-factor', nargs='+', type=float, default=[1.0],
                help='isothermal T as a multiple of Teff')
args = ap.parse_args()

# compile kernels first
P, Tg, n0 = load_initial_guess(1000, 1000)
cr = CoupledFluxResidual(make_bundle(1000, 1000, P, Tg, n0), opacity_ck, Tg, nblocks=4)
cr(Tg); cr.jacobian(Tg); cr.jacobian(Tg, method='analytic')

for m in args.models:
    tint, grav = (int(v) for v in m.split(','))
    P, Tg, n0 = load_initial_guess(tint, grav)
    _, T_picaso, cvz, _ = load_restart(tint, grav)
    try:
        warm = solve_rce(make_bundle(tint, grav, P, Tg, n0), opacity_ck, Tg, SHALLOW_START, adiabat, nblocks=4,
                         verbose=False)
        print(f'=== Teff {tint} K, g {grav} m/s^2: PICASO RCB layer {int(cvz[1])}; from stored guess: '
              f'RCB layer {warm["rcb_layer"]}, {warm["wall"]:.1f} s', flush=True)
    except Exception as e:
        warm = None
        print(f'=== Teff {tint} K, g {grav} m/s^2: PICASO RCB layer {int(cvz[1])}; from stored guess: '
              f'FAILED: {type(e).__name__}: {e}', flush=True)
    for fac in args.tiso_factor:
        T0 = np.full(len(P), fac * tint)
        n_start = SHALLOW_START
        t0 = time.perf_counter()
        try:
            out = solve_rce(make_bundle(tint, grav, P, T0, n_start), opacity_ck, T0, n_start, adiabat,
                            nblocks=4, verbose=False)
        except Exception as e:
            print(f'  isothermal {fac * tint:.0f} K: FAILED after {time.perf_counter() - t0:.1f} s: '
                  f'{type(e).__name__}: {e}', flush=True)
            continue
        dw = np.max(np.abs(out['temperature'] / warm['temperature'] - 1)) if warm else np.nan
        dp = np.max(np.abs(out['temperature'] / T_picaso - 1))
        print(f'  isothermal {fac * tint:.0f} K: RCB layer {out["rcb_layer"]} (P {out["P_rcb"]:.4g} bar), '
              f'converged {out["converged"]} |G| {out["max_abs_G"]:.1e}, {out["wall"]:.1f} s, '
              f'{out["newton_its"]} Newton its, {out["newton_solves"]} solves, {out["halvings"]} halvings; '
              f'max|dT/T| vs stored-guess run {dw:.1e}, vs PICASO {dp:.1e}', flush=True)
