"""
Benchmark the continuous-RCB-pressure solver (rcb_nlp.solve_rce: one reduced-space solve with
chemistry/opacities evaluated at every iterate's T) against PICASO's climate(), cloudless brown dwarfs in chemical
equilibrium.

Every method starts from the initial guess the stored run in data/unified_restart started from
(its pressure grid, temp_guess and nstr_upper_init), so PICASO here should reproduce the stored
answer. Methods:
  picaso       climate() as is (finite-difference Jacobian in t_start)
  picaso_exact climate() with climate.JACOBIAN_METHOD = 'analytic'
  rcb_pressure rcb_nlp.solve_rce

Common checks on every final T, with chemistry and opacities recomputed at that T:
  max|r| on the radiative rows (rows 0..n1, n1 = the method's RCB level), r in the first
  convective layer, max(nabla - grad_ad) over the radiative layers (grad_ad as PICASO builds
  convective layers: did_grad_cp at the upper level), and differences from the stored solution.

--fused runs PICASO's t_start with the fused thermal-flux kernel (climate.FLUX_METHOD = 'fused').

usage: python benchmark_rce.py [--models 1000,1000 ...] [--skip picaso_exact] [--fused]
"""
import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings('ignore')
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference_models import (load_restart, load_initial_guess, make_bundle, opacity_ck,  # noqa: E402
                              adiabat)
from picaso import climate  # noqa: E402
from picaso.rcb_nlp import FluxResidual, solve_rce, SHALLOW_START  # noqa: E402

DEFAULT_MODELS = ['400,1000', '700,316', '1000,1000', '1500,100', '2000,100']


def run_picaso(tint, grav, jacobian):
    P, Tg, n0 = load_initial_guess(tint, grav)
    climate.JACOBIAN_METHOD = jacobian
    bundle = make_bundle(tint, grav, P, Tg, n0)
    t0 = time.perf_counter()
    out = bundle.climate(opacity_ck, verbose=False)
    wall = time.perf_counter() - t0
    climate.JACOBIAN_METHOD = 'fd'
    cvz = np.asarray(out['cvz_locs']).ravel().astype(int)
    return dict(T=np.asarray(out['temperature'], float), rcb_level=int(cvz[1]), cvz=cvz.tolist(),
                converged=int(out['converged']), wall=wall)


def run_rcb_pressure(tint, grav):
    P, Tg, n0 = load_initial_guess(tint, grav)
    bundle = make_bundle(tint, grav, P, Tg, n0)
    out = solve_rce(bundle, opacity_ck, Tg, SHALLOW_START, adiabat, verbose=False)
    return dict(T=out['temperature'], rcb_level=out['rcb_layer'] if out['f'] == 0 else out['rcb_layer'] + 1,
                P_rcb=out['P_rcb'], f=out['f'], converged=int(out['converged']), wall=out['wall'],
                limited_by=out['limited_by'], newton_its=out['newton_its'], jacobians=out['jacobians'],
                chemistry_rebuilds=out['chemistry_rebuilds'])


def checks(tint, grav, T, n1):
    """Self-consistent checks with chemistry/opacities at T. n1: first convective level."""
    P, _, n0 = load_initial_guess(tint, grav)
    fr = FluxResidual.from_bundle(make_bundle(tint, grav, P, T, n0), opacity_ck, temperature=T)
    r = fr(T)
    nabla = np.diff(np.log(T)) / np.diff(np.log(P))
    gad = adiabat.layer(T, P)[0]
    d = nabla - gad
    return dict(max_r_rad=float(np.max(np.abs(r[:n1 + 1]))), r_first_conv=float(r[n1 + 1]),
                stab_rad=float(np.max(d[:n1])), adiabat_conv=float(np.max(np.abs(d[n1:]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=DEFAULT_MODELS)
    ap.add_argument('--skip', nargs='*', default=[])
    ap.add_argument('--out', default=None, help='write results as JSON here')
    ap.add_argument('--fused', action='store_true', help="PICASO uses the fused flux kernel")
    args = ap.parse_args()
    if args.fused:
        climate.FLUX_METHOD = 'fused'

    # compile numba kernels once (get_fluxes is not cached; exact Jacobians) so no timing pays it
    from picaso.rcb_nlp import CoupledFluxResidual
    P, Tg, n0 = load_initial_guess(1000, 1000)
    cr = CoupledFluxResidual(make_bundle(1000, 1000, P, Tg, n0), opacity_ck, Tg)
    cr(Tg)
    cr.jacobian(Tg, method='full')
    cr.jacobian(Tg, method='analytic')
    # climate.t_start misses numba's on-disk cache in every new process (~50 s compile per
    # signature), so run one untimed PICASO solve per Jacobian method first
    for name, jac in [('picaso', 'fd'), ('picaso_exact', 'analytic')]:
        if name not in args.skip:
            run_picaso(1000, 1000, jac)

    results = {}
    for m in args.models:
        tint, grav = (int(v) for v in m.split(','))
        P, T_ref, cvz_ref, conv_ref = load_restart(tint, grav)
        print(f'\n=== Teff = {tint} K, g = {grav} m/s^2: stored PICASO run RCB level {int(cvz_ref[1])} '
              f'(P = {P[int(cvz_ref[1])]:.4g} bar), cvz_locs {cvz_ref.tolist()}, converged {conv_ref}',
              flush=True)
        res = {}
        for name, fn in [('picaso', lambda: run_picaso(tint, grav, 'fd')),
                         ('picaso_exact', lambda: run_picaso(tint, grav, 'analytic')),
                         ('rcb_pressure', lambda: run_rcb_pressure(tint, grav))]:
            if name in args.skip:
                continue
            try:
                r = fn()
            except Exception as e:   # report and carry on with the other methods/models
                print(f'  {name:<13} FAILED: {type(e).__name__}: {e}', flush=True)
                res[name] = dict(error=f'{type(e).__name__}: {e}')
                continue
            r.update(checks(tint, grav, r['T'], r['rcb_level']))
            r['dT_vs_stored'] = float(np.max(np.abs(r['T'] / T_ref - 1)))
            res[name] = r
            extra = (f", P_rcb {r['P_rcb']:.5g} bar (f={r['f']:.3f}), {r['newton_its']} Newton its, "
                     f"{r['jacobians']} Jacobians, {r['chemistry_rebuilds']} chemistry rebuilds"
                     if name == 'rcb_pressure' else f", cvz_locs {r['cvz']}")
            print(f'  {name:<13} {r["wall"]:7.1f} s  RCB level {r["rcb_level"]:>2d}  converged {r["converged"]}  '
                  f'max|r| rad {r["max_r_rad"]:.1e}  r 1st conv {r["r_first_conv"]:+.4f}  '
                  f'stab rad {r["stab_rad"]:+.4f}  |dT/T| vs stored {r["dT_vs_stored"]:.1e}{extra}', flush=True)
        if 'picaso' in res and 'rcb_pressure' in res and 'T' in res['picaso'] and 'T' in res['rcb_pressure']:
            d = np.abs(res['rcb_pressure']['T'] / res['picaso']['T'] - 1)
            print(f'  rcb_pressure vs picaso: max |dT/T| = {d.max():.1e} (level {d.argmax()}), median {np.median(d):.1e}; '
                  f'speedup {res["picaso"]["wall"] / res["rcb_pressure"]["wall"]:.1f}x', flush=True)
        results[m] = {k: {kk: vv for kk, vv in v.items() if kk != 'T'} for k, v in res.items()}

    if args.out:
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=1, default=float)


if __name__ == '__main__':
    main()
