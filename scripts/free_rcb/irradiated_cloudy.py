"""
Irradiated planets with self-consistent virga clouds: the new solver (rcb_nlp.solve_rce, two-zone
bracket) and PICASO's climate(), set up as scripts/unified.py sets up its irradiated grid: a
Sun-like star (phoenix, 5778 K, 1 R_sun, log g 4.4) at semi_major AU, rfacv = 0.5, visscher
chemistry, solar metallicity, the 91-level 1e-4 - 3000 bar grid.

The starlight is computed as t_start does: for each opacity state (chemistry, and with clouds the
cloud, at the iterate's T), the visible fluxes come from one get_fluxes call with reflected light
and are held fixed there. Their T-dependence is not in the Jacobian (only the thermal fluxes are
differentiated), so the Newton steps are approximate where starlight is absorbed; convergence is
still judged on the exact residual.

Two stages, each saved to figures/cloudy/irradiated/:
    python irradiated_cloudy.py --tint 1000 --grav 316 --semi-major 0.04 --stage cloudless
        our cloudless solution, from PICASO's stored cloudless irradiated run
        (data/unified_restart/unified_tint..._semimajor..._nc.h5) and its RCB
    python irradiated_cloudy.py --tint 1000 --grav 316 --semi-major 0.04 --fsed 2 --solver two
    python irradiated_cloudy.py --tint 1000 --grav 316 --semi-major 0.04 --fsed 2 --solver picaso
        the cloudy model, from our cloudless solution
"""
import argparse
import os
import sys
import warnings

import numpy as np
import h5py
import astropy.units as u

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reference_models import opacity_ck, AdiabatBundle, RESTART   # noqa: E402  (sets picaso_refdata first)
import picaso.justdoit as jdi                                # noqa: E402
import cloudy_diamondback as cd                             # noqa: E402
import fast_virga                                           # noqa: E402
from benchmark_cloudy import CompileClock, run_new, run_picaso, report   # noqa: E402
from compare_picaso_cloudy import evaluate                 # noqa: E402

OUT = os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'irradiated')
RFACV = 0.5


def stem(tint, grav, a):
    return f'tint{tint}_g{grav}_a{a:.2f}'


def make_bundle(tint, grav, a, P, T, nstr1, fsed=None):
    """scripts/unified.py's irradiated bundle; with fsed, virga clouds attached as in the cloudy benchmark."""
    b = jdi.inputs(calculation='planet', climate=True)
    b.gravity(gravity=grav, gravity_unit=u.Unit('m/(s**2)'))
    b.effective_temp(tint)
    b.star(opacity_ck, temp=5778.0, metal=0.0, logg=4.4, radius=1.0, database='phoenix',
           radius_unit=u.R_sun, semi_major=a, semi_major_unit=u.AU)
    b.inputs_climate(temp_guess=np.copy(T), pressure=P, rcb_guess=nstr1, rfacv=RFACV)
    b.atmosphere(mh=1, cto_relative=1, chem_method='visscher')
    if fsed:
        fast_virga.install()
        b.virga(condensates=cd.CONDENSATES, directory=cd.VIRGA_DIR, fsed=fsed, mh=1, verbose=False)
    return b


def picaso_cloudless(tint, grav, a):
    """PICASO's stored cloudless irradiated run: (P, T, RCB layer, converged)."""
    with h5py.File(os.path.join(RESTART, f'unified_tint{tint}_grav{grav}_semimajor{a:.2f}_nc.h5')) as f:
        return (np.array(f['pressure']), np.array(f['level_temperature']), int(f['cvz_locs'][1]),
                bool(f['converged'][()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tint', type=int, default=1000)
    ap.add_argument('--grav', type=int, default=316)
    ap.add_argument('--semi-major', type=float, default=0.04)
    ap.add_argument('--stage', choices=['cloudless', 'cloudy'], default='cloudy')
    ap.add_argument('--fsed', type=float, default=2)
    ap.add_argument('--solver', choices=['two', 'picaso'], default='two')
    ap.add_argument('--p-bottom', type=float, default=None,
                    help='cloudless stage: regrid to the same number of levels from the stored top pressure '
                         'down to this pressure (bar), interpolating the stored profile in ln P')
    ap.add_argument('--start-level', type=int, default=None,
                    help='new solver: the RCB search start (default: the start profile\'s RCB layer)')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import picaso.rcb_nlp as rn
    s = stem(args.tint, args.grav, args.semi_major)
    P, T_pic, rcb_pic, conv = picaso_cloudless(args.tint, args.grav, args.semi_major)
    if args.stage == 'cloudless' and args.p_bottom:
        if args.p_bottom <= P[rcb_pic]:
            raise SystemExit(f'--p-bottom {args.p_bottom} bar is above PICASO\'s RCB ({P[rcb_pic]:.3g} bar)')
        P_new = np.logspace(np.log10(P[0]), np.log10(args.p_bottom), len(P))
        T_pic = np.exp(np.interp(np.log(P_new), np.log(P), np.log(T_pic)))
        rcb_pic = int(np.argmin(np.abs(np.log(P_new) - np.log(P[rcb_pic]))))
        P = P_new
        print(f'regridded to {P[0]:.3g}-{P[-1]:.3g} bar ({len(P)} levels); PICASO\'s RCB is level {rcb_pic} '
              f'on it', flush=True)
    if args.stage == 'cloudless':
        print(f'{s}: cloudless, from PICASO\'s stored run (converged {conv}, RCB layer {rcb_pic})', flush=True)
        bundle = make_bundle(args.tint, args.grav, args.semi_major, P, T_pic, rcb_pic)
        start = rcb_pic if args.start_level is None else args.start_level
        with CompileClock() as clock:
            out = rn.solve_rce(bundle, opacity_ck, T_pic, start, cd.adiabat, verbose=True, two_zones=True)
            wall = clock.now()[1]
        T = out['temperature']
        print(f"RESULT {s} cloudless: converged {int(out['converged'])}, wall {wall:.1f} s excluding numba "
              f"compilation, zones {out['nstr']}; max |T - T_PICASO| {np.max(np.abs(T - T_pic)):.1f} K "
              f"(PICASO RCB layer {rcb_pic}{', regridded' if args.p_bottom else ''}); "
              f"grid {P[0]:.3g}-{P[-1]:.3g} bar, T {T.min():.0f}-{T.max():.0f} K", flush=True)
        np.savez(os.path.join(OUT, f'{s}_cloudless.npz'), P=P, T=T, T_picaso=T_pic, rcb_picaso=rcb_pic,
                 nstr=np.array(out['nstr']), rcb_layer=int(out['rcb_layer']), converged=int(out['converged']),
                 wall=wall)
        return
    z = np.load(os.path.join(OUT, f'{s}_cloudless.npz'))
    T0, rcb0, P = z['T'], int(z['rcb_layer']), z['P']          # the cloudless run's grid
    model = f'{s}_f{args.fsed:g}'
    path = os.path.join(OUT, f'{model}_{args.solver}.npz')
    print(f'{model}: {args.solver}, start from our cloudless solution (RCB layer {rcb0}); saving to {path}',
          flush=True)
    bundle = make_bundle(args.tint, args.grav, args.semi_major, P, T0, rcb0, fsed=args.fsed)
    start = rcb0 if args.start_level is None else args.start_level
    res = run_picaso(bundle) if args.solver == 'picaso' else run_new(bundle, T0, start, two_zones=True)
    print(f"RESULT {model} {args.solver}: converged {res['converged']}, wall {res['wall']:.1f} s excluding "
          f"numba compilation ({res['wall_raw']:.1f} s raw), RCB layer {res['rcb_layer']}, "
          f"{len(res['t'])} recorded iterates", flush=True)
    ev = evaluate(bundle, res['T'], P, res['nstr'])
    report(model, args.solver, P, res, ev)
    np.savez(path, model=model, solver=args.solver, P=P, T_db=T0, db_rcb=rcb0, start_level=start, **res, **ev)


if __name__ == '__main__':
    main()
