"""
Benchmark a regular PICASO climate run (cloud-free, chemical equilibrium, no star) with the two
ways t_start can build its Newton-Raphson Jacobian A_ij:

  fd       : the default. One get_fluxes call per perturbed radiative level.
  analytic : the exact d(flux)/dT from picaso/flux_jacobian.py, computed once per t_start
             iteration (the thermal net flux is linear in the Planck source at fixed opacities).

Both runs use the same setup as scripts/unified.py's cloudless brown-dwarf runs: 91 levels from
1e-4 to 3e3 bar, preweighted sonora_2121grid_feh0.0_co0.46 opacities, Visscher chemistry with
mh=1 and cto_relative=1, and a Bobcat cloudless profile as the initial T(P) guess.

Usage (picaso_nlp env):
    python scripts/free_rcb/benchmark_climate_jacobian.py
    python scripts/free_rcb/benchmark_climate_jacobian.py --models 1000,1000 2000,100 --nblocks 1 10
"""
import argparse
import os
import sys
import time
import warnings
from collections import defaultdict

warnings.filterwarnings('ignore')

import astropy.units as u
import numpy as np

import picaso.justdoit as jdi
from picaso import climate

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from calculate_t10 import regrid_initial_guess  # noqa: E402

REFDATA = os.environ['picaso_refdata']
NLEVEL = 91
PRESSURE = np.logspace(-4, 3 + np.log10(3), NLEVEL)
CK_DB = os.path.join(REFDATA, 'opacities', 'preweighted', 'sonora_2121grid_feh0.0_co0.46.hdf5')
BOBCAT = os.path.join(REFDATA, 'sonora_grids', 'bobcat', 'structures_m+0.0')


# ---------------------------------------------------------------- instrumentation
STATS = defaultdict(float)


def _timed(module, name, key):
    """Wrap module.name so every call is counted and timed into STATS[key]."""
    original = getattr(module, name)

    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            STATS[key + '_s'] += time.perf_counter() - t0
            STATS[key + '_n'] += 1

    setattr(module, name, wrapper)


# climate.profile (plain Python) looks t_start up as a module global at call time, so this
# wrapper sees every call. get_fluxes and the exact Jacobian are called from inside t_start,
# which is numba nopython, so they can't be wrapped; t_start's total time is what changes.
_timed(climate, 't_start', 't_start')


# ---------------------------------------------------------------- setup
def initial_guess(teff, grav):
    p, t = np.loadtxt(os.path.join(BOBCAT, f't{teff}g{grav}nc_m0.0.dat'), usecols=[1, 2],
                      unpack=True, skiprows=1)
    temp_guess = regrid_initial_guess(p, t, PRESSURE)
    below = np.where(PRESSURE > p.max())[0]
    rcb_guess = min(NLEVEL - 2, below.min()) if len(below) > 1 else NLEVEL - 2  # as unified.py
    return temp_guess, rcb_guess


def run(opacity_ck, teff, grav, method, nblocks):
    climate.JACOBIAN_METHOD = method
    climate.JACOBIAN_NBLOCKS = nblocks
    temp_guess, rcb_guess = initial_guess(teff, grav)

    bundle = jdi.inputs(calculation='browndwarf', climate=True)
    bundle.gravity(gravity=grav, gravity_unit=u.Unit('m/(s**2)'))
    bundle.effective_temp(teff)
    bundle.inputs_climate(temp_guess=np.copy(temp_guess), pressure=PRESSURE, rcb_guess=rcb_guess,
                          rfacv=0.0)
    bundle.atmosphere(mh=1, cto_relative=1, chem_method='visscher')

    STATS.clear()
    t0 = time.perf_counter()
    out = bundle.climate(opacity_ck, verbose=False)
    wall = time.perf_counter() - t0
    climate.JACOBIAN_METHOD, climate.JACOBIAN_NBLOCKS = 'fd', 1
    return dict(wall=wall, stats=dict(STATS), T=np.asarray(out['temperature'], float),
                cvz=list(np.asarray(out['cvz_locs']).ravel()), converged=out.get('converged'),
                rcb_guess=rcb_guess)


def warm_up(opacity_ck, nblocks_list):
    """
    Compile the flux and exact-Jacobian kernels. t_start itself is compiled (and cached to disk)
    on its first call for each method, so in a fresh numba cache the first fd and first analytic
    run include that compile: run the script a second time for clean timings.
    """
    from picaso.rcb_nlp import FluxResidual
    temp_guess, rcb_guess = initial_guess(1000, 1000)
    bundle = jdi.inputs(calculation='browndwarf', climate=True)
    bundle.gravity(gravity=1000, gravity_unit=u.Unit('m/(s**2)'))
    bundle.effective_temp(1000)
    bundle.inputs_climate(temp_guess=temp_guess, pressure=PRESSURE, rcb_guess=rcb_guess, rfacv=0.0)
    bundle.atmosphere(mh=1, cto_relative=1, chem_method='visscher')
    fr = FluxResidual.from_bundle(bundle, opacity_ck, temperature=temp_guess)
    fr(temp_guess)
    for nb in nblocks_list:
        fr.jacobian_nblocks = nb
        fr.jacobian(temp_guess, method='analytic')


def report(teff, grav, results):
    print(f'\n=== Teff={teff} K, g={grav} m/s^2 (initial RCB guess {results[0][1]["rcb_guess"]})')
    print(f'{"method":<22}{"wall [s]":>10}{"speedup":>9}{"t_start [s]":>13}{"speedup":>9}'
          f'{"t_start calls":>15}  converged  cvz_locs')
    base = results[0][1]['wall']
    base_t = results[0][1]['stats'].get('t_start_s', np.nan)
    for label, r in results:
        s = r['stats']
        ts = s.get('t_start_s', np.nan)
        print(f'{label:<22}{r["wall"]:>10.1f}{base / r["wall"]:>8.1f}x{ts:>13.1f}{base_t / ts:>8.1f}x'
              f'{int(s.get("t_start_n", 0)):>15d}  {str(r["converged"]):>9}  {r["cvz"]}')
    T0 = results[0][1]['T']
    for label, r in results[1:]:
        d = np.abs(r['T'] / T0 - 1)
        print(f'  {label} vs fd: max |dT/T| = {d.max():.2e} (at level {d.argmax()}), '
              f'median {np.median(d):.2e}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', default=['1000,1000', '2000,100'],
                    help='Teff,gravity[m/s^2] pairs with a Bobcat cloudless profile')
    ap.add_argument('--nblocks', nargs='+', type=int, default=[1, 10],
                    help='thread counts (wavenumber blocks) for the exact Jacobian')
    args = ap.parse_args()

    opacity_ck = jdi.opannection(ck_db=CK_DB, method='preweighted')
    warm_up(opacity_ck, args.nblocks)

    for m in args.models:
        teff, grav = (int(v) for v in m.split(','))
        results = [('fd', run(opacity_ck, teff, grav, 'fd', 1))]
        for nb in args.nblocks:
            results.append((f'analytic ({nb} thr)', run(opacity_ck, teff, grav, 'analytic', nb)))
        report(teff, grav, results)


if __name__ == '__main__':
    main()
