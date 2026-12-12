"""
Where the time goes: one PICASO climate() run (finite-difference Jacobian) and one
rcb_nlp.solve_rce run, on the same model and initial guess, with everything numba-compiled.

PICASO's t_start is numba nopython, so a Python profiler sees it as one call. To see inside it
without leaving compiled code:
  * each get_fluxes call site in t_start's source is renamed to its own compiled wrapper
    (initial flux / finite-difference Jacobian column / line search);
  * a wrapper reads the clock in a numba objmode block (a few microseconds, against ~40 ms per
    get_fluxes call), calls the compiled get_fluxes, and adds the elapsed time to a counter;
  * the modified t_start is compiled with numba (nopython, like the original) before timing.
cProfile covers the Python parts (chemistry, opacities, profile/find_strat). The new solver's
kernels are compiled functions called from Python, so cProfile sees them directly.

Usage: python profile_solvers.py [tint grav] [--skip-picaso] [--isothermal]   (default 2000 100)
--isothermal starts both solvers from T = Teff everywhere instead of the stored guess.
"""
import cProfile
import inspect
import pstats
import sys
import time

import numpy as np
from numba import njit, objmode

from reference_models import load_initial_guess, make_bundle, opacity_ck, adiabat
from picaso import climate
from picaso.rcb_nlp import CoupledFluxResidual, solve_rce, SHALLOW_START

SKIP_PICASO = '--skip-picaso' in sys.argv
_pos = [a for a in sys.argv[1:] if not a.startswith('--')]
tint, grav = (int(a) for a in _pos[:2]) if len(_pos) > 1 else (2000, 100)
P, Tg, n0 = load_initial_guess(tint, grav)
if '--isothermal' in sys.argv:
    Tg = np.full(len(P), float(tint))

# ------------------------------------------------------------------ timed get_fluxes wrappers
LABELS = ['initial flux', 'FD Jacobian columns', 'line search']
_time = np.zeros(len(LABELS))
_calls = np.zeros(len(LABELS), dtype=int)


def _record(idx, t0):
    _time[idx] += time.perf_counter() - t0
    _calls[idx] += 1


_orig_get_fluxes = climate.get_fluxes
_wrapper_src = '''
@njit
def get_fluxes_{i}(Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Opagrid, F0PI,
                   reflected, thermal, do_holes=False, fhole=0.0,
                   hole_OpacityWEd=OpacityWEd_Tuple_default, hole_OpacityNoEd=OpacityNoEd_Tuple_default):
    with objmode(t0='float64'):
        t0 = time.perf_counter()
    out = _orig_get_fluxes(Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Opagrid, F0PI,
                           reflected, thermal, do_holes, fhole, hole_OpacityWEd, hole_OpacityNoEd)
    with objmode():
        _record({i}, t0)
    return out
'''
ns = dict(njit=njit, objmode=objmode, time=time, _record=_record, _orig_get_fluxes=_orig_get_fluxes,
          OpacityWEd_Tuple_default=climate.OpacityWEd_Tuple_default,
          OpacityNoEd_Tuple_default=climate.OpacityNoEd_Tuple_default)
for i in range(len(LABELS)):
    exec(_wrapper_src.format(i=i), ns)

# ------------------------------------------------------------------ instrumented, compiled t_start
src_lines, _ = inspect.getsourcelines(climate.t_start.py_func)
src_lines = src_lines[next(k for k, l in enumerate(src_lines) if l.startswith('def ')):]
sites = [k for k, l in enumerate(src_lines) if 'get_fluxes(' in l and not l.strip().startswith('#')]
assert len(sites) == 6, sites     # initial (2 branches), Jacobian columns (2), line search (2)
for n, k in enumerate(sites):
    src_lines[k] = src_lines[k].replace('get_fluxes(', f'get_fluxes_{n // 2}(')
g = dict(vars(climate))
g.update({f'get_fluxes_{i}': ns[f'get_fluxes_{i}'] for i in range(len(LABELS))})
exec(''.join(src_lines), g)
t_start_timed = njit(g['t_start'])
_compiled = [False]
t_start_time = [0.0, 0]


def t_start_wrapper(*args, **kws):
    if not _compiled[0]:          # compile outside the timed region
        t0 = time.perf_counter()
        argtypes = tuple(t_start_timed.typeof_pyval(a) for a in args)
        kwtypes = {k: t_start_timed.typeof_pyval(v) for k, v in kws.items()}
        _, folded = t_start_timed.fold_argument_types(argtypes, kwtypes)
        t_start_timed.compile(tuple(folded))
        _compiled[0] = True
        compile_time[0] = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = t_start_timed(*args, **kws)
    t_start_time[0] += time.perf_counter() - t0
    t_start_time[1] += 1
    return out


compile_time = [0.0]


def cum(prof, name):
    t, n = 0.0, 0
    for (fn, line, nm), (cc, nc, tt, ct, callers) in pstats.Stats(prof).stats.items():
        if nm == name:
            t += ct
            n += nc
    return t, n


def report(title, wall, rows):
    print(f'\n{title}: {wall:.1f} s')
    acc = 0.0
    for label, t, n in rows:
        if label.startswith('  '):
            print(f'  {label:<50} {t:7.1f} s  {100 * t / wall:5.1f}%' + (f'   {n:6d} calls' if n else ''))
            continue
        acc += t
        print(f'  {label:<50} {t:7.1f} s  {100 * t / wall:5.1f}%   {n:6d} calls'
              + (f'  ({1e3 * t / n:6.1f} ms each)' if n else ''))
    print(f'  {"everything else":<50} {wall - acc:7.1f} s  {100 * (wall - acc) / wall:5.1f}%')


# ------------------------------------------------------------------ compile the new solver's kernels
cr = CoupledFluxResidual(make_bundle(tint, grav, P, Tg, n0), opacity_ck, Tg)
cr(Tg); cr.jacobian(Tg); cr.jacobian(Tg, method='analytic')

# ------------------------------------------------------------------ PICASO
def run_picaso():
    climate.JACOBIAN_METHOD = 'fd'
    orig_t_start = climate.t_start
    climate.t_start = t_start_wrapper
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    out = make_bundle(tint, grav, P, Tg, n0).climate(opacity_ck, verbose=False)
    prof.disable()
    wall_p = time.perf_counter() - t0 - compile_time[0]
    climate.t_start = orig_t_start
    chem, nchem = cum(prof, 'premix_atmosphere')
    atm, natm = cum(prof, 'calculate_atm')
    flux_total = _time.sum()
    print(f'=== Teff {tint} K, g {grav} m/s^2')
    print(f'PICASO: cvz_locs {np.asarray(out["cvz_locs"]).ravel().tolist()}, '
          f'{t_start_time[1]} t_start calls; instrumented t_start compiled in {compile_time[0]:.1f} s (excluded)')
    rows = [(f'get_fluxes in t_start: {LABELS[i]}', _time[i], _calls[i]) for i in (1, 2, 0)]
    rows += [('t_start excluding get_fluxes (NR algebra, adiabat rebuild)', t_start_time[0] - flux_total, 0),
             ('chemistry (premix_atmosphere)', chem, nchem), ('opacities (calculate_atm)', atm, natm)]
    report('PICASO climate(), finite-difference Jacobian', wall_p, rows)


if not SKIP_PICASO:
    run_picaso()

# ------------------------------------------------------------------ new solver
prof = cProfile.Profile()
t0 = time.perf_counter()
prof.enable()
res = solve_rce(make_bundle(tint, grav, P, Tg, n0), opacity_ck, Tg, SHALLOW_START, adiabat, verbose=False)
prof.disable()
wall_n = time.perf_counter() - t0
gf, ngf = cum(prof, '_thermal_fluxes')                   # FluxResidual -> fused flux kernel
jf, njf = cum(prof, 'thermal_flux_jacobian')            # -> compiled frozen-opacity kernel
jfull, njfull = cum(prof, 'thermal_flux_jacobian_full')  # -> compiled full kernel
od, nod = cum(prof, 'optical_derivatives')
chem, nchem = cum(prof, 'premix_atmosphere')
atm, natm = cum(prof, 'calculate_atm')
cont, ncont = cum(prof, 'get_continuum')
ck, nck = cum(prof, 'get_pre_mix_ck')
compop, ncompop = cum(prof, 'compute_opacity')
addpt, naddpt = cum(prof, 'add_pt')
print(f'\nnew solver: RCB layer {res["rcb_layer"]}, {res["newton_its"]} Newton its, {res["jacobians"]} Jacobians, '
      f'{res["chemistry_rebuilds"]} chemistry rebuilds')
rows = [('flux evaluations (fused kernel)', gf, ngf),
        ('frozen-opacity Jacobian kernel', jf, njf),
        ('full Jacobian kernel (opacity terms)', jfull, njfull),
        ('chemistry (premix_atmosphere)', chem, nchem),
        ('opacities (calculate_atm)', atm, natm),
        ('  of which continuum tables (get_continuum)', cont, ncont),
        ('  of which k-table interpolation (get_pre_mix_ck)', ck, nck),
        ('  of which optical depths (compute_opacity)', compop, ncompop),
        ('add_pt', addpt, naddpt),
        ('  rebuilds for table perturbations (optical_derivatives)', od, nod)]
report('new solver solve_rce', wall_n, rows)

print('\nnew solver, top 15 functions by own time:')
pstats.Stats(prof).sort_stats('tottime').print_stats(15)
