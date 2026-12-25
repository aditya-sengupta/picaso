"""
time_picaso.py with PICASO's convergence tests tightened by --factor (picaso/ itself is not changed):

    python -u time_picaso_tight.py --model t900g316f4 --factor 10 --where final --out iterations/tight/final10

- t_start's fractional flux and temperature tolerances (tolf, tolx; 5e-3), in every zone configuration;
- profile's mean temperature change between opacity updates (convt; 2-5 K) and update_clouds' change of the averaged cloud (0.4
  of its largest optical depth), and up to --updates opacity updates (5-7), in every zone configuration (--where all) or in
  the last one only (--where final).
t_start is compiled, so its tolerances are changed in a copy of climate.py loaded in its place.
"""
import argparse
import atexit
import importlib.util
import os
import shutil
import sys
import tempfile

import picaso

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_tight(factor=10, where='final', updates=60, run_all=False, fix_kzz=False):
    """Install the tightened copy of picaso.climate; run_all: always do all the updates (T can stand still while the averaged cloud
    and Kzz still move); fix_kzz: t_start returns midpoint fluxes when it converges too (it returns level fluxes there, midpoint ones when it
    runs out of iterations, and get_kzz takes them as midpoint fluxes: Kzz is off by half a layer). Call before anything imports picaso.climate."""
    assert 'picaso.climate' not in sys.modules
    src = open(os.path.join(os.path.dirname(picaso.__file__), 'climate.py')).read()
    for name in ('tolf', 'tolx'):
        old = f'    {name} = 5e-3 '
        assert src.count(old) == 1, name
        src = src.replace(old, f'    {name} = {5e-3 / factor!r} ')
    if fix_kzz:
        old = 'all_profiles , flux_net_ir,flux_net_v, flux_plus_ir[0,:]'
        assert src.count(old) == 2
        src = src.replace(old, 'all_profiles , flux_net_ir_layer,flux_net_v, flux_plus_ir[0,:]')
    # a folder per process: loading this module's functions from another process's numba cache crashes
    folder = tempfile.mkdtemp(prefix='picaso_tight_')
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    path = os.path.join(folder, f'climate_{factor:g}.py')
    open(path, 'w').write(src)
    spec = importlib.util.spec_from_file_location('picaso.climate', path)
    climate = importlib.util.module_from_spec(spec)
    sys.modules['picaso.climate'] = picaso.climate = climate
    spec.loader.exec_module(climate)

    tight = [False]
    profile, update_clouds = climate.profile, climate.update_clouds


    def tight_profile(bundle, nofczns, nstr, *args, **kw):
        i = next(i for i, x in enumerate(args) if isinstance(x, climate.Conv))
        tight[0] = where == 'all' or bool(args[i + 1])          # args[i + 1]: profile's `final`
        if tight[0]:
            args = list(args)
            args[i] = args[i]._replace(convt=0.0 if run_all else args[i].convt / factor, itmx=updates)
        try:
            return profile(bundle, nofczns, nstr, *args, **kw)
        finally:
            tight[0] = False


    def tight_clouds(*args, **kw):
        out = list(update_clouds(*args, **kw))
        if tight[0]:
            out[3] = out[3] / factor                             # taudif_tol
        return tuple(out)


    climate.profile, climate.update_clouds = tight_profile, tight_clouds
    climate.JACOBIAN_METHOD, climate.FLUX_METHOD = 'analytic', 'fused'
    return climate


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--factor', type=float, default=10)
    ap.add_argument('--where', choices=['all', 'final'], default='final')
    ap.add_argument('--updates', type=int, default=60)
    ap.add_argument('--fix-kzz', action='store_true', help='midpoint fluxes for Kzz (see load_tight)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    climate = load_tight(a.factor, a.where, a.updates, fix_kzz=a.fix_kzz)
    import benchmark_cloudy as bc               # noqa: E402
    assert sys.modules['picaso.climate'] is climate
    print(f'PICASO tolerances / {a.factor:g} ({a.where}), up to {a.updates} updates; Jacobian {climate.JACOBIAN_METHOD}, fluxes {climate.FLUX_METHOD}', flush=True)
    start = bc.cloudless_start(a.model)
    bc.cloudless_start = lambda model: start
    bc.OUT = os.path.join(HERE, '..', '..', 'figures', 'cloudy', a.out)
    sys.argv = ['benchmark_cloudy.py', '--model', a.model, '--solver', 'picaso']
    bc.main()
