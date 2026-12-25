"""
Self-consistent cloudy PICASO solutions with two convective zones that really are in equilibrium, to compare the new solver with.

    python -u find_reference.py --out iterations/reference t1500g1000f8 t1600g316f8 ...

Each model (one Diamondback's EGP log gives two zones) is reconverged with PICASO from Diamondback's profile and RCB, then from
PICASO's own answer up to --recycle more times, until it passes, with everything recomputed at the final T:
  |net flux| < 1e-3 sigma Teff^4 in radiative layers; nabla < 1.01 nabla_ad there; downward convective flux < 5e-3.
Saves the best pass as figures/cloudy/<out>/<model>_reference.npz. One process per many models: PICASO recompiles in each.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if '--tight' in sys.argv:                                              # PICASO's tolerances / 10, before picaso.climate loads
    from time_picaso_tight import load_tight
    load_tight(10, updates=int(os.environ.get('UPDATES', 40)), run_all=True, fix_kzz='--fix-kzz' in sys.argv)
import benchmark_cloudy as bc                                          # noqa: E402
import cloudy_diamondback as cd                                        # noqa: E402
import picaso.climate as climate                                       # noqa: E402
import picaso.rcb_nlp as rn                                            # noqa: E402
from check_picaso_convergence import metrics                           # noqa: E402
from picaso.rce_free_zones import CloudyModel                          # noqa: E402
from reference_models import AdiabatBundle, opacity_ck                 # noqa: E402

LIMITS = dict(flux_max=1e-3, super_max=1e-2, conv_down=5e-3)


def check(bundle, T, P, nstr):
    M = CloudyModel(bundle, opacity_ck, T, rn.VirgaClouds(bundle, AdiabatBundle), cd.adiabat)
    e = M.errors(T, nstr)
    m = metrics(T, P, e['r'], nstr)
    return dict(m, loop=e['loop'], r=e['r'], worst=max(m[k] / v for k, v in LIMITS.items()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='+')
    ap.add_argument('--out', default='iterations/reference')
    ap.add_argument('--recycle', type=int, default=3)
    ap.add_argument('--tight', action='store_true', help="PICASO's own tolerances / 10 and $UPDATES (40) opacity updates in the last stage (time_picaso_tight.py); its flag is then always 0")
    ap.add_argument('--fix-kzz', action='store_true', help='with --tight: midpoint fluxes for Kzz (see load_tight)')
    ap.add_argument('--start-from', help='folder of <model>_reference.npz to start from, instead of Diamondback')
    a = ap.parse_args()
    climate.JACOBIAN_METHOD, climate.FLUX_METHOD = 'analytic', 'fused'
    out = os.path.join(HERE, '..', '..', 'figures', 'cloudy', a.out)
    os.makedirs(out, exist_ok=True)
    for model in a.models:
        rcb = cd.egp_rcb_layer(cd.egp_zones(f'{model}_m0.0_co1.0'))
        T0, best = None, None
        if a.start_from:
            z = np.load(os.path.join(HERE, '..', '..', 'figures', 'cloudy', a.start_from, f'{model}_reference.npz'))
            T0, rcb = z['T'], int(z['nstr'][4] or z['nstr'][1])
        for k in range(a.recycle + 1):
            try:
                bundle, P, T_db = bc.setup(model, rcb, T0=T0) if T0 is not None else bc.setup(model, rcb)
                res = bc.run_picaso(bundle)
                c = check(bundle, res['T'], P, res['nstr'])
            except Exception as e:
                print(f'RESULT {model} pass {k}: {type(e).__name__}: {e}', flush=True)
                break
            n = res['nstr']
            dT = np.abs(np.diff(res['T_hist'][-9:], axis=0) / res['T_hist'][-1]).max(axis=1)
            print('  last changes of T per update:', ' '.join(f'{x:.0e}' for x in dT), flush=True)
            two = bool(n[3]) and n[3] > n[1]
            ok = two and c['worst'] <= 1
            print(f"RESULT {model} pass {k}: {'OK' if ok else '--'} flag {res['converged']} zones {[int(x) for x in n]} flux {c['flux_max']:.1e} "
                  f"super {c['super_max']:+.3f} down {c['conv_down']:+.1e} loop {c['loop']:.0e} {res['wall']:.1f} s {len(res['t'])} updates", flush=True)
            if best is None or c['worst'] < best[0]:
                best = c['worst'], k
                np.savez(os.path.join(out, f'{model}_reference.npz'), model=model, P=P, T_db=T_db, passes=k, ok=ok, r=c['r'],
                         **res, **{x: c[x] for x in LIMITS})
            if ok or not two:
                break
            T0, rcb = res['T'], int(n[4])
