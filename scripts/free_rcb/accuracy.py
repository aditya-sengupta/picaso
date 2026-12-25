"""
How far each recorded state of a run is from radiative-convective equilibrium, the same way for PICASO and the new solver.

    python accuracy.py <model> <run>_two_cl.npz <run>_picaso_cl.npz ...      # writes <run>_accuracy.npz beside each

At a state's temperatures and convective zones, chemistry, Kzz, clouds and opacities are recomputed (no averaging over past
clouds; Kzz from the cloudy fluxes, as PICASO's, with that loop converged - nan where it did not), and the error is the largest of
  flux:     |net flux| in the radiative layers, in units of sigma Teff^4;
  unstable: nabla - nabla_ad in the radiative layers, where positive;
  convect:  net flux in the convective layers where positive (convection would have to carry energy downward).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_cloudy as bc                       # noqa: E402
import cloudy_diamondback as cd                     # noqa: E402
import picaso.rcb_nlp as rn                         # noqa: E402
from picaso.rce_free_zones import CloudyModel       # noqa: E402
from reference_models import opacity_ck, AdiabatBundle      # noqa: E402


def zones(b, lnP):
    """nstr from the new solver's three boundaries (ln P)"""
    k = [int(np.clip(np.searchsorted(lnP, x + 1e-9, side='right') - 1, 0, len(lnP) - 2)) for x in b]
    return (0, k[0], k[1], k[1], k[2], len(lnP) - 2) if k[1] > k[0] else (0, k[2], len(lnP) - 2, 0, 0, 0)


def main():
    model = sys.argv[1]
    last = '--last' in sys.argv                     # only the final state
    for path in [p for p in sys.argv[2:] if p != '--last']:
        z = np.load(path, allow_pickle=True)
        P, T_db = z['P'], z['T_db']
        bundle, _, _ = bc.setup(model, int(z['db_rcb']), T0=T_db)
        M = CloudyModel(bundle, opacity_ck, T_db, rn.VirgaClouds(bundle, AdiabatBundle), cd.adiabat)
        n = z['nstr_hist'] if 'nstr_hist' in z else [zones(b, np.log(P)) for b in z['bounds_hist']]
        e = []
        for T, k in [(z['T'], z['nstr'])] if last else zip(list(z['T_hist']) + [z['T']], list(n) + [z['nstr']]):
            try:
                q = M.errors(T, k)
                e.append((q['flux'], q['unstable'], q['convective']) if q['loop'] < 1e-6 else (np.nan,) * 3)
            except (ArithmeticError, ValueError):                 # virga at an absurd trial temperature
                e.append((np.inf,) * 3)
        e = np.array(e)
        if last:
            print(f'{path}: flux {e[-1, 0]:.1e}, unstable {e[-1, 1]:.1e}, convect {e[-1, 2]:.1e}', flush=True)
            continue
        out = path.replace('_cl.npz', '_accuracy.npz')
        np.savez(out, t=np.r_[z['t'], float(z['wall'])], errors=e, converged=int(z['converged']))
        print(f'{path}: converged {int(z["converged"])}, {float(z["wall"]):.1f} s, final flux {e[-1, 0]:.1e}, unstable {e[-1, 1]:.1e}, convect {e[-1, 2]:.1e}', flush=True)


if __name__ == '__main__':
    main()
