"""
check_picaso_convergence.py's tests on self-consistent cloudy solutions (.npz from benchmark_cloudy.py / time_picaso.py), with the
clouds recomputed at the final T (Kzz from the cloudy fluxes, as PICASO's; no averaging over past clouds).

    python check_picaso_convergence_cloudy.py [--level-flux] <model>_picaso_cl.npz [...]

--level-flux: Kzz from the net fluxes at levels, as climate() does once t_start converges (climate.py 1111, 1603), instead of the midpoint
fluxes get_kzz takes: then the test is of PICASO's own equations. 'loop' is the remaining change of ln Kzz.
"""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_cloudy as bc                                          # noqa: E402
import cloudy_diamondback as cd                                        # noqa: E402
import picaso.virga_tangent as vt                                     # noqa: E402
import picaso.rcb_nlp as rn                                            # noqa: E402
from check_picaso_convergence import metrics                           # noqa: E402
from picaso.rce_free_zones import CloudyModel, conv_of, nstr_of                          # noqa: E402
from reference_models import AdiabatBundle, opacity_ck                 # noqa: E402



def level_errors(M, T, nstr, n=80):
    """r at T with the clouds and Kzz(level fluxes) consistent: damped substitution."""
    conv = conv_of(nstr, M.N - 1)
    M.consistent(T, conv)
    cl, a = M.cl, M.at
    kz, Ftop, best = a['kz'], a['Ftop'], None
    for i in range(n):
        o = vt.eddysed_tangent(cl.tangent_setup, T, M.P, kz, cl.grav_cgs, a['mmw'], np.zeros((M.N, 0)), np.zeros((M.N, 0)))
        f = cl.attach(a['clear'], dict(opd_per_layer=o['opd'], single_scattering=o['w0'], asymmetry=o['g0'], pressure=o['pressure'], wave=o['wave']))
        c = a['clear']
        Fl, Fm, up = f._thermal_fluxes(T, with_top=True)
        r = (c.rfaci * rn._assemble(Fl, Fm) + np.asarray(c.tidal, float)) / a['norm']
        new = cl._get_kzz(cl.grav, c.tidal, c.rfaci * np.asarray(Fl), up, cl.adiabat_bundle, np.array(nstr_of(conv)), c.Atmosphere)
        loop = float(np.abs(np.log(new / kz)).max())
        if best is None or loop < best['loop']:
            best = dict(r=r, loop=loop)
        if loop < 1e-8:
            break
        kz = np.exp(np.log(kz) + (1.0 if i < 20 else 0.4) * np.log(new / kz))
    return best


if __name__ == '__main__':
    LEVEL = '--level-flux' in sys.argv
    for path in [p for p in sys.argv[1:] if p != '--level-flux']:
        z = np.load(path, allow_pickle=True)
        model = re.match(r't\d+g\d+f\d+', os.path.basename(path))[0]
        T, P = z['T'], z['P']
        bundle = bc.setup(model, int(z['db_rcb'] if 'db_rcb' in z.files else z['nstr'][4] or z['nstr'][1]), T0=T)[0]
        M = CloudyModel(bundle, opacity_ck, T, rn.VirgaClouds(bundle, AdiabatBundle), cd.adiabat)
        try:
            e = level_errors(M, T, z['nstr']) if LEVEL else M.errors(T, z['nstr'])
        except (ArithmeticError, ValueError) as err:
            print(f'{path} {type(err).__name__}: {err}', flush=True)
            continue
        m = metrics(T, P, e['r'], z['nstr'])
        k = ('flux_max', 'flux_layer', 'flux_med', 'super_max', 'super_layer', 'conv_down', 'rcb_deep_flux', 'rcb_deep_kink', 'rcb_dtop_flux', 'rcb_dtop_kink',
             'rcb_dbot_flux', 'rcb_dbot_kink', 'empty_zone')
        print('RESULT', path.split('cloudy/')[-1], 'flag', int(z['converged']), 'zones', [int(x) for x in z['nstr']], f"loop {e['loop']:.0e}",
              ' '.join(f'{x}={m[x]:.3g}' for x in k if x in m), flush=True)
