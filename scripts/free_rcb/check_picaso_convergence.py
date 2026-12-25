"""
Are PICASO's stored solutions (data/unified_restart, all flagged converged) in radiative-convective equilibrium?

    python check_picaso_convergence.py --out <dir> --part 0/4 [--kind ns|star] [--sample 0.1] [--limit-seconds 600]

Chemistry, opacities and fluxes are recomputed at each stored T (clouds as stored: they were fixed in these runs), so nothing is
lagged. One CSV row per model. Fluxes are in units of sigma Teff^4 (Teff: the internal one), gradients as nabla/nabla_ad - 1.
  flux_max, flux_med   |net flux| over the radiative levels (PICASO's own test: midpoints, < 5e-3)
  super_max, super_layer  largest nabla/nabla_ad - 1 over the radiative layers below find_strat's first 9 (its test: < 0.02)
  conv_down            largest net radiative flux excess in a convective layer (> 0: convection would carry energy down)
  adiabat_err          largest |nabla/nabla_ad - 1| in convective layers (a temperature jump off the adiabat)
  rcb_*                per boundary (deep: top of the deep zone; dtop, dbot: detached zone): flux excess in the first convective
                       layer, and the kink nabla/nabla_ad - 1 in the adjacent radiative layer
  emitted              flux of PICASO's saved spectrum (made at the final T); for irradiated planets, the scale of the total flux
  check                largest difference between the recomputed and PICASO's stored net level flux in radiative levels
"""
import argparse
import csv
import glob
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reference_models import RESTART, adiabat, opacity_ck                    # noqa: E402  (first: sets picaso's paths)
import astropy.units as u                                                    # noqa: E402
import h5py                                                                  # noqa: E402
import picaso.justdoit as jdi                                                # noqa: E402
import virga.justdoit as vj                                                  # noqa: E402
from picaso.rcb_nlp import FluxResidual                                      # noqa: E402

SIGMA = 5.670374e-5


def zones(n):
    """(radiative-level mask, [(a, b) convective layer ranges]) for PICASO's cvz_locs."""
    n = [int(k) for k in n]
    rad = np.zeros(91, bool)
    if n[3] and n[4] > n[3]:
        z = [(n[1], n[3]), (n[4], 90)]
        rad[:n[1] + 1] = rad[n[3] + 1:n[4] + 1] = True
    else:
        z = [(n[1], 90)]
        rad[:n[1] + 1] = True
    return rad, z


def metrics(T, P, r, n):
    rad, z = zones(n)
    q = np.diff(np.log(T)) / np.diff(np.log(P)) / adiabat.layer(T, P)[0] - 1
    radl = rad[1:].copy()
    radl[:9] = False
    conv = ~rad[1:]
    k = int(np.argmax(np.where(radl, q, -np.inf)))
    out = dict(flux_max=np.abs(r[rad]).max(), flux_layer=int(np.argmax(np.where(rad, np.abs(r), -1))), flux_med=np.median(np.abs(r[rad])),
               super_max=q[k], super_layer=k, conv_down=r[1:][conv].max(), conv_layer=int(np.argmax(np.where(conv, r[1:], -np.inf))),
               adiabat_err=np.abs(q[conv]).max(), zones=len(z), empty_zone=int(len(z) == 2 and z[0][0] == z[0][1]), n1=z[0][0], n3=z[0][1], n4=z[-1][0])
    out.update(rcb_deep_flux=r[z[-1][0] + 1], rcb_deep_kink=q[z[-1][0] - 1])
    if len(z) == 2 and z[0][0] < z[0][1]:
        a, b = z[0]
        out.update(rcb_dtop_flux=r[a + 1], rcb_dtop_kink=q[a - 1], rcb_dbot_flux=r[b], rcb_dbot_kink=q[b])
    return out


def audit(path):
    name = os.path.basename(path)[:-3]
    m = re.match(r'unified_tint(\d+)_grav(\d+)_(ns|semimajor([\d.]+))_(nc|f(\d+))$', name)
    if not m:
        return None
    tint, grav, a = int(m[1]), int(m[2]), float(m[4] or 0)
    with h5py.File(path) as f:
        g = {k: np.array(f[k]) for k in ('pressure', 'temperature', 'cvz_locs', 'converged', 'flux_balance_flux_net', 'fixed_opd', 'fixed_g0',
                                         'fixed_w0') if k in f and f[k].shape is not None}
        te = float(f.attrs['effective_temperature'])
    P, T, n = g['pressure'], g['temperature'], g['cvz_locs']
    b = jdi.inputs(calculation='planet' if a else 'browndwarf', climate=True)
    b.gravity(gravity=grav, gravity_unit=u.Unit('m/(s**2)'))
    b.effective_temp(tint)
    if a:
        b.star(opacity_ck, temp=5778.0, metal=0.0, logg=4.4, radius=1.0, database='phoenix', radius_unit=u.R_sun, semi_major=a,
               semi_major_unit=u.AU)
    b.inputs_climate(temp_guess=T.copy(), pressure=P, rcb_guess=int(n[1]), rfacv=0.5 if a else 0.0)
    if m[5] != 'nc':
        cld = vj.picaso_format(g['fixed_opd'], g['fixed_w0'], g['fixed_g0'], pressure=np.sqrt(P[:-1] * P[1:]), wavenumber=opacity_ck.wno)
    b.atmosphere(mh=1, cto_relative=1, chem_method='visscher')
    if m[5] != 'nc':
        b.clouds(df=cld)                       # as climate() attaches fixed clouds
    fr = FluxResidual.from_bundle(b, opacity_ck, temperature=T)
    r = fr(T)
    rad, _ = zones(n)
    d = (fr.net_fluxes(T)[0] - g['flux_balance_flux_net'])[rad] / (SIGMA * tint ** 4)
    return dict(model=name, tint=tint, grav=grav, a=a, cloud=m[5], flag=int(g['converged']), **metrics(T, P, r, n), check=np.abs(d).max(),
                emitted=(te / tint) ** 4)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--part', default='0/1')
    ap.add_argument('--kind', default='ns', choices=['ns', 'star'])
    ap.add_argument('--sample', type=float, default=1.0)
    ap.add_argument('--limit-seconds', type=float, default=1e9)
    a = ap.parse_args()
    i, k = map(int, a.part.split('/'))
    fs = sorted(f for f in glob.glob(os.path.join(RESTART, '*.h5')) if ('_ns_' in f) == (a.kind == 'ns'))
    fs = list(np.random.default_rng(0).permutation(fs))[:int(np.ceil(a.sample * len(fs)))][i::k]
    t0, w = time.time(), None
    with open(os.path.join(a.out, f'{a.kind}_{i}.csv'), 'w', newline='') as fh:
        for j, f in enumerate(fs):
            if time.time() - t0 > a.limit_seconds:
                break
            try:
                row = audit(f)
            except Exception as e:
                print(f'{f}: {type(e).__name__}: {e}', flush=True)
                continue
            if row is None:
                continue
            if w is None:
                keys = list(row) + [x for x in ('rcb_dtop_flux', 'rcb_dtop_kink', 'rcb_dbot_flux', 'rcb_dbot_kink') if x not in row]
                w = csv.DictWriter(fh, keys)
                w.writeheader()
            w.writerow({k: f'{v:.6g}' if isinstance(v, float) else v for k, v in row.items()})
            fh.flush()
            if j % 50 == 0:
                print(j, len(fs), f'{time.time() - t0:.0f} s', flush=True)
