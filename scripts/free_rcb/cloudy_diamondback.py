# %%
"""
The new RCE solver with self-consistent virga clouds on a Sonora Diamondback model that is hard
to converge (Morley et al. 2024, Sec. 4.1 lists it among models with kinked P-T profiles) but
whose converged structure has a single convective zone.

t1000g100f3 (Teff 1000 K, g 100 m/s^2, fsed 3, [M/H] 0, C/O 1x solar): during EGP's iterations a
detached convective zone appeared at level 60 and grew down until it merged with the deep zone;
the final model has one convective zone, top at EGP level 57 (1-based), i.e. layer 56.

Setup: Diamondback's f3 pressure grid; start from Diamondback's cloudless t1000g100nc profile
(interpolated onto that grid); clouds MgSiO3, Mg2SiO4, Fe, Al2O3 with fsed 3, recomputed with
the chemistry at every T (rcb_nlp.VirgaClouds); bracketing RCB search from level 40.

The other two single-zone models on the Morley+24 list are t1200g316f3 and t1400g3160f1.

Every accepted Newton iterate is recorded (T, RCB pressure, max|G|, the cloud) and saved with
--out; plot_cloudy_iterations.py draws them.

usage: python cloudy_diamondback.py [--model t1000g100f3] [--start nc|f3] [--out results.npz]
"""
import argparse
import os
import re
import sys
import time
import warnings
warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from reference_models import opacity_ck, make_bundle, AdiabatBundle, adiabat
import fast_virga
import picaso.rcb_nlp as rn
from picaso.rcb_nlp import solve_rce, VirgaClouds, FluxResidual, SHALLOW_START

GRIDS = os.path.join(os.environ['picaso_refdata'], 'sonora_grids')
VIRGA_DIR = os.path.expanduser('~/atmospheres/virga/refrind')
CONDENSATES = ['MgSiO3', 'Mg2SiO4', 'Fe', 'Al2O3']


def load_pt(stem):
    a = np.loadtxt(os.path.join(GRIDS, 'diamondback', stem + '.pt'), skiprows=2)
    return a[:, 1], a[:, 2]


def egp_zones(stem):
    """The last convective-zone line of the EGP log, as written there (1-based levels)."""
    with open(os.path.join(GRIDS, 'diamondback_allmodels', stem + '.out'), errors='ignore') as f:
        return [l.strip() for l in f if 'TOP OF' in l][-1]


def convective_blocks(d, tol):
    """Contiguous layer ranges with nabla - nabla_ad > -tol (adiabatic or superadiabatic)."""
    on = d > -tol
    blocks, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            blocks.append((i, j))
            i = j + 1
        else:
            i += 1
    return blocks


def egp_rcb_layer(zones):
    """0-based top layer of the deepest EGP convective zone."""
    m = re.search(r'TOP OF (?:BOTTOM|CONVECTION ZONE)=\s*(\d+)', zones)
    return int(m[1]) - 1


def record_iterates(clouds, trace):
    """Wrap RCBPressureSystem._line_search to record every accepted Newton iterate."""
    orig = rn.RCBPressureSystem._line_search
    t0 = time.perf_counter()

    def line_search(self, lnT, step, s, m0):
        alpha, G = orig(self, lnT, step, s, m0)
        if alpha is not None:          # the last residual evaluated was the accepted point
            T, kz, nstr, cld = clouds.last
            trace.append(dict(t=time.perf_counter() - t0, T=T.copy(), s=s, G=float(np.max(np.abs(G))),
                              opd=np.asarray(cld['opd_per_layer']).mean(axis=1), kz=kz.copy()))
        return alpha, G
    rn.RCBPressureSystem._line_search = line_search


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='t1000g100f3')
    ap.add_argument('--start', default='nc', choices=['nc', 'f3'], help="start from Diamondback's "
                    "cloudless profile (nc) or its cloudy solution (f3)")
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    m = re.match(r't(\d+)g(\d+)f(\d+)', args.model)
    teff, grav, fsed = int(m[1]), int(m[2]), int(m[3])
    stem = f'{args.model}_m0.0_co1.0'
    P, T_db = load_pt(stem)
    if args.start == 'nc':
        Pnc, Tnc = load_pt(f't{teff}g{grav}nc_m0.0_co1.0')
        T0 = np.exp(np.interp(np.log(P), np.log(Pnc), np.log(Tnc)))
    else:
        T0 = T_db.copy()
    print(f'{args.model}: Teff {teff} K, g {grav} m/s^2, fsed {fsed}; {len(P)} levels, '
          f'{P[0]:.3g}-{P[-1]:.3g} bar; start: Diamondback {args.start}', flush=True)
    print(f'EGP final zones: {egp_zones(stem)}', flush=True)

    fast_virga.install()
    bundle = make_bundle(teff, grav, P, T0, SHALLOW_START)
    bundle.virga(condensates=CONDENSATES, directory=VIRGA_DIR, fsed=fsed, mh=1, verbose=False)
    clouds = VirgaClouds(bundle, AdiabatBundle)
    trace = []
    record_iterates(clouds, trace)

    t0 = time.perf_counter()
    out = solve_rce(bundle, opacity_ck, T0, SHALLOW_START, adiabat, verbose=True, clouds=clouds)
    wall = time.perf_counter() - t0
    T = out['temperature']

    # checks with chemistry and the cloud recomputed at the final T
    e = out['model'].errors(T, out['nstr'])               # Kzz from the cloudy fluxes, as PICASO's
    r, at = e['r'], out['model'].at
    d = np.diff(np.log(T)) / np.diff(np.log(P)) - adiabat.layer(T, P)[0]
    kz, cld = at['kz'], at['cld']
    opd = np.asarray(cld['opd_per_layer'])
    blocks = convective_blocks(d, 1e-6)
    print(f"\nconverged {out['converged']}  max|G| {out['max_abs_G']:.1e}  wall {wall:.1f} s  "
          f"(virga updates {out['cloud_updates']})", flush=True)
    print(f"P_rcb {out['P_rcb']:.4g} bar, RCB layer {out['rcb_layer']} (f {out['f']:.3f}); "
          f"Newton its {out['newton_its']}, Jacobians {out['jacobians']}")
    print(f"radiative layers: max|r| {e['flux']:.1e}, max(nabla - nabla_ad) {out['max_dnabla_rad']:+.2e}; zones {out['nstr']}")
    print(f"layers with nabla >= nabla_ad - 1e-6: {blocks}")
    print(f"cloud: max opd per layer {opd.max():.2f} at layer {np.unravel_index(opd.argmax(), opd.shape)[0]}, "
          f"total column opd (max over wavelength) {opd.sum(axis=0).max():.1f}")
    dT = T / T_db - 1
    k_db = egp_rcb_layer(egp_zones(stem))
    print(f"vs Diamondback {args.model}: max |dT/T| {np.abs(dT).max():.3f} (layer {np.abs(dT).argmax()}), "
          f"median {np.median(np.abs(dT)):.3f}; Diamondback RCB layer {k_db} (0-based), level P "
          f"{P[k_db]:.3g} bar")
    print(f"{len(trace)} accepted Newton iterates recorded")
    if args.out:
        np.savez(args.out, P=P, T=T, T0=T0, T_db=T_db, r=r, d=d, kz=kz, opd=opd, model=args.model,
                 P_db_rcb=P[k_db],
                 it_t=np.array([x['t'] for x in trace]), it_T=np.array([x['T'] for x in trace]),
                 it_s=np.array([x['s'] for x in trace]), it_G=np.array([x['G'] for x in trace]),
                 it_opd=np.array([x['opd'] for x in trace]), it_kz=np.array([x['kz'] for x in trace]),
                 **{k: v for k, v in out.items() if np.isscalar(v)})


if __name__ == '__main__':
    main()
