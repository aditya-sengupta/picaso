"""
Self-consistent virga clouds: PICASO's own climate() against the new RCB-pressure solver
(rcb_nlp.solve_rce with VirgaClouds), both warm-started from the Diamondback profile and RCB.

    python compare_picaso_cloudy.py --model t1200g100f4 --solver picaso --out a.npz
    python compare_picaso_cloudy.py --model t1200g100f4 --solver new    --out b.npz
    python compare_picaso_cloudy.py --compare a.npz b.npz

Both use the same bundle (Diamondback pressure grid, visscher chemistry, solar), the same virga
settings, and fast_virga's vectorized optics. PICASO runs with its defaults (finite-difference
Jacobian, original get_fluxes; rolling-average cloud and lagged Kzz as in climate.profile).
"""
import argparse
import os
import re
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cloudy_diamondback as cd                      # noqa: E402
import fast_virga                                    # noqa: E402
from reference_models import make_bundle, opacity_ck, AdiabatBundle   # noqa: E402

FIG = os.path.join(HERE, '..', '..', 'figures', 'cloudy')


def setup(model, rcb_layer, T0=None):
    """The cloudy bundle on the model's own P grid, started from T0 (default its Diamondback T)."""
    m = re.match(r't(\d+)g(\d+)f(\d+)', model)
    teff, grav, fsed = int(m[1]), int(m[2]), int(m[3])
    P, T_db = cd.load_pt(f'{model}_m0.0_co1.0')
    if T0 is not None:
        T_db = np.asarray(T0, dtype=float)
    fast_virga.install()
    bundle = make_bundle(teff, grav, P, T_db.copy(), rcb_layer)
    bundle.virga(condensates=cd.CONDENSATES, directory=cd.VIRGA_DIR, fsed=fsed, mh=1, verbose=False)
    return bundle, P, T_db


def run_picaso(bundle):
    t0 = time.perf_counter()
    out = bundle.climate(opacity_ck, save_all_profiles=True, verbose=True)
    wall = time.perf_counter() - t0
    cvz = np.asarray(out['cvz_locs']).ravel().astype(int)
    return dict(T=np.asarray(out['temperature'], float), wall=wall, converged=int(out['converged']),
                rcb_layer=int(cvz[1]), cvz=cvz,
                all_T=np.asarray(out.get('all_profiles', []), float))


def run_new(bundle, T0, rcb_layer):
    from picaso.rcb_nlp import VirgaClouds, solve_rce
    clouds = VirgaClouds(bundle, AdiabatBundle)
    out = solve_rce(bundle, opacity_ck, T0, rcb_layer, cd.adiabat, verbose=True, clouds=clouds)
    return dict(T=out['temperature'], wall=out['wall'], converged=int(out['converged']),
                rcb_layer=int(out['rcb_layer'] if out['f'] == 0 else out['rcb_layer'] + 1),
                P_rcb=out['P_rcb'], jacobians=out['jacobians'], cloud_updates=out['cloud_updates'])


def evaluate(bundle, T, P, nstr=None):
    """
    Our residual with the cloud and chemistry recomputed at T (no lag, no averaging). The cloud's
    Kzz uses the convective zones nstr (PICASO's layout) if given, else one zone from the deepest
    convective block; its fluxes are the cloudy atmosphere's, as in PICASO, with that loop converged
    ('loop': its remaining error). With a star: the clear-sky fluxes, as solve_rce then uses.
    """
    from picaso.rcb_nlp import VirgaClouds, FluxResidual
    cl = VirgaClouds(bundle, AdiabatBundle)
    d = np.diff(np.log(T)) / np.diff(np.log(P)) - cd.adiabat.layer(T, P)[0]
    blocks = cd.convective_blocks(d, 1e-3)
    cl.rcb_layer = (tuple(int(k) for k in nstr) if nstr is not None
                    else blocks[-1][0] if blocks else len(T) - 2)
    if not FluxResidual.from_bundle(bundle, opacity_ck, temperature=T).compute_reflected:
        from picaso.rce_free_zones import CloudyModel
        z = cl.rcb_layer if isinstance(cl.rcb_layer, tuple) else (0, cl.rcb_layer, len(T) - 2, 0, 0, 0)
        M = CloudyModel(bundle, opacity_ck, T, VirgaClouds(bundle, AdiabatBundle), cd.adiabat)
        e = M.errors(T, z)
        return dict(r=e['r'], d=d, blocks=blocks, opd=np.asarray(M.at['cld']['opd_per_layer']).mean(axis=1), kz=M.at['kz'],
                    loop=e['loop'], flux_error=e['flux'], unstable=e['unstable'], convective=e['convective'])
    clear, cld0 = cl.update(bundle, opacity_ck, T)
    fr = cl.attach(clear, cld0)
    if clear.compute_reflected:                   # a star: the starlight in the cloudy atmosphere at T
        fr._vis = cl.visible(bundle, opacity_ck, T, cld0)
    r = fr(T)
    cld = cl.last[3]
    return dict(r=r, d=d, blocks=blocks, opd=np.asarray(cld['opd_per_layer']).mean(axis=1), kz=cl.last[1])


def compare(paths):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a, b = (np.load(p, allow_pickle=True) for p in paths)
    model = str(a['model'])
    P, Pl = a['P'], np.sqrt(a['P'][1:] * a['P'][:-1])
    print(f'{model}')
    for d, name in ((a, 'PICASO climate()'), (b, 'new solver')):
        n1 = int(d['rcb_layer'])
        rad = np.abs(d['r'][:n1 + 1]).max()
        print(f"  {name:17s}: converged {int(d['converged'])}, {float(d['wall']):6.1f} s, RCB layer {n1} "
              f"(P {P[n1]:.3g} bar); our residual at its T, cloud recomputed: max|r| radiative {rad:.1e}; "
              f"convective blocks (nabla >= nabla_ad - 1e-3) {[tuple(map(int, x)) for x in d['blocks']]}; "
              f"column opd {d['opd'].sum():.2f}")
    dT = (b['T'] - a['T']) / a['T']
    print(f"  new - PICASO: max |dT/T| {np.abs(dT).max():.3f} (level {np.abs(dT).argmax()}), median {np.median(np.abs(dT)):.4f}")
    dD = (a['T'] - a['T_db']) / a['T_db']
    print(f"  PICASO - Diamondback: max |dT/T| {np.abs(dD).max():.3f}; new - Diamondback: "
          f"{np.abs((b['T'] - a['T_db']) / a['T_db']).max():.3f}; Diamondback RCB layer {int(a['db_rcb'])}")

    INK, PIC, DB = '#1f2937', '#2563eb', '#c2410c'
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.2), layout='constrained')
    ax = axs[0]
    ax.semilogy(a['T_db'], P, color=DB, ls='--', lw=1.5, label='Diamondback (start)')
    ax.semilogy(a['T'], P, color=PIC, lw=2.2, label=f"PICASO climate(), {float(a['wall']):.0f} s")
    ax.semilogy(b['T'], P, color=INK, lw=1.2, label=f"new solver, {float(b['wall']):.0f} s")
    for d, c in ((a, PIC), (b, INK)):
        ax.axhline(P[int(d['rcb_layer'])], color=c, lw=0.8)
    ax.set_ylim(P[-1], P[0]); ax.set_xlabel('T (K)'); ax.set_ylabel('P (bar)')
    ax.set_title(model, loc='left', fontsize=10); ax.legend(fontsize=7, frameon=False, loc='upper right')
    ax = axs[1]
    ax.semilogy(100 * (b['T'] - a['T']) / a['T'], P, color=INK, lw=1.2)
    ax.axvline(0, color='0.7', lw=0.8); ax.set_ylim(P[-1], P[0])
    ax.set_xlabel('new - PICASO (% of T)')
    ax = axs[2]
    for d, c, lab in ((a, PIC, 'PICASO'), (b, INK, 'new')):
        n1 = int(d['rcb_layer'])
        ax.loglog(np.maximum(np.abs(d['r'][:n1 + 1]), 1e-12), P[:n1 + 1], color=c, lw=1.2, label=lab)
    ax.set_ylim(P[-1], P[0])
    ax.set_xlabel('|flux residual| / $\\sigma T_{eff}^4$, radiative zone\n(Kzz from clear-sky fluxes, cloud recomputed at T)')
    ax.legend(fontsize=7, frameon=False)
    ax = axs[3]
    for d, c, lab in ((a, PIC, 'PICASO'), (b, INK, 'new')):
        ax.loglog(np.maximum(d['opd'], 1e-5), Pl, color=c, lw=1.2, label=lab)
    ax.set_ylim(P[-1], P[0]); ax.set_xlim(1e-4, None)
    ax.set_xlabel('cloud opd per layer (mean over $\\lambda$)'); ax.legend(fontsize=7, frameon=False)
    out = os.path.join(FIG, f'{model}_picaso_vs_new.png')
    fig.savefig(out, dpi=150)
    print('wrote', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='t1200g100f4')
    ap.add_argument('--solver', choices=['picaso', 'new'])
    ap.add_argument('--out')
    ap.add_argument('--compare', nargs=2)
    args = ap.parse_args()
    if args.compare:
        return compare(args.compare)
    stem = f'{args.model}_m0.0_co1.0'
    db_rcb = cd.egp_rcb_layer(cd.egp_zones(stem))
    bundle, P, T_db = setup(args.model, db_rcb)
    print(f'{args.model}: {args.solver}, warm start from Diamondback T and RCB layer {db_rcb}', flush=True)
    res = run_picaso(bundle) if args.solver == 'picaso' else run_new(bundle, T_db, db_rcb)
    print(f"{args.solver}: converged {res['converged']}, wall {res['wall']:.1f} s, RCB layer {res['rcb_layer']}", flush=True)
    ev = evaluate(bundle, res['T'], P)
    np.savez(args.out, model=args.model, solver=args.solver, P=P, T_db=T_db, db_rcb=db_rcb,
             **{k: v for k, v in res.items()}, **ev)


if __name__ == '__main__':
    main()
