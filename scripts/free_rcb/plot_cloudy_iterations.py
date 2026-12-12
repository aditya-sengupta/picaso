"""
Iterations of the new RCE solver with self-consistent virga clouds (cloudy_diamondback.py) on the
Diamondback models whose converged structure has one convective zone.

One row per model:
  1. T(P) at every accepted Newton iterate, light to dark; the start, the converged profile and
     the Diamondback solution; the converged and Diamondback RCB pressures.
  2. cloud optical depth per layer (mean over wavelength) at the same iterates.
  3. max|G| against wall time, with the cloud's response in the Jacobian (analytic forward
     sensitivities of virga) and, if figures/cloudy/frozen_cloud_jacobian/ has the same model,
     with the cloud held fixed in the Jacobian.
  4. RCB pressure against wall time, the same two runs (the bracketing search moves it; Newton
     solves at fixed RCB).

usage: python plot_cloudy_iterations.py [npz ...]   (default: figures/cloudy/*_iterations.npz)
"""
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm, colors
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', '..', 'figures', 'cloudy')
DB_COLOR = '#c2410c'      # Diamondback reference (a single categorical accent)
INK = '#1f2937'
BASE = '0.6'              # the frozen-cloud-Jacobian baseline


def label(model):
    t, rest = model[1:].split('g')
    g, f = rest.split('f')
    return f'Teff {t} K, g {g} m/s$^2$, fsed {f}'


def main(paths):
    data = [np.load(p, allow_pickle=True) for p in paths]
    fig, axs = plt.subplots(len(data), 4, figsize=(15, 3.6 * len(data)), squeeze=False,
                            gridspec_kw=dict(width_ratios=[1.3, 1.1, 1, 1]), layout='constrained')
    cmap = cm.Blues
    for row, d in zip(axs, data):
        P, Tit, n = d['P'], d['it_T'], len(d['it_T'])
        norm = colors.Normalize(vmin=-0.3 * n, vmax=n - 1)        # keep the first iterates visible
        Pl = np.sqrt(P[1:] * P[:-1])
        ax = row[0]
        ax.semilogy(d['T0'], P, color='0.55', lw=1.2, ls=':', label='start (Diamondback cloudless)')
        for i in range(n):
            ax.semilogy(Tit[i], P, color=cmap(norm(i)), lw=0.8, alpha=0.8)
        ax.semilogy(d['T'], P, color=INK, lw=2, label='converged, this solver')
        ax.semilogy(d['T_db'], P, color=DB_COLOR, lw=1.5, ls='--', label='Diamondback (EGP)')
        ax.axhline(float(d['P_rcb']), color=INK, lw=0.8)
        ax.axhline(float(d['P_db_rcb']), color=DB_COLOR, lw=0.8, ls='--')
        ax.set_ylim(P[-1], P[0])
        ax.set_xlabel('T (K)')
        ax.set_ylabel('P (bar)')
        ax.set_title(f"{label(str(d['model']))}", fontsize=10, loc='left')
        ax.legend(fontsize=7, loc='upper right', frameon=False)

        ax = row[1]
        for i in range(n):
            ax.loglog(np.maximum(d['it_opd'][i], 1e-6), Pl, color=cmap(norm(i)), lw=0.8, alpha=0.8)
        ax.loglog(np.maximum(d['opd'].mean(axis=1), 1e-6), Pl, color=INK, lw=2)
        ax.axhline(float(d['P_rcb']), color=INK, lw=0.8)
        ax.set_xlim(1e-4, None)
        ax.set_ylim(P[-1], P[0])
        ax.set_xlabel('cloud optical depth per layer (mean over $\\lambda$)')

        bpath = os.path.join(FIG, 'frozen_cloud_jacobian', f"{d['model']}_iterations.npz")
        base = np.load(bpath, allow_pickle=True) if os.path.exists(bpath) else None
        runs = [(d, INK, f"cloud in Jacobian: {n} iterates, {float(d['wall']):.0f} s")]
        if base is not None:
            runs.append((base, BASE, f"cloud fixed in Jacobian: {len(base['it_t'])} iterates, "
                                     f"{float(base['wall']):.0f} s"))
        ax = row[2]
        for r, c, lab in runs[::-1]:
            ax.semilogy(r['it_t'], r['it_G'], color=c, lw=1.2, marker='o', ms=2, label=lab)
        ax.axhline(1e-7, color='0.6', lw=0.8, ls=':')
        ax.text(0, 1.3e-7, 'final tolerance', fontsize=7, color='0.4')
        ax.set_xlabel('wall time (s)')
        ax.set_ylabel('max|G| at accepted iterates')
        ax.legend(fontsize=7, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0))

        ax = row[3]
        for r, c, lab in runs[::-1]:
            ax.semilogy(r['it_t'], np.exp(r['it_s']), color=c, lw=1.2, drawstyle='steps-post')
        ax.axhline(float(d['P_db_rcb']), color=DB_COLOR, lw=0.8, ls='--', label='Diamondback RCB')
        ax.invert_yaxis()
        ax.set_xlabel('wall time (s)')
        ax.set_ylabel('RCB pressure (bar)')
        ax.legend(fontsize=7, frameon=False)
    sm = cm.ScalarMappable(norm=colors.Normalize(1, max(len(d['it_T']) for d in data)), cmap=cmap)
    fig.colorbar(sm, ax=axs[-1, :2], location='bottom', shrink=0.6, aspect=40,
                 label='accepted Newton iterate (cloud in Jacobian; light = first, dark = last)')
    for ext in ('png', 'pdf'):
        out = os.path.join(FIG, f'cloudy_iterations.{ext}')
        fig.savefig(out, dpi=150)
    print('wrote', os.path.join(FIG, 'cloudy_iterations.png'))


if __name__ == '__main__':
    order = ['t1000g100f3', 't1200g316f3', 't1400g3160f1']
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(FIG, '*_iterations.npz')),
                                   key=lambda p: next((i for i, m in enumerate(order) if m in p), 99))
    main(paths)
