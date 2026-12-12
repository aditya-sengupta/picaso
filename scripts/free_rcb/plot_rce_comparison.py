"""
Temperature structure of PICASO's converged runs vs the continuous RCB pressure solver
(rcb_nlp.solve_rce), with the convective zones and RCBs marked.

PICASO's profile is its stored run (data/unified_restart), which the benchmark reproduces to
<= 1.3e-5 in T. The new solver is run from the same initial guess (or loaded from --cache).

Usage: python plot_rce_comparison.py [--cache file.npz] [--out figures/rce_comparison.png]
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from reference_models import load_initial_guess, load_restart, make_bundle, opacity_ck, adiabat

MODELS = [(400, 1000), (700, 316), (1000, 1000), (1500, 100), (2000, 100)]
C_PICASO, C_NEW = '#257de0', '#f47230'          # categorical slots 1, 2
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def run_new(cache):
    if cache and os.path.exists(cache):
        d = np.load(cache)
        return {m: (d[f'T_{m[0]}_{m[1]}'], float(d[f'P_rcb_{m[0]}_{m[1]}']), int(d[f'layer_{m[0]}_{m[1]}']))
                for m in MODELS}
    from picaso.rcb_nlp import solve_rce, SHALLOW_START
    out, save = {}, {}
    for tint, grav in MODELS:
        P, Tg, n0 = load_initial_guess(tint, grav)
        r = solve_rce(make_bundle(tint, grav, P, Tg, n0), opacity_ck, Tg, SHALLOW_START, adiabat, nblocks=4,
                      verbose=False)
        out[(tint, grav)] = (r['temperature'], r['P_rcb'], r['rcb_layer'])
        save[f'T_{tint}_{grav}'], save[f'P_rcb_{tint}_{grav}'] = r['temperature'], r['P_rcb']
        save[f'layer_{tint}_{grav}'] = r['rcb_layer']
        print(f'{tint} {grav}: RCB layer {r["rcb_layer"]}, P {r["P_rcb"]:.4g} bar', flush=True)
    if cache:
        np.savez(cache, **save)
    return out


def picaso_zones(P, cvz):
    """Convective zones of a PICASO run as (P_top, P_bottom) from cvz_locs."""
    n = [int(v) for v in cvz]
    zones = []
    for top, bot in ((n[1], n[2]), (n[4], n[5])):
        if bot > top:
            zones.append((P[top], P[min(bot + 1, len(P) - 1)]))
    return zones


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=None)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), '..', '..', 'figures',
                                                  'rce_comparison.png'))
    args = ap.parse_args()
    new = run_new(args.cache)

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})
    fig, axes = plt.subplots(2, len(MODELS), figsize=(15, 7.2), sharey='col',
                             gridspec_kw=dict(height_ratios=[3, 1.2], hspace=0.08, wspace=0.28))
    for j, (tint, grav) in enumerate(MODELS):
        P, T_p, cvz, _ = load_restart(tint, grav)
        T_n, P_rcb_n, layer_n = new[(tint, grav)]
        ax, axr = axes[0, j], axes[1, j]

        # convective zones as strips at the panel's right edge: PICASO (outer), new (inner)
        for zones, x0, c in ((picaso_zones(P, cvz), 0.955, C_PICASO), ([(P_rcb_n, P[-1])], 0.91, C_NEW)):
            for top, bot in zones:
                ax.fill_between([x0, x0 + 0.035], top, bot, transform=ax.get_yaxis_transform(),
                                color=c, alpha=0.85, lw=0)
        ax.plot(T_p, P, color=C_PICASO, lw=2, label='PICASO (finite-difference Jacobian)')
        ax.plot(T_n, P, color=C_NEW, lw=2, ls=(0, (4, 2)), label='continuous RCB solver')
        n1 = int(cvz[1])
        ax.plot(T_p[n1], P[n1], 'o', ms=8, mfc=C_PICASO, mec='white', mew=2, zorder=5)
        ax.plot(np.interp(np.log(P_rcb_n), np.log(P), T_n), P_rcb_n, 'D', ms=7, mfc=C_NEW, mec='white',
                mew=2, zorder=6)
        ax.axhline(P[n1], color=C_PICASO, lw=0.8, alpha=0.5, zorder=1)
        ax.axhline(P_rcb_n, color=C_NEW, lw=0.8, alpha=0.5, ls='--', zorder=1)
        detached = int(cvz[4]) > 0 and int(cvz[5]) > int(cvz[4])
        title = f'Teff {tint} K, g {grav} m/s²'
        sub = f'RCB layer\nPICASO {n1}, new {layer_n}' + ('\nPICASO: detached\nconvective zone' if detached else '')
        ax.set_title(title, fontsize=10, color=INK, loc='left')
        ax.text(0.86, 0.72, sub, transform=ax.transAxes, fontsize=8.5, color=INK2, va='top', ha='right')
        ax.set_ylim(P[-1], P[0])
        ax.set_xlim(right=ax.get_xlim()[1] + 0.12 * np.ptp(ax.get_xlim()))  # room for the strips

        rel = T_n / T_p - 1
        axr.axvline(0, color=INK2, lw=0.8)
        axr.plot(100 * rel, P, color=INK, lw=1.5)
        axr.axhline(P[n1], color=C_PICASO, lw=0.8, alpha=0.5)
        axr.axhline(P_rcb_n, color=C_NEW, lw=0.8, alpha=0.5, ls='--')
        lim = max(0.05, 1.15 * np.max(np.abs(100 * rel)))
        axr.set_xlim(-lim, lim)
        axr.set_xlabel('T_new / T_PICASO − 1 (%)')
        ax.set_xlabel('temperature (K)')
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()
        for a in (ax, axr):
            a.set_yscale('log')
            a.grid(True, color=GRID, lw=0.6)
            a.set_axisbelow(True)
            for s in ('right',):
                a.spines[s].set_visible(False)
    axes[0, 0].set_ylabel('pressure (bar)')
    axes[1, 0].set_ylabel('pressure (bar)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles += [Line2D([], [], ls='', marker='o', ms=8, mfc=C_PICASO, mec='white', mew=2),
                Line2D([], [], ls='', marker='D', ms=7, mfc=C_NEW, mec='white', mew=2),
                Patch(color=C_PICASO, alpha=0.85), Patch(color=C_NEW, alpha=0.85)]
    labels += ['PICASO RCB', 'new solver RCB', 'PICASO convective zones (right strip)',
               'new solver convective zone (inner strip)']
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle('Cloud-free brown dwarfs: PICASO vs the continuous RCB pressure solver (same initial guess)',
                 fontsize=12, x=0.01, ha='left', y=1.02)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches='tight', facecolor='white')
    print('wrote', os.path.abspath(args.out))


if __name__ == '__main__':
    main()
