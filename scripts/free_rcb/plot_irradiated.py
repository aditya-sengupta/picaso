"""
Irradiated self-consistent cloudy models against cloud-free ones, all from the new solver
(irradiated_cloudy.py), at one irradiation level, swept in T_int.

    python plot_irradiated.py --grav 316 --semi-major 0.04 --fsed 2 --tints 200 600 1000 1400 1800

(a) T-P: cloudy solid, cloud-free dashed, one color per T_int (light to dark, cool to hot);
    convective layers drawn thick; dashed gray: condensation curves.
(b) the cloud's optical depth per layer (mean over wavelength).
(c) T(cloudy) - T(cloud-free).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'irradiated')
# ordinal blue ramp, steps 250, 400, 500, 600, 700 (the dataviz reference palette)
RAMP = ['#84b9f3', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
INK, MUTED = '#1f2937', '#9ca3af'


def conv_mask(nstr, nlayer):
    c = np.zeros(nlayer, bool)
    n = [int(k) for k in nstr]
    if n[3] != 0:
        c[n[1]:n[3]] = True
        c[n[4]:n[5] + 1] = True
    else:
        c[n[1]:n[2] + 1] = True
    return c


def draw(ax, T, P, conv, color, ls, lw):
    ax.plot(T, P, color=color, ls=ls, lw=lw, solid_capstyle='round')
    seg = np.zeros(len(P), bool)
    seg[:-1] |= conv
    seg[1:] |= conv
    Tc = np.where(seg, T, np.nan)
    ax.plot(Tc, P, color=color, ls=ls, lw=lw * 2.4, solid_capstyle='round')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grav', type=int, default=316)
    ap.add_argument('--semi-major', type=float, default=0.04)
    ap.add_argument('--fsed', type=float, default=2)
    ap.add_argument('--tints', type=int, nargs='+', default=[200, 600, 1000, 1400, 1800])
    args = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = RAMP if len(args.tints) == len(RAMP) else plt.cm.Blues(np.linspace(0.45, 0.95, len(args.tints)))
    fig, axs = plt.subplots(1, 3, figsize=(13, 6.2), layout='constrained', sharey=True,
                            gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    rows = []
    pmin, pmax = np.inf, 0.0
    for t, c in zip(args.tints, colors):
        s = f'tint{t}_g{args.grav}_a{args.semi_major:.2f}'
        pc, pn = os.path.join(OUT, f'{s}_f{args.fsed:g}_two.npz'), os.path.join(OUT, f'{s}_cloudless.npz')
        if not (os.path.exists(pc) and os.path.exists(pn)):
            print(f'T_int {t}: missing {pc if not os.path.exists(pc) else pn}')
            continue
        zc, zn = np.load(pc, allow_pickle=True), np.load(pn, allow_pickle=True)
        P = zc['P']
        pmin, pmax = min(pmin, P[0]), max(pmax, P[-1])
        nl = len(P) - 1
        draw(axs[0], zn['T'], P, conv_mask(zn['nstr'], nl), c, (0, (4, 2.5)), 1.0)
        draw(axs[0], zc['T'], P, conv_mask(zc['nstr'], nl), c, '-', 1.3)
        Pl = np.sqrt(P[1:] * P[:-1])
        axs[1].plot(np.maximum(zc['opd'], 1e-6), Pl, color=c, lw=1.4)
        axs[2].plot(zc['T'] - zn['T'], P, color=c, lw=1.4)
        # direct label at the bottom of the T-P panel
        axs[0].annotate(f'{t} K', (zc['T'][-1], P[-1]), xytext=(4, 6), textcoords='offset points',
                        fontsize=8, color=INK, ha='left', va='bottom')
        rows.append((c, t, int(zc['converged']), int(zn['converged']), tuple(int(k) for k in zc['nstr']),
                     tuple(int(k) for k in zn['nstr']), float(np.max(zc['T'] - zn['T'])),
                     float(np.max(zc['opd']) and np.sum(zc['opd']))))
    if not rows:
        raise SystemExit('nothing to plot')
    # condensation curves (virga), for reference
    try:
        from virga.justdoit import condensation_t
        Pc = np.logspace(np.log10(pmin), np.log10(pmax), 200)
        for gas, lab_p in (('MgSiO3', 3e-3), ('Fe', 3e-4)):
            Tc = condensation_t(gas, 1, 2.3, pressure=Pc)[1]
            axs[0].plot(Tc, Pc, color=MUTED, ls=(0, (1.5, 2)), lw=1.0)
            k = np.argmin(abs(Pc - lab_p))
            axs[0].text(Tc[k], Pc[k], f' {gas}', color='#6b7280', fontsize=7.5, va='center')
    except Exception as e:                       # condensation curves are decoration
        print('no condensation curves:', e)
    ax = axs[0]
    ax.set_yscale('log')
    ax.set_ylim(pmax, pmin)
    ax.set_xlabel('T (K)')
    ax.set_ylabel('P (bar)')
    ax.set_title('(a) temperature', loc='left', fontsize=10)
    ax.set_xlim(left=600)
    axs[1].set_xscale('log')
    axs[1].set_xlim(1e-4, None)
    axs[1].set_xlabel('cloud optical depth per layer (mean over wavelength)')
    axs[1].set_title('(b) cloud', loc='left', fontsize=10)
    axs[2].axvline(0, color=MUTED, lw=0.8)
    axs[2].set_xlabel('T(cloudy) - T(cloud-free) (K)')
    axs[2].set_title('(c) cloud warming', loc='left', fontsize=10)
    for a in axs:
        a.grid(True, which='major', color='#e5e7eb', lw=0.6)
        a.set_axisbelow(True)
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
    handles = [Line2D([], [], color=r[0], lw=2, label=f'T_int {r[1]} K') for r in rows]
    handles += [Line2D([], [], color=INK, lw=1.3, label=f'cloudy (f_sed {args.fsed:g})'),
                Line2D([], [], color=INK, lw=1.0, ls=(0, (4, 2.5)), label='cloud-free'),
                Line2D([], [], color=INK, lw=3.1, label='convective'),
                Line2D([], [], color=MUTED, lw=1.0, ls=(0, (1.5, 2)), label='condensation curve')]
    axs[0].legend(handles=handles, fontsize=7.5, frameon=False, loc='upper right')
    fig.suptitle(f'Irradiated, self-consistent virga clouds vs cloud-free (new solver): g = {args.grav} m/s$^2$, '
                 f'Sun-like star at {args.semi_major:g} AU', fontsize=11)
    out = os.path.join(OUT, f'tint_sweep_g{args.grav}_a{args.semi_major:.2f}_f{args.fsed:g}.png')
    fig.savefig(out, dpi=150)
    print('wrote', out)
    for _, t, cc, cn, nc, nn, dT, opd in rows:
        print(f'T_int {t}: cloudy converged {cc} zones {nc}; cloud-free converged {cn} zones {nn}; '
              f'max warming {dT:.0f} K; column opd {opd:.2f}')


if __name__ == '__main__':
    main()
