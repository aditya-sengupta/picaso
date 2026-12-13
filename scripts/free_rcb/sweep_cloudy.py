"""
The (Teff, g) sweep of the new solver (two-zone bracket, self-consistent virga clouds, started
from our cloudless solution): every model's temperature structure and cloud optical depth on
shared axes, one column per gravity, colored by Teff.

    xargs -P 4 -n 1 run.sh < models.txt        # each model: benchmark_cloudy.py --solver two --start-level 40
    python sweep_cloudy.py                      # figure + summary table

Reads figures/cloudy/benchmark/t<teff>g<g>f<fsed>_two_cl.npz; writes figures/cloudy/sweep/.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'benchmark')
OUT = os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'sweep')
TEFFS = list(range(900, 2401, 100))
GRAVS = [31, 100, 316, 1000, 3160]
# one-hue blue ramp (ordinal: the lightest step still clears 2:1 on white)
RAMP = ['#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd', '#1b64be', '#1757ac',
        '#0f4a96', '#0e3d7e']
TEXT, MUTED = '#191919', '#666666'


def conv_mask(nstr, nlayer):
    """Convective layers from PICASO-layout nstr (one or two zones)."""
    c = np.zeros(nlayer, bool)
    nstr = [int(k) for k in nstr]
    if nstr[3] != 0:
        c[nstr[1]:nstr[3]] = True
        c[nstr[4]:nstr[5] + 1] = True
    else:
        c[nstr[1]:nstr[2] + 1] = True
    return c


def load(fsed):
    runs = {}
    for t in TEFFS:
        for g in GRAVS:
            path = os.path.join(BENCH, f't{t}g{g}f{fsed}_two_cl.npz')
            if os.path.exists(path):
                runs[t, g] = dict(np.load(path, allow_pickle=True))
    return runs


def table(runs, fsed):
    lines = [f'| Teff \\ g | ' + ' | '.join(str(g) for g in GRAVS) + ' |',
             '|---|' + '---|' * len(GRAVS)]
    for t in TEFFS:
        cells = []
        for g in GRAVS:
            z = runs.get((t, g))
            if z is None:
                cells.append('missing')
                continue
            c = conv_mask(z['nstr'], len(z['P']) - 1)
            nz = 2 if int(z['nstr'][3]) else 1
            r = z['r'][1:]
            ok = int(z['converged']) and r[c].max() <= 1e-6 and z['d'][~c].max() <= 1e-6
            cells.append(f"{float(z['wall']):.0f} s, {nz}z{'' if ok else ' (!)'}")
        lines.append(f'| {t} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def plot(runs, fsed, path):
    cmap = LinearSegmentedColormap.from_list('teff', RAMP)
    norm = BoundaryNorm(np.arange(TEFFS[0] - 50, TEFFS[-1] + 51, 100), cmap.N)
    fig, axes = plt.subplots(2, len(GRAVS), figsize=(3.3 * len(GRAVS) + 1.2, 9.2), sharey=True,
                             gridspec_kw=dict(hspace=0.22, wspace=0.08))
    for j, g in enumerate(GRAVS):
        axT, axO = axes[0, j], axes[1, j]
        bad = []
        for t in TEFFS:
            z = runs.get((t, g))
            if z is None:
                bad.append(f'{t} missing')
                continue
            P, T = z['P'], z['T']
            col = cmap(norm(t))
            ok = bool(int(z['converged']))
            if not ok:
                bad.append(f'{t} not converged')
            ls = '-' if ok else '--'
            axT.plot(T, P, color=col, lw=0.9, ls=ls)
            c = conv_mask(z['nstr'], len(P) - 1)
            for k in np.flatnonzero(c):                       # convective layers drawn thick
                axT.plot(T[k:k + 2], P[k:k + 2], color=col, lw=2.6, solid_capstyle='butt')
            Pl = np.sqrt(P[1:] * P[:-1])
            axO.plot(np.maximum(z['opd'], 1e-4), Pl, color=col, lw=1.0, ls=ls)
        axT.set_title(f'g = {g} m/s$^2$', fontsize=10, color=TEXT)
        axT.set_xlabel('T (K)', color=TEXT)
        axO.set_xlabel('cloud opd per layer\n(mean over wavelength)', color=TEXT)
        axO.set_xscale('log')
        axO.set_xlim(1e-4, 1e3)
        if bad:
            axT.text(0.97, 0.03, '\n'.join(bad), transform=axT.transAxes, ha='right', va='bottom',
                     fontsize=7, color=MUTED)
        for ax in (axT, axO):
            ax.set_yscale('log')
            ax.grid(color='#e6e6e6', lw=0.6)
            ax.tick_params(colors=MUTED, labelsize=8)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            for sp in ('left', 'bottom'):
                ax.spines[sp].set_color('#bbbbbb')
    Ts = [z['T'] for z in runs.values()]
    if Ts:
        for ax in axes[0]:
            ax.set_xlim(0.95 * min(T.min() for T in Ts), 1.02 * max(T.max() for T in Ts))
    axes[0, 0].set_ylim(300, 1e-4)
    axes[0, 0].set_ylabel('P (bar)', color=TEXT)
    axes[1, 0].set_ylabel('P (bar)', color=TEXT)
    axes[0, 0].legend(handles=[Line2D([], [], color=MUTED, lw=0.9, label='radiative'),
                               Line2D([], [], color=MUTED, lw=2.6, label='convective')],
                      loc='upper right', fontsize=7.5, frameon=False)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, ticks=TEFFS[::2], fraction=0.015, pad=0.015)
    cb.set_label('Teff (K)', color=TEXT)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    fig.suptitle(f'New solver across (Teff, g), fsed = {fsed}: self-consistent virga clouds, two-zone '
                 f'RCB bracket, started from our cloudless solutions', fontsize=11, color=TEXT, x=0.47)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print('wrote', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fsed', type=int, default=2)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    runs = load(args.fsed)
    print(f'{len(runs)} of {len(TEFFS) * len(GRAVS)} models found')
    plot(runs, args.fsed, os.path.join(OUT, f'sweep_f{args.fsed}.png'))
    print(table(runs, args.fsed))


if __name__ == '__main__':
    main()
