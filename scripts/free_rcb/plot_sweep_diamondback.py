"""
The sweep's temperature profiles against Sonora Diamondback's published ones (sweep_diamondback.py's results).

    python plot_sweep_diamondback.py        # -> figures/cloudy/sweep_diamondback/{profiles,difference}_vs_diamondback.{pdf,png}, all_profiles_vs_diamondback.pdf
"""
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                 # noqa: E402
import numpy as np                                              # noqa: E402
import pandas as pd                                             # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages            # noqa: E402
from matplotlib.colors import LinearSegmentedColormap           # noqa: E402
from matplotlib.lines import Line2D                             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cloudy_diamondback as cd                                 # noqa: E402

D = os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'sweep_diamondback')
INK, MUTED, NEW, OUTSIDE, PIC = '#191919', '#666666', '#257de0', '#a9cdf5', '#f47230'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#b5b5b5', 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
M, rows = {}, []
for f in sorted(glob.glob(os.path.join(D, 't*_m0.0.npz'))):
    z = dict(np.load(f))
    name = str(z['model'])
    t, r = name[1:].split('g')
    g, c = map(int, r.split('f'))
    M[int(t), g, c] = z
    Pn, Tn = cd.load_pt(f't{t}g{g}nc_m0.0_co1.0')               # Diamondback's cloudless profile, where the grids overlap
    k = (z['P'] >= Pn[0]) & (z['P'] <= Pn[-1])
    d = dict(model=name, teff=int(t), g=g, fsed=c, clear=np.abs(z['T0'][k] / np.exp(np.interp(np.log(z['P'][k]), np.log(Pn), np.log(Tn))) - 1).max())
    for s in ('new', 'picaso'):
        e = z[f'{s}_T'] / z['T_db'] - 1
        d |= {f'{s}_max': np.abs(e).max(), f'{s}_med': np.median(np.abs(e)), f'{s}_signed': np.median(e), f'{s}_ok': bool(z[f'{s}_worst'] <= 1),
              f'{s}_pmax': z['P'][np.abs(e).argmax()]}
    rows.append(d)
R = pd.DataFrame(rows)
R.to_csv(os.path.join(D, 'difference_vs_diamondback.csv'), index=False)
T, G, C = (sorted(R[k].unique()) for k in ('teff', 'g', 'fsed'))


def save(fig, name):
    for e in ('pdf', 'png'):
        fig.savefig(os.path.join(D, f'{name}.{e}'), dpi=130)
    plt.close(fig)


def profiles(solver, name, show, colors):
    """One panel per g and fsed, with every Teff in show"""
    fig, ax = plt.subplots(len(G), len(C), figsize=(13, 14), sharex=True, sharey=True)
    fig.subplots_adjust(left=.06, right=.985, top=.915, bottom=.045, wspace=.06, hspace=.08)
    for i, g in enumerate(G):
        for j, c in enumerate(C):
            x = ax[i, j]
            for t in show:
                z = M[t, g, c]
                x.plot(z[f'{solver}_T'], z['P'], color=colors[0 if z[f'{solver}_worst'] <= 1 else 1], lw=2)
                x.plot(z['T_db'], z['P'], color=INK, lw=.9, ls=(0, (4, 2)))
            x.set(yscale='log', xlim=(0, 4900), xticks=range(0, 4001, 1000))
            x.text(.97, .95, f'g = {g}, $f_{{sed}}$ = {c}', transform=x.transAxes, ha='right', va='top', fontsize=9, color=INK)
    ax[0, 0].set_ylim(1e3, 1e-4)
    fig.supxlabel('temperature (K)', fontsize=11, y=.012)
    fig.supylabel('pressure (bar)', fontsize=11, x=.008)
    fig.text(.06, .972, f'{name[0].upper() + name[1:]} against Sonora Diamondback, [M/H] = 0', fontsize=15, weight='bold', color=INK)
    fig.text(.06, .953, f"Each panel, coolest to hottest: Teff = {', '.join(map(str, show))} K; g in m/s²", fontsize=10, color=MUTED)
    fig.legend(handles=[Line2D([], [], color=colors[0], lw=2, label=f'{name}, within limits'), Line2D([], [], color=colors[1], lw=2, label=f'{name}, outside limits'),
                        Line2D([], [], color=INK, lw=.9, ls=(0, (4, 2)), label='Sonora Diamondback')], loc='upper left', bbox_to_anchor=(.055, .95), ncol=3, frameon=False, fontsize=10)
    return fig


SOLVERS = (('new', 'new solver', (NEW, OUTSIDE)), ('picaso', 'PICASO', (PIC, '#fac9ac')))
save(profiles(*SOLVERS[0][:2], T[::3], SOLVERS[0][2]), 'profiles_vs_diamondback')
with PdfPages(os.path.join(D, 'all_profiles_vs_diamondback.pdf')) as pdf:       # all 400, for both solvers
    for s, n, col in SOLVERS:
        for k in range(3):
            fig = profiles(s, n, T[k::3], col)
            pdf.savefig(fig)
            plt.close(fig)

# largest difference, model by model
seq = LinearSegmentedColormap.from_list('s', ['#eef5fd', '#a9cdf5', '#257de0', '#0b2f5c'])
fig, ax = plt.subplots(2, len(C), figsize=(14.2, 6.4), layout='constrained', sharex=True, sharey=True)
for i, (s, n) in enumerate((('new', 'New solver'), ('picaso', 'PICASO'))):
    for j, c in enumerate(C):
        x, q = ax[i, j], R[R.fsed == c]
        im = x.imshow(100 * q.pivot(index='teff', columns='g', values=f'{s}_max').values, cmap=seq, vmin=0, vmax=25, origin='lower', aspect='auto')
        for _, r in q[~q[f'{s}_ok']].iterrows():
            x.plot(G.index(r.g), T.index(r.teff), 'x', color='w', ms=4.5, mew=2.2)
            x.plot(G.index(r.g), T.index(r.teff), 'x', color=INK, ms=4, mew=.9)
        x.set_xticks(range(len(G)), G)
        x.set_yticks(range(0, len(T), 3), T[::3])
        x.set_xticks(np.arange(-.5, len(G)), minor=True)
        x.set_yticks(np.arange(-.5, len(T)), minor=True)
        x.grid(which='minor', color='w', lw=1.5)
        x.tick_params(which='both', length=0)
        x.spines[:].set_visible(False)
        if i == 0:
            x.set_title(f'$f_{{sed}}$ = {c}', fontsize=10)
        else:
            x.set_xlabel('g (m/s²)')
    ax[i, 0].set_ylabel(f'{n}\nTeff (K)')
fig.colorbar(im, ax=ax, extend='max', label='largest |T / T(Diamondback) − 1| at any level (%)', shrink=.8)
fig.legend(handles=[Line2D([], [], marker='x', ls='', color=INK, label='outside the accuracy limits')], loc='outside upper right', frameon=False)
save(fig, 'difference_vs_diamondback')

for s in ('new', 'picaso'):
    for n, q in (('all', R), ('within limits', R[R[f'{s}_ok']]), ('outside', R[~R[f'{s}_ok']])):
        print(f"{s:7s} {n:14s} n {len(q):3d}: largest dT median {100 * q[f'{s}_max'].median():.1f}% (90%: {100 * q[f'{s}_max'].quantile(.9):.1f}%), "
              f"median level {100 * q[f'{s}_med'].median():.1f}%, signed {100 * q[f'{s}_signed'].median():+.1f}%, within 5% everywhere {(q[f'{s}_max'] < .05).sum()}, pressure of largest {q[f'{s}_pmax'].median():.2g} bar")
print(f"cloudless baseline: median {100 * R.drop_duplicates(['teff', 'g']).clear.median():.1f}%, 90% {100 * R.drop_duplicates(['teff', 'g']).clear.quantile(.9):.1f}%")
b = R[R.new_ok & R.picaso_ok]
print('both within limits:', len(b), 'new', b.new_max.median(), 'picaso', b.picaso_max.median())
o = R[R.new_ok]
for k in ('teff', 'fsed', 'g'):
    print((100 * o.groupby(k)[['new_max', 'picaso_max', 'new_signed', 'clear']].median()).round(1).assign(n=o.groupby(k).size()).T.to_string())
print(o.sort_values('new_max').iloc[[0, 1, -4, -3, -2, -1]][['model', 'new_max', 'new_pmax', 'clear']].to_string())
print('new closer to DB than PICASO, new within limits:', (o.new_max < o.picaso_max).sum(), 'of', len(o))
