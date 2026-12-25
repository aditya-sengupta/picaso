"""
Tables (and maps) of sweep_diamondback.py's results: where each solver is accurate, and which stops sooner.

    python summarize_sweep.py [--out sweep_diamondback] [--tag m0.0] [--fig figures/x.pdf]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--out', default='sweep_diamondback')
ap.add_argument('--tag', default='m0.0')
ap.add_argument('--fig')
a = ap.parse_args()
SOLVERS = ('new', 'picaso', 'picaso_db')
rows = []
for f in sorted(glob.glob(os.path.join(HERE, '..', '..', 'figures', 'cloudy', a.out, f't*_{a.tag}.npz'))):
    z = np.load(f)
    t, g = str(z['model'])[1:].split('g')
    g, c = g.split('f')
    d = dict(model=str(z['model']), teff=int(t), g=int(g), fsed=int(c), error='error' in z.files)
    for s in SOLVERS:
        d[f'{s}_ran'] = f'{s}_worst' in z.files
        for k in ('worst', 'flux_max', 'super_max', 'conv_down', 'wall', 'cpu', 'steps', 'converged', 'loop'):
            d[f'{s}_{k}'] = float(z[f'{s}_{k}']) if f'{s}_{k}' in z.files else np.nan
        n = z[f'{s}_nstr'] if f'{s}_nstr' in z.files else np.zeros(6)
        d[f'{s}_two'] = bool(n[3] and n[2] > n[1])
        d[f'{s}_ok'] = bool(d[f'{s}_worst'] <= 1)
    if 'new_T' in z.files:
        for s in ('picaso', 'picaso_db'):
            d[f'dT_{s}'] = np.abs(z[f'{s}_T'] / z['new_T'] - 1).max() if f'{s}_T' in z.files else np.nan
        d['dT_diamondback'] = np.abs(z['T_db'] / z['new_T'] - 1).max()
    rows.append(d)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(HERE, '..', '..', 'figures', 'cloudy', a.out, f'summary_{a.tag}.csv'), index=False)
print(f'{len(D)} models, {D.error.sum()} without a cloudless start')
for s in SOLVERS:
    w = D[D[f'{s}_ran']]
    print(f"{s:10s} ran {len(w):3d}  within limits {w[f'{s}_ok'].sum():3d}  reports convergence {int(w[f'{s}_converged'].sum()):3d} (of these outside the limits "
          f"{int(((w[f'{s}_converged'] == 1) & ~w[f'{s}_ok']).sum())})  median worst/limit {w[f'{s}_worst'].median():.2g}  median flux {w[f'{s}_flux_max'].median():.1e}  "
          f"median wall {w[f'{s}_wall'].median():.1f} s, steps {w[f'{s}_steps'].median():.0f}")
D['ratio'] = D.picaso_wall / D.new_wall
D['faster'] = D.ratio > 1
D['better'] = D.new_worst.fillna(np.inf) < D.picaso_worst.fillna(np.inf)
D['outcome'] = np.select([D.new_ok & D.picaso_ok, D.new_ok, D.picaso_ok], ['both', 'new only', 'PICASO only'], 'neither')
print('\noutcome, same start:', D.outcome.value_counts().to_dict(), '| smaller worst error: new in', int(D.better.sum()))
print('PICASO within limits from either start:', int((D.picaso_ok | D.picaso_db_ok).sum()), '; from either, and new not:', int(((D.picaso_ok | D.picaso_db_ok) & ~D.new_ok).sum()))
print(f'new faster in {int(D.faster.sum())} of {int(D.ratio.notna().sum())}; median PICASO/new time {D.ratio.median():.2f}; total time new {D.new_wall.sum():.0f} s, PICASO {D.picaso_wall.sum():.0f} s')
for o, q in D.groupby('outcome'):
    print(f'  {o:12s} n {len(q):3d}  new faster {q.faster.mean():4.0%}  median PICASO/new time {q.ratio.median():.2f}')
for k in ('teff', 'g', 'fsed'):
    q = D.groupby(k)
    print('\n' + pd.DataFrame(dict(n=q.size(), new_ok=q.new_ok.mean(), picaso_ok=q.picaso_ok.mean(), picaso_db_ok=q.picaso_db_ok.mean(), new_faster=q.faster.mean(),
                                   ratio=q.ratio.median(), new_wall=q.new_wall.median(), picaso_wall=q.picaso_wall.median(), two_zones=q.new_two.mean())).round(2).to_string())
if a.fig:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from matplotlib.patches import Patch
    names = ['both', 'new only', 'PICASO only', 'neither']
    cols = ['#84b9f3', '#257de0', '#f47230', '#e1e0d9']
    T, G, C = (sorted(D[k].unique()) for k in ('teff', 'g', 'fsed'))
    fig, ax = plt.subplots(2, len(C), figsize=(2.6 * len(C) + 1.2, 6.2), layout='constrained', sharex=True, sharey=True, squeeze=False)
    div = LinearSegmentedColormap.from_list('d', ['#f47230', '#f0efec', '#257de0'])
    for j, c in enumerate(C):
        o, s = np.full((2, len(T), len(G)), np.nan)
        for _, r in D[D.fsed == c].iterrows():
            i, k = T.index(r.teff), G.index(r.g)
            o[i, k], s[i, k] = names.index(r.outcome), np.log2(r.ratio)
            if r.new_two:
                ax[0, j].plot(k, i, 'o', color='#191919', ms=2.5)
        ax[0, j].imshow(
            o, cmap=ListedColormap(cols), vmin=-.5, vmax=3.5, origin='lower', aspect='auto')
        im = ax[1, j].imshow(s, cmap=div, vmin=-3, vmax=3, origin='lower', aspect='auto')
        ax[0, j].set_title(f'$f_{{sed}}$ = {c}', fontsize=10)
        for x in ax[:, j]:
            x.set_xticks(range(len(G)), G, fontsize=8)
            x.set_yticks(range(0, len(T), 3), T[::3], fontsize=8)
            x.set_xticks(np.arange(-.5, len(G)), minor=True)
            x.set_yticks(np.arange(-.5, len(T)), minor=True)
            x.grid(which='minor', color='w', lw=1.5)
            x.tick_params(which='both', length=0)
            x.spines[:].set_visible(False)
        ax[1, j].set_xlabel('g (m/s²)')
    ax[0, 0].set_ylabel('Accuracy\nTeff (K)')
    ax[1, 0].set_ylabel('Speed\nTeff (K)')
    ax[0, -1].legend(handles=[Patch(color=c, label=n) for n, c in zip(['both within limits', 'new solver only', 'PICASO only', 'neither'], cols)] +
                     [plt.Line2D([], [], marker='o', color='#191919', ls='', ms=3, label='two zones (new)')], loc='center left', bbox_to_anchor=(1, .5), frameon=False, fontsize=8)
    cb = fig.colorbar(im, ax=ax[1, -1], ticks=[-3, -2, -1, 0, 1, 2, 3])
    cb.ax.set_yticklabels(['8× slower', '4×', '2×', 'equal', '2×', '4×', '8× faster'], fontsize=8)
    fig.savefig(a.fig)
    fig.savefig(a.fig.replace('.pdf', '.png'), dpi=130)
