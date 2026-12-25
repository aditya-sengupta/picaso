"""
Figures of plans/nlp_rcb_summary.tex, from the saved sweep (sweep_diamondback.py, summarize_sweep.py) and compare_reference.py:

    python plot_summary_sweep.py        # -> figures/nlp_rcb_summary_{maps,errors}.{pdf,png}
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                         # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap    # noqa: E402
from matplotlib.lines import Line2D                                     # noqa: E402
from matplotlib.patches import Patch                                    # noqa: E402

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures')
INK, MUTED, NEW, PIC, DB = '#191919', '#666666', '#257de0', '#f47230', '#7a5bc7'
plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': '#b5b5b5', 'xtick.color': MUTED, 'ytick.color': MUTED, 'mathtext.fontset': 'dejavusans'})
D = pd.read_csv(os.path.join(FIG, 'cloudy', 'sweep_diamondback', 'summary_m0.0.csv'))
T, G, C = (sorted(D[k].unique()) for k in ('teff', 'g', 'fsed'))


def save(fig, name):
    for e in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG, f'nlp_rcb_summary_{name}.{e}'), dpi=200)


# which solver ends within the limits, and the ratio of run times
D['outcome'] = np.select([D.new_ok & D.picaso_ok, D.new_ok, D.picaso_ok], [0, 1, 2], 3)
D['log'] = np.log2(D.picaso_wall / D.new_wall)
cols = ['#a9cdf5', NEW, PIC, '#e1e0d9']
fig, ax = plt.subplots(2, 5, figsize=(6.7, 5.4), sharex=True, sharey=True)
fig.subplots_adjust(left=.095, right=.875, top=.885, bottom=.085, wspace=.07, hspace=.1)
div = LinearSegmentedColormap.from_list('d', [PIC, '#f0efec', NEW])
for j, c in enumerate(C):
    q = D[D.fsed == c]
    for i, (k, kw) in enumerate((('outcome', dict(cmap=ListedColormap(cols), vmin=-.5, vmax=3.5)), ('log', dict(cmap=div, vmin=-3, vmax=3)))):
        x = ax[i, j]
        im = x.imshow(q.pivot(index='teff', columns='g', values=k).values, origin='lower', aspect='auto', **kw)
        x.set_xticks(range(5), ['3.5', '4', '4.5', '5', '5.5'])
        x.set_yticks(range(0, 16, 3), T[::3])
        x.set_xticks(np.arange(-.5, 5), minor=True)
        x.set_yticks(np.arange(-.5, 16), minor=True)
        x.grid(which='minor', color='w', lw=1)
        x.tick_params(which='both', length=0)
        x.spines[:].set_visible(False)
    ax[0, j].set_title(rf'$f_{{\rm sed}}={c}$', fontsize=9)
fig.supxlabel(r'log $g$ (cgs)', fontsize=9, y=.005)
for i in (0, 1):
    ax[i, 0].set_ylabel(r'$T_{\rm eff}$ (K)')
fig.legend(handles=[Patch(color=c, label=n) for n, c in zip(['both', 'new solver only', 'PICASO only', 'neither'], cols)],
           title='In equilibrium:', loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(.485, 1.015), title_fontsize=8.5, columnspacing=1.4)
cb = fig.colorbar(im, cax=fig.add_axes([.895, .085, .018, .38]), ticks=range(-3, 4))
cb.ax.set_yticklabels(['1/8', '1/4', '1/2', '1', '2', '4', '8'])
cb.set_label('PICASO time / new time')
cb.outline.set_visible(False)
save(fig, 'maps')

# how far outside the limits: all models, and one model against time
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'grid.color': '#e6e5e0', 'grid.linewidth': .6})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.7, 2.9), layout='constrained')
for s, n, col in (('new', 'new solver', NEW), ('picaso', 'PICASO', PIC), ('picaso_db', "PICASO from\nDiamondback", DB)):
    a.semilogx(np.maximum(np.sort(D[f'{s}_worst']), 1e-9), np.arange(1, 401) / 4, color=col, lw=2, label=n)
a.axvline(1, color=MUTED, lw=1, ls='--')
a.set(xlim=(1e-5, 1e4), ylim=(0, 100), xlabel='largest error / its limit', ylabel='models with a smaller error (%)', title='(a) All 400 cloudy models')
S = np.load(os.path.join(FIG, 'cloudy', 'iterations', 'reference_fix', 't1700g100f8_compare.npz'))
for s, n, col in (('new', 'new solver', NEW), ('picaso', 'PICASO', PIC), ('tight', 'PICASO, 10 times\ntighter tolerances', '#00967a')):
    b.semilogy(S[f'{s}_t'], np.max(S[f'{s}_score'][:, :3] / [1e-3, 1e-2, 5e-3], axis=1), color=col, lw=1.8, marker='o', ms=3, label=n)
b.axhline(1, color=MUTED, lw=1, ls='--')
b.set(xlabel='wall time (s)', ylabel='largest error / its limit', title=r'(b) $T_{\rm eff}=1700$ K, $g=100$ m s$^{-2}$, $f_{\rm sed}=8$', ylim=(1e-3, 200))
for x in (a, b):
    x.grid(True)
    x.title.set_fontsize(9)
a.legend(frameon=False, fontsize=7.5, loc='upper left')
b.legend(frameon=False, fontsize=7.5, loc='lower right')
save(fig, 'errors')
