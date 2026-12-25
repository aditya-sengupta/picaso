"""Figure for compare_reference.py: python plot_reference.py t1700g100f8 <reference.npz> <new.npz> <picaso.npz> <picaso_tight.npz> <out.pdf>"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                 # noqa: E402
import numpy as np                              # noqa: E402

model, out = sys.argv[1], sys.argv[6]
ref, new, pic, tight = (np.load(p) for p in sys.argv[2:6])
S = np.load(os.path.join(os.path.dirname(sys.argv[2]), f'{model}_compare.npz'))
P, INK, MUTED = ref['P'], '#0b0b0b', '#898781'
runs = [('new solver', new, 'new', '#257de0'), ('PICASO', pic, 'picaso', '#f47230'), ('PICASO, tolerances / 10', tight, 'tight', '#00b894')]
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'grid.color': '#e1e0d9', 'grid.linewidth': .6})
fig, (a, b, c) = plt.subplots(1, 3, figsize=(11, 4), layout='constrained')


def zones(n):
    return [(n[i], n[j]) for i, j in ((1, 2), (4, 5)) if n[j] > n[i]]


a.semilogy(ref['T'], P, color=INK, lw=2, label='reference (PICASO)')
start = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures', 'cloudy', 'benchmark', f"{model.split('f')[0]}_cloudless.npz"))['T']
a.semilogy(start, P, color=MUTED, lw=1.2, ls='--', label='cloudless start')
a.semilogy(new['T'], P, color=runs[0][3], lw=2, ls=(0, (4, 3)), label='new solver')
a.set(xlabel='temperature (K)', ylabel='pressure (bar)', title='Profile')
for k, (name, z, _, col) in enumerate(runs):
    b.semilogy(z['T'] - ref['T'], P, color=col, lw=2, label=name)
b.axvline(0, color=MUTED, lw=.8)
x = b.get_xlim()
for k, (n, col) in enumerate([(ref['nstr'], INK)] + [(z['nstr'], col) for _, z, _, col in runs]):
    for i, j in zones(n):
        b.plot([1.04 + .03 * k] * 2, [P[i], P[j]], color=col, lw=4, solid_capstyle='butt', transform=b.get_yaxis_transform(), clip_on=False)
b.set(xlabel='T minus reference (K)', title='Difference (bars: convective zones)', ylim=(P[-1], 1e-2), xlim=x)
a.set_ylim(P[-1], 1e-2)
for name, z, key, col in runs:
    c.semilogy(S[f'{key}_t'], S[f'{key}_score'][:, 0], color=col, lw=2, marker='o', ms=4, label=name)
c.axhline(1e-3, color=MUTED, lw=1, ls='--')
c.annotate('limit', (1, 1e-3), xycoords=('axes fraction', 'data'), ha='right', va='bottom', color=MUTED)
c.set(xlabel='wall time (s)', ylabel='largest flux error, radiative levels (σTeff⁴)', title='Flux error of each iterate')
for ax in (a, b, c):
    ax.grid(True)
    ax.title.set_fontsize(10)
a.legend(frameon=False, fontsize=8, loc='lower left')
c.legend(frameon=False, fontsize=8, loc='lower right')
fig.savefig(out)
fig.savefig(out.replace('.pdf', '.png'), dpi=130)
