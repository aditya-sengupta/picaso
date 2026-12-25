"""
PICASO's climate() and the new solver on one model, with the same Jacobian and flux kernels, matched in wall time.

    python animate_matched.py figures/cloudy/iterations/matched/t1200g3160f2 [--seconds 35]

Reads <base>_picaso_cl.npz (time_picaso.py), <base>_two_cl.npz and <base>_iterates.npz (record_iterations.py), which should have
been run side by side, or all three from record_matched.py; writes <base>_matched.mp4 and _matched_final.png. At wall time t each solver shows the last
profile it had finished by t: PICASO's after each opacity update, the new solver's at each Newton iterate.
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt             # noqa: E402
import numpy as np                          # noqa: E402
from matplotlib.animation import FFMpegWriter   # noqa: E402
from matplotlib.collections import LineCollection   # noqa: E402
from matplotlib.lines import Line2D         # noqa: E402
from matplotlib.patches import Patch, Rectangle   # noqa: E402

INK, MUTED, PIC, NEW, LIM = '#191919', '#666666', '#257de0', '#191919', '#f47230'
CPIC, CNEW = '#b9d5f7', '#cdcdcd'

ap = argparse.ArgumentParser()
ap.add_argument('base')
ap.add_argument('--seconds', type=float, default=35, help='length of the video, before the hold')
ap.add_argument('--fps', type=int, default=12)
ap.add_argument('--hold', type=float, default=3)
ap.add_argument('--still', type=float, nargs='*', help='write PNGs at these wall times instead')
a = ap.parse_args()
p, b, z = (np.load(a.base + s, allow_pickle=True) for s in ('_picaso_cl.npz', '_two_cl.npz', '_iterates.npz'))
P = b['P']
lnP = np.log(P)
nl = len(P)
Pe = np.exp(np.concatenate([[lnP[0]], 0.5 * (lnP[1:] + lnP[:-1]), [lnP[-1]]]))
assert np.allclose(P, p['P']) and np.allclose(p['T_db'], b['T_db']) and np.array_equal(z['v'], b['T_hist'])


def layers(nstr):
    """convective fraction per layer from PICASO's zones"""
    n, c, i = [int(k) for k in nstr], np.zeros(nl - 1), np.arange(nl - 1)
    c[(i >= n[1]) & (i < (n[3] if n[3] else nl))] = 1
    if n[3]:
        c[i >= n[4]] = 1
    return c


# state k of each solver holds from t[k] to t[k+1]; state 0 is the start
start = layers([0, int(p['db_rcb']), nl - 2, 0, 0, 0])
A = dict(t=np.r_[0, p['t']], T=np.vstack([p['T_db'], p['T_hist']]), c=np.vstack([start, [layers(n) for n in p['nstr_hist']]]),
         end=float(p['wall']), ok=int(p['converged']))
B = dict(t=np.r_[0, b['t']], T=np.vstack([b['T_db'], z['v']]), c=np.vstack([1 - z['f'][:1], 1 - z['f']]), end=float(b['wall']),
         ok=int(b['converged']), x=np.vstack([b['T_db'], z['T']]), lim=np.vstack([np.zeros((1, nl), bool), z['limited']]))
# distance from each solver's own answer, or from the new solver's if PICASO did not converge
assert B['ok'], 'the new solver did not converge'
gap = np.abs(p['T'] / b['T'] - 1).max()
for q, fin in ((A, p['T'] if A['ok'] else b['T']), (B, b['T'])):
    q['err'] = np.maximum(np.abs(q['T'] / fin - 1).max(axis=1), 1e-8)
ERR = (f"Largest |ΔT|/T from its own answer (the answers differ by up to {100 * gap:.1f}%)" if A['ok'] else
       "Largest |ΔT|/T from the converged profile (new solver's)")
tend = max(A['end'], B['end'])
digits = 0 if tend > 60 else 1
for q, y in ((A, p), (B, b)):               # flux error of the answer, if scored (record_matched.py)
    q['flux'] = f", flux error {float(y['flux_max']):.0e}" if 'flux_max' in y.files else ''

plt.rcParams.update({'font.size': 11, 'axes.edgecolor': '#b5b5b5', 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'sans-serif'})
fig = plt.figure(figsize=(12.8, 8), dpi=100)
gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.2], height_ratios=[1.35, 1.35, 1], left=.07, right=.98, top=.815, bottom=.075, wspace=.17, hspace=.32)
ax = fig.add_subplot(gs[:, 0])
ma, mb, er = (fig.add_subplot(gs[i, 1]) for i in range(3))
ax.set(yscale='log', ylim=(P[-1], P[0]), xlim=(0, max(A['T'].max(), B['T'].max()) * 1.08), xlabel='temperature (K)', ylabel='pressure (bar)')
ax.plot(b['T_db'], P, color='#a0a0a0', ls='--', lw=1.2, zorder=1)
S = []
for q, c, cc, w in ((A, PIC, CPIC, 13), (B, NEW, CNEW, 8)):
    halo = LineCollection([], colors=cc, lw=w, zorder=2, capstyle='butt')
    ax.add_collection(halo)
    S.append((q, halo, ax.plot([], [], color=c, lw=2, zorder=4)[0]))
pull = LineCollection([], colors=LIM, lw=1, alpha=.55, zorder=3)
ax.add_collection(pull)
dots, = ax.plot([], [], 'o', ms=5.5, color=LIM, mec='white', mew=.6, zorder=5)
ax.legend(handles=[Line2D([], [], color=PIC, lw=2, label='PICASO algorithm'), Line2D([], [], color=NEW, lw=2, label='new solver'),
                   Patch(color=CPIC, label='convective, PICASO'), Patch(color=CNEW, label='convective, new solver'),
                   Line2D([], [], color='#a0a0a0', ls='--', lw=1.2, label='start for both (cloudless)'),
                   Line2D([], [], marker='o', lw=1, color=LIM, mec='white', ms=6, label='limited level, to its Newton iterate')],
          loc='lower left', bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=9, handlelength=1.8, columnspacing=1.2, borderaxespad=.2)
cover, now = [], []
for m, q, cc, title in ((ma, A, CPIC, 'PICASO: convective layers'), (mb, B, CNEW, 'New solver: convective layers and limited levels')):
    te = np.r_[q['t'], max(q['end'], q['t'][-1])]
    m.set(yscale='log', ylim=(P[-1], P[0]), xlim=(0, tend * 1.01), ylabel='pressure (bar)')
    m.set_title(title, loc='left', fontsize=11, color=INK)
    img = np.ones((nl - 1, len(q['t']), 4))
    img[..., :3] = 1 + q['c'].T[..., None] * (np.array(matplotlib.colors.to_rgb(cc)) - 1)
    m.pcolormesh(te, P, img, zorder=0)
    if q is B:
        img = np.zeros((nl, len(q['t']), 4))
        img[..., :3], img[..., 3] = matplotlib.colors.to_rgb(LIM), q['lim'].T
        m.pcolormesh(te, Pe, img, zorder=1)
        m.legend(handles=[Patch(color=LIM, label='limited')], loc='upper right', frameon=False, fontsize=9)
er.set(yscale='log', xlim=(0, tend * 1.01), ylim=(5e-9, 3), xlabel='wall time (s)')
er.set_title(ERR, loc='left', fontsize=11, color=INK)
er.grid(axis='y', color='#ececec', lw=.8)
er.set_axisbelow(True)
lines = [er.plot([], [], color=c, lw=1.6, drawstyle='steps-post')[0] for c in (PIC, NEW)]
for m in (ma, mb):
    cover.append(m.add_patch(Rectangle((0, P[0]), tend * 1.02, P[-1] - P[0], color='white', lw=0, zorder=2)))
for m in (ma, mb, er):
    now.append(m.axvline(0, color=INK, lw=.8, zorder=3))
fig.text(.07, .952, f'{b["model"]}: PICASO and the new solver at equal wall time', fontsize=15, color=INK, weight='bold')
clock = fig.text(.98, .952, '', fontsize=15, color=INK, ha='right', weight='bold')
txt = [fig.text(.98, y, '', fontsize=10.5, color=c, ha='right') for y, c in ((.915, PIC), (.885, NEW))]


def draw(t):
    for (q, halo, line), ln, s, unit in zip(S, lines, txt, ('opacity update', 'Newton iterate')):
        k = int(np.searchsorted(q['t'], t, side='right')) - 1
        T = q['T'][k]
        line.set_data(T, P)
        halo.set_segments([[(T[i], P[i]), (T[i + 1], P[i + 1])] for i in np.flatnonzero(q['c'][k] > .5)])
        ln.set_data(np.r_[q['t'][:k + 1], min(t, q['end'])], np.r_[q['err'][:k + 1], q['err'][k]])
        done = t >= q['end']
        name = 'PICASO' if q is A else 'new solver'
        word = 'reports convergence' if q is A else 'converged'
        s.set_text(f'{name}: ' + ((f'{word} at {q["end"]:.{digits}f} s{q["flux"]}' if q['ok'] else f'stopped, not converged, at {q["end"]:.{digits}f} s{q["flux"]}') if done
                                  else f'{unit} {k} of {len(q["t"]) - 1}'))
        if q is B:
            m = q['lim'][k] & (not done)
            dots.set_data(T[m], P[m])
            pull.set_segments([[(u, y), (w, y)] for u, w, y in zip(T[m], q['x'][k][m], P[m])])
    for c in cover:
        c.set_x(t)
    for w in now:
        w.set_xdata([t, t])
    clock.set_text(f'{t:.{digits}f} s')


if a.still is not None:
    for t in a.still:
        draw(t)
        fig.savefig(f'{a.base}_matched_{t:.0f}s.png')
else:
    w = FFMpegWriter(fps=a.fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '18', '-vf', 'fps=24'])
    nf = int(a.seconds * a.fps)
    with w.saving(fig, a.base + '_matched.mp4', 100):
        for t in np.r_[np.linspace(0, tend, nf), np.full(int(a.hold * a.fps), tend)]:
            draw(t)
            w.grab_frame()
    fig.savefig(a.base + '_matched_final.png', dpi=130)
    print(f'wrote {a.base}_matched.mp4: {tend:.0f} s of wall time at {tend / a.seconds:.1f}x')
