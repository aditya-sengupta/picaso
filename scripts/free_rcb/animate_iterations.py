"""
Animate one solve's Newton iterates: T-P profile, convective layers and limited levels.

    python animate_iterations.py figures/cloudy/iterations/t1200g3160f2 [--fps 5]

Reads <base>_iterates.npz and <base>_two_cl.npz (record_iterations.py); writes <base>_iterations.mp4 and _iterations_final.png.
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt             # noqa: E402
import numpy as np                          # noqa: E402
from matplotlib.animation import FFMpegWriter   # noqa: E402
from matplotlib.collections import LineCollection   # noqa: E402
from matplotlib.lines import Line2D         # noqa: E402
from matplotlib.patches import Patch        # noqa: E402
from matplotlib.ticker import MaxNLocator    # noqa: E402

INK, MUTED, LIM, CONV, LINE = '#191919', '#666666', '#f47230', '#cfe2f8', '#257de0'

ap = argparse.ArgumentParser()
ap.add_argument('base')
ap.add_argument('--fps', type=int, default=5)
ap.add_argument('--hold', type=float, default=3, help='seconds on the last frame')
ap.add_argument('--still', type=int, nargs='*', help='write these iterates as PNGs instead')
a = ap.parse_args()
z, end = np.load(a.base + '_iterates.npz'), np.load(a.base + '_two_cl.npz')
T, v, lim, f, G, stage = (z[k] for k in ('T', 'v', 'limited', 'f', 'G', 'stage'))
P, n = end['P'], len(G)
lnP = np.log(P)
Pe = np.exp(np.concatenate([[lnP[0]], 0.5 * (lnP[1:] + lnP[:-1]), [lnP[-1]]]))     # cells around the levels

plt.rcParams.update({'font.size': 11, 'axes.edgecolor': '#b5b5b5', 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'sans-serif'})
fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[2.1, 1], left=.07, right=.98, top=.83, bottom=.085, wspace=.16, hspace=.2)
ax, mp, res = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

ax.set(yscale='log', ylim=(P[-1], P[0]), xlim=(0, 5300), xlabel='temperature (K)', ylabel='pressure (bar)')
ax.plot(end['T_db'], P, color='#a0a0a0', ls='--', lw=1.2, zorder=2)
bands = [ax.axhspan(P[i], P[i + 1], color=CONV, lw=0, alpha=0, zorder=0) for i in range(len(P) - 1)]
pull = LineCollection([], colors=LIM, lw=1, alpha=.55, zorder=3)
ax.add_collection(pull)
prof, = ax.plot([], [], color=INK, lw=2, zorder=4)
dots, = ax.plot([], [], 'o', ms=5.5, color=LIM, mec='white', mew=.6, zorder=5)
ax.legend(handles=[Line2D([], [], color=INK, lw=2, label='profile the clouds and opacities see'),
                   Line2D([], [], marker='o', ls='-', lw=1, color=LIM, mec='white', ms=6, label='limited level; line runs to its Newton iterate'),
                   Patch(color=CONV, label='convective layers'),
                   Line2D([], [], color='#a0a0a0', ls='--', lw=1.2, label='start (cloudless solution)')],
          loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9, handlelength=1.8, columnspacing=1.2, borderaxespad=.2)

mp.set(yscale='log', ylim=(P[-1], P[0]), xlim=(.5, n + .5), ylabel='pressure (bar)')
mp.set_title('Convective layers and limited levels at each iterate', loc='left', fontsize=11, color=INK)
rgb = lambda h: np.array(matplotlib.colors.to_rgb(h))


def image(k):
    """conv shading per layer, painted on P edges; limited levels as cells over it"""
    c, l = np.ones((len(P) - 1, n, 4)), np.zeros((len(P), n, 4))
    c[..., :3] = 1 + (1 - f[:, :].T[..., None]) * (rgb(CONV) - 1)
    c[:, k + 1:, 3] = 0
    l[..., :3], l[..., 3] = rgb(LIM), lim.T
    l[:, k + 1:, 3] = 0
    return c, l


xe = np.arange(n + 1) + .5
c0, l0 = image(-1)
mc, ml = mp.pcolormesh(xe, P, c0, zorder=0), mp.pcolormesh(xe, Pe, l0, zorder=1)
now = [q.axvline(0, color=INK, lw=.8, zorder=3) for q in (mp, res)]
res.set(yscale='log', xlim=(.5, n + .5), ylim=(max(G.min() * .4, 1e-13), G.max() * 3), xlabel='Newton iterate')
res.set_title('Largest residual, max|G| (jumps up when a new solve starts)', loc='left', fontsize=11, color=INK)
res.grid(axis='y', color='#ececec', lw=.8)
res.set_axisbelow(True)
for q in (mp, res):
    q.xaxis.set_major_locator(MaxNLocator(8, integer=True))
gl, = res.plot([], [], color=LINE, lw=1.6)
gd, = res.plot([], [], 'o', color=LIM, ms=4, mec='white', mew=.4)
res.legend(handles=[Line2D([], [], marker='o', ls='', color=LIM, ms=5, label='limiting active')], loc='lower left', frameon=False, fontsize=9)
fig.text(.07, .95, f'{end["model"]}: Newton iterates of the two-zone solve', fontsize=15, color=INK, weight='bold')
status = fig.text(.98, .95, '', fontsize=12, color=INK, ha='right')
detail = fig.text(.98, .915, '', fontsize=10.5, color=MUTED, ha='right')


def zones(fr):
    conv = np.concatenate([[False], fr < 1, [False]])
    return int(np.sum(conv[1:] & ~conv[:-1]))


def draw(k):
    for b, fr in zip(bands, f[k]):
        b.set_alpha(1 - fr)
    prof.set_data(v[k], P)
    m = lim[k]
    dots.set_data(v[k][m], P[m])
    pull.set_segments([[(x, p), (y, p)] for x, y, p in zip(v[k][m], T[k][m], P[m])])
    c, l = image(k)
    mc.set_array(c)
    ml.set_array(l)
    gl.set_data(np.arange(k + 1) + 1, G[:k + 1])
    w = np.flatnonzero(lim[:k + 1].any(axis=1))
    gd.set_data(w + 1, G[w])
    for q in now:
        q.set_xdata([k + 1, k + 1])
    nz = zones(f[k])
    status.set_text(f'iterate {k + 1} of {n}: {stage[k]}')
    detail.set_text(f'{nz} convective zone{"s" if nz != 1 else ""}, ' + (f'{m.sum()} of {len(P)} levels limited' if m.any() else 'no limiting'))


if a.still is not None:
    for k in a.still:
        draw(k)
        fig.savefig(f'{a.base}_iterate{k + 1}.png')
else:
    w = FFMpegWriter(fps=a.fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '18', '-vf', 'fps=25'])
    with w.saving(fig, a.base + '_iterations.mp4', 100):
        for k in list(range(n)) + [n - 1] * int(a.hold * a.fps):
            draw(k)
            w.grab_frame()
    fig.savefig(a.base + '_iterations_final.png', dpi=130)
    print('wrote', a.base + '_iterations.mp4', n, 'iterates')
