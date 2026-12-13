"""
Morley et al. (2024), Sonora Diamondback, Fig. 3, against the new solver.

Fig. 3 shows P-T profiles at Teff = 900, 1300, 1800, 2400 K, log g = 4.5 (g = 316 m/s^2):
cloud-free (blue), fsed = 8 (purple), fsed = 4 (red); thick segments convective, thin radiative;
dashed condensation curves of MgSiO3, Mg2SiO4, Fe and Al2O3 (solar metallicity).

    (a) the Diamondback profiles themselves (convective zones from their EGP logs),
    (b) the new solver: our cloudless solution (cloud-free) and the two-zone RCB bracket with
        self-consistent virga clouds started from it (benchmark_cloudy.py --solver two),
    (c) T(new) - T(Diamondback) on the shared 91-level grid.

    python morley24_fig3.py                          # (a) base PICASO climate(): morley24_fig3_picaso.png
    python morley24_fig3.py --reference diamondback  # (a) Diamondback: morley24_fig3.png
The PICASO runs are benchmark_cloudy.py --solver picaso: the cloudy models with the same bundle,
opacities and virga clouds as the new solver, from the same starts (our cloudless solutions). With
--reference picaso panel (a) and the difference have no cloud-free curves. Unconverged runs are dashed.
"""
import os
import re
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
import cloudy_diamondback as cd                    # noqa: E402

BENCH = os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'benchmark')
OUT = os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'morley24_fig3{}.png')
TEFFS = [900, 1300, 1800, 2400]
GRAV = 316
CASES = [('nc', 'cloud-free', '#2370cd'), (8, '$f_{\\rm sed}$ = 8', '#8a3fd1'), (4, '$f_{\\rm sed}$ = 4', '#d03b2f')]
TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'


def egp_conv(stem, nlayer):
    """Convective layers of a Diamondback model from its EGP log (1-based levels there)."""
    z = cd.egp_zones(stem)
    c = np.zeros(nlayer, bool)
    up = re.search(r'TOP OF UPPER ZONE=\s*(\d+)\s+BOTTOM=\s*(\d+)', z)
    if up:
        c[int(up[1]) - 1:int(up[2])] = True
    c[cd.egp_rcb_layer(z):] = True
    return c


def conv_from_nstr(nstr, nlayer):
    c = np.zeros(nlayer, bool)
    nstr = [int(k) for k in nstr]
    if nstr[3] != 0:
        c[nstr[1]:nstr[3]] = True
        c[nstr[4]:nstr[5] + 1] = True
    else:
        c[nstr[1]:nstr[2] + 1] = True
    return c


def diamondback(teff, case):
    stem = f't{teff}g{GRAV}{"nc" if case == "nc" else f"f{case}"}_m0.0_co1.0'
    P, T = cd.load_pt(stem)
    return P, T, egp_conv(stem, len(P) - 1)


def picaso(teff, case):
    if case == 'nc':
        return 'skip'                                                    # cloudy models only
    path = os.path.join(BENCH, f't{teff}g{GRAV}f{case}_picaso_cl.npz')
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    return z['P'], z['T'], conv_from_nstr(z['nstr'], len(z['P']) - 1), bool(z['converged'])


def ours(teff, case):
    if case == 'nc':
        path = os.path.join(BENCH, f't{teff}g{GRAV}_cloudless.npz')
    else:
        path = os.path.join(BENCH, f't{teff}g{GRAV}f{case}_two_cl.npz')
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    P = z['P'] if 'P' in z.files else cd.load_pt(f't{teff}g{GRAV}nc_m0.0_co1.0')[0]
    return P, z['T'], conv_from_nstr(z['nstr'], len(P) - 1)


def condensation_curves():
    import virga.justdoit as vj
    P = np.logspace(-4, 2, 60)
    return P, {g: vj.condensation_t(g, 1, 2.3, pressure=P)[1] for g in cd.CONDENSATES}


def draw(ax, P, T, conv, color, converged=True):
    lp = np.log10(P)
    ax.plot(T, lp, color=color, lw=1.0, ls='-' if converged else (0, (4, 2)))
    for k in np.flatnonzero(conv):
        ax.plot(T[k:k + 2], lp[k:k + 2], color=color, lw=3.2, solid_capstyle='butt')


def style(ax):
    ax.set_xlim(250, 2700)
    ax.set_ylim(2, -4)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=9)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#bbbbbb')
    ax.set_xlabel('temperature (K)', color=TEXT)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--reference', default='picaso', choices=['picaso', 'diamondback'])
    ref = ap.parse_args().reference
    ref_src = picaso if ref == 'picaso' else diamondback
    ref_name = 'base PICASO climate()' if ref == 'picaso' else 'Diamondback'
    Pc, Tc = condensation_curves()
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), gridspec_kw=dict(width_ratios=[1, 1, 0.8], wspace=0.22))
    missing = []
    title_a = ('(a) base PICASO climate(), same starts' if ref == 'picaso'
               else '(a) Sonora Diamondback (Morley et al. 2024, Fig. 3)')
    unconv = []
    for ax, title, src in ((axes[0], title_a, ref_src),
                           (axes[1], '(b) new solver, from our cloudless solutions', ours)):
        for (g, T), y in zip(Tc.items(), (1.85, 1.55, 1.25, 1.85)):     # labels staggered in P
            ax.plot(T, np.log10(Pc), color='#9a9a9a', lw=0.9, ls='--')
            ax.text(np.interp(y, np.log10(Pc), T) + 12, y, g.replace('2', '$_2$').replace('3', '$_3$').replace('4', '$_4$'),
                    fontsize=7.5, color='#7a7a7a', ha='left', va='center',
                    bbox=dict(fc='white', ec='none', pad=0.6))
        for teff in TEFFS:
            for case, _, col in CASES:
                out = src(teff, case)
                if ref == 'picaso' and case == 'nc':          # cloudy models only, in both panels
                    continue
                if isinstance(out, str):
                    continue
                if out is None:
                    missing.append((ax, f'{teff} K {case}'))
                    continue
                draw(ax, *out[:3], col, *out[3:])
                if len(out) > 3 and not out[3]:
                    unconv.append(f'{teff} K {case}')
            lab = src(teff, 'nc')                                        # this panel's own cloud-free curve
            lab = lab if isinstance(lab, tuple) else ours(teff, 'nc') or diamondback(teff, 'nc')
            P_nc, T_nc = lab[0], lab[1]
            lp = np.log10(P_nc)                                          # where it leaves the frame, or ends
            x, y = (2700, np.interp(2700, T_nc, lp)) if T_nc.max() > 2700 else (T_nc[-1], lp[-1])
            ax.text(x + 15, y, f'{teff} K', fontsize=8, color=MUTED, ha='left', va='center', clip_on=False)
        style(ax)
        ax.set_title(title, fontsize=10, color=TEXT, loc='left')
    axes[0].set_ylabel('log$_{10}$ pressure (bar)', color=TEXT)
    handles = [Line2D([], [], color=c, lw=2.2, label=l) for k, l, c in CASES if not (ref == 'picaso' and k == 'nc')]
    handles += [Line2D([], [], color=MUTED, lw=1.0, label='radiative'), Line2D([], [], color=MUTED, lw=3.2, label='convective'),
                Line2D([], [], color='#9a9a9a', lw=0.9, ls='--', label='condensation curves')]
    axes[0].legend(handles=handles, loc='lower left', fontsize=8, frameon=False)

    ax = axes[2]                                                         # (c) the difference
    styles = {900: '-', 1300: (0, (5, 2)), 1800: (0, (2, 2)), 2400: (0, (1, 1.5))}
    for teff in TEFFS:
        for case, _, col in CASES:
            o, rf = ours(teff, case), ref_src(teff, case)
            if o is None or rf is None or isinstance(rf, str):
                continue
            ax.plot(o[1] - rf[1], np.log10(rf[0]), color=col, lw=1.3, ls=styles[teff])
    ax.axvline(0, color='#bbbbbb', lw=0.8)
    style(ax)
    ax.set_xlim(-400, 400)
    ax.set_xlabel(f'T(new solver) - T({"PICASO" if ref == "picaso" else "Diamondback"}) (K)', color=TEXT)
    ax.set_title('(c) difference', fontsize=10, color=TEXT, loc='left')
    ax.legend(handles=[Line2D([], [], color=MUTED, lw=1.3, ls=styles[t], label=f'{t} K') for t in TEFFS],
              loc='lower left', fontsize=8, frameon=False)
    for k, ax in enumerate(axes[:2]):
        notes = sorted(set(m for a, m in missing if a is ax))
        text = ('not yet run:\n' + '\n'.join(notes) if notes else '')
        if k == 0 and unconv:
            text += ('\n' if text else '') + 'not converged (dashed):\n' + '\n'.join(unconv)
        if text:
            ax.text(0.98, 0.98, text, transform=ax.transAxes, fontsize=7, color=MUTED, va='top', ha='right')
    fig.suptitle(f'P-T profiles at log g = 4.5 (g = {GRAV} m/s$^2$): {ref_name} against the new solver',
                 fontsize=11, color=TEXT, x=0.4)
    out = OUT.format('_picaso' if ref == 'picaso' else '')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('wrote', out, '| missing:', [m for _, m in missing] or 'none', '| not converged:', unconv or 'none')


if __name__ == '__main__':
    main()
