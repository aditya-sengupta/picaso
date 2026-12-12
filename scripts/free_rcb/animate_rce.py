"""
Side-by-side real-time animation: PICASO climate() (finite-difference Jacobian) against the
bracketing RCB-pressure solver (rcb_nlp.solve_rce), both starting from the same isothermal profile.

Recording (both solvers numba-compiled; compilation is done before the clocks start):
  * PICASO: every get_fluxes call site in t_start is renamed to a compiled wrapper. The wrappers
    for the initial flux and the line-search trials copy the trial temperature out through a
    numba objmode block with a timestamp; a Python wrapper around t_start records its nstr (the
    convective zone PICASO is currently assuming).
  * new solver: RCBPressureSystem.residual is wrapped to record (time, T, s) at every evaluation.
Rendering plays both traces against one wall clock: each frame shows the latest profile each
solver had evaluated by that time.

Usage: python animate_rce.py [tint grav] [--tiso T] [--record-only] [--render-only] [--fps 10]
                             [--speed 1] [--trace trace.npz] [--out figures/rce_animation.mp4]
"""
import argparse
import inspect
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference_models import load_initial_guess, load_restart, make_bundle, opacity_ck, adiabat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('model', nargs='*', type=int, default=[1500, 100])
ap.add_argument('--tiso', type=float, default=None, help='isothermal start temperature (default Teff)')
ap.add_argument('--record-only', action='store_true')
ap.add_argument('--render-only', action='store_true')
ap.add_argument('--fps', type=float, default=10.0)
ap.add_argument('--speed', type=float, default=1.0, help='playback speed (1 = real time)')
ap.add_argument('--trace', default=None)
ap.add_argument('--out', default=None)
args = ap.parse_args()
tint, grav = args.model
tiso = args.tiso or float(tint)
HERE = os.path.dirname(os.path.abspath(__file__))
trace_path = args.trace or os.path.join(HERE, '..', '..', 'figures', f'rce_trace_{tint}_{grav}.npz')
out_path = args.out or os.path.join(HERE, '..', '..', 'figures', f'rce_animation_{tint}_{grav}.mp4')


def record():
    from numba import njit, objmode
    from picaso import climate
    from picaso import rcb_nlp
    from picaso.rcb_nlp import CoupledFluxResidual, solve_rce, SHALLOW_START

    P, _, n0 = load_initial_guess(tint, grav)
    T0 = np.full(len(P), tiso)

    # ---------------------------------------------------------------- PICASO recorder
    pic = dict(t=[], T=[], nstr=[])
    clock = [0.0]
    current_nstr = [np.zeros(6, dtype=int)]

    def _rec(t, T):
        pic['t'].append(t - clock[0])
        pic['T'].append(np.array(T))
        pic['nstr'].append(current_nstr[0].copy())

    _orig = climate.get_fluxes
    src = '''
@njit
def get_fluxes_{i}(Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Opagrid, F0PI,
                   reflected, thermal, do_holes=False, fhole=0.0,
                   hole_OpacityWEd=OpacityWEd_Tuple_default, hole_OpacityNoEd=OpacityNoEd_Tuple_default):
    T = Atmosphere.t_level
    if {record}:
        with objmode():
            _rec(time.perf_counter(), T)
    return _orig(Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Opagrid, F0PI,
                 reflected, thermal, do_holes, fhole, hole_OpacityWEd, hole_OpacityNoEd)
'''
    ns = dict(njit=njit, objmode=objmode, time=time, _rec=_rec, _orig=_orig,
              OpacityWEd_Tuple_default=climate.OpacityWEd_Tuple_default,
              OpacityNoEd_Tuple_default=climate.OpacityNoEd_Tuple_default)
    for i, rec in enumerate(('True', 'False', 'True')):    # initial flux, FD columns, line search
        exec(src.format(i=i, record=rec), ns)
    lines, _ = inspect.getsourcelines(climate.t_start.py_func)
    lines = lines[next(k for k, l in enumerate(lines) if l.startswith('def ')):]
    sites = [k for k, l in enumerate(lines) if 'get_fluxes(' in l and not l.strip().startswith('#')]
    assert len(sites) == 6, sites
    for n, k in enumerate(sites):
        lines[k] = lines[k].replace('get_fluxes(', f'get_fluxes_{n // 2}(')
    g = dict(vars(climate))
    g.update({f'get_fluxes_{i}': ns[f'get_fluxes_{i}'] for i in range(3)})
    exec(''.join(lines), g)
    t_start_rec = njit(g['t_start'])
    compiled = [False]

    def t_start_wrapper(*a, **kw):
        if not compiled[0]:                 # compile, then restart the clock
            c0 = time.perf_counter()
            argtypes = tuple(t_start_rec.typeof_pyval(v) for v in a)
            kwtypes = {k: t_start_rec.typeof_pyval(v) for k, v in kw.items()}
            _, folded = t_start_rec.fold_argument_types(argtypes, kwtypes)
            t_start_rec.compile(tuple(folded))
            compiled[0] = True
            clock[0] += time.perf_counter() - c0
            print(f'  instrumented t_start compiled in {time.perf_counter() - c0:.1f} s (excluded)', flush=True)
        current_nstr[0] = np.asarray(a[1]).astype(int)
        return t_start_rec(*a, **kw)

    # warm up the new solver's kernels (compiles get_fluxes too)
    Pg, Tg, ng = load_initial_guess(1000, 1000)
    cr = CoupledFluxResidual(make_bundle(1000, 1000, Pg, Tg, ng), opacity_ck, Tg, nblocks=4)
    cr(Tg); cr.jacobian(Tg); cr.jacobian(Tg, method='analytic')

    print(f'PICASO from isothermal {tiso:.0f} K (nstr guess {n0})', flush=True)
    climate.JACOBIAN_METHOD = 'fd'
    orig_t_start = climate.t_start
    climate.t_start = t_start_wrapper
    bundle = make_bundle(tint, grav, P, T0, n0)
    clock[0] = time.perf_counter()
    out = bundle.climate(opacity_ck, verbose=False)
    wall_p = time.perf_counter() - clock[0]
    climate.t_start = orig_t_start
    cvz = np.asarray(out['cvz_locs']).ravel().astype(int)
    T_p = np.asarray(out['temperature'], float)
    print(f'  PICASO: {wall_p:.1f} s, cvz_locs {cvz.tolist()}, converged {out["converged"]}, '
          f'{len(pic["t"])} recorded profiles', flush=True)

    # ---------------------------------------------------------------- new solver recorder
    new = dict(t=[], T=[], s=[])
    orig_residual = rcb_nlp.RCBPressureSystem.residual

    def residual(self, lnT, s):
        new['t'].append(time.perf_counter() - clock[0])
        new['T'].append(np.exp(lnT))
        new['s'].append(float(s))
        return orig_residual(self, lnT, s)

    rcb_nlp.RCBPressureSystem.residual = residual
    print(f'new solver from isothermal {tiso:.0f} K (start level {SHALLOW_START})', flush=True)
    clock[0] = time.perf_counter()
    res = solve_rce(make_bundle(tint, grav, P, T0, SHALLOW_START), opacity_ck, T0, SHALLOW_START, adiabat,
                    nblocks=4, verbose=False)
    wall_n = time.perf_counter() - clock[0]
    rcb_nlp.RCBPressureSystem.residual = orig_residual
    print(f'  new solver: {wall_n:.1f} s, RCB layer {res["rcb_layer"]} (P {res["P_rcb"]:.4g} bar), '
          f'|G| {res["max_abs_G"]:.1e}, {len(new["t"])} recorded profiles', flush=True)
    print(f'  max|dT/T| between the answers: {np.max(np.abs(res["temperature"] / T_p - 1)):.2e}', flush=True)

    np.savez(trace_path, P=P, T0=T0, tint=tint, grav=grav,
             pic_t=np.array(pic['t']), pic_T=np.array(pic['T']), pic_nstr=np.array(pic['nstr']),
             pic_wall=wall_p, pic_T_final=T_p, pic_cvz=cvz,
             new_t=np.array(new['t']), new_T=np.array(new['T']), new_s=np.array(new['s']),
             new_wall=wall_n, new_T_final=res['temperature'], new_s_final=np.log(res['P_rcb']),
             new_rcb_layer=res['rcb_layer'])
    print(f'trace written to {trace_path}', flush=True)


def render():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    try:                                    # a self-contained ffmpeg, if imageio-ffmpeg is installed
        import imageio_ffmpeg
        matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass

    d = np.load(trace_path)
    P = d['P']
    blue, orange, ink, muted, grid = '#257de0', '#f47230', '#1f2328', '#6e7781', '#d0d7de'
    t_end = float(max(d['pic_wall'], d['new_wall'])) + 2.0
    n_frames = int(np.ceil(t_end / args.speed * args.fps))

    plt.rcParams.update({'font.size': 11, 'axes.edgecolor': muted, 'axes.labelcolor': ink,
                         'xtick.color': muted, 'ytick.color': muted})
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharey=True, dpi=110)
    Tall = np.concatenate([d['pic_T'].ravel(), d['new_T'].ravel(), d['T0']])
    xlim = (0.9 * Tall.min(), 1.04 * Tall.max())
    panels = []
    for ax, name, color in ((axes[0], 'PICASO climate() (finite-difference Jacobian)', blue),
                            (axes[1], 'bracketing RCB-pressure solver', orange)):
        ax.set_yscale('log')
        ax.set_ylim(P.max(), P.min())
        ax.set_xlim(*xlim)
        ax.grid(color=grid, lw=0.6)
        ax.set_xlabel('temperature (K)')
        ax.set_title(name, color=ink, fontsize=12)
        ax.plot(d['T0'], P, color=muted, lw=1, ls=':', label='isothermal start')
        zone = ax.axhspan(P.max(), P.max(), color=color, alpha=0.10, lw=0, label='convective zone')
        rcb = ax.axhline(np.nan, color=color, lw=1, ls='--')
        line, = ax.plot([], [], color=color, lw=2, label='current profile')
        status = ax.text(0.97, 0.62, '', transform=ax.transAxes, fontsize=10.5, color=ink, va='center', ha='right',
                         bbox=dict(facecolor='white', edgecolor=grid, boxstyle='round,pad=0.4'))
        ax.legend(loc='upper right', fontsize=9, frameon=False)
        panels.append((line, zone, rcb, status))
    axes[0].set_ylabel('pressure (bar)')
    clock = fig.suptitle('', fontsize=13, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    def set_zone(zone, p_top):
        y0, y1 = p_top, P.max()
        if hasattr(zone, 'set_height'):     # matplotlib >= 3.9: axhspan returns a Rectangle
            zone.set_y(y0)
            zone.set_height(y1 - y0)
        else:
            zone.set_xy([[0, y0], [0, y1], [1, y1], [1, y0], [0, y0]])

    pic_t, new_t = d['pic_t'], d['new_t']
    Pmid_layer = np.sqrt(P[:-1] * P[1:])

    def frame(f):
        t = f * args.speed / args.fps
        clock.set_text(f'Teff {int(d["tint"])} K, g {int(d["grav"])} m/s², isothermal start — '
                       f'wall clock {t:6.1f} s' + ('' if args.speed == 1 else f'  ({args.speed:g}× speed)'))
        # PICASO
        line, zone, rcb, status = panels[0]
        k = np.searchsorted(pic_t, t, side='right') - 1
        if k >= 0:
            line.set_data(d['pic_T'][k], P)
            nstr = d['pic_nstr'][k]
            set_zone(zone, P[nstr[1]])
            rcb.set_ydata([P[nstr[1]]] * 2)
            if t >= d['pic_wall']:
                cvz = d['pic_cvz']
                set_zone(zone, P[cvz[1]])
                rcb.set_ydata([P[cvz[1]]] * 2)
                line.set_data(d['pic_T_final'], P)
                status.set_text(f'done in {float(d["pic_wall"]):.1f} s\nRCB level {cvz[1]} '
                                f'(P {P[cvz[1]]:.3g} bar)')
            else:
                status.set_text(f'running: {k + 1} flux evaluations shown\n'
                                f'assumed convective zone from level {nstr[1]}')
        # new solver
        line, zone, rcb, status = panels[1]
        k = np.searchsorted(new_t, t, side='right') - 1
        if k >= 0:
            if t >= d['new_wall']:
                pb = float(np.exp(d['new_s_final']))
                line.set_data(d['new_T_final'], P)
                status.set_text(f'done in {float(d["new_wall"]):.1f} s\nRCB in layer {int(d["new_rcb_layer"])} '
                                f'(P {pb:.3g} bar)')
            else:
                pb = float(np.exp(d['new_s'][k]))
                line.set_data(d['new_T'][k], P)
                lvl = int(np.argmin(np.abs(np.log(P) - d['new_s'][k])))
                status.set_text(f'running: {k + 1} residual evaluations\ntrial RCB P_b = {pb:.3g} bar '
                                f'(≈ level {lvl})')
            set_zone(zone, pb)
            rcb.set_ydata([pb] * 2)
        return []

    writer = FFMpegWriter(fps=args.fps, bitrate=1800)
    with writer.saving(fig, out_path, dpi=110):
        for f in range(n_frames):
            frame(f)
            writer.grab_frame()
    print(f'{n_frames} frames ({t_end:.0f} s of wall clock at {args.speed:g}x) written to {out_path}')


if not args.render_only:
    record()
if not args.record_only:
    render()
