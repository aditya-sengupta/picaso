"""
Benchmark on self-consistent virga clouds: PICASO's climate() against the new solver
(rcb_nlp.solve_rce with VirgaClouds and limited Newton), both warm-started from the Sonora
Diamondback profile and RCB layer, with every iterate recorded against wall time.

    python benchmark_cloudy.py --model t1200g100f4 --solver picaso
    python benchmark_cloudy.py --model t1200g100f4 --solver new
    python benchmark_cloudy.py --animate t1100g100f4 t1200g100f4 t1300g100f4

Results go to figures/cloudy/benchmark/<model>_<solver>.npz.

PICASO: one record per outer (opacity/cloud) iteration of climate.profile, i.e. per t_start call
(climate.t_start is wrapped). PICASO runs with its defaults. New solver: one record per Newton
iteration (RCBPressureSystem.on_iterate), with the temperatures the residual was evaluated at
(under limiting, the limited ones). Both single-threaded (run with NUMBA_NUM_THREADS=1). Times exclude numba compilation (CompileClock):
PICASO's get_fluxes is compiled with cache=False, so every fresh process recompiles it.
"""
import argparse
import os
import re
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cloudy_diamondback as cd                      # noqa: E402
from compare_picaso_cloudy import setup, evaluate    # noqa: E402
from reference_models import opacity_ck, AdiabatBundle   # noqa: E402

OUT = os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'benchmark')


class CompileClock:
    """
    Wall time with numba compilation excluded: numba's compile events (top level only; nested
    compiles happen inside their caller's) are recorded, and now() is the time since start minus
    the compilation that finished or ran before it.
    """

    def __enter__(self):
        from numba.core import event
        self._rec = event.install_recorder('numba:compile')
        self.buffer = self._rec.__enter__().buffer
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        return self._rec.__exit__(*a)

    def intervals(self):
        out, depth, start = [], 0, None
        for ts, e in list(self.buffer):
            if e.status.name == 'START':
                if depth == 0:
                    start = ts
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    out.append((start, ts))
        if depth > 0:
            out.append((start, time.time()))
        return out

    def compiled(self, until=None):
        until = time.time() if until is None else until
        return sum(max(0.0, min(b, until) - max(a, self.t0)) for a, b in self.intervals())

    def now(self):
        """(raw seconds since start, seconds excluding compilation)"""
        t = time.time()
        return t - self.t0, t - self.t0 - self.compiled(t)


def run_picaso(bundle):
    import picaso.climate as clim
    trace = []
    orig = clim.t_start
    with CompileClock() as clock:
        def t_start(*a, **k):
            nstr = np.array(a[1], dtype=int)          # the zones this inner solve holds fixed
            out = orig(*a, **k)
            trace.append((*clock.now(), np.array(out[0], dtype=float), nstr))
            return out
        clim.t_start = t_start
        try:
            out = bundle.climate(opacity_ck, save_all_profiles=False, verbose=True)   # trajectory in the log
        finally:
            clim.t_start = orig
        wall_raw, wall = clock.now()
    cvz = np.asarray(out['cvz_locs']).ravel().astype(int)
    return dict(T=np.asarray(out['temperature'], float), wall=wall, wall_raw=wall_raw,
                converged=int(out['converged']), rcb_layer=int(cvz[1]), nstr=cvz[:6],
                t=np.array([x[1] for x in trace]), t_raw=np.array([x[0] for x in trace]),
                T_hist=np.array([x[2] for x in trace]), nstr_hist=np.array([x[3] for x in trace]))


def run_new(bundle, T0, rcb_layer, zones=False, two_zones=False, zone_options=None):
    import picaso.rcb_nlp as rn
    trace = []
    with CompileClock() as clock:
        def on_iterate(system, lnT, s, G):
            b = [s, s, s] if system.window is None else list(system.window)
            if system.window is not None:
                b[system.moving] = s
            info = system.iter_info or {}
            trace.append((*clock.now(), np.exp(lnT), s, G, np.array(b), info.get('limited', 0),
                          info.get('frozen', 0)))
        rn.RCBPressureSystem.on_iterate = staticmethod(on_iterate)
        clouds = rn.VirgaClouds(bundle, AdiabatBundle)
        if zones:
            out = rn.solve_rce_zones(bundle, opacity_ck, T0, rcb_layer, cd.adiabat, verbose=True, clouds=clouds,
                                     **(zone_options or {}))
        else:
            out = rn.solve_rce(bundle, opacity_ck, T0, rcb_layer, cd.adiabat, verbose=True, clouds=clouds,
                               two_zones=two_zones)
        wall_raw, wall = clock.now()
    extra = (dict(nstr=np.array(out['nstr']), rcb_layer=int(out['rcb_layer'])) if zones or two_zones else
             dict(rcb_layer=int(out['rcb_layer'] if out['f'] == 0 else out['rcb_layer'] + 1), P_rcb=out['P_rcb']))
    if not (zones or two_zones):
        extra['nstr'] = np.array([0, extra['rcb_layer'], len(T0) - 2, 0, 0, 0])
    return dict(T=out['temperature'], wall=wall, wall_raw=wall_raw, converged=int(out['converged']), **extra,
                jacobians=out['jacobians'], cloud_updates=out['cloud_updates'],
                newton_its=out['newton_its'], n_discontinuities=len(out['discontinuities']),
                t=np.array([x[1] for x in trace]), t_raw=np.array([x[0] for x in trace]),
                T_hist=np.array([x[2] for x in trace]),
                s_hist=np.array([x[3] for x in trace]), G_hist=np.array([x[4] for x in trace]),
                bounds_hist=np.array([x[5] for x in trace]),          # [s1, s2, s3] in ln P (bar)
                limited_hist=np.array([x[6] for x in trace]), frozen_hist=np.array([x[7] for x in trace]))


def cloudless_start(model):
    """
    Our own cloudless RCE solution at the model's Teff and g (solve_rce, two-zone search, no
    clouds), started from Diamondback's cloudless profile and RCB. Cached in OUT as
    t<teff>g<grav>_cloudless.npz. Returns (T, rcb_layer).
    """
    import picaso.rcb_nlp as rn
    teff, grav = re.match(r't(\d+)g(\d+)', model).groups()
    path = os.path.join(OUT, f't{teff}g{grav}_cloudless.npz')
    if os.path.exists(path):
        z = np.load(path)
        print(f'cloudless start: our cloudless solution from {path} (RCB layer {int(z["rcb_layer"])})', flush=True)
        return z['T'], int(z['rcb_layer'])
    nc = f't{teff}g{grav}nc_m0.0_co1.0'
    db_rcb = cd.egp_rcb_layer(cd.egp_zones(nc))
    _, Tnc = cd.load_pt(nc)
    bundle, P, _ = setup(model, db_rcb, T0=Tnc)
    bundle.inputs['clouds']['profile'] = bundle.inputs['clouds']['wavenumber'] = None
    print(f'cloudless start: solving the cloudless problem from Diamondback {nc} (RCB layer {db_rcb})', flush=True)
    with CompileClock() as clock:
        out = rn.solve_rce(bundle, opacity_ck, Tnc, db_rcb, cd.adiabat, verbose=True, two_zones=True)
        wall = clock.now()[1]
    if not out['converged']:
        raise RuntimeError('the cloudless solve did not converge')
    rcb = int(out['rcb_layer'])
    np.savez(path, T=out['temperature'], P=P, rcb_layer=rcb, nstr=np.array(out['nstr']), wall=wall)
    print(f'cloudless start: solved in {wall:.1f} s, zones {out["nstr"]}, saved to {path}', flush=True)
    return out['temperature'], rcb


LABELS = dict(new='new solver (limited Newton)', zones='new solver, PICASO zone search',
              two='new solver, two-zone bracket')


def animate(models, other='new', name='cloudy_benchmark', speed=5.0, fps=10, start='f'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    try:                                     # a self-contained ffmpeg, if imageio-ffmpeg is installed
        import imageio_ffmpeg
        matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    PIC, NEW, DB = '#2563eb', '#1f2937', '#c2410c'
    tag = {'nc': '_nc', 'f': '', 'cloudless': '_cl'}[start]
    start_label = {'nc': 'cloudless Diamondback', 'f': 'Diamondback', 'cloudless': 'our cloudless solution'}[start]
    runs = {m: {s: np.load(os.path.join(OUT, f'{m}_{s}{tag}.npz'), allow_pickle=True) for s in ('picaso', other)}
            for m in models}
    t_end = max(float(r[s]['wall']) for r in runs.values() for s in r)
    fig, axs = plt.subplots(2, len(models), figsize=(4.6 * len(models), 8), layout='constrained',
                            gridspec_kw=dict(height_ratios=[1.6, 1]))
    axs = np.atleast_2d(axs)
    artists = []
    for j, m in enumerate(models):
        a, b = runs[m]['picaso'], runs[m][other]
        P = a['P']
        ax = axs[0, j]
        ax.semilogy(a['T_db'], P, color=DB, ls='--', lw=1.0, label=f'{start_label} (start)')
        ax.semilogy(a['T'], P, color=PIC, lw=0.8, alpha=0.3)
        ax.semilogy(b['T'], P, color=NEW, lw=0.8, alpha=0.3)
        lp, = ax.semilogy(a['T_db'], P, color=PIC, lw=2.0, label='PICASO climate()')
        ln, = ax.semilogy(a['T_db'], P, color=NEW, lw=1.4, label=LABELS[other])
        ax.set_ylim(P[-1], P[0])
        ax.set_xlim(min(a['T'].min(), b['T'].min()) * 0.9, max(a['T'].max(), b['T'].max()) * 1.05)
        ax.set_xlabel('T (K)')
        if j == 0:
            ax.set_ylabel('P (bar)')
        ax.set_title(m, loc='left', fontsize=10)
        ax.legend(fontsize=7, frameon=False, loc='upper right')
        tp = ax.text(0.03, 0.04, '', transform=ax.transAxes, fontsize=8, family='monospace')
        ax = axs[1, j]
        for d, c, lab in ((a, PIC, 'PICASO'), (b, NEW, other)):
            err = np.max(np.abs(d['T_hist'] - d['T'][None]) / d['T'][None], axis=1)
            ax.semilogy(d['t'], np.maximum(err, 1e-10), color=c, lw=0.8, alpha=0.25)
        cp, = ax.semilogy([], [], color=PIC, lw=1.6, marker='o', ms=2, label='PICASO')
        cn, = ax.semilogy([], [], color=NEW, lw=1.2, marker='o', ms=2, label=other)
        ax.set_xlim(0, t_end * 1.02)
        ax.set_ylim(1e-10, 2)
        ax.set_xlabel('wall time, numba compilation excluded (s)')
        if j == 0:
            ax.set_ylabel('max |T - T_final| / T_final\n(each against its own answer)')
        ax.legend(fontsize=7, frameon=False, loc='upper right')
        artists.append((a, b, lp, ln, cp, cn, tp))
    title = fig.suptitle('', fontsize=11)

    def frame(k):
        t = k * speed / fps
        for a, b, lp, ln, cp, cn, tp in artists:
            for d, line, curve in ((a, lp, cp), (b, ln, cn)):
                n = int(np.searchsorted(d['t'], t, side='right'))
                if n:
                    line.set_xdata(d['T_hist'][n - 1])
                err = np.max(np.abs(d['T_hist'][:n] - d['T'][None]) / d['T'][None], axis=1) if n else []
                curve.set_data(d['t'][:n], np.maximum(err, 1e-10))
            tp.set_text(f"PICASO {'done' if t >= float(a['wall']) else 'running'} ({float(a['wall']):.0f} s)\n"
                        f"{other:<7}{'done' if t >= float(b['wall']) else 'running'} ({float(b['wall']):.0f} s)")
        title.set_text(f'self-consistent virga clouds, start from {start_label}: wall time {t:5.1f} s '
                       f'(shown at {speed:g}x)')
        return []
    n_frames = int(np.ceil(t_end * fps / speed)) + 2 * fps
    anim = FuncAnimation(fig, frame, frames=n_frames, blit=False)
    out = os.path.join(OUT, f'{name}.mp4')
    anim.save(out, writer=FFMpegWriter(fps=fps, bitrate=2400), dpi=110)
    frame(n_frames - 1)
    fig.savefig(os.path.join(OUT, f'{name}_final.png'), dpi=130)
    print('wrote', out)


def _picaso_bounds(nstr, P):
    """PICASO's zones (nstr) as three boundary pressures [top of the upper convective zone, top
    of the window, top of the lower zone]; one zone gives three equal values."""
    n = [int(k) for k in nstr]
    if n[3] != 0:
        return np.array([P[n[1]], P[n[3]], P[n[4]]])
    return np.array([P[n[1]]] * 3)


def animate_rcb(models, name, speed=10.0, fps=10, start='cloudless'):
    """
    PICASO's climate() against the two-zone solver, per model (columns):
      (1) the T-P profile each solver holds at that wall time, with its RCB marked;
      (2) the RCB pressure against wall time: the upper zone's top (line) and, with two zones,
          the radiative window between them (band), for both solvers;
      (3) the number of levels the new solver's limited Newton is limiting (and freezing);
      (4) distance from each solver's own answer.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    PIC, NEW, LIM, FRZ, START = '#2563eb', '#1f2937', '#d97706', '#9a3412', '#9ca3af'
    tag = {'nc': '_nc', 'f': '', 'cloudless': '_cl'}[start]
    runs = {m: {k: np.load(os.path.join(OUT, f'{m}_{k}{tag}.npz'), allow_pickle=True) for k in ('picaso', 'two')}
            for m in models}
    for m, r in runs.items():
        if 'nstr_hist' not in r['picaso'] or 'bounds_hist' not in r['two']:
            raise SystemExit(f'{m}: rerun with the current benchmark_cloudy.py (no RCB/limiter history saved)')
    t_end = max(float(r[k]['wall']) for r in runs.values() for k in r)
    nm = len(models)
    fig, axs = plt.subplots(4, nm, figsize=(4.3 * nm, 11.5), layout='constrained',
                            gridspec_kw=dict(height_ratios=[1.7, 1.15, 0.45, 0.9]))
    axs = axs.reshape(4, nm)
    state = []
    for j, m in enumerate(models):
        a, b = runs[m]['picaso'], runs[m]['two']
        P = a['P']
        N = len(P)
        pa = np.array([_picaso_bounds(n, P) for n in a['nstr_hist']])             # (n_outer, 3), bar
        pb = np.exp(b['bounds_hist'])                                               # (n_iter, 3), bar
        # (1) T-P
        ax = axs[0, j]
        ax.semilogy(a['T_db'], P, color=START, ls='--', lw=1.0, label='start (our cloudless solution)')
        ax.semilogy(a['T'], P, color=PIC, lw=0.8, alpha=0.25)
        ax.semilogy(b['T'], P, color=NEW, lw=0.8, alpha=0.25)
        lp, = ax.semilogy(a['T_db'], P, color=PIC, lw=2.0, label='PICASO climate()')
        ln, = ax.semilogy(a['T_db'], P, color=NEW, lw=1.3, label='new solver (two-zone bracket)')
        rp = ax.axhline(np.nan, color=PIC, lw=0.8, ls=':')
        rn_ = ax.axhline(np.nan, color=NEW, lw=0.8, ls=':')
        ax.set_ylim(P[-1], P[0])
        lo = min(a['T'].min(), b['T'].min(), a['T_db'].min(), np.min(a['T_hist']), np.min(b['T_hist']))
        hi = max(a['T'].max(), b['T'].max(), a['T_db'].max())
        ax.set_xlim(max(lo, 0.5 * a['T'].min()) * 0.95, hi * 1.03)
        ax.set_xlabel('T (K)')
        ax.set_title(m, loc='left', fontsize=10)
        if j == 0:
            ax.set_ylabel('P (bar)')
            ax.legend(fontsize=7, frameon=False, loc='lower left')
        status = ax.text(0.97, 0.97, '', transform=ax.transAxes, fontsize=7.5, family='monospace',
                         ha='right', va='top')
        # (2) RCB against time
        ax = axs[1, j]
        ax.set_yscale('log')
        ax.set_ylim(P[-1], P[0])
        for fin, c in ((_picaso_bounds(a['nstr'], P), PIC), (np.exp(b['bounds_hist'][-1]), NEW)):
            ax.axhline(fin[0], color=c, lw=0.6, alpha=0.3)
        ra, = ax.plot([], [], color=PIC, lw=1.8, drawstyle='steps-pre', label='PICASO: top of convection')
        rb, = ax.plot([], [], color=NEW, lw=1.0, marker='.', ms=2.5, label='new: top of convection')
        ax.fill_between([], [], [], color=PIC, alpha=0.18, label='PICASO: radiative window')
        ax.fill_between([], [], [], color=NEW, alpha=0.18, label='new: radiative window')
        if j == 0:
            ax.set_ylabel('RCB pressure (bar)')
            ax.legend(fontsize=6.5, frameon=False, loc='upper right', ncol=1)
        ax.set_xlim(0, t_end * 1.02)
        # (3) limiting
        ax3 = axs[2, j]
        ax3.set_ylim(0, N)
        ax3.set_xlim(0, t_end * 1.02)
        if j == 0:
            ax3.set_ylabel('levels\nlimited')
        ax3.plot([], [], color=LIM, lw=4, label='limiting active (levels limited)')
        ax3.plot([], [], color=FRZ, lw=4, label='levels frozen (cycle across a jump of r)')
        if j == 0:
            ax3.legend(fontsize=6.5, frameon=False, loc='upper right')
        # (4) convergence
        ax4 = axs[3, j]
        ax4.set_yscale('log')
        ax4.set_ylim(1e-10, 2)
        ax4.set_xlim(0, t_end * 1.02)
        ax4.set_xlabel('wall time, numba compilation excluded (s)')
        if j == 0:
            ax4.set_ylabel('max |T - T_final| / T_final')
        for d, c in ((a, PIC), (b, NEW)):
            err = np.max(np.abs(d['T_hist'] - d['T'][None]) / d['T'][None], axis=1)
            ax4.plot(d['t'], np.maximum(err, 1e-10), color=c, lw=0.7, alpha=0.2)
        ca, = ax4.plot([], [], color=PIC, lw=1.6, marker='o', ms=2)
        cb, = ax4.plot([], [], color=NEW, lw=1.0, marker='o', ms=1.5)
        errs = {id(d): np.maximum(np.max(np.abs(d['T_hist'] - d['T'][None]) / d['T'][None], axis=1), 1e-10)
                for d in (a, b)}
        state.append(dict(a=a, b=b, P=P, pa=pa, pb=pb, lp=lp, ln=ln, rp=rp, rn=rn_, ra=ra, rb=rb,
                          ax2=axs[1, j], ax3=ax3, ca=ca, cb=cb, errs=errs, status=status, polys=[]))
    title = fig.suptitle('', fontsize=11)

    def window_band(ax, t, bounds, color, steps):
        """the radiative window (s2 < s3) as a band over the times it is open"""
        lo, hi = bounds[:, 1], bounds[:, 2]
        open_ = hi > lo * (1 + 1e-9)
        return ax.fill_between(t, lo, hi, where=open_, color=color, alpha=0.18, lw=0,
                               step='pre' if steps else 'post', interpolate=False)

    def frame(k):
        t = k * speed / fps
        for st in state:
            a, b = st['a'], st['b']
            for p in st['polys']:
                p.remove()
            st['polys'] = []
            na = int(np.searchsorted(a['t'], t, side='right'))
            nb = int(np.searchsorted(b['t'], t, side='right'))
            if na:
                st['lp'].set_xdata(a['T_hist'][na - 1])
                st['rp'].set_ydata([st['pa'][na - 1, 0]] * 2)
                ta = np.concatenate([[0.0], a['t'][:na]])
                ya = np.vstack([st['pa'][:1], st['pa'][:na]])
                st['ra'].set_data(ta, ya[:, 0])
                st['polys'].append(window_band(st['ax2'], ta, ya, PIC, True))
                st['ca'].set_data(a['t'][:na], st['errs'][id(a)][:na])
            if nb:
                st['ln'].set_xdata(b['T_hist'][nb - 1])
                st['rn'].set_ydata([st['pb'][nb - 1, 0]] * 2)
                st['rb'].set_data(b['t'][:nb], st['pb'][:nb, 0])
                st['polys'].append(window_band(st['ax2'], b['t'][:nb], st['pb'][:nb], NEW, False))
                tt = b['t'][:nb]
                st['polys'].append(st['ax3'].fill_between(tt, 0, b['limited_hist'][:nb], step='post',
                                                          color=LIM, lw=0))
                st['polys'].append(st['ax3'].fill_between(tt, 0, b['frozen_hist'][:nb], step='post',
                                                          color=FRZ, lw=0))
                st['cb'].set_data(tt, st['errs'][id(b)][:nb])
            lim = int(b['limited_hist'][nb - 1]) if nb else 0
            st['status'].set_text(
                f"PICASO {'done' if t >= float(a['wall']) else 'running'} ({float(a['wall']):.0f} s)\n"
                f"new    {'done' if t >= float(b['wall']) else 'running'} ({float(b['wall']):.0f} s)\n"
                + (f"limiting {lim} levels" if lim and t < float(b['wall']) else
                   ('limiting inactive' if t < float(b['wall']) else '')))
        title.set_text(f'PICASO climate() vs the new solver, self-consistent virga clouds, from our cloudless '
                       f'solutions: wall time {t:5.1f} s (shown at {speed:g}x)')
        return []

    n_frames = int(np.ceil(t_end * fps / speed)) + 2 * fps
    anim = FuncAnimation(fig, frame, frames=n_frames, blit=False)
    out = os.path.join(OUT, f'{name}.mp4')
    anim.save(out, writer=FFMpegWriter(fps=fps, bitrate=3000), dpi=100)
    frame(n_frames - 1)
    fig.savefig(os.path.join(OUT, f'{name}_final.png'), dpi=130)
    print('wrote', out)


def report(model, solver, P, res, ev):
    """Zones, our residual at the solution's radiative levels, and its stability there."""
    nstr = [int(k) for k in res['nstr']]
    rad = np.zeros(len(P), dtype=bool)                  # t_start's radiative levels
    rad[:nstr[1] + 1] = True
    if nstr[3] != 0:
        rad[nstr[3] + 1:nstr[4] + 1] = True
    zones = [(nstr[1], nstr[3] - 1), (nstr[4], nstr[5])] if nstr[3] != 0 else [(nstr[1], nstr[2])]
    T = np.asarray(res['T'], float)
    c = cd.adiabat.layer(T, P)[0]
    sup = (np.diff(np.log(T)) / np.diff(np.log(P)) - c) / c      # (nabla - nabla_ad) / nabla_ad per layer
    rad_layers = rad[1:].copy()
    rad_layers[:9] = False                                        # find_strat ignores the top layers
    print(f"RESULT {model} {solver}: convective layers {zones}; our residual at its T (cloud recomputed "
          f"there, Kzz from these zones): radiative-level max|r| {np.max(np.abs(ev['r'][rad])):.1e}; "
          f"max (nabla - nabla_ad)/nabla_ad in radiative layers {np.max(sup[rad_layers]):+.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model')
    ap.add_argument('--solver', choices=['picaso', 'new', 'zones', 'two'])
    ap.add_argument('--quirks', action='store_true',
                    help="zones solver: find_strat's stale adiabat and empty zone opening (saved as zones_quirks)")
    ap.add_argument('--other', default='new', help='animation: the solver shown against PICASO')
    ap.add_argument('--name', default='cloudy_benchmark', help='animation: output name')
    ap.add_argument('--animate', nargs='+')
    ap.add_argument('--animate-rcb', nargs='+', help='animation of T, the RCB and limiting against wall time')
    ap.add_argument('--speed', type=float, default=10.0, help='animation: wall seconds per video second')
    ap.add_argument('--start', default='cloudless', choices=['cloudless', 'f', 'nc'],
                    help="start from our own cloudless solution at the same Teff and g (cloudless, the "
                         "default), the model's own Diamondback profile (f) or Diamondback's cloudless "
                         "one (nc), with that profile's RCB layer")
    ap.add_argument('--reevaluate', action='store_true',
                    help='recompute the residual check of a saved --model/--solver result, without solving')
    ap.add_argument('--start-level', type=int, default=None,
                    help="new solver: the RCB search's starting level (default: Diamondback's RCB layer)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.animate_rcb:
        return animate_rcb(args.animate_rcb, args.name, speed=args.speed, start=args.start)
    if args.animate:
        return animate(args.animate, other=args.other, name=args.name, start=args.start)
    stem = f'{args.model}_m0.0_co1.0'
    if args.start == 'cloudless':
        T_cl, db_rcb = cloudless_start(args.model)
        bundle, P, T_db = setup(args.model, db_rcb, T0=T_cl)
    elif args.start == 'nc':
        teff, grav = re.match(r't(\d+)g(\d+)', args.model).groups()
        nc = f't{teff}g{grav}nc_m0.0_co1.0'
        db_rcb = cd.egp_rcb_layer(cd.egp_zones(nc))
        P_f, _ = cd.load_pt(stem)
        Pnc, Tnc = cd.load_pt(nc)
        assert np.allclose(Pnc, P_f), 'cloudless and cloudy grids differ'
        bundle, P, T_db = setup(args.model, db_rcb, T0=Tnc)
    else:
        db_rcb = cd.egp_rcb_layer(cd.egp_zones(stem))
        bundle, P, T_db = setup(args.model, db_rcb)
    tag = {'nc': '_nc', 'f': '', 'cloudless': '_cl'}[args.start]
    path = os.path.join(OUT, f'{args.model}_{args.solver}{"_quirks" if args.quirks else ""}{tag}.npz')
    if args.reevaluate:
        old = dict(np.load(path, allow_pickle=True))
        ev = evaluate(bundle, old['T'], P, old['nstr'])
        report(args.model, args.solver, P, old, ev)
        old.update(ev)
        np.savez(path, **old)
        return
    start_name = {'nc': 'Diamondback cloudless', 'f': 'Diamondback', 'cloudless': 'our cloudless solution'}[args.start]
    print(f'{args.model}: {args.solver}, start from {start_name}: T and RCB layer {db_rcb}; '
          f'saving to {path}', flush=True)
    start = db_rcb if args.start_level is None else args.start_level
    if args.solver != 'picaso':
        print(f'{args.solver} solver: starts from level {start}', flush=True)
    res = (run_picaso(bundle) if args.solver == 'picaso' else
           run_new(bundle, T_db, start, args.solver == 'zones', args.solver == 'two',
                   dict(stale_adiabat=True, open_empty=True) if args.quirks else None))
    print(f"RESULT {args.model} {args.solver}: converged {res['converged']}, wall {res['wall']:.1f} s "
          f"excluding numba compilation ({res['wall_raw']:.1f} s raw), "
          f"RCB layer {res['rcb_layer']}, {len(res['t'])} recorded iterates", flush=True)
    ev = evaluate(bundle, res['T'], P, res['nstr'])           # the cloud's Kzz from the solution's own zones
    report(args.model, args.solver, P, res, ev)
    np.savez(path, model=args.model, solver=args.solver, P=P,
             T_db=T_db, db_rcb=db_rcb, start_level=start, **res, **ev)


if __name__ == '__main__':
    main()
