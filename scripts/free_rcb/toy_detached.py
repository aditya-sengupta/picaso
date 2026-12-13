"""
Grey-diffusion test problem for two convective zones (detached convection), with no PICASO fluxes.

The atmosphere is grey, in the diffusion limit, with an opacity bump standing in for a cloud deck:

    kappa(P) = kappa0 (P / 1 bar)^alpha [1 + A exp(-1/2 ((ln P - ln Pc) / w)^2)],   tau = int kappa dP

(gravity absorbed into kappa0). Away from the bump, the radiative gradient grows with depth and
the deep atmosphere is convective. Inside the bump, the radiative gradient is steep (an upper
convective zone). Just below it, tau is dominated by the bump's integral while kappa P is small
again, so the gradient is shallow (a radiative window) until the deep zone begins.

The residual has RCBPressureSystem's `fr` interface and FluxResidual's layout and sign, in units
of the total flux sigma Teff^4:

    r[0]   = T_0^4 / (3/4 Teff^4 (tau_0 + 2/3)) - 1                      (top boundary, Eddington)
    r[i+1] = 4/3 (T_{i+1}^4 - T_i^4) / (dtau_i Teff^4) - 1                (layer i: F_rad / F - 1)

so in a layer on the adiabat, r < 0 means convection carries a positive flux, and r > 0 means
radiation alone would carry more than the total (the layer could be radiative). The adiabat is
nabla_ad = 2/7 everywhere.

usage: python toy_detached.py [--check] [--sweep] [--plot]
"""
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings('ignore')
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import picaso.rcb_nlp as rn  # noqa: E402

NABLA_AD = 2.0 / 7.0
VERBOSE = True               # solver trajectories printed as they run (--quiet turns them off)
G_TOL = 1e-7                 # as solve_rce; the top layers (dtau ~ 1e-7) put the floor near 1e-9
TEFF = 400.0                  # low enough that an adiabat from 0.05 bar stays under T_MAX at 100 bar


class GreyResidual:
    """Grey diffusion flux residual r(T) (see the module docstring) and its exact Jacobian."""

    def __init__(self, A=30.0, Pc=0.3, w=0.3, alpha=0.5, kappa0=1.0, N=91, P_top=1e-4, P_bot=100.0):
        self.params = dict(A=A, Pc=Pc, w=w, alpha=alpha, kappa0=kappa0)
        self.lnP = np.linspace(np.log(P_top), np.log(P_bot), N)
        self.pressure = np.exp(self.lnP)
        self.nlevel = N
        P = self.pressure
        kap = kappa0 * P ** alpha * (1.0 + A * np.exp(-0.5 * ((self.lnP - np.log(Pc)) / w) ** 2))
        kP = kap * P                                            # d tau / d ln P
        tau0 = kappa0 * P[0] ** (1 + alpha) / (1 + alpha)       # above the top level (no bump there)
        self.dtau = 0.5 * (kP[1:] + kP[:-1]) * np.diff(self.lnP)
        self.tau = tau0 + np.concatenate([[0.0], np.cumsum(self.dtau)])

    def T_radiative(self):
        """Radiative equilibrium (r = 0 everywhere): T^4 = 3/4 Teff^4 (tau + 2/3)."""
        return TEFF * (0.75 * (self.tau + 2.0 / 3.0)) ** 0.25

    def __call__(self, T, **kw):
        x = (np.asarray(T, float) / TEFF) ** 4
        return np.concatenate([[x[0] / (0.75 * (self.tau[0] + 2.0 / 3.0)) - 1.0],
                               4.0 / 3.0 * np.diff(x) / self.dtau - 1.0])

    def jacobian(self, T, method=None, **kw):
        T = np.asarray(T, float)
        dx = 4.0 * T ** 3 / TEFF ** 4
        N = len(T)
        J = np.zeros((N, N))
        J[0, 0] = dx[0] / (0.75 * (self.tau[0] + 2.0 / 3.0))
        i = np.arange(N - 1)
        J[i + 1, i + 1] = 4.0 / 3.0 * dx[1:] / self.dtau
        J[i + 1, i] = -4.0 / 3.0 * dx[:-1] / self.dtau
        return J


class CloudyGreyResidual(GreyResidual):
    """
    GreyResidual with a cloud deck that follows the temperature, as a condensate cloud does:

        kappa = kappa0 (P / 1 bar)^alpha + A g(u),   u = ln(Tc(P) / T) / delta,   Tc(P) = Tc0 (P / 1 bar)^gamma,
        g(u) = exp(-u / U) / (1 + exp(-u))

    u > 0 where the gas is colder than the condensation curve (cloud), u < 0 below the cloud base.
    g rises across the base (width delta in ln T) and decays above it (U), so the deck sits just
    above where T crosses Tc, and moves with T. tau_0 (top) keeps only the gas part. The Jacobian
    includes d(dtau)/dT.
    """

    def __init__(self, A=30.0, Tc0=380.0, gamma=0.05, delta=0.03, U=3.0, **kw):
        super().__init__(A=0.0, **kw)
        self.params.update(A=A, Tc0=Tc0, gamma=gamma, delta=delta, U=U, cloud=True)
        self.Tc = Tc0 * self.pressure ** gamma
        self.kgas = self.params['kappa0'] * self.pressure ** self.params['alpha']

    def _kappa(self, T):
        p = self.params
        u = np.log(self.Tc / T) / p['delta']
        e = np.exp(-np.clip(u, -50, 50))
        g = np.exp(-u / p['U']) / (1.0 + e)
        dg_du = g * (-1.0 / p['U'] + e / (1.0 + e))
        return self.kgas + p['A'] * g, p['A'] * dg_du * (-1.0 / (p['delta'] * T))   # kappa, d kappa / dT

    def opd(self, T):
        """Cloud optical depth per layer."""
        k, _ = self._kappa(np.asarray(T, float))
        kc = (k - self.kgas) * self.pressure
        return 0.5 * (kc[1:] + kc[:-1]) * np.diff(self.lnP)

    def _dtau(self, T):
        k, dk = self._kappa(T)
        w = 0.5 * np.diff(self.lnP)
        kP, dkP = k * self.pressure, dk * self.pressure
        return w * (kP[1:] + kP[:-1]), w * dkP[:-1], w * dkP[1:]      # dtau, d/dT_i, d/dT_{i+1}

    def T_radiative(self):
        """Radiative equilibrium with the cloud at its own T (fixed-point iteration)."""
        T = super().T_radiative()
        for _ in range(200):
            dtau, _, _ = self._dtau(T)
            tau = self.tau[0] + np.concatenate([[0.0], np.cumsum(dtau)])
            T_new = TEFF * (0.75 * (tau + 2.0 / 3.0)) ** 0.25
            if np.max(np.abs(T_new / T - 1)) < 1e-12:
                break
            T = 0.5 * (T + T_new)
        return T

    def __call__(self, T, **kw):
        T = np.asarray(T, float)
        self.dtau = self._dtau(T)[0]
        return super().__call__(T)

    def jacobian(self, T, method=None, **kw):
        T = np.asarray(T, float)
        dtau, dlo, dhi = self._dtau(T)
        self.dtau = dtau
        J = super().jacobian(T)
        x = (T / TEFF) ** 4
        q = -4.0 / 3.0 * np.diff(x) / dtau ** 2                         # d r_{i+1} / d dtau_i
        i = np.arange(len(T) - 1)
        J[i + 1, i] += q * dlo
        J[i + 1, i + 1] += q * dhi
        return J


class ConstantAdiabat:
    """nabla_ad = 2/7 in every layer, with zero derivatives (RCBPressureSystem's adiabat interface)."""

    def layer(self, T, P):
        n = len(T) - 1
        return np.full(n, NABLA_AD), np.zeros(n), np.zeros(n)


def make_system(cloud=False, **kw):
    fr = CloudyGreyResidual(**kw) if cloud else GreyResidual(**kw)
    return rn.RCBPressureSystem(fr, ConstantAdiabat()), fr


def check(verbose=True):
    """Jacobian against finite differences, and the single-zone bracket on the toy."""
    system, fr = make_system()
    T = fr.T_radiative() * (1 + 0.05 * np.sin(np.arange(fr.nlevel)))
    J = fr.jacobian(T)
    h = 1e-6
    Jfd = np.stack([(fr(T * (1 + h * (np.arange(fr.nlevel) == j))) - fr(T * (1 - h * (np.arange(fr.nlevel) == j))))
                    / (2 * h * T[j]) for j in range(fr.nlevel)], axis=1)
    print(f'toy Jacobian vs FD: max rel error {np.max(np.abs(J - Jfd)) / np.max(np.abs(J)):.1e}')
    lnT, s, info = rn.solve_rcb_pressure(system, np.log(fr.T_radiative()), fr.lnP[rn.SHALLOW_START], G_tol=G_TOL,
                                         verbose=verbose)
    d, f, r = system.stability(lnT, s)
    conv = f <= 0
    print(f'single-zone bracket: RCB at {np.exp(s):.4g} bar (layer {info["rcb_layer"]}); '
          f'max r over convective layers {np.max(r[1:][conv]):+.3f} (> 0: a layer that could be radiative)')
    return system, fr, lnT, s


def check_window(system, fr, lnT, s1):
    """dG/ds for each boundary against finite differences; s2 = s3 reproduces one RCB exactly."""
    lnP = fr.lnP
    G1 = system.residual(lnT, s1)
    system.set_window([s1, lnP[60], lnP[60]], moving=0)
    print(f'window with s2 = s3: max|G - G(one RCB)| {np.max(np.abs(system.residual(lnT, s1) - G1)):.1e}')
    bounds = [s1 + 0.3 * (lnP[50] - lnP[49]), lnP[60] + 0.4 * (lnP[61] - lnP[60]), lnP[70] + 0.6 * (lnP[71] - lnP[70])]
    for slot in range(3):
        system.set_window(bounds, moving=slot)
        s, h = bounds[slot], 1e-6
        _, _, Gs = system.jacobian(lnT, s)
        fd = (system.residual(lnT, s + h) - system.residual(lnT, s - h)) / (2 * h)
        print(f'dG/ds{slot + 1} vs FD: max abs error {np.max(np.abs(Gs - fd)):.1e} (scale {np.max(np.abs(Gs)):.1e})')
    system.set_window(None)


def run_two_zones(verbose=None, **kw):
    verbose = VERBOSE if verbose is None else verbose
    system, fr = make_system(**kw)
    t0 = time.perf_counter()
    lnT, bounds, info = rn.solve_rcb_two_zones(system, np.log(fr.T_radiative()), fr.lnP[rn.SHALLOW_START],
                                               G_tol=G_TOL, verbose=verbose)
    info['wall'] = time.perf_counter() - t0
    return system, fr, lnT, bounds, info


def zone_mask(nstr, N):
    """Convective layers of a PICASO-layout nstr (as RCBPressureSystem.set_zones)."""
    conv = np.zeros(N - 1, dtype=bool)
    if nstr[3] != 0:
        conv[nstr[1]:nstr[3]] = True
        conv[nstr[4]:nstr[5] + 1] = True
    else:
        conv[nstr[1]:nstr[2] + 1] = True
    return conv


def consistency(system, lnT, conv):
    """(max r over convective layers, max nabla - nabla_ad over radiative layers) for 0/1 zones."""
    T = np.exp(lnT)
    r = system.fr(T)
    d = np.diff(lnT) / system.dlnP - NABLA_AD
    return (float(np.max(r[1:][conv])) if conv.any() else -np.inf,
            float(np.max(d[~conv])) if (~conv).any() else -np.inf)


def solve_fixed(system, conv_nstr, lnT0):
    """Root with fixed zones; (lnT, max|G|)."""
    system.set_zones(conv_nstr)
    try:
        lnT, info = system.solve(0.0, lnT0, tol=1e-9, max_iter=60, broyden=True)
    finally:
        system.set_zones(None)
    return lnT, info['max_abs_G']


def reference(system, lnT_guess, nstr, span=4, tol=1e-6):
    """
    Exhaustive search over the window: every one-zone configuration with its RCB k1 within +-span
    levels of the answer's, and every two-zone configuration with that k1 and any window
    (upper zone k1..k2-1, radiative k2..k3-1, deep zone from k3, k1 < k2 < k3 <= N-2), whatever
    the answer was. A configuration is valid if its root
    converges, every radiative layer is stable and every convective layer has r <= tol. Returns the
    valid configuration with the most radiative layers (ties: deepest boundaries), with the count
    of configurations tried.
    """
    N = system.N
    k1 = nstr[1]
    cands = set()
    for a in range(k1 - span, k1 + span + 1):
        cands.add((0, a, N - 2, 0, 0, 0))
        for b in range(a + 1, N - 2):
            for c in range(b + 1, N - 1):
                if a >= 1:
                    cands.add((0, a, b, b, c, N - 2))
    best, n_tried = None, 0
    for c in sorted(cands):
        if c[1] < 1:
            continue
        n_tried += 1
        lnT, G = solve_fixed(system, c, lnT_guess)
        if G > 1e-7:
            continue
        conv = zone_mask(c, N)
        mr, md = consistency(system, lnT, conv)
        if mr <= tol and md <= tol:
            key = (int((~conv).sum()), c[4] if c[3] else c[1], c[1])
            if best is None or key > best[0]:
                best = (key, c, lnT)
    return (best[1], best[2], n_tried) if best else (None, None, n_tried)


def run_zone_search(system, fr, start=85):
    """PICASO's find_strat search with limited Newton (rn.solve_zones) from radiative equilibrium."""
    t0 = time.perf_counter()
    n0 = system.n_jac
    lnT, nstr, info = rn.solve_zones(system, np.log(fr.T_radiative()), [0, start, fr.nlevel - 2, 0, 0, 0],
                                     G_tol=G_TOL, verbose=VERBOSE)
    system.set_zones(None)
    return lnT, tuple(int(k) for k in nstr), dict(info, wall=time.perf_counter() - t0, jacobians=system.n_jac - n0)


def sweep(As, **kw):
    """The two-zone bracket, the zone search and the local exhaustive reference for each A."""
    rows = []
    for A in As:
        system, fr, lnT, bounds, info = run_two_zones(A=A, **kw)
        nstr = info['nstr']
        row = dict(A=A, new=dict(nstr=nstr, bounds=bounds, lnT=lnT, two=info['two_zones'],
                                 max_r=info['max_r_conv'], max_d=info['max_dnabla_rad'], wall=info['wall'],
                                 solves=info['newton_solves'], its=info['newton_its'], note=info['note'],
                                 bracket=info['bracket'], step1=info['step1']))
        ref, lnT_ref, n_tried = reference(system, lnT, nstr)
        row['ref'] = dict(nstr=ref, lnT=lnT_ref, tried=n_tried)
        try:
            lnT_z, nstr_z, inf_z = run_zone_search(system, fr)
            mr, md = consistency(system, lnT_z, zone_mask(nstr_z, fr.nlevel))
            row['zones'] = dict(nstr=nstr_z, lnT=lnT_z, max_r=mr, max_d=md, wall=inf_z['wall'],
                                solves=inf_z['newton_solves'], its=inf_z['newton_its'])
        except RuntimeError as e:
            row['zones'] = dict(nstr=None, error=str(e))
        z = row['zones']
        print(f"A {A:6.1f}: new {nstr} ({info['note']}; r {info['max_r_conv']:+.1e}, d {info['max_dnabla_rad']:+.1e}; "
              f"{info['newton_solves']} solves) | reference {ref} ({n_tried} tried) | zone search "
              f"{z['nstr']}" + (f" (r {z['max_r']:+.1e}, d {z['max_d']:+.1e}; {z['solves']} solves)" if z['nstr'] else
                                f" ({z.get('error')})"), flush=True)
        rows.append(row)
    return rows


NEW, ZONES, REF, GREY, INK, MUTED = '#257de0', '#f47230', '#191919', '#9c9c9c', '#191919', '#666666'


def _boundaries(nstr, lnP):
    """Pressures (bar) of the zone boundaries of an nstr: (top, upper-zone bottom, deep top) or one."""
    if nstr is not None and nstr[3] == 0:
        nstr = (0, nstr[1], nstr[2], 0, 0, 0)
    if nstr is None:
        return (np.nan, np.nan, np.nan)
    P = np.exp(lnP)
    if nstr[3] != 0:
        return (P[nstr[1]], P[nstr[3]], P[nstr[4]])
    return (P[nstr[1]], np.nan, np.nan)


def plot(path_npy, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                         'legend.frameon': False, 'lines.linewidth': 2})
    data = np.load(path_npy, allow_pickle=True).item()
    system, fr, lnT, bounds, info = run_two_zones(A=30.0)
    P, lnP = fr.pressure, fr.lnP
    Pl = np.sqrt(P[1:] * P[:-1])
    conv = zone_mask(info['nstr'], fr.nlevel)
    lnT1, s1 = info['step1']['lnT'], info['step1']['s1']
    conv1 = Pl > np.exp(s1)

    fig = plt.figure(figsize=(15, 9.2))
    gs = fig.add_gridspec(2, 4, hspace=0.4, wspace=0.42)

    def shade(ax, mask, color, alpha):
        for i in np.flatnonzero(mask):
            ax.axhspan(P[i], P[i + 1], color=color, alpha=alpha, lw=0)

    # (a) T-P
    ax = fig.add_subplot(gs[0, 0])
    shade(ax, conv, NEW, 0.12)
    ax.semilogy(fr.T_radiative(), P, color=GREY, ls='--', lw=1.2, label='radiative equilibrium')
    ax.semilogy(np.exp(lnT1), P, color=GREY, lw=1.6, label='step 1: one RCB')
    ax.semilogy(np.exp(lnT), P, color=NEW, label='two zones (this method)')
    ax.set_ylim(P[-1], P[0]); ax.set_xlabel('T (K)'); ax.set_ylabel('P (bar)')
    ax.set_title('(a) T-P: A = 30, Pc = 0.3 bar')
    ax.legend(loc='upper right', fontsize=8)
    ax.text(0.97, 0.03, 'shaded: convective layers', transform=ax.transAxes, ha='right', color=MUTED, fontsize=8)

    # (b) r per layer
    ax = fig.add_subplot(gs[0, 1])
    shade(ax, conv, NEW, 0.12)
    r1, r2 = fr(np.exp(lnT1))[1:], fr(np.exp(lnT))[1:]
    ax.semilogy(np.where(conv1, r1, np.nan), Pl, color=GREY, lw=1.6, marker='o', ms=3, label='step 1, convective layers')
    ax.semilogy(np.where(conv, r2, np.nan), Pl, color=NEW, marker='o', ms=3, label='two zones, convective layers')
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_ylim(P[-1], P[0]); ax.set_xlim(-1.2, 6)
    ax.set_xlabel('r = F_rad / F - 1  (> 0: negative convective flux)')
    ax.set_title('(b) r in convective layers')
    ax.legend(loc='lower right', fontsize=8)
    ax.annotate('step 1 leaves these layers\nconvective with r up to +5:\nthe window is opened here',
                xy=(5.0, Pl[59]), xytext=(1.6, 0.03), fontsize=8, color=MUTED,
                arrowprops=dict(arrowstyle='->', color=MUTED, lw=0.8))

    # (c) nabla - nabla_ad
    ax = fig.add_subplot(gs[0, 2])
    shade(ax, conv, NEW, 0.12)
    d1 = np.diff(lnT1) / np.diff(lnP) - NABLA_AD
    d2 = np.diff(lnT) / np.diff(lnP) - NABLA_AD
    ax.semilogy(np.where(~conv1, d1, np.nan), Pl, color=GREY, lw=1.6, label='step 1, radiative layers')
    ax.semilogy(np.where(~conv, d2, np.nan), Pl, color=NEW, marker='o', ms=2.5, label='two zones, radiative layers')
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_ylim(P[-1], P[0]); ax.set_xlim(-0.3, 0.05)
    ax.set_xlabel('nabla - nabla_ad in radiative layers')
    ax.set_title('(c) radiative layers stay stable')
    ax.legend(loc='lower left', fontsize=8)

    # (d) bracket trace
    ax = fig.add_subplot(gs[0, 3])
    names = {0: 's1 (RCB)', 1: 's2 (window top)', 2: 's3 (window bottom)'}
    marks = {'good': ('o', NEW), 'r<0': ('s', GREY), 'unstable': ('x', ZONES), 'too deep': ('x', ZONES),
             'failed': ('x', ZONES), 'stays': ('s', GREY), 'inside': ('d', NEW)}
    for n, (slot, m, v) in enumerate(info['bracket']):
        if not isinstance(m, (int, np.integer)):
            continue
        mk, c = marks.get(v, ('.', MUTED))
        ax.semilogy(n, P[m], marker=mk, color=c, ls='none', ms=6, mfc='none' if mk == 's' else c)
    for slot, b in zip(range(3), info['bounds']):
        ax.axhline(np.exp(b), color=NEW, lw=0.8, ls=':')
        ax.text(1.02, np.exp(b), names[slot], fontsize=7.5, color=INK, ha='left', va='center',
                transform=ax.get_yaxis_transform())
    for v, lab in (('good', 'good: boundary can move on'), ('r<0', 'stable, next layer r < 0: stops'),
                   ('unstable', 'a radiative layer unstable')):
        mk, c = marks[v]
        ax.plot([], [], marker=mk, color=c, ls='none', mfc='none' if mk == 's' else c, label=lab)
    ax.set_ylim(P[-1], P[0]); ax.set_xlabel('trial (in order)'); ax.set_ylabel('trial level P (bar)')
    ax.set_title(f'(d) bracket trials: {info["newton_solves"]} Newton solves')
    ax.legend(loc='lower left', fontsize=7.5)

    # (e), (f) boundaries over the sweeps
    for col, key, xlab, title in ((0, 'A', 'bump amplitude A (Pc = 0.3 bar)', '(e) zone boundaries vs bump strength'),
                                  (1, 'Pc', 'bump pressure Pc (bar), A = 30', '(f) zone boundaries vs bump depth')):
        ax = fig.add_subplot(gs[1, col])
        rows = data[key]
        x = np.array([r['A'] if key == 'A' else r['Pc'] for r in rows])
        for meth, c, mk, lab, kw in (('new', NEW, 'o', 'this method', dict(ls='-', ms=4)),
                                     ('zones', ZONES, 'x', 'PICASO zone search', dict(ls='none', ms=6)),
                                     ('ref', REF, 'o', 'exhaustive reference', dict(ls='none', ms=9, mfc='none', mew=0.9))):
            B = np.array([_boundaries(r[meth]['nstr'], lnP) for r in rows])
            for j in range(3):
                ax.plot(x, B[:, j], color=c, marker=mk, label=lab if j == 0 else None, lw=1.5, **kw)
        ax.set_yscale('log'); ax.set_ylim(P[-1], 0.01)
        if key == 'Pc':
            ax.set_xscale('log')
        ax.set_xlabel(xlab); ax.set_ylabel('boundary P (bar)'); ax.set_title(title)
        ax.legend(loc='lower right' if key == 'A' else 'lower left', fontsize=8)

    # (g) consistency: max r over convective layers
    ax = fig.add_subplot(gs[1, 2])
    allrows = data['A'] + data['Pc']
    lab = [f"A={r['A']:.0f}" for r in data['A']] + [f"Pc={r['Pc']:.2g}" for r in data['Pc']]
    xs = np.arange(len(allrows))
    ax.plot(xs, [r['new']['max_r'] for r in allrows], color=NEW, marker='o', ms=4, lw=1.2, label='this method')
    ax.plot(xs, [r['zones'].get('max_r', np.nan) for r in allrows], color=ZONES, marker='x', ms=6, lw=0, label='PICASO zone search')
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(len(data['A']) - 0.5, color=GREY, lw=0.8)
    ax.text(len(data['A']) / 2, 0.97, 'A sweep', transform=ax.get_xaxis_transform(), ha='center', color=MUTED, fontsize=8)
    ax.text(len(data['A']) + len(data['Pc']) / 2, 0.97, 'Pc sweep', transform=ax.get_xaxis_transform(), ha='center', color=MUTED, fontsize=8)
    ax.set_xticks([])
    ax.set_xlabel('sweep instance'); ax.set_ylabel('max r over convective layers (> 0: negative flux)')
    ax.set_title('(g) worst convective layer')
    ax.legend(loc='lower left', fontsize=8)

    # (h) agreement and cost
    ax = fig.add_subplot(gs[1, 3])
    def same(a, b):                              # the same convective layers (nstr can carry stale entries)
        return a is not None and b is not None and np.array_equal(zone_mask(a, fr.nlevel), zone_mask(b, fr.nlevel))
    agree_new = sum(same(r['new']['nstr'], r['ref']['nstr']) for r in allrows)
    agree_z = sum(same(r['zones']['nstr'], r['ref']['nstr']) for r in allrows)
    bars = ax.bar([0, 1], [agree_new, agree_z], color=[NEW, ZONES], width=0.6)
    for b, v in zip(bars, (agree_new, agree_z)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f'{v} / {len(allrows)}', ha='center', color=INK, fontsize=9)
    ax.set_xticks([0, 1], ['this method', 'PICASO\nzone search'])
    ax.set_ylim(0, len(allrows) * 1.15); ax.set_ylabel('instances matching the reference')
    sv_new = np.median([r['new']['solves'] for r in allrows])
    sv_z = np.median([r['zones'].get('solves', np.nan) for r in allrows])
    ax.set_title('(h) same zones as the reference')
    ax.text(0.5, 0.96, f'median Newton solves: {sv_new:.0f} (this method), {sv_z:.0f} (zone search)',
            transform=ax.transAxes, ha='center', color=MUTED, fontsize=8)
    fig.suptitle('Two convective zones from the bracketing solver on a grey toy atmosphere '
                 '(RCB bracket, then a radiative window bisected inside the convective zone)', fontsize=11, x=0.08, ha='left')
    fig.savefig(out_png, dpi=140, bbox_inches='tight')
    print('wrote', out_png)


CLOUDY_GRID = [dict(cloud=True, delta=d, U=U, Tc0=Tc0, A=A) for d in (0.05, 0.1) for U in (3.0, 8.0)
               for Tc0 in (540.0, 580.0, 620.0, 680.0) for A in (3.0, 10.0, 30.0)]


def verdict(max_r, max_d):
    """'unstable' (a radiative layer > 2% superadiabatic: wrong by find_strat's own rule), 'r>0' (a
    convective layer needing negative convective flux), or 'ok'."""
    if not np.isfinite(max_d):
        return 'failed'
    if max_d / NABLA_AD > 0.02:
        return 'unstable'
    if max_r > 1e-6 or max_d > 1e-6:
        return 'r>0'
    return 'ok'


def cloudy_sweep():
    """The cloud-following toy: both methods from a deep or radiative start and from the cloudless RCE."""
    s0, f0 = make_system(A=0.0)
    lnT_nc, _, inf_nc = rn.solve_rcb_pressure(s0, np.log(f0.T_radiative()), f0.lnP[rn.SHALLOW_START], G_tol=G_TOL)
    k_nc = inf_nc['rcb_layer']
    rows = []
    for kw in CLOUDY_GRID:
        row = dict(kw=kw)
        for start in ('rad', 'nc'):
            system, fr = make_system(**kw)
            lnT0 = np.log(fr.T_radiative()) if start == 'rad' else lnT_nc
            t0 = time.perf_counter()
            try:
                lnT, bounds, info = rn.solve_rcb_two_zones(system, lnT0, fr.lnP[rn.SHALLOW_START], G_tol=G_TOL,
                                                           verbose=VERBOSE)
                row[f'new_{start}'] = dict(nstr=info['nstr'], lnT=lnT, max_r=info['max_r_conv'],
                                           max_d=info['max_dnabla_rad'], solves=info['newton_solves'],
                                           wall=time.perf_counter() - t0)
            except RuntimeError as e:
                row[f'new_{start}'] = dict(nstr=None, max_r=np.nan, max_d=np.nan, error=str(e))
        for tol, (subad, sup) in (('picaso', (0.98, 0.02)), ('strict', (1.0, 0.0))):
            rn.SUBAD, rn.SUPER = subad, sup
            for start in ('deep', 'nc'):
                system, fr = make_system(**kw)
                lnT0, k0 = (np.log(fr.T_radiative()), 85) if start == 'deep' else (lnT_nc, k_nc)
                try:
                    lnT, nstr, info = rn.solve_zones(system, lnT0, [0, k0, fr.nlevel - 2, 0, 0, 0], G_tol=G_TOL,
                                                     verbose=VERBOSE)
                    system.set_zones(None)
                    nstr = tuple(int(k) for k in nstr)
                    mr, md = consistency(system, lnT, zone_mask(nstr, fr.nlevel))
                    row[f'zones_{tol}_{start}'] = dict(nstr=nstr, lnT=lnT, max_r=mr, max_d=md,
                                                       solves=info['newton_solves'])
                except RuntimeError as e:
                    system.set_zones(None)
                    row[f'zones_{tol}_{start}'] = dict(nstr=None, max_r=np.nan, max_d=np.nan, error=str(e))
        rn.SUBAD, rn.SUPER = 0.98, 0.02
        print(' | '.join(f"{k} {verdict(v['max_r'], v['max_d'])}" for k, v in row.items() if k != 'kw'), flush=True)
        rows.append(row)
    return dict(rows=rows, lnT_nc=lnT_nc, k_nc=k_nc)


def plot_cloudy(path_npy, out_png):
    """Outcome of each method and start on the cloud-following toy, with the worst zone-search case."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                         'legend.frameon': False, 'lines.linewidth': 2})
    data = np.load(path_npy, allow_pickle=True).item()
    rows = data['rows']
    cols = [('new_rad', 'this\nmethod\nrad.'), ('new_nc', 'this\nmethod\ncloudless'),
            ('zones_picaso_deep', 'zone\nsearch\ndeep'), ('zones_picaso_nc', 'zone\nsearch\ncloudless'),
            ('zones_strict_deep', 'strict\nzone s.\ndeep'), ('zones_strict_nc', 'strict\nzone s.\ncloudless')]
    xnote = ('start: rad. = radiative equilibrium, deep = RCB at level 85, cloudless = the cloud-free RCE; '
             'strict = SUBAD 1, SUPER 0')
    fig = plt.figure(figsize=(15, 5.2))
    gs = fig.add_gridspec(1, 3, wspace=0.32, width_ratios=[1.25, 1.25, 1])

    # (a) outcomes
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(cols))
    ok = np.array([sum(verdict(r[k]['max_r'], r[k]['max_d']) == 'ok' for r in rows) for k, _ in cols])
    rp = np.array([sum(verdict(r[k]['max_r'], r[k]['max_d']) == 'r>0' for r in rows) for k, _ in cols])
    un = np.array([sum(verdict(r[k]['max_r'], r[k]['max_d']) in ('unstable', 'failed') for r in rows) for k, _ in cols])
    colors = [NEW if k.startswith('new') else ZONES for k, _ in cols]
    ax.bar(x, ok, color=colors, width=0.62)
    ax.bar(x, rp, bottom=ok, color='white', edgecolor=colors, hatch='///', width=0.62, lw=1)
    for xi, o in zip(x, ok):
        ax.text(xi, o + 0.6, f'{o}', ha='center', color=INK, fontsize=9)
    ax.set_xticks(x, [c for _, c in cols], fontsize=8)
    ax.set_ylim(0, len(rows) * 1.32)
    ax.set_ylabel(f'consistent answers (of {len(rows)})')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=MUTED, label='consistent: stable radiative, convective flux >= 0'),
                       Patch(facecolor='white', edgecolor=MUTED, hatch='///', label='a convective layer with r > 0')],
              loc='upper right', fontsize=7.5)
    ax.set_title('(a) cloud-following toy: 48 cloud settings')

    # (b) how wrong: max r over convective layers
    ax = fig.add_subplot(gs[0, 1])
    for xi, (k, _) in enumerate(cols):
        v = np.array([r[k]['max_r'] for r in rows], float)
        jitter = (np.arange(len(v)) % 7 - 3) * 0.05
        ax.plot(xi + jitter, v, ls='none', marker='o', ms=3.5, color=colors[xi], alpha=0.8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_yscale('symlog', linthresh=0.01)
    ax.set_xticks(x, [c for _, c in cols], fontsize=8)
    ax.set_ylabel('max r over convective layers (> 0: negative convective flux)')
    ax.set_title('(b) size of the violation, per setting')

    # (c) the worst zone-search case
    worst = max(rows, key=lambda r: r['zones_picaso_nc']['max_r'])
    kw = worst['kw']
    system, fr = make_system(**kw)
    P = fr.pressure
    ax = fig.add_subplot(gs[0, 2])
    for key, c, lab in (('new_rad', NEW, 'this method'), ('zones_picaso_nc', ZONES, 'zone search, cloudless start')):
        d = worst[key]
        conv = zone_mask(d['nstr'], fr.nlevel)
        T = np.exp(d['lnT'])
        ax.semilogy(T, P, color=c, label=lab)
        for i in np.flatnonzero(conv):
            ax.plot([T[i], T[i + 1]], [P[i], P[i + 1]], color=c, lw=5, alpha=0.25, solid_capstyle='butt')
    ax.semilogy(np.exp(data['lnT_nc']), P, color=GREY, ls='--', lw=1.2, label='cloudless start')
    ax.semilogy(fr.Tc, P, color=GREY, ls=':', lw=1.2, label='condensation curve')
    ax.set_ylim(P[-1], P[0]); ax.set_xlabel('T (K)'); ax.set_ylabel('P (bar)')
    ax.legend(loc='upper right', fontsize=7.5)
    ax.text(0.03, 0.03, 'thick: convective layers', transform=ax.transAxes, color=MUTED, fontsize=8)
    ax.set_title(f"(c) worst case: zone search r = {worst['zones_picaso_nc']['max_r']:+.1f}")
    fig.text(0.08, -0.02, xnote, fontsize=8, color=MUTED)
    fig.suptitle('The cloud deck follows T: find_strat only grows zones upward, so from a start whose RCB is too '
                 'shallow it cannot recover', fontsize=11, x=0.08, ha='left')
    fig.savefig(out_png, dpi=140, bbox_inches='tight')
    print('wrote', out_png)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--quiet', action='store_true', help='no per-iteration solver output')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--plot', action='store_true')
    ap.add_argument('--cloudy', action='store_true', help='the cloud-following toy (cloudy_sweep)')
    args = ap.parse_args()
    VERBOSE = not args.quiet
    if args.check:
        check_window(*check(verbose=False))
    if args.run:
        _, _, _, bounds, info = run_two_zones(verbose=True)
        print(info['note'], info['nstr'], f"{info['wall']:.2f} s, {info['newton_solves']} Newton solves")
    if args.sweep:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures', 'toy_detached')
        os.makedirs(out, exist_ok=True)
        rows_A = sweep(np.linspace(0, 120, 25))
        print('--- bump pressure, A = 30')
        rows_P = []
        for Pc in np.geomspace(0.02, 5.0, 17):
            r = sweep([30.0], Pc=Pc)[0]
            r['Pc'] = Pc
            rows_P.append(r)
        np.save(os.path.join(out, 'sweep.npy'), np.array(dict(A=rows_A, Pc=rows_P), dtype=object),
                allow_pickle=True)
    if args.cloudy:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures', 'toy_detached')
        os.makedirs(out, exist_ok=True)
        np.save(os.path.join(out, 'cloudy_sweep.npy'), np.array(cloudy_sweep(), dtype=object), allow_pickle=True)
    if args.plot:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures', 'toy_detached')
        plot(os.path.join(out, 'sweep.npy'), os.path.join(out, 'toy_detached.png'))
        if os.path.exists(os.path.join(out, 'cloudy_sweep.npy')):
            plot_cloudy(os.path.join(out, 'cloudy_sweep.npy'), os.path.join(out, 'toy_cloudy.png'))
