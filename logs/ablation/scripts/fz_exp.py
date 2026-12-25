"""
Radiative-convective equilibrium with virga clouds, the convective zones free, and PICASO's Kzz.

Every layer is either radiative (flux balance r = 0, and nabla <= nabla_ad) or convective (nabla = nabla_ad, and r <= 0:
convection carries flux upward). Each Newton iteration linearizes r and nabla - nabla_ad once and solves the linearized problem
together with those conditions (lcp), so the temperatures and the zones converge together; there is no search over zones.

The clouds' Kzz comes from PICASO's get_kzz with the net flux of the *cloudy* atmosphere, as in climate.profile. (rcb_nlp.VirgaClouds
uses the clear-sky flux, which is a different problem: 6% in T for t900g316f4.) The cloud then depends on the fluxes and the
fluxes on the cloud, a loop that repeated substitution does not converge, so it is solved in the same Newton iteration:
- unknowns: x = ln T at the levels, and w = (-r)^(1/3) in the convective layers. Kzz goes as the cube root of the convective flux,
  -r, so r is close to linear in w; the remaining w^3 = -r is solved exactly in the linear model (flux_loop).
- in radiative layers the flux given to get_kzz is the balanced one, which is exact at the solution.

At most two convective zones, the lower one reaching the bottom, as in PICASO. No starlight and no patchy clouds.
"""
import time

import numpy as np

from . import rcb_nlp as rn
from . import virga_tangent as vt
from .flux_jacobian import thermal_flux_jacobian_cloud

R_MAX = -1e-5             # convective layers' flux for Kzz is kept at or below this (units of sigma Teff^4)
W_MIN = (-R_MAX) ** (1 / 3)
FLOOR = 35                # no convective layers above this level
SETTLE = 1e-2             # once zones repeat, they change only from states with max|G| below this
REPEATS = 2               # times a layout may come back before that
CONSISTENT = 5e-3         # zones accepted when max(r in convective layers, nabla - nabla_ad in radiative ones) is below this
PASSES = 4                # relinearizations of the flux loop in the linear model, per iteration
HOLD, STICKY, STEP, PLANCK = 5e-3, 1, 'tanh', 0
LAM = 1.0
MAX_STEP = 0.5            # largest |d ln T| of the linear model's solution


def _runs(c):
    e = np.flatnonzero(np.diff(np.r_[False, c, False].astype(int)))
    return list(zip(e[::2], e[1::2]))                     # [a, b)


def two_zones(conv):
    """At most two convective zones, the lower one reaching the bottom: merged across the thinnest radiative gaps."""
    c = conv.copy()
    c[-1] = True
    z = _runs(c)
    while len(z) > 2:
        i = int(np.argmin([z[k + 1][0] - z[k][1] for k in range(len(z) - 1)]))
        c[z[i][1]:z[i + 1][0]] = True
        z = _runs(c)
    return c


def nstr_of(conv):
    """PICASO's nstr for a mask of convective layers."""
    z, last = _runs(conv), len(conv) - 1
    n = (0, z[0][0], last, 0, 0, 0) if len(z) == 1 else (0, z[0][0], z[0][1], z[0][1], z[1][0], last)
    return tuple(int(k) for k in n)


def conv_of(nstr, nlayer):
    """The mask of convective layers for PICASO's nstr."""
    n = [int(k) for k in nstr]
    c = np.zeros(nlayer, bool)
    c[n[1]:(n[3] if n[3] else nlayer)] = True
    if n[3]:
        c[n[4]:] = True
    return c


def _shift(c0, c1):
    """c0 with each boundary moved one layer toward c1's; c1 itself if the number of zones differs."""
    a, b = _runs(c0), _runs(c1)
    if len(a) != len(b):
        return c1.copy()
    c = np.zeros(len(c0), bool)
    for (p, q), (x, y) in zip(a, b):
        c[p + int(np.sign(x - p)):q + int(np.sign(y - q))] = True
    return two_zones(c)


def _newton(Ar, br, Ad, bd, conv):
    rad = ~conv
    A = np.concatenate([Ar[:1], np.where(rad[:, None], Ar[1:], Ad)])
    return np.linalg.solve(A, -np.concatenate([br[:1], np.where(rad, br[1:], bd)]))


def lcp(Ar, br, Ad, bd, conv, floor=None, maxit=60):
    floor = FLOOR if floor is None else floor
    """
    The linear model r = Ar x + br, d = Ad x + bd (d = nabla - nabla_ad) with, in every layer, r = 0 and d <= 0 or d = 0 and
    r <= 0. Primal-dual active set from conv; if a layout comes back, only the deepest violator is flipped. (x, zones)
    """
    c, seen, single = conv.copy(), set(), False
    for _ in range(maxit):
        x = _newton(Ar, br, Ad, bd, c)
        bad = np.where(c, (Ar @ x + br)[1:] > 1e-9, Ad @ x + bd > 1e-9)
        bad[-1] = False
        bad[:floor] &= c[:floor]
        if not bad.any():
            break
        single = single or c.tobytes() in seen
        seen.add(c.tobytes())
        if single:
            bad[:np.flatnonzero(bad)[-1]] = False
        c = c ^ bad
    return x, c


def flux_loop(r, JT, Jw, w0, dx, conv, w):
    """w in the convective layers with -w^3 = r + JT dx + Jw (w - w0), w >= W_MIN: Kzz's flux loop in the linear model."""
    k = np.flatnonzero(conv)
    w = np.where(conv, w, w0)
    b, A = (r + JT @ dx)[1:], Jw[1:][np.ix_(k, k)]
    for _ in range(40):
        wk = w[k]
        c = b[k] + A @ (wk - w0[k]) + wk ** 3
        free = ~((wk <= W_MIN) & (c > 0))
        if not free.any():
            break
        dw = np.zeros(len(k))
        dw[free] = np.linalg.solve((A + np.diag(3 * wk ** 2))[np.ix_(free, free)], -c[free])
        w[k] = np.maximum(wk + np.clip(dw, -0.3, 0.3), W_MIN)
        if np.abs(w[k] - wk).max() < 1e-13:
            break
    return w


def _w(r):
    return np.maximum(-r, -R_MAX) ** (1 / 3)


class CloudyModel:
    """r (levels: top, then layer midpoints; units of sigma Teff^4) and its Jacobian at (T, w, zones)."""

    def __init__(self, bundle, opacityclass, T0, clouds, adiabat):
        self.fr = rn.CoupledFluxResidual(bundle, opacityclass, T0, clouds=clouds)
        self.cl, self.adiabat, self.cloudy = clouds, adiabat, clouds is not None
        self.P = np.asarray(self.fr.pressure, dtype=float)
        self.N = len(self.P)
        self.dlnP = np.diff(np.log(self.P))
        self.Ftop = None
        self.n_flux = self.n_jac = 0
        clear = self._clear(np.asarray(T0, dtype=float))
        if clear.do_holes or (self.cloudy and clear.compute_reflected):
            raise NotImplementedError('free zones: no patchy clouds, no clouds with starlight')
        self.lnT_bounds = np.log(max(float(clear.Opagrid.tmin), 1e-300)), np.log(rn.T_MAX)

    def _clear(self, T):
        return self.fr._clear_at(T) if self.cloudy else self.fr._at(T)

    def clear_r(self, T):
        return np.asarray(self._clear(T)(T))

    def __call__(self, T, w, conv):
        cl, N = self.cl, self.N
        T = np.array(T, dtype=float)
        if not self.cloudy:                               # r depends on T only
            self.at = dict(T=T, w=np.array(w), conv=conv)
            self.n_flux += 1
            return self.clear_r(T)
        clear = self.fr._clear_at(T)
        A, tidal = clear.Atmosphere, np.asarray(clear.tidal, dtype=float)
        norm = np.broadcast_to(np.asarray(clear.norm, dtype=float), (N,))
        nstr, mmw = np.array(nstr_of(conv)), float(np.mean(A.mmw_layer))
        F = np.zeros(N)
        F[:-1] = (np.where(conv, -np.asarray(w) ** 3, 0.0) * norm[1:] - tidal[1:]) / clear.rfaci
        F[-1] = F[-2]                                     # unused
        if self.Ftop is None:
            Fl, _, up = clear._thermal_fluxes(T, with_top=True)
            self.Ftop = up * (1 - (clear.rfaci * Fl[0] + tidal[0]) / np.sum(up))
        kz = cl._get_kzz(cl.grav, clear.tidal, clear.rfaci * F, self.Ftop, cl.adiabat_bundle, nstr, A)
        o = vt.eddysed_tangent(cl.tangent_setup, T, self.P, kz, cl.grav_cgs, mmw, np.zeros((N, 0)), np.zeros((N, 0)))
        cld = dict(opd_per_layer=o['opd'], single_scattering=o['w0'], asymmetry=o['g0'], pressure=o['pressure'], wave=o['wave'])
        f = cl.attach(clear, cld)
        Fl, Fm, up = f._thermal_fluxes(T, with_top=True)
        r = (clear.rfaci * rn._assemble(Fl, Fm) + tidal) / norm
        self.at = dict(T=T, w=np.array(w), conv=conv, clear=clear, f=f, cld=cld, kz=kz, F=F, Ftop=self.Ftop, nstr=nstr, mmw=mmw, norm=norm)
        self.Ftop = up * (1 - r[0] * norm[0] / np.sum(up))     # with the net flux at the top balanced
        self.n_flux += 1
        return r

    def jacobian(self):
        """dr/dlnT at fixed w, and dr/dw, at the latest call's point."""
        a, cl, N = self.at, self.cl, self.N
        if not self.cloudy:
            self.n_jac += 1
            return np.asarray(self.fr.jacobian(a['T'])) * a['T'][None, :], np.zeros((N, N - 1))
        T, clear, f = a['T'], a['clear'], a['f']
        A, I, Z = clear.Atmosphere, np.eye(N), np.zeros((N, N))
        dprops = self.fr._mix_cloud(self.fr.optical_derivatives(T), f, clear)
        dF, k = np.zeros((N, N)), np.flatnonzero(a['conv'])
        dF[k, k] = -3 * a['w'][k] ** 2 * a['norm'][k + 1]
        dT = np.hstack([I, Z])
        _, dkz = vt.kzz_tangent(cl.grav, clear.tidal, clear.rfaci * a['F'], np.sum(a['Ftop']), cl.adiabat_bundle, a['nstr'], T,
                                self.P, A.mmw_layer, A.dtdp, dT, np.hstack([Z, dF]), np.zeros(2 * N), cl._grad)
        o = vt.eddysed_tangent(cl.tangent_setup, T, self.P, a['kz'], cl.grav_cgs, a['mmw'], dT, dkz)
        coef = vt.coefficients(o).reshape(N - 1, -1, 2 * N)
        rg = cl.on_grid(a['cld'], f.Opagrid.wno)
        basis = rg(o['basis'])
        basis = basis.reshape(N - 1, -1, 3, basis.shape[-1])
        tau, w0 = rg(a['cld']['opd_per_layer']), rg(a['cld']['single_scattering'])

        def J(c):
            Jl, Jm = thermal_flux_jacobian_cloud(f.Atmosphere, f.OpacityWEd, f.OpacityNoEd, f.ScatteringPhase, f.Disco,
                                                 f.Opagrid, *dprops, basis, np.ascontiguousarray(c), tau, w0, T=T)[:2]
            return clear.rfaci * rn._assemble(Jl, Jm) / a['norm'][:, None]
        # the kernel is affine in the cloud's response, so dr/dw is a difference of two calls (scaled to like sizes)
        cT, cw = coef[..., :N], coef[..., N:]
        JT, big = J(cT), np.abs(cw).max()
        Jw = Z
        if big > 0:
            s = np.abs(cT).max() / big
            Jw = (J(cT + s * cw) - JT) / s
        self.n_jac += 1
        return JT * T[None, :], Jw[:, :N - 1]

    def consistent(self, T, conv, tol=1e-9, max_iter=25):
        """r at T and the given zones with Kzz's flux loop converged (clouds recomputed, no averaging), and the loop's error."""
        w, best = _w(self.clear_r(T)[1:]), None
        if not self.cloudy:
            return self(T, w, conv), 0.0
        for _ in range(max_iter):
            r = self(T, w, conv)
            e = float(np.abs(np.where(conv, np.minimum(r[1:], R_MAX) + w ** 3, 0)).max())
            if best is None or e < best[1]:
                best = r, e
            if e < tol:
                break
            JT, Jw = self.jacobian()
            w = flux_loop(r, JT, Jw, w, np.zeros(self.N), conv, w)
        return best

    def errors(self, T, nstr):
        """How far T is from equilibrium with zones nstr: flux in radiative layers, nabla - nabla_ad there, downward convection."""
        conv = conv_of(nstr, self.N - 1)
        r, loop = self.consistent(T, conv)
        d = np.diff(np.log(T)) / self.dlnP - self.adiabat.layer(T, self.P)[0]
        rad = np.r_[True, ~conv]
        return dict(flux=float(np.abs(r[rad]).max()), flux_median=float(np.median(np.abs(r[rad]))),
                    unstable=float(max(d[~conv].max(), 0)), convective=float(max(r[1:][conv].max(), 0)), loop=loop, r=r, d=d)


def limit_lnT(x, v, delta):
    """v moved toward x by |x - v| up to delta, and by at most 2 delta (tanh) beyond."""
    a = np.abs(x - v)
    return np.where(a > delta, v + np.sign(x - v) * delta * (1 + np.tanh(np.maximum(a / delta, 1) - 1)), x)


def solve(bundle, opacityclass, T0, rcb_layer0, adiabat, clouds, tol=1e-8, max_iter=40, t_limit=0.1, verbose=True):
    """
    From the profile T0, convective below layer rcb_layer0 (e.g. the cloudless solution). T moves by about t_limit in ln T
    per iteration at most, less where a level reverses direction. The Jacobian is reused (Broyden) while the zones hold and
    max|G| falls fourfold. When a layout comes back, the solve returns to its best state and moves boundaries one layer at a
    time, each from a nearly converged state; if no layout is consistent, it ends on the least inconsistent one.
    Converged: max|G| < tol and zones consistent to CONSISTENT. Returns solve_rce's fields.
    """
    say = (lambda s: print(s, flush=True)) if verbose else (lambda s: None)
    t0 = time.perf_counter()
    M = CloudyModel(bundle, opacityclass, T0, clouds, adiabat)
    hook = rn.RCBPressureSystem(M.fr, adiabat)            # only carries the state to RCBPressureSystem.on_iterate
    N, i, lnP = M.N, np.arange(M.N - 1), np.log(M.P)
    clip = lambda x: np.clip(x, *M.lnT_bounds)
    x = np.log(np.asarray(T0, dtype=float))
    conv = two_zones(i >= rcb_layer0)
    w = _w(M.clear_r(np.exp(x))[1:])
    delta, dx_prev = np.full(N, t_limit), np.zeros(N)
    J = prev = z_prev = r_prev = None
    m_prev, states, count, tried, reused, limited = np.inf, [], {}, {}, 0, 0
    settled = final = False
    r_next, lam = None, 1.0

    def restart(s):
        nonlocal x, w, conv, J, prev, m_prev, r_next
        r_next = None
        x, w, conv = s
        J = prev = None
        m_prev = np.inf
        delta[:] = t_limit
        dx_prev[:] = 0

    say(f'free zones: from layer {rcb_layer0}, Kzz from the cloudy fluxes')
    for it in range(max_iter + 1):
        T, nstr = np.exp(x), nstr_of(conv)
        r = M(T, w, conv) if r_next is None else r_next
        r_next = None
        g, g_lo, g_hi = adiabat.layer(T, M.P)
        d = np.diff(x) / M.dlnP - g
        loop = np.where(conv & M.cloudy, np.minimum(r[1:], R_MAX) + w ** 3, 0.0)
        m = float(max(np.abs(np.r_[r[:1], np.where(conv, d, r[1:])]).max(), np.abs(loop).max()))
        off = float(max(d[~conv].max(), r[1:][conv].max(), 0.0))
        same = prev == nstr
        states.append((m, x, w, conv))
        b = [lnP[nstr[1]], lnP[nstr[3]], lnP[nstr[4]]] if nstr[3] else [lnP[nstr[1]]] * 3
        hook.window, hook.moving, hook.iter_info = b, 0, dict(limited=limited, frozen=0)
        if hook.on_iterate is not None:
            hook.on_iterate(hook, x, b[0], m)
        line = f'  it {it:2d} {time.perf_counter() - t0:5.1f} s: zones {nstr[1:5]}, max|G| {m:.1e}, zones off by {off:.1e}'
        hold = m < SETTLE and off < HOLD
        if hold and STICKY:
            final = True
        if (m < tol and same and (final or hold)) or it == max_iter:
            say(line)
            break
        if not same:
            count[nstr] = count.get(nstr, 0) + 1
            if not settled and count[nstr] >= REPEATS:
                settled = True
                k = min(range(len(states)), key=lambda k: states[k][0])
                say(line + f'; zones repeat, settling from iterate {k}')
                if k != it:
                    restart(states[k][1:])
                    continue
        z = np.r_[x, w]
        if J is not None and (same or settled) and m <= 0.25 * m_prev:
            dz = z - z_prev
            J = J + np.outer(r - r_prev - J @ dz, dz) / max(dz @ dz, 1e-300)
            reused += 1
        else:
            J = np.hstack(M.jacobian())
        JT, Jw = J[:, :N], J[:, N:]
        Ad = np.zeros((N - 1, N))
        Ad[i, i] = -1 / M.dlnP - g_lo * T[:-1]
        Ad[i, i + 1] = 1 / M.dlnP - g_hi * T[1:]
        bd = d - Ad @ x
        free = not final and not hold and (not settled or m < SETTLE)
        c, y, wm = conv, x.copy(), w.copy()
        for _ in range(PASSES if M.cloudy else 1):        # Kzz's flux loop, linearized at the linear model's own solution
            wm = flux_loop(r, JT, Jw, w, y - x, conv, wm) if M.cloudy else w
            k, dwdx = np.flatnonzero(conv & M.cloudy & (wm > W_MIN)), np.zeros((N - 1, N))
            if len(k):
                dwdx[k] = -np.linalg.solve(Jw[1:][np.ix_(k, k)] + np.diag(3 * wm[k] ** 2), JT[1:][k])
            Ar = JT + Jw @ dwdx
            br, y_old = r + JT @ (y - x) + Jw @ (wm - w) - Ar @ y, y
            if free:
                c = two_zones(lcp(Ar, br, Ad, bd, c)[1])
            y = _newton(Ar, br, Ad, bd, c)
            y = x + np.clip(clip(y) - x, -MAX_STEP, MAX_STEP) if STEP == 'tanh' else x + (y - x) * min(1, MAX_STEP / np.abs(y - x).max()) if STEP != 'natural' else y
            if np.abs(y - y_old).max() < 1e-10:
                break
        if free and m < tol and same and (c == conv).all():
            final = True                                  # a fixed point: no other layout is preferred
        if free and settled and (c != conv).any():
            tried[nstr] = (off, x, w, conv)
            c, order = _shift(conv, c), list(tried.values())
            best = min(order, key=lambda s: s[0])
            if nstr_of(c) in tried or (c == conv).all() or (len(order) >= 3 and min(order[-1][0], order[-2][0]) > best[0]):
                final = True
                say(line + f'; no whole-layer zones are fully consistent, taking {nstr_of(best[3])[1:5]}')
                if (best[3] != conv).any():
                    restart(best[1:])
                    continue
                c = conv
            y = clip(_newton(Ar, br, Ad, bd, c))
        step = y - x
        if PLANCK:
            step = np.where(step > 0, np.log1p(4 * np.maximum(step, 0)) / 4, step)
            y = x + step
        delta = np.where((step * dx_prev < 0) & (np.abs(step) > 1e-12), 0.5 * delta, np.minimum(1.5 * delta, t_limit))
        if STEP == 'tanh':
            x_new = clip(limit_lnT(y, x, delta))
        elif STEP == 'natural':
            A = np.vstack([Ar[:1], np.where(c[:, None], Ad, Ar[1:])])
            size, top = np.linalg.norm(step), min(1.0, 2 * MAX_STEP / max(np.abs(step).max(), 1e-300))
            lam = min(lam, top)
            for k in range(6):
                x_new = clip(x + lam * step)
                r_next = M(np.exp(x_new), w, c)
                d1 = np.diff(x_new) / M.dlnP - adiabat.layer(np.exp(x_new), M.P)[0]
                s1 = np.linalg.solve(A, -np.r_[r_next[:1], np.where(c, d1, r_next[1:])])
                mu = 0.5 * size * lam ** 2 / max(np.linalg.norm(s1 - (1 - lam) * step), 1e-300)
                if np.linalg.norm(s1) <= (1 - lam / 4) * size or lam < 0.02 or size < 1e-6:
                    break
                lam = max(min(mu, lam / 2), 0.01)
            say(f'      lam {lam:.3g} after {k + 1}, |step| {size:.2e} -> {np.linalg.norm(s1):.2e}')
            lam = min(1.0, max(mu, lam))
        elif STEP == 'uniform':
            x_new = clip(x + step * min(1.0, 2 * t_limit / max(np.abs(step).max(), 1e-300)))
        else:                                             # 'smooth': the levels' factors, minimum over neighbours then averaged
            a = (limit_lnT(y, x, delta) - x) / np.where(np.abs(step) > 1e-14, step, 1.0)
            a = np.where(np.abs(step) > 1e-14, a, 1.0)
            n = 8
            q = np.lib.stride_tricks.sliding_window_view(np.pad(a, n, mode='edge'), 2 * n + 1).min(1)
            a = np.convolve(np.pad(q, n, mode='edge'), np.ones(2 * n + 1) / (2 * n + 1), 'valid')
            x_new = clip(x + a * step)
        limited = int(np.sum(x_new != y))
        say(line + f' -> {nstr_of(c)[1:5]}, step {np.abs(step).max():.2f}, {limited} levels limited')
        dx_prev = x_new - x
        w_new = flux_loop(r, JT, Jw, w, dx_prev, conv, wm) if M.cloudy else w
        w_new = w if not M.cloudy else np.where(conv, w_new, _w((r + JT @ dx_prev + Jw @ (w_new - w))[1:]))      # new convective layers: their predicted flux
        z_prev, r_prev, m_prev, prev = z, r, m, nstr
        x, w, conv = x_new, w_new, c
    ok = m < tol and off < CONSISTENT
    wall = time.perf_counter() - t0
    say(f'free zones: {"CONVERGED" if ok else "ZONES UNRESOLVED" if m < tol else "NOT CONVERGED"} (max|G| {m:.1e}, zones off by {off:.1e}) in '
        f'{wall:.1f} s: {it} iterations, {M.n_jac} Jacobians ({reused} more reused), {M.n_flux} residuals')
    return dict(temperature=T, pressure=M.P, nstr=nstr, bounds=b, s=b[0], P_rcb=float(np.exp(b[0])), f=0.0, two_zones=bool(nstr[3]),
                rcb_layer=int(nstr[4] or nstr[1]), converged=bool(ok), rcb_unresolved=bool(m < tol and not ok), max_abs_G=m,
                max_r_conv=float(r[1:][conv].max()), max_dnabla_rad=float(d[~conv].max()), newton_its=it, jacobians=M.n_jac,
                flux_calls=M.n_flux, cloud_updates=M.n_flux, discontinuities=[], wall=wall, model=M)
