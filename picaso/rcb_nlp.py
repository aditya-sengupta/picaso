"""
Full-space nonlinear-programming radiative-convective solver (work in progress).

See nlp_rcb_solver_plan.md at the repo root. This module currently provides
- FluxResidual: the radiative flux residual F(T), used as the flux-balance constraint
- AdiabatSpline: a C2 (bicubic spline) adiabatic gradient grad_ad(T, P) with analytic derivatives
- AdiabatBilinear: exactly PICASO's did_grad_cp lookup (C0), with piecewise derivatives
"""
from collections import namedtuple

import numpy as np
from scipy.interpolate import RectBivariateSpline

from .climate import calculate_atm, get_fluxes, replace_temp
from .fluxes import tidal_flux

OpagridT = namedtuple('Opagrid', ['nwno', 'delta_wno', 'wno', 'ngauss', 'gauss_wts', 'tmin', 'tmax'])
InjectionBundleT = namedtuple('InjectionBundle', ['inject_energy', 'inject_beam', 'wave_in', 'pm', 'hratio', 'beam_profile'])


def make_opagrid(opacityclass, teff):
    """Same Opagrid construction as `inputs.climate` in justdoit.py."""
    min_temp = min(opacityclass.temps)
    tmin = min_temp * (1 - 0.3) if teff > 300 else 10
    tmax = 10_000
    return OpagridT(opacityclass.nwno, opacityclass.delta_wno, opacityclass.wno,
                    opacityclass.ngauss, opacityclass.gauss_wts, tmin, tmax)


def make_tidal(teff, pressure, grav_cgs):
    """sigma*Teff^4 term (no energy injection), as in `inputs.climate`."""
    col_den = 1e6 * (pressure[1:] - pressure[:-1]) / grav_cgs
    injection = InjectionBundleT(False, False, 0, 1, 1, 0)
    return tidal_flux(teff, len(pressure), pressure, col_den, injection)


class FluxResidual:
    """
    Net radiative flux imbalance as a function of the level temperature profile,
    with opacities held fixed (as in `climate.t_start`).

    The residual vector has length nlevel and follows the `t_start` layout:

        r[0]   = flux_net[0]            (net flux at the top level)
        r[j]   = flux_net_midpt[j-1]    (net flux at layer midpoint j-1), j = 1..nlevel-1

    where flux_net = rfaci*F_IR + rfacv*F_vis + tidal, normalized by |tidal[0]| = sigma Teff^4.
    For a layer j-1 that is radiative, r[j] should be ~0 (t_start converges at max|r| < tolf = 5e-3).
    In convective layers r is nonzero: convection carries the remainder.
    """

    def __init__(self, Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Opagrid,
                 F0PI, rfaci, rfacv, tidal, holes=(None, None), fhole=None):
        self.Atmosphere = Atmosphere
        self.OpacityWEd = OpacityWEd
        self.OpacityNoEd = OpacityNoEd
        self.ScatteringPhase = ScatteringPhase
        self.Disco = Disco
        self.Opagrid = Opagrid
        self.F0PI = F0PI
        self.rfaci = rfaci
        self.rfacv = rfacv
        self.tidal = np.asarray(tidal)
        self.norm = abs(self.tidal[0])
        self.pressure = np.asarray(Atmosphere.p_level)
        self.nlevel = len(self.pressure)
        self.do_holes = holes[0] is not None
        self.holes = holes
        self.fhole = fhole
        self.compute_reflected = rfacv != 0
        self._vis = None  # cached visible fluxes (held fixed under T perturbations, as in t_start)
        self._cache_key = None
        self._cache_val = None

    @classmethod
    def from_bundle(cls, bundle, opacityclass, temperature=None, verbose=False):
        """
        Build from a `jdi.inputs` bundle that has had `gravity`, `effective_temp`,
        `inputs_climate` and `atmosphere` (chemistry) set up. Chemistry and opacities
        are evaluated at `temperature` (default: the climate guess) and then frozen.
        """
        inputs = bundle.inputs
        pressure = np.asarray(inputs['climate']['pressure'])
        T = np.asarray(inputs['climate']['guess_temp'] if temperature is None else temperature, dtype=float)
        teff = inputs['planet']['T_eff']
        grav_cgs = inputs['planet']['gravity']

        rfaci = inputs['climate']['rfaci']
        if 'nostar' in inputs['star']['database']:
            rfacv = 0.0
            F0PI = np.zeros(opacityclass.nwno) + 1.0
            opacityclass.relative_flux = F0PI
        else:
            rfacv = inputs['climate']['rfacv']
            F0PI = opacityclass.relative_flux

        bundle.add_pt(T, pressure)
        bundle.premix_atmosphere(opa=opacityclass, quench_levels=None, verbose=verbose)
        OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Atmosphere, holes = calculate_atm(bundle, opacityclass)

        hole_kwargs = inputs['climate'].get('virga_kwargs', {})
        fhole = hole_kwargs.get('patchy_fhole', None)

        return cls(Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco,
                   make_opagrid(opacityclass, teff), F0PI, rfaci, rfacv,
                   make_tidal(teff, pressure, grav_cgs), holes=holes, fhole=fhole)

    def _get_fluxes(self, T, reflected):
        Atm = replace_temp(self.Atmosphere, np.ascontiguousarray(T, dtype=float))
        if self.do_holes:
            return get_fluxes(Atm, self.OpacityWEd, self.OpacityNoEd, self.ScatteringPhase,
                              self.Disco, self.Opagrid, self.F0PI, reflected, True,
                              do_holes=True, fhole=self.fhole,
                              hole_OpacityWEd=self.holes[0], hole_OpacityNoEd=self.holes[1])
        return get_fluxes(Atm, self.OpacityWEd, self.OpacityNoEd, self.ScatteringPhase,
                          self.Disco, self.Opagrid, self.F0PI, reflected, True)

    def net_fluxes(self, T):
        """Unnormalized (flux_net at levels, flux_net at layer midpoints), in erg/cm^2/s."""
        T = np.asarray(T, dtype=float)
        if self._vis is None:
            out = self._get_fluxes(T, self.compute_reflected)
            self._vis = (out[1][0, 0, :].copy(), out[0][0, 0, :].copy())
        else:
            out = self._get_fluxes(T, False)
        flux_net_v, flux_net_v_layer = self._vis
        flux_net_ir_layer, flux_net_ir = out[4], out[5]
        flux_net = self.rfaci * flux_net_ir + self.rfacv * flux_net_v + self.tidal
        flux_net_midpt = self.rfaci * flux_net_ir_layer + self.rfacv * flux_net_v_layer + self.tidal
        # layer arrays are allocated with length nlevel; only the first nlevel-1 entries are layers
        return flux_net, flux_net_midpt[:-1]

    def __call__(self, T):
        """Normalized residual vector r(T), length nlevel."""
        T = np.asarray(T, dtype=float)
        key = T.tobytes()
        if key == self._cache_key:
            return self._cache_val.copy()
        flux_net, flux_net_midpt = self.net_fluxes(T)
        r = np.empty(self.nlevel)
        r[0] = flux_net[0]
        r[1:] = flux_net_midpt
        r /= self.norm
        self._cache_key, self._cache_val = key, r
        return r.copy()

    def jacobian(self, T, eps=1e-4, min_step=3.0, method=None):
        """
        dr/dT (nlevel x nlevel).
        method='fd' (default unless self.jacobian_method is set): forward difference with
            perturbation max(eps*T, min_step), as in t_start; nlevel+1 get_fluxes calls.
        method='analytic': exact, from flux_jacobian.thermal_flux_jacobian (the visible part is
            frozen here anyway, so only the thermal branch contributes).
        """
        method = method or getattr(self, 'jacobian_method', 'fd')
        T = np.asarray(T, dtype=float)
        if method == 'analytic':
            from .flux_jacobian import thermal_flux_jacobian
            Jlev, Jmid = thermal_flux_jacobian(
                self.Atmosphere, self.OpacityWEd, self.OpacityNoEd, self.ScatteringPhase, self.Disco,
                self.Opagrid, T=T, do_holes=self.do_holes, fhole=self.fhole or 0.0,
                hole_OpacityWEd=self.holes[0], hole_OpacityNoEd=self.holes[1],
                nblocks=getattr(self, 'jacobian_nblocks', 1))
            J = np.empty((self.nlevel, self.nlevel))
            J[0] = Jlev[0]
            J[1:] = Jmid[:-1]
            return self.rfaci * J / self.norm
        if method != 'fd':
            raise ValueError(method)
        r0 = self(T)
        J = np.empty((self.nlevel, self.nlevel))
        for k in range(self.nlevel):
            dT = max(eps * T[k], min_step)
            Tp = T.copy()
            Tp[k] += dT
            J[:, k] = (self(Tp) - r0) / dT
        self(T)  # restore cache to the base point
        return J


class AdiabatSpline:
    """
    Smooth adiabatic gradient grad_ad = (d ln T / d ln P)_S as a function of (T, P).

    Interpolating bicubic spline (s=0, passes through every table node) on the same
    (log10 T, log10 P) table that `did_grad_cp` bilinearly interpolates. Nothing about the
    table's size or contents is assumed beyond it being a regular rectilinear grid.

    Outside the table, inputs are clamped to the table edge (matching `did_grad_cp`'s
    edge clamping), so the gradient is constant and its derivative is zero there.
    """

    def __init__(self, t_table, p_table, grad, kx=3, ky=3):
        self.t_table = np.asarray(t_table, dtype=float)   # log10 T [K]
        self.p_table = np.asarray(p_table, dtype=float)   # log10 P [bar]
        self.grad_table = np.asarray(grad, dtype=float)   # shape (len(t_table), len(p_table))
        self._spl = RectBivariateSpline(self.t_table, self.p_table, self.grad_table, kx=kx, ky=ky, s=0)
        self._lt = (self.t_table[0], self.t_table[-1])
        self._lp = (self.p_table[0], self.p_table[-1])

    @classmethod
    def from_bundle(cls, AdiabatBundle, **kwargs):
        return cls(AdiabatBundle.t_table, AdiabatBundle.p_table, AdiabatBundle.grad, **kwargs)

    def _clamp(self, T, P):
        lt = np.log10(np.asarray(T, dtype=float))
        lp = np.log10(np.asarray(P, dtype=float))
        lt_c = np.clip(lt, *self._lt)
        lp_c = np.clip(lp, *self._lp)
        inside_t = (lt >= self._lt[0]) & (lt <= self._lt[1])
        inside_p = (lp >= self._lp[0]) & (lp <= self._lp[1])
        return lt_c, lp_c, inside_t, inside_p

    def __call__(self, T, P):
        """grad_ad at temperature T [K] and pressure P [bar] (broadcasting)."""
        lt, lp, _, _ = self._clamp(T, P)
        lt, lp = np.broadcast_arrays(lt, lp)
        return self._spl.ev(lt.ravel(), lp.ravel()).reshape(lt.shape)

    def derivatives(self, T, P):
        """
        Returns (grad_ad, d grad_ad / d ln T, d grad_ad / d ln P), with the log derivatives
        zeroed where the input was clamped.
        """
        lt, lp, in_t, in_p = self._clamp(T, P)
        lt, lp, in_t, in_p = np.broadcast_arrays(lt, lp, in_t, in_p)
        shape = lt.shape
        lt, lp = lt.ravel(), lp.ravel()
        g = self._spl.ev(lt, lp).reshape(shape)
        ln10 = np.log(10.0)
        dg_dlnT = (self._spl.ev(lt, lp, dx=1) / ln10).reshape(shape) * in_t
        dg_dlnP = (self._spl.ev(lt, lp, dy=1) / ln10).reshape(shape) * in_p
        return g, dg_dlnT, dg_dlnP

    def layer(self, T_level, P_level, at='mean'):
        return _layer_adiabat(self, T_level, P_level, at)


def _layer_adiabat(adiabat, T_level, P_level, at='mean'):
    """
    grad_ad for each layer, at pbar = sqrt(P_j P_{j+1}) and
      at='mean': tbar = (T_j + T_{j+1})/2   (as climate.convec / find_strat's convection test)
      at='top' : T_j, the upper level        (as profile/t_start build convective layers:
                 T_{j+1} = T_j (P_{j+1}/P_j)^grad_ad(T_j, pbar))
    Returns (grad_ad[nlayer], dgrad/dT_j[nlayer], dgrad/dT_{j+1}[nlayer]): the diagonal and
    superdiagonal of the (nlayer x nlevel) Jacobian with respect to the level temperatures.
    """
    T_level = np.asarray(T_level, dtype=float)
    P_level = np.asarray(P_level, dtype=float)
    pbar = np.sqrt(P_level[:-1] * P_level[1:])
    if at == 'mean':
        tbar = 0.5 * (T_level[:-1] + T_level[1:])
        g, dg_dlnT, _ = adiabat.derivatives(tbar, pbar)
        dg_dtbar = dg_dlnT / tbar
        return g, 0.5 * dg_dtbar, 0.5 * dg_dtbar
    if at == 'top':
        ttop = T_level[:-1]
        g, dg_dlnT, _ = adiabat.derivatives(ttop, pbar)
        return g, dg_dlnT / ttop, np.zeros_like(g)
    raise ValueError(at)


class AdiabatBilinear:
    """
    Exactly PICASO's `did_grad_cp` lookup, vectorized, with its piecewise derivatives.

    Bilinear in (log10 T, log10 P), clamped at the table edges, and (as in did_grad_cp,
    because `locate` returns 0 there) constant inside the first cell of each axis.
    Derivatives are those of the active cell; at a node they are one-sided.
    """

    def __init__(self, t_table, p_table, grad):
        self.t_table = np.asarray(t_table, dtype=float)
        self.p_table = np.asarray(p_table, dtype=float)
        self.grad_table = np.asarray(grad, dtype=float)

    @classmethod
    def from_bundle(cls, AdiabatBundle):
        return cls(AdiabatBundle.t_table, AdiabatBundle.p_table, AdiabatBundle.grad)

    @staticmethod
    def _cell(table, v):
        n = len(table)
        pos = np.clip(np.searchsorted(table, v, side='right') - 1, 0, n - 1)   # == numerics.locate
        top = pos == n - 1
        first = pos == 0
        pos = np.where(top, n - 2, pos)
        width = table[pos + 1] - table[pos]
        interp = ~(top | first)
        f = np.where(top, 1.0, np.where(first, 0.0, (v - table[pos]) / width))
        df = np.where(interp, 1.0 / width, 0.0)                               # d f / d log10 v
        return pos, f, df

    def derivatives(self, T, P):
        lt = np.log10(np.asarray(T, dtype=float))
        lp = np.log10(np.asarray(P, dtype=float))
        lt, lp = np.broadcast_arrays(lt, lp)
        it, ft, dft = self._cell(self.t_table, lt)
        ip, fp, dfp = self._cell(self.p_table, lp)
        G = self.grad_table
        g1, g2, g3, g4 = G[it, ip], G[it + 1, ip], G[it + 1, ip + 1], G[it, ip + 1]
        g = (1 - ft) * (1 - fp) * g1 + ft * (1 - fp) * g2 + ft * fp * g3 + (1 - ft) * fp * g4
        dg_dft = (1 - fp) * (g2 - g1) + fp * (g3 - g4)
        dg_dfp = (1 - ft) * (g4 - g1) + ft * (g3 - g2)
        ln10 = np.log(10.0)
        return g, dg_dft * dft / ln10, dg_dfp * dfp / ln10

    def __call__(self, T, P):
        return self.derivatives(T, P)[0]

    def layer(self, T_level, P_level, at='mean'):
        return _layer_adiabat(self, T_level, P_level, at)


# ---------------------------------------------------------------------------------------
# The full-space NLP
# ---------------------------------------------------------------------------------------

# ============================================================================================
# Continuous RCB pressure
# ============================================================================================
def radiative_fraction(s, lnP):
    """
    For an RCB at ln P_b = s: f_i, the fraction (in ln P) of layer i that lies above the RCB,
    and df_i/ds. f = 1 for layers fully above the RCB, 0 fully below, linear in s inside the
    layer that contains it.
    """
    lo, hi = lnP[:-1], lnP[1:]
    f = np.clip((s - lo) / (hi - lo), 0.0, 1.0)
    df = np.where((s > lo) & (s < hi), 1.0 / (hi - lo), 0.0)
    return f, df


class RCBPressureSystem:
    """
    Square system G(ln T; s) = 0, continuous in the RCB log-pressure s, whose solutions at
    s = ln P[n1] are exactly the fixed-RCB roots (RCB at level n1, as t_start with nstr[1] = n1):

        G_0     = r_0                                              (top level: radiative)
        G_{i+1} = f_i(s) r_{i+1} + (1 - f_i(s)) kappa (nabla_i - grad_ad_i)   (layer i)

    A fully radiative layer (f = 1) balances flux; a fully convective one (f = 0) follows the
    local adiabat; the layer holding the RCB blends the two. In that layer
    nabla - grad_ad = -f r / ((1 - f) kappa), so it is stable against convection exactly when
    r >= 0 there.
    """

    def __init__(self, fr, adiabat, at='top', kappa=1.0):
        self.fr, self.adiabat, self.at, self.kappa = fr, adiabat, at, kappa
        self.P = np.asarray(fr.pressure, dtype=float)
        self.lnP = np.log(self.P)
        self.dlnP = np.diff(self.lnP)
        self.N = len(self.P)
        self.n_flux = 0
        self.n_jac = 0

    def parts(self, lnT, s):
        T = np.exp(lnT)
        r = self.fr(T)
        self.n_flux += 1
        nabla = np.diff(lnT) / self.dlnP
        g, dg_lo, dg_hi = self.adiabat.layer(T, self.P, at=self.at)
        f, df = radiative_fraction(s, self.lnP)
        return T, r, nabla, g, dg_lo * T[:-1], dg_hi * T[1:], f, df

    def residual(self, lnT, s):
        T, r, nabla, g, _, _, f, _ = self.parts(lnT, s)
        G = np.empty(self.N)
        G[0] = r[0]
        G[1:] = f * r[1:] + (1 - f) * self.kappa * (nabla - g)
        return G

    def jacobian(self, lnT, s):
        """(G, dG/dlnT [N x N], dG/ds [N]) with the exact flux Jacobian."""
        T, r, nabla, g, dg_lo, dg_hi, f, df = self.parts(lnT, s)
        Jr = self.fr.jacobian(T, method='analytic') * T[None, :]   # dr/dlnT
        self.n_jac += 1
        N, k = self.N, self.kappa
        G = np.empty(N)
        G[0] = r[0]
        G[1:] = f * r[1:] + (1 - f) * k * (nabla - g)
        J = np.empty((N, N))
        J[0] = Jr[0]
        J[1:] = f[:, None] * Jr[1:]
        i = np.arange(N - 1)
        J[i + 1, i] += (1 - f) * k * (-1.0 / self.dlnP - dg_lo)
        J[i + 1, i + 1] += (1 - f) * k * (1.0 / self.dlnP - dg_hi)
        Gs = np.zeros(N)
        Gs[1:] = df * (r[1:] - k * (nabla - g))
        return G, J, Gs

    def stability(self, lnT, s):
        """nabla - grad_ad per layer, the radiative fractions f, and r."""
        T, r, nabla, g, _, _, f, _ = self.parts(lnT, s)
        return nabla - g, f, r

    def solve(self, s, lnT0, tol=1e-10, max_iter=30, max_dlnT=0.3, broyden=False):
        """
        Newton on G(.; s) = 0 from lnT0, with a step cap and backtracking.

        broyden=True: the exact Jacobian is computed once and then corrected after every step by
        the "good" Broyden rank-1 update, J += (dG - J dy) dy^T / (dy^T dy). With a chemistry-
        coupled residual this recovers the d(opacity)/dT part the frozen-opacity Jacobian leaves
        out, and each iteration costs one residual instead of one Jacobian. If the line search
        fails, the exact Jacobian is recomputed once before giving up.
        """
        lnT = np.array(lnT0, dtype=float)
        G = self.residual(lnT, s)
        hist = [float(np.max(np.abs(G)))]
        J = None
        refreshed = False
        for _ in range(max_iter):
            if hist[-1] < tol:
                break
            if J is None or not broyden:
                G, J, _ = self.jacobian(lnT, s)
            step = np.linalg.solve(J, -G)
            step *= min(1.0, max_dlnT / np.max(np.abs(step)))
            alpha = 1.0
            while True:
                G_new = self.residual(lnT + alpha * step, s)
                if np.max(np.abs(G_new)) < (1 - 1e-4 * alpha) * hist[-1] or alpha < 1e-6:
                    break
                alpha *= 0.5
            if alpha < 1e-6:
                if broyden and not refreshed:   # stale Broyden Jacobian: refresh and retry
                    J, refreshed = None, True
                    continue
                break
            dy = alpha * step
            if broyden:
                J = J + np.outer(G_new - G - J @ dy, dy) / (dy @ dy)
            lnT, G = lnT + dy, G_new
            hist.append(float(np.max(np.abs(G))))
        return lnT, dict(max_abs_G=hist[-1], iterations=len(hist) - 1)

    def tangent(self, lnT, s):
        """d lnT / ds along the solution curve: -(dG/dlnT)^{-1} dG/ds."""
        _, J, Gs = self.jacobian(lnT, s)
        return np.linalg.solve(J, -Gs)


class RCBPressureNLP:
    """
    cyipopt problem in x = [ln T (N), s]:

        maximize   s
        subject to G(ln T; s) = 0                        (N equalities, RCBPressureSystem)
                   f_i(s) (nabla_i - grad_ad_i) <= 0     (layers at least partly radiative are
                                                          stable against convection)

    The RCB pressure is continuous, so there are no indicators and nothing is mixed-integer.
    s is scaled by s_scale in the objective.
    """

    def __init__(self, system, s_bounds, s_scale=1.0):
        self.sys = system
        self.N = system.N
        self.s_bounds = s_bounds
        self.s_scale = s_scale
        self._key, self._val = None, None
        self.history = []

    def _eval(self, x):
        key = x.tobytes()
        if key != self._key:
            lnT, s = x[:self.N], float(x[self.N])
            G, J, Gs = self.sys.jacobian(lnT, s)
            T, r, nabla, g, dg_lo, dg_hi, f, df = self.sys.parts(lnT, s)
            h = f * (nabla - g)
            N = self.N
            H = np.zeros((N - 1, N + 1))
            i = np.arange(N - 1)
            H[i, i] = f * (-1.0 / self.sys.dlnP - dg_lo)
            H[i, i + 1] = f * (1.0 / self.sys.dlnP - dg_hi)
            H[:, N] = df * (nabla - g)
            Jfull = np.zeros((2 * N - 1, N + 1))
            Jfull[:N, :N] = J
            Jfull[:N, N] = Gs
            Jfull[N:] = H
            self._key, self._val = key, (np.concatenate([G, h]), Jfull)
        return self._val

    def objective(self, x):
        return -x[self.N] / self.s_scale

    def gradient(self, x):
        g = np.zeros(self.N + 1)
        g[self.N] = -1.0 / self.s_scale
        return g

    def constraints(self, x):
        return self._eval(x)[0]

    def jacobian(self, x):
        return self._eval(x)[1].ravel()

    def intermediate(self, alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm,
                     regularization_size, alpha_du, alpha_pr, ls_trials):
        self.history.append((iter_count, -obj_value * self.s_scale, inf_pr))

    def bounds(self):
        lb = np.concatenate([np.full(self.N, np.log(50.0)), [self.s_bounds[0]]])
        ub = np.concatenate([np.full(self.N, np.log(1e4)), [self.s_bounds[1]]])
        cl = np.concatenate([np.zeros(self.N), np.full(self.N - 1, -1e19)])
        cu = np.zeros(2 * self.N - 1)
        return lb, ub, cl, cu

    def solve(self, lnT0, s0, ipopt_options=None):
        import cyipopt
        lb, ub, cl, cu = self.bounds()
        prob = cyipopt.Problem(n=self.N + 1, m=2 * self.N - 1, problem_obj=self,
                               lb=lb, ub=ub, cl=cl, cu=cu)
        opts = dict(hessian_approximation='limited-memory', tol=1e-8, constr_viol_tol=1e-8,
                    max_iter=200, print_level=0, mu_strategy='adaptive')
        opts.update(ipopt_options or {})
        for k, v in opts.items():
            prob.add_option(k, v)
        x, info = prob.solve(np.concatenate([lnT0, [s0]]))
        return x, info


# ============================================================================================
# Reduced-space solver: T(s) by Newton, 1-D search on s; outer chemistry/opacity loop
# ============================================================================================
def _rcb_state(system, lnT, s):
    """
    Stability along the curve at (lnT, s):
      h_rad  : max (nabla - grad_ad) over fully radiative layers
      h_part : (nabla - grad_ad) of the layer holding the RCB (0 if s is on a grid level)
      r      : the flux residual vector (r[k+1] is layer k's midpoint)
    """
    d, f, r = system.stability(lnT, s)
    rad = f >= 1.0
    part = (f > 0.0) & (f < 1.0)
    h_rad = float(np.max(d[rad])) if rad.any() else -np.inf
    h_part = float(np.max(d[part])) if part.any() else -np.inf
    return h_rad, h_part, r


def solve_rcb_pressure(system, lnT0, s0, s_tol=1e-3, G_tol=1e-9, walk_tol=1e-4, margin_factor=20.0,
                       max_halvings=8, newton_max_iter=30, broyden=False, verbose=False):
    """
    Reduced-space solve of   max s  s.t.  G(y; s) = 0,  every (partly) radiative layer stable.

    y(s) is followed by a tangent predictor + Newton corrector (RCBPressureSystem.tangent /
    .solve), halving the step in s if Newton fails. The search moves level by level:

    * at a grid level k (layers < k radiative, >= k convective), the RCB can move into layer k
      only if r in layer k is >= 0: inside the RCB layer nabla - grad_ad = -f r / ((1-f) kappa),
      so r < 0 makes it unstable for any f > 0 and the answer is s = ln P[k] exactly;
    * otherwise step to level k+1; if a fully radiative layer has become unstable there, the
      answer lies inside layer k and is found by bisection (to s_tol of the layer's width).

    Intermediate levels are only solved to |G| < walk_tol; a level is re-solved to G_tol when
    the quantity that decides it (max nabla - grad_ad of the radiative layers, or r in the next
    layer) is within margin_factor * walk_tol of zero. The returned point is always solved to
    G_tol. s0 is snapped to the nearest grid level; an unstable start moves up first.
    Returns (lnT, s, info).
    """
    lnP = system.lnP
    N = system.N
    stats = dict(newton_solves=0, newton_its=0, tangents=0, halvings=0, refinements=0, path=[])

    def newton_at(s, lnT_guess, tol):
        lnT, info = system.solve(s, lnT_guess, tol=0.1 * tol, max_iter=newton_max_iter, broyden=broyden)
        stats['newton_solves'] += 1
        stats['newton_its'] += info['iterations']
        return lnT, info['max_abs_G']

    def move(lnT, s_from, s_to, tol, depth=0):
        """Follow the curve from (lnT, s_from) to s_to, solving to |G| < tol."""
        pred = lnT + (s_to - s_from) * system.tangent(lnT, s_from)
        stats['tangents'] += 1
        lnT_new, G = newton_at(s_to, pred, tol)
        if G < tol:
            return lnT_new
        if depth >= max_halvings:
            raise RuntimeError(f'path following failed between s={s_from:.5f} and {s_to:.5f} (|G|={G:.1e})')
        stats['halvings'] += 1
        s_mid = 0.5 * (s_from + s_to)
        lnT_mid = move(lnT, s_from, s_mid, tol, depth + 1)
        return move(lnT_mid, s_mid, s_to, tol, depth + 1)

    def level(k, lnT, tol):
        """State at grid level k; re-solve to G_tol if a decision there is marginal."""
        h_rad, _, r = _rcb_state(system, lnT, lnP[k])
        margin = min(abs(h_rad), abs(r[k + 1]) if k + 1 < N else np.inf)
        if tol > G_tol and margin < margin_factor * tol:
            lnT, G = newton_at(lnP[k], lnT, G_tol)
            stats['refinements'] += 1
            if G >= G_tol:
                raise RuntimeError(f'Newton failed refining level {k} (|G|={G:.1e})')
            h_rad, _, r = _rcb_state(system, lnT, lnP[k])
            tol = G_tol
        stats['path'].append((k, h_rad, float(r[k + 1]) if k + 1 < N else np.nan))
        return lnT, h_rad, r, tol

    def stable(h_rad, h_part):
        return h_rad <= 0.0 and h_part <= 0.0

    k = int(np.clip(np.argmin(np.abs(lnP - s0)), 1, N - 2))
    lnT, G = newton_at(lnP[k], np.asarray(lnT0, dtype=float), walk_tol)
    if G >= walk_tol:
        raise RuntimeError(f'Newton failed at the starting RCB level {k} (|G|={G:.1e})')
    lnT, h_rad, r, tol = level(k, lnT, walk_tol)

    # unstable start: move up level by level until the radiative layers are stable
    while not stable(h_rad, -np.inf):
        if k <= 1:
            raise RuntimeError('no stable RCB found above the start')
        lnT = move(lnT, lnP[k], lnP[k - 1], walk_tol)
        k -= 1
        lnT, h_rad, r, tol = level(k, lnT, walk_tol)

    # stable at level k: deepen while the RCB can enter the next layer
    s_star = None
    while s_star is None:
        if r[k + 1] < 0.0:
            s_star, where = lnP[k], 'level (next layer would need negative convective flux)'
            break
        if k + 1 >= N - 1:
            s_star, where = lnP[k], 'bottom of the grid'
            break
        lnT_next = move(lnT, lnP[k], lnP[k + 1], walk_tol)
        lnT_next, h_next, r_next, tol_next = level(k + 1, lnT_next, walk_tol)
        if stable(h_next, -np.inf):
            k, lnT, r, tol = k + 1, lnT_next, r_next, tol_next
            continue
        # a radiative layer turns superadiabatic inside layer k: bisect (at full accuracy)
        lo, hi = lnP[k], lnP[k + 1]
        lnT_lo, _ = newton_at(lo, lnT, G_tol)
        while hi - lo > s_tol * (lnP[k + 1] - lnP[k]):
            mid = 0.5 * (lo + hi)
            lnT_mid = move(lnT_lo, lo, mid, G_tol)
            h_rad_m, h_part_m, _ = _rcb_state(system, lnT_mid, mid)
            if stable(h_rad_m, h_part_m):
                lo, lnT_lo = mid, lnT_mid
            else:
                hi = mid
        s_star, lnT, where = lo, lnT_lo, 'inside a layer (a radiative layer reaches the adiabat)'

    # the answer is always solved to G_tol (and its decision re-checked there)
    lnT_star, G = newton_at(s_star, lnT, G_tol)
    if G >= G_tol:
        raise RuntimeError(f'final Newton solve failed at s = {s_star:.5f} (|G|={G:.1e})')
    if where.startswith('level'):
        h_rad, _, r = _rcb_state(system, lnT_star, s_star)
        kk = int(np.argmin(np.abs(lnP - s_star)))
        if h_rad > 0 or r[kk + 1] >= 0:
            raise RuntimeError(f'decision at level {kk} flipped at full accuracy '
                               f'(stab {h_rad:+.1e}, r {r[kk + 1]:+.1e}); lower walk_tol')
    i = int(np.clip(np.searchsorted(lnP, s_star, side='right') - 1, 0, N - 2))
    f = float(radiative_fraction(s_star, lnP)[0][i])
    info = dict(stats, s=float(s_star), P_rcb=float(np.exp(s_star)), rcb_layer=i, f=f, limited_by=where,
                max_abs_G=float(np.max(np.abs(system.residual(lnT_star, s_star)))))
    if verbose:
        print(f'  RCB at P = {info["P_rcb"]:.5g} bar (layer {i}, f = {f:.3f}; {where}); '
              f'{stats["newton_solves"]} Newton solves, {stats["newton_its"]} iterations, '
              f'{stats["tangents"]} tangents, {stats["refinements"]} refinements')
    return lnT_star, float(s_star), info


class CoupledFluxResidual:
    """
    The flux residual r(T) with chemistry and opacities evaluated at T itself, which is what
    climate.profile's outer loop converges to. Same interface as FluxResidual (r(T),
    jacobian(T, method), pressure), so RCBPressureSystem uses it unchanged.

    Every new T rebuilds the atmosphere (bundle.add_pt, premix_atmosphere, calculate_atm) via
    FluxResidual.from_bundle. jacobian() is the exact *frozen-opacity* Jacobian at T: it leaves
    out d(opacity)/dT, so Newton on the coupled residual is an inexact Newton (linear
    convergence), with the line search on the coupled |G| controlling the step.
    """

    def __init__(self, bundle, opacityclass, T0, nblocks=1):
        self.bundle, self.opacityclass, self.nblocks = bundle, opacityclass, nblocks
        self._T, self._fr = None, None
        self.n_rebuilds = 0
        fr = self._at(np.asarray(T0, dtype=float))
        self.pressure, self.nlevel = fr.pressure, fr.nlevel

    def _at(self, T):
        if self._T is None or not np.array_equal(T, self._T):
            self._fr = FluxResidual.from_bundle(self.bundle, self.opacityclass, temperature=T)
            self._fr.jacobian_nblocks = self.nblocks
            self._T = np.array(T, dtype=float)
            self.n_rebuilds += 1
        return self._fr

    def __call__(self, T):
        T = np.asarray(T, dtype=float)
        return self._at(T)(T)

    def jacobian(self, T, method='analytic', **kwargs):
        T = np.asarray(T, dtype=float)
        return self._at(T).jacobian(T, method=method, **kwargs)


def solve_rce(bundle, opacityclass, T0, rcb_level0, adiabat, nblocks=1, kappa=1.0, G_tol=1e-7,
              newton_max_iter=80, broyden=True, verbose=True):
    """
    Radiative-convective equilibrium with a continuous RCB pressure and chemistry/opacities
    consistent with T, in one reduced-space solve (no separate inner/outer loops): the
    residual G uses CoupledFluxResidual, so every Newton iterate, path step and stability test
    sees chemistry and opacities at its own T.

    `bundle` must have gravity, effective_temp, inputs_climate and atmosphere (chemistry) set.
    """
    import time
    t0 = time.perf_counter()
    fr = CoupledFluxResidual(bundle, opacityclass, T0, nblocks=nblocks)
    P = np.asarray(fr.pressure, dtype=float)
    system = RCBPressureSystem(fr, adiabat, at='top', kappa=kappa)
    lnT, s, info = solve_rcb_pressure(system, np.log(np.asarray(T0, dtype=float)), np.log(P[rcb_level0]),
                                      G_tol=G_tol, newton_max_iter=newton_max_iter, broyden=broyden,
                                      verbose=verbose)
    return dict(temperature=np.exp(lnT), pressure=P, s=s, P_rcb=info['P_rcb'], rcb_layer=info['rcb_layer'],
                f=info['f'], limited_by=info['limited_by'], max_abs_G=info['max_abs_G'],
                converged=info['max_abs_G'] < G_tol, newton_solves=info['newton_solves'],
                refinements=info['refinements'],
                newton_its=info['newton_its'], tangents=info['tangents'], halvings=info['halvings'],
                flux_calls=system.n_flux, jacobians=system.n_jac, chemistry_rebuilds=fr.n_rebuilds,
                wall=time.perf_counter() - t0)
