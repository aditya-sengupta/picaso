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


T_MAX = 5199.9   # upper temperature limit on solver iterates (K), as in main PICASO
SHALLOW_START = 40   # default starting RCB level for the bracketing search (above any expected RCB)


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

    def _seed(self, T, Flev, Fmid):
        """Cache r(T) from thermal net fluxes a Jacobian kernel computed in the same pass."""
        if self._vis is not None:
            fv, fvl = self._vis
        elif not self.compute_reflected:
            fv = fvl = np.zeros(self.nlevel)
        else:
            return                     # the visible part needs one get_fluxes call first
        r = np.empty(self.nlevel)
        r[0] = self.rfaci * Flev[0] + self.rfacv * fv[0] + self.tidal[0]
        r[1:] = (self.rfaci * Fmid + self.rfacv * fvl + self.tidal)[:-1]
        r /= self.norm
        self._cache_key, self._cache_val = np.asarray(T, dtype=float).tobytes(), r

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
            # r(T) can come from the same pass (slightly dearer kernel): only if it isn't cached
            want = T.tobytes() != self._cache_key
            Jlev, Jmid, Flev, Fmid = thermal_flux_jacobian(
                self.Atmosphere, self.OpacityWEd, self.OpacityNoEd, self.ScatteringPhase, self.Disco,
                self.Opagrid, T=T, do_holes=self.do_holes, fhole=self.fhole or 0.0,
                hole_OpacityWEd=self.holes[0], hole_OpacityNoEd=self.holes[1],
                nblocks=getattr(self, 'jacobian_nblocks', 1), return_flux=True, compute_flux=want)
            if want:
                self._seed(T, Flev, Fmid)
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

    def __init__(self, fr, adiabat, at='top', kappa=1.0, jacobian_method=None):
        self.fr, self.adiabat, self.at, self.kappa = fr, adiabat, at, kappa
        # flux Jacobian: 'full' (with d(opacity)/dT) for a CoupledFluxResidual, else 'analytic'
        self.jacobian_method = jacobian_method or ('full' if isinstance(fr, CoupledFluxResidual) else 'analytic')
        self.P = np.asarray(fr.pressure, dtype=float)
        self.lnP = np.log(self.P)
        self.dlnP = np.diff(self.lnP)
        self.N = len(self.P)
        self.n_flux = 0
        self.n_jac = 0
        # iterates are clipped to [T_min, T_max] like t_start's "artificial damper"; T_max = 5199.9 K
        # as in main PICASO, T_min = the opacity grid's tmin when the residual carries one
        self.T_max = T_MAX
        opagrid = getattr(getattr(fr, 'fr_ref', None) or getattr(fr, '_fr', None) or fr, 'Opagrid', None)
        self.T_min = float(opagrid.tmin) if opagrid is not None else 0.0

    def clip(self, lnT):
        return np.clip(lnT, np.log(max(self.T_min, 1e-300)), np.log(self.T_max))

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
        # the Jacobian first: its kernel also computes r(T), so parts() below reuses it
        Jr = self.fr.jacobian(np.exp(lnT), method=self.jacobian_method) * np.exp(lnT)[None, :]   # dr/dlnT
        T, r, nabla, g, dg_lo, dg_hi, f, df = self.parts(lnT, s)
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
        if getattr(self.fr, 'lazy', False):
            return self._solve_lazy(s, lnT0, tol=tol, max_iter=max_iter, max_dlnT=max_dlnT, broyden=broyden)
        lnT = np.array(lnT0, dtype=float)
        # Jacobian first: its kernel also returns r(lnT0), so the start costs no separate flux call
        G, J, _ = self.jacobian(lnT, s)
        hist = [float(np.max(np.abs(G)))]
        J_current = True
        refreshed = False
        for _ in range(max_iter):
            if hist[-1] < tol:
                break
            if J is None or (not broyden and not J_current):
                G, J, _ = self.jacobian(lnT, s)
            J_current = False
            step = np.linalg.solve(J, -G)
            step *= min(1.0, max_dlnT / np.max(np.abs(step)))
            alpha = 1.0
            while True:
                G_new = self.residual(self.clip(lnT + alpha * step), s)
                if np.max(np.abs(G_new)) < (1 - 1e-4 * alpha) * hist[-1] or alpha < 1e-6:
                    break
                alpha *= 0.5
            if alpha < 1e-6:
                if broyden and not refreshed:   # stale Broyden Jacobian: refresh and retry
                    J, refreshed = None, True
                    continue
                break
            dy = self.clip(lnT + alpha * step) - lnT
            if broyden and dy @ dy > 0:      # dy = 0 if the step was clipped away entirely
                J = J + np.outer(G_new - G - J @ dy, dy) / (dy @ dy)
            lnT, G = lnT + dy, G_new
            hist.append(float(np.max(np.abs(G))))
        return lnT, dict(max_abs_G=hist[-1], iterations=len(hist) - 1)

    def _solve_lazy(self, s, lnT0, tol=1e-10, max_iter=30, max_dlnT=0.3, broyden=False,
                    eta0=0.3, eta_min=0.05, eta_max=0.5, ew_gamma=0.9, radius_bounds=(0.005, 0.3)):
        """
        Newton on G(.; s) = 0 when self.fr is a LazyCoupledFluxResidual: steps use the linearized
        opacity model, and chemistry/opacities are refreshed (at the current T) when

          1. the model residual is already below eta * (the opacity change the model is
             extrapolating), |G_model| <= eta * |f * J_opa (T - T_ref)|: further frozen steps would
             only polish a stale model (inexact Newton). eta follows Eisenstat-Walker,
             eta = gamma (|G_k| / |G_k-1|)^2 over the true residuals at successive refreshes;
          2. T has drifted the trust radius from T_ref, max|ln T - ln T_ref| >= radius;
          3. the model says converged (|G_model| < tol), or its line search fails.

        At each refresh rho = (actual decrease of the true |G|) / (decrease the model predicted)
        since the phase began; rho > 0.75 at the radius doubles it, rho < 0.25 halves it, and a
        true |G| above the phase's starting value rejects the phase (back to its start, radius / 4).
        The solve always ends on a fresh point, so stability decisions see current chemistry.
        """
        fr = self.fr
        lo, hi = radius_bounds
        f, _ = radiative_fraction(s, self.lnP)
        w = np.concatenate([[1.0], f])           # dG/dr row weights

        def gnorm(G):
            return float(np.max(np.abs(G)))

        lnT = np.array(lnT0, dtype=float)
        G, J, _ = self.jacobian(lnT, s)               # Jacobian first: its kernel also gives r
        phase_start, G_start = lnT.copy(), gnorm(G)   # model value at the phase start
        G_true_prev = None
        eta = eta0
        refreshed_J = True
        J_current = True       # J was computed at the current lnT
        its = 0
        force = False
        while True:
            T = np.exp(lnT)
            fresh = fr.is_fresh(T)
            Gn = gnorm(G)
            if fresh and Gn < tol:
                break
            if not fresh:
                drift = float(np.max(np.abs(lnT - np.log(fr.T_ref))))
                stale = float(np.max(np.abs(w * fr.opacity_change(T))))
                if force or Gn < tol or Gn <= eta * stale or drift >= 0.999 * fr.radius or its >= max_iter:
                    force = False
                    G_model = Gn
                    new_opa = fr.refresh(T)
                    G = self.residual(lnT, s)
                    Gt = gnorm(G)
                    if Gt > G_start and not np.array_equal(lnT, phase_start):
                        # the model misled us: back to the phase start, with a smaller radius
                        fr.radius = max(lo, 0.25 * fr.radius)
                        lnT = phase_start.copy()
                        fr.refresh(np.exp(lnT), opacity_jacobian=True)
                        G = self.residual(lnT, s)
                        phase_start, G_start, J = lnT.copy(), gnorm(G), None
                        continue
                    pred = G_start - G_model
                    rho = (G_start - Gt) / pred if pred > 0 else 1.0
                    if rho > 0.75 and drift >= 0.999 * fr.radius:
                        fr.radius = min(hi, 2.0 * fr.radius)
                    elif rho < 0.25:
                        fr.radius = max(lo, 0.5 * fr.radius)
                        if not new_opa:     # the kept opacity Jacobian may be what missed
                            fr.refresh(T, opacity_jacobian=True)
                            new_opa = True
                    if G_true_prev:
                        eta = min(eta_max, max(eta_min, ew_gamma * (Gt / G_true_prev)**2))
                    G_true_prev = Gt
                    phase_start, G_start = lnT.copy(), Gt
                    if new_opa or not broyden:
                        J = None            # otherwise Broyden keeps updating across the refresh
                    continue
            if its >= max_iter:
                break
            if J is None or (not broyden and not J_current):
                G, J, _ = self.jacobian(lnT, s)
                refreshed_J = True
            J_current = False
            step = np.linalg.solve(J, -G)
            drift = float(np.max(np.abs(lnT - np.log(fr.T_ref))))
            cap = min(max_dlnT, max(fr.radius - drift, 0.25 * fr.radius))
            step *= min(1.0, cap / np.max(np.abs(step)))
            alpha = 1.0
            while True:
                G_new = self.residual(self.clip(lnT + alpha * step), s)
                if gnorm(G_new) < (1 - 1e-4 * alpha) * Gn or alpha < 1e-6:
                    break
                alpha *= 0.5
            its += 1
            if alpha < 1e-6:
                if broyden and not refreshed_J:
                    J = None
                    continue
                if not fresh:
                    force = True
                    continue
                break
            dy = self.clip(lnT + alpha * step) - lnT
            if broyden and dy @ dy > 0:      # dy = 0 if the step was clipped away entirely
                J = J + np.outer(G_new - G - J @ dy, dy) / (dy @ dy)
                refreshed_J = False
            lnT, G = lnT + dy, G_new
        return lnT, dict(max_abs_G=gnorm(G), iterations=its)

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
                       max_halvings=8, newton_max_iter=30, broyden=False, k_max=None,
                       bracket_halvings=3, verbose=False):
    """
    Reduced-space solve of   max s  s.t.  G(y; s) = 0,  every (partly) radiative layer stable.

    y(s) is followed by a tangent predictor + Newton corrector (RCBPressureSystem.tangent /
    .solve), halving the step in s if Newton fails. The search brackets the RCB level:

    * start at a shallow grid level (s0, snapped; e.g. level 40), where the radiative zone is small
      and the starting solve is feasible; if its radiative layers are unstable, move up first;
    * a level m is *good* if the curve can be followed to it from the deepest good level found so
      far (predictor-corrector, at most bracket_halvings step halvings), its radiative layers are
      stable, and r in layer m is >= 0 (the RCB can enter layer m: inside the RCB layer
      nabla - grad_ad = -f r / ((1-f) kappa)). A failed continuation counts as too deep;
    * bisect on m between the start and k_max (default: the deepest level). Every trial starts
      from a good, feasible point. This assumes a single change from good to not good;
    * with good level lo and bad level hi = lo + 1: if hi is stable (so r < 0 in its next layer)
      the answer is s = ln P[hi] exactly; otherwise a radiative layer reaches the adiabat inside
      layer lo, and the answer is found by bisection in s (to s_tol of the layer's width).

    Trial levels are only solved to |G| < walk_tol; a level is re-solved to G_tol when the
    quantity that decides it (max nabla - grad_ad of the radiative layers, or r in the next layer)
    is within margin_factor * walk_tol of zero. The returned point is always solved to G_tol.
    Returns (lnT, s, info); info['bracket'] lists the trial levels and their verdicts.
    """
    lnP = system.lnP
    N = system.N
    stats = dict(newton_solves=0, newton_its=0, tangents=0, halvings=0, refinements=0, path=[])

    def newton_at(s, lnT_guess, tol):
        lnT, info = system.solve(s, lnT_guess, tol=0.1 * tol, max_iter=newton_max_iter, broyden=broyden)
        stats['newton_solves'] += 1
        stats['newton_its'] += info['iterations']
        return lnT, info['max_abs_G']

    def move(lnT, s_from, s_to, tol, depth=0, halvings=None):
        """Follow the curve from (lnT, s_from) to s_to, solving to |G| < tol."""
        halvings = max_halvings if halvings is None else halvings
        pred = system.clip(lnT + (s_to - s_from) * system.tangent(lnT, s_from))
        stats['tangents'] += 1
        lnT_new, G = newton_at(s_to, pred, tol)
        if G < tol:
            return lnT_new
        if depth >= halvings:
            raise RuntimeError(f'path following failed between s={s_from:.5f} and {s_to:.5f} (|G|={G:.1e})')
        stats['halvings'] += 1
        s_mid = 0.5 * (s_from + s_to)
        lnT_mid = move(lnT, s_from, s_mid, tol, depth + 1, halvings)
        return move(lnT_mid, s_mid, s_to, tol, depth + 1, halvings)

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

    def bisect_layer(k, lnT):
        """A radiative layer turns superadiabatic inside layer k: bisect (at full accuracy)."""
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
        return lo, lnT_lo, 'inside a layer (a radiative layer reaches the adiabat)'

    # bisect on the level: good(m) = continuation converges, stable, r[m+1] >= 0
    s_star = None
    stats['bracket'] = []
    k_end = N - 2 if k_max is None else int(min(k_max, N - 2))
    lo, lnT_lo, r_lo = k, lnT, r
    hi, hi_state = k_end + 1, None          # k_end + 1: sentinel, never evaluated
    if r_lo[lo + 1] < 0.0:
        s_star, where = lnP[lo], 'level (next layer would need negative convective flux)'
    while s_star is None and hi - lo > 1:
        m = (lo + hi) // 2
        try:
            lnT_m = move(lnT_lo, lnP[lo], lnP[m], walk_tol, halvings=bracket_halvings)
            lnT_m, h_m, r_m, _ = level(m, lnT_m, walk_tol)
            is_stable = stable(h_m, -np.inf)
            good = is_stable and r_m[m + 1] >= 0.0
        except RuntimeError:
            is_stable, good, lnT_m = False, False, None
            stats['path'].append((m, np.nan, np.nan))
        stats['bracket'].append((m, 'good' if good else ('r<0' if is_stable else 'too deep')))
        if good:
            lo, lnT_lo, r_lo = m, lnT_m, r_m
        else:
            hi, hi_state = m, (is_stable, lnT_m)
    if s_star is None:
        if hi > k_end:
            s_star, lnT, where = lnP[lo], lnT_lo, 'bottom of the search range'
        elif hi_state[0]:
            # level hi is stable but its next layer needs negative convective flux
            s_star, lnT, where = lnP[hi], hi_state[1], 'level (next layer would need negative convective flux)'
        else:
            s_star, lnT, where = bisect_layer(lo, lnT_lo)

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
    FluxResidual.from_bundle. jacobian() defaults to the full Jacobian, including d(opacity)/dT
    from the chemistry/opacity tables; method='analytic' gives the frozen-opacity one.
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

    @staticmethod
    def _props(fr):
        return (np.array(fr.OpacityNoEd.DTAU, dtype=float), np.array(fr.OpacityWEd.W0_no_raman, dtype=float),
                np.array(fr.OpacityNoEd.COSB, dtype=float))

    def optical_derivatives(self, T, rel_step=1e-4):
        """
        d(DTAU, W0_no_raman, COSB)/dT for every layer with respect to its two bounding levels,
        through the whole chemistry/opacity pipeline (Visscher chemistry table, premixed
        k-table interpolation in (1/T, log P), continuum tables, layer averaging, column mass).

        Layer i depends only on levels i and i+1, so perturbing all even (or all odd) levels at
        once moves each layer through exactly one of its levels. Central differences over the
        two colorings give every derivative from 4 table evaluations.
        Returns three arrays of shape (nlayer, nwno, ngauss, 2): [..., 0] = d/dT_i, [..., 1] = d/dT_{i+1}.
        """
        T = np.asarray(T, dtype=float)
        nlev = len(T)
        nlay = nlev - 1
        h = rel_step * T
        out = None
        for parity in (0, 1):
            mask = (np.arange(nlev) % 2 == parity).astype(float)
            plus = self._props(FluxResidual.from_bundle(self.bundle, self.opacityclass, temperature=T + h * mask))
            minus = self._props(FluxResidual.from_bundle(self.bundle, self.opacityclass, temperature=T - h * mask))
            self.n_rebuilds += 2
            if out is None:
                out = [np.zeros(a.shape + (2,)) for a in plus]
            for i in range(nlay):
                k = i if i % 2 == parity else i + 1      # the level of layer i that moved
                c = k - i
                for o, ap, am in zip(out, plus, minus):
                    o[i, ..., c] = (ap[i] - am[i]) / (2 * h[k])
        self._T = None   # the bundle now holds a perturbed T; force a rebuild on the next call
        return out

    def jacobian(self, T, method='full', **kwargs):
        """
        dr/dT. method='full' (default): exact two-stream derivative including the temperature
        dependence of the optical properties (optical_derivatives). 'analytic': frozen opacities.
        'fd': forward differences with frozen opacities.
        """
        T = np.asarray(T, dtype=float)
        if method != 'full':
            return self._at(T).jacobian(T, method=method, **kwargs)
        from .flux_jacobian import thermal_flux_jacobian_full
        dprops = self.optical_derivatives(T, **kwargs)
        fr = self._at(T)
        if fr.do_holes:
            raise NotImplementedError("full Jacobian with patchy clouds")
        Jlev, Jmid, Flev, Fmid = thermal_flux_jacobian_full(fr.Atmosphere, fr.OpacityWEd, fr.OpacityNoEd,
                                                            fr.ScatteringPhase, fr.Disco, fr.Opagrid, *dprops,
                                                            T=T, nblocks=self.nblocks, return_flux=True)
        fr._seed(T, Flev, Fmid)
        J = np.empty((fr.nlevel, fr.nlevel))
        J[0] = Jlev[0]
        J[1:] = Jmid[:-1]
        return fr.rfaci * J / fr.norm


class LazyCoupledFluxResidual(CoupledFluxResidual):
    """
    The coupled residual, with chemistry and opacities refreshed only when needed.

    Between refreshes it is the linearized model
        r_model(T) = r_frozen(T; T_ref) + J_opa (T - T_ref),
    where r_frozen has chemistry/opacities frozen at T_ref and J_opa = J_full - J_frozen (both
    at T_ref) is the opacity part of the exact Jacobian. At T = T_ref the model, its value and
    its Jacobian, equal the coupled residual's. RCBPressureSystem.solve decides when to refresh
    (see _solve_lazy); `radius` is the trust radius in max|ln T - ln T_ref|, kept across solves.
    """
    lazy = True

    def __init__(self, bundle, opacityclass, T0, nblocks=1, radius=0.05, keep_opacity_jacobian=True,
                 opa_radius=0.1):
        super().__init__(bundle, opacityclass, T0, nblocks=nblocks)
        self.radius = radius
        self.keep_opacity_jacobian, self.opa_radius = keep_opacity_jacobian, opa_radius
        self.n_refresh = 0
        self.n_opa_jac = 0
        self.T_ref = self.T_opa = None
        self.refresh(np.asarray(T0, dtype=float))

    def refresh(self, T, opacity_jacobian=None):
        """
        Re-evaluate chemistry/opacities at T (one rebuild). The opacity Jacobian J_opa is kept
        from an earlier refresh (cheap refresh) unless opacity_jacobian=True, keep_opacity_jacobian
        is False, or T has moved more than opa_radius in ln T since J_opa was computed.
        """
        T = np.array(T, dtype=float)
        if opacity_jacobian is None:
            opacity_jacobian = (not self.keep_opacity_jacobian or self.T_opa is None
                                or np.max(np.abs(np.log(T / self.T_opa))) > self.opa_radius)
        if opacity_jacobian:
            J_full = CoupledFluxResidual.jacobian(self, T, method='full')
            fr = self._at(T)
            self.J_opa = J_full - fr.jacobian(T, method='analytic')
            self.T_opa = T
            self.n_opa_jac += 1
        else:
            fr = self._at(T)
        self.fr_ref, self.T_ref = fr, T
        self.n_refresh += 1
        return opacity_jacobian

    def is_fresh(self, T):
        return self.T_ref is not None and np.array_equal(np.asarray(T, dtype=float), self.T_ref)

    def opacity_change(self, T):
        """J_opa (T - T_ref): the linearized change in r from the opacities since T_ref."""
        return self.J_opa @ (np.asarray(T, dtype=float) - self.T_ref)

    def __call__(self, T):
        T = np.asarray(T, dtype=float)
        return self.fr_ref(T) + self.opacity_change(T)

    def jacobian(self, T, method=None, **kwargs):
        T = np.asarray(T, dtype=float)
        return self.fr_ref.jacobian(T, method='analytic') + self.J_opa


def solve_rce(bundle, opacityclass, T0, rcb_level0, adiabat, nblocks=1, kappa=1.0, G_tol=1e-7,
              newton_max_iter=80, jacobian='full', broyden=True, refresh='lazy', keep_opacity_jacobian=True,
              k_max=None, verbose=True):
    """
    Radiative-convective equilibrium with a continuous RCB pressure and chemistry/opacities
    consistent with T, in one reduced-space solve (no separate inner/outer loops): the
    residual G uses CoupledFluxResidual, so every Newton iterate, path step and stability test
    sees chemistry and opacities at its own T.

    `bundle` must have gravity, effective_temp, inputs_climate and atmosphere (chemistry) set.
    rcb_level0 is the shallow level the bracketing search starts from (SHALLOW_START = 40 in the
    tests); it should lie above the expected RCB, where the starting solve is feasible.
    jacobian='full' (default): exact Newton, with d(opacity)/dT from the chemistry/opacity
    tables. jacobian='analytic': frozen-opacity Jacobian. broyden=True (default): the Jacobian
    is computed once per Newton solve and then Broyden-updated (fastest in tests with either).
    refresh='lazy' (default, needs jacobian='full'): chemistry/opacities are refreshed only when
    RCBPressureSystem._solve_lazy's heuristic asks, and a refresh keeps the previous opacity
    Jacobian unless the model's prediction missed or T moved > 10% since it was computed
    (keep_opacity_jacobian=False recomputes it at every refresh). refresh='every': at every T.
    """
    import time
    t0 = time.perf_counter()
    if refresh == 'lazy':
        if jacobian != 'full':
            raise ValueError("refresh='lazy' needs jacobian='full'")
        fr = LazyCoupledFluxResidual(bundle, opacityclass, T0, nblocks=nblocks,
                                     keep_opacity_jacobian=keep_opacity_jacobian)
    else:
        fr = CoupledFluxResidual(bundle, opacityclass, T0, nblocks=nblocks)
    P = np.asarray(fr.pressure, dtype=float)
    system = RCBPressureSystem(fr, adiabat, at='top', kappa=kappa, jacobian_method=jacobian)
    lnT, s, info = solve_rcb_pressure(system, np.log(np.asarray(T0, dtype=float)), np.log(P[rcb_level0]),
                                      G_tol=G_tol, newton_max_iter=newton_max_iter, broyden=broyden,
                                      k_max=k_max, verbose=verbose)
    return dict(temperature=np.exp(lnT), pressure=P, s=s, P_rcb=info['P_rcb'], rcb_layer=info['rcb_layer'],
                f=info['f'], limited_by=info['limited_by'], max_abs_G=info['max_abs_G'],
                converged=info['max_abs_G'] < G_tol, newton_solves=info['newton_solves'],
                refinements=info['refinements'],
                newton_its=info['newton_its'], tangents=info['tangents'], halvings=info['halvings'],
                flux_calls=system.n_flux, jacobians=system.n_jac, chemistry_rebuilds=fr.n_rebuilds,
                refreshes=getattr(fr, 'n_refresh', None), opacity_jacobians=getattr(fr, 'n_opa_jac', None),
                wall=time.perf_counter() - t0)
