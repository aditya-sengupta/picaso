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

def _objective_weighted_sq(nlp, x):
    c = x[nlp.N:]
    return np.sum(nlp.w * c**2), np.concatenate([np.zeros(nlp.N), 2 * nlp.w * c])


def _objective_sq(nlp, x):
    c = x[nlp.N:]
    return np.sum(c**2), np.concatenate([np.zeros(nlp.N), 2 * c])


def _make_subadiabatic_pnorm(p=2):
    """-sum_i w_i max(grad_ad_i - nabla_i, 0)^p : reward subadiabaticity (doc section 3)."""
    def obj(nlp, x):
        lnT = x[:nlp.N]
        nabla, dn_lo, dn_hi = nlp._nabla(lnT)
        g, dg_lo, dg_hi = nlp._grad_ad(lnT)
        s = np.maximum(g - nabla, 0.0)
        f = -np.sum(nlp.w * s**p)
        ds = -p * nlp.w * s**(p - 1)  # d f / d s
        grad = np.zeros(nlp.n)
        grad[:nlp.N - 1] += ds * (dg_lo - dn_lo)
        grad[1:nlp.N] += ds * (dg_hi - dn_hi)
        return f, grad
    return obj


class FluxPenaltyObjective:
    """
    base objective + lam * sum_k (1 - c_{l(k)})^2 r_k(T)^2

    Pushes the radiative rows toward r = 0 (a root, as t_start does) instead of anywhere in
    the +-flux_tol band, and rewards c -> 1 in convective layers (where r is large).
    The gradient needs the flux Jacobian; `value` does not, so line-search trial points cost
    one get_fluxes call, not N.
    """

    def __init__(self, lam, base='weighted_sq'):
        self.lam = lam
        self.base = OBJECTIVES[base] if isinstance(base, str) else base

    def value(self, nlp, x):
        N = nlp.N
        r = nlp.fr(np.exp(x[:N]))
        m = 1 - x[N:][nlp.layer_of_row]
        return self.base(nlp, x)[0] + self.lam * np.sum(m**2 * r**2)

    def __call__(self, nlp, x):
        N = nlp.N
        f, g = self.base(nlp, x)
        g = g.copy()
        r = nlp.fr(np.exp(x[:N]))
        m = 1 - x[N:][nlp.layer_of_row]
        f = f + self.lam * np.sum(m**2 * r**2)
        g[:N] += 2 * self.lam * (m**2 * r) @ nlp._flux_jacobian_lnT(x[:N])
        np.add.at(g, N + nlp.layer_of_row, -2 * self.lam * m * r**2)
        return f, g


OBJECTIVES = {
    'weighted_sq': _objective_weighted_sq,      # sum w_i c_i^2, w_i ∝ Δln P_i (grid-independent)
    'sq': _objective_sq,                        # the CVXPY-workshop toy objective
    'subadiabatic_p2': _make_subadiabatic_pnorm(2),
}


class RCNLP:
    """
    Radiative-convective balance as one nonlinear program, with opacities frozen.

    Variables (n = 2N - 1, N = nlevel):
        x[:N]  = ln T at levels
        x[N:]  = c, convective indicator per layer (0 radiative, 1 convective), N-1 of them

    Constraint blocks, in order (see nlp_rcb_solver_plan.md):
        schw   (N-1):  nabla_i - grad_ad_i                 <= schwarzschild_slack
                       (or <= schwarzschild_slack * c_i if slack_scales_with_c: no slack in
                       radiative layers, slack only to absorb spline-vs-table differences in
                       convective ones)
        mono   (N-2):  c_{i+1} - c_i                       >= 0          (omitted if allow_detached)
        flux   (N)  :  (1 - c_{l(k)}) r_k(T)               in [-flux_tol, flux_tol]
                       where r is FluxResidual's t_start-layout vector and l(0)=0, l(k)=k-1
        adia   (N-1):  c_i (grad_ad_i - nabla_i)           <= adiabat_tol
        smooth (N-2):  |Δ² ln T|                           <= smoothness  (only if smoothness given)
        binary (N-1):  c_i (1 - c_i)                       <= binary_tol  (only if binary_tol given;
                       forces each c_i to within ~binary_tol of 0 or 1)

    nabla_i = Δln T_i / Δln P_i; grad_ad_i from AdiabatSpline at the convec()-style layer means.
    """

    def __init__(self, flux_residual, adiabat, objective='weighted_sq', allow_detached=False,
                 flux_tol=5e-3, schwarzschild_slack=2e-3, adiabat_tol=1e-3, smoothness=None, binary_tol=None, slack_scales_with_c=False,
                 adiabat_at='mean',
                 pin_top_radiative=True, pin_bottom_convective=True, tmin=None, tmax=None,
                 fd_eps=1e-4, fd_min_step=3.0, verbose=True):
        self.fr = flux_residual
        self.adiabat = adiabat
        self.P = np.asarray(flux_residual.pressure, dtype=float)
        self.N = N = len(self.P)
        self.n = 2 * N - 1
        self.dlnP = np.diff(np.log(self.P))
        self.w = self.dlnP / self.dlnP.sum()
        self.objective_fn = OBJECTIVES[objective] if isinstance(objective, str) else objective
        self.allow_detached = allow_detached
        self.flux_tol = flux_tol
        self.schwarzschild_slack = schwarzschild_slack
        self.adiabat_tol = adiabat_tol
        self.smoothness = smoothness
        self.binary_tol = binary_tol
        self.slack_scales_with_c = slack_scales_with_c
        self.adiabat_at = adiabat_at
        self.pin_top_radiative = pin_top_radiative
        self.pin_bottom_convective = pin_bottom_convective
        self.tmin = flux_residual.Opagrid.tmin if tmin is None else tmin
        self.tmax = flux_residual.Opagrid.tmax if tmax is None else tmax
        self.fd_eps, self.fd_min_step = fd_eps, fd_min_step
        self.verbose = verbose

        # constraint block layout
        self.blocks = [('schw', N - 1)]
        if not allow_detached:
            self.blocks.append(('mono', N - 2))
        self.blocks += [('flux', N), ('adia', N - 1)]
        if smoothness is not None:
            self.blocks.append(('smooth', N - 2))
        if binary_tol is not None:
            self.blocks.append(('binary', N - 1))
        self.slices, start = {}, 0
        for name, size in self.blocks:
            self.slices[name] = slice(start, start + size)
            start += size
        self.m = start
        self.layer_of_row = np.concatenate([[0], np.arange(N - 1)])  # flux row k -> indicator l(k)

        self._flux_jac_key = None
        self._flux_jac = None
        self.n_flux_jacobians = 0
        self.history = []
        self._structure = self._sparsity()

    # ---------------- pieces ----------------
    def unpack(self, x):
        return np.exp(x[:self.N]), x[self.N:]

    def _nabla(self, lnT):
        nabla = np.diff(lnT) / self.dlnP
        return nabla, -1.0 / self.dlnP, 1.0 / self.dlnP   # value, d/dlnT_i, d/dlnT_{i+1}

    def _grad_ad(self, lnT):
        T = np.exp(lnT)
        g, dg_dT_lo, dg_dT_hi = self.adiabat.layer(T, self.P, at=self.adiabat_at)
        return g, dg_dT_lo * T[:-1], dg_dT_hi * T[1:]   # chain rule to ln T

    def _flux_jacobian_lnT(self, lnT):
        key = lnT.tobytes()
        if key != self._flux_jac_key:
            T = np.exp(lnT)
            self._flux_jac = self.fr.jacobian(T, eps=self.fd_eps, min_step=self.fd_min_step) * T[None, :]
            self._flux_jac_key = key
            self.n_flux_jacobians += 1
        return self._flux_jac

    # ---------------- cyipopt interface ----------------
    def objective(self, x):
        if hasattr(self.objective_fn, 'value'):
            return self.objective_fn.value(self, x)
        return self.objective_fn(self, x)[0]

    def gradient(self, x):
        return self.objective_fn(self, x)[1]

    def _constraints_no_flux(self, x):
        """All constraint blocks except flux (left as NaN); cheap, no get_fluxes call."""
        N = self.N
        lnT, c = x[:N], x[N:]
        nabla = self._nabla(lnT)[0]
        g = self._grad_ad(lnT)[0]
        out = np.full(self.m, np.nan)
        out[self.slices['schw']] = nabla - g
        if self.slack_scales_with_c:
            out[self.slices['schw']] -= self.schwarzschild_slack * c
        if not self.allow_detached:
            out[self.slices['mono']] = np.diff(c)
        out[self.slices['adia']] = c * (g - nabla)
        if self.smoothness is not None:
            out[self.slices['smooth']] = np.diff(lnT, 2)
        if self.binary_tol is not None:
            out[self.slices['binary']] = c * (1 - c)
        return out

    def constraints(self, x):
        N = self.N
        out = self._constraints_no_flux(x)
        r = self.fr(np.exp(x[:N]))
        out[self.slices['flux']] = (1 - x[N:][self.layer_of_row]) * r
        return out

    def _dense_jacobian(self, x):
        N = self.N
        lnT, c = x[:N], x[N:]
        J = np.zeros((self.m, self.n))
        nabla, dn_lo, dn_hi = self._nabla(lnT)
        g, dg_lo, dg_hi = self._grad_ad(lnT)
        i = np.arange(N - 1)

        s = self.slices['schw']
        J[s.start + i, i] = dn_lo - dg_lo
        J[s.start + i, i + 1] = dn_hi - dg_hi
        if self.slack_scales_with_c:
            J[s.start + i, N + i] = -self.schwarzschild_slack

        if not self.allow_detached:
            s = self.slices['mono']
            k = np.arange(N - 2)
            J[s.start + k, N + k] = -1.0
            J[s.start + k, N + k + 1] = 1.0

        s = self.slices['flux']
        r = self.fr(np.exp(lnT))
        Jr = self._flux_jacobian_lnT(lnT)
        J[s, :N] = (1 - c[self.layer_of_row])[:, None] * Jr
        J[s.start + np.arange(N), N + self.layer_of_row] = -r

        s = self.slices['adia']
        J[s.start + i, i] = c * (dg_lo - dn_lo)
        J[s.start + i, i + 1] = c * (dg_hi - dn_hi)
        J[s.start + i, N + i] = g - nabla

        if self.smoothness is not None:
            s = self.slices['smooth']
            k = np.arange(N - 2)
            J[s.start + k, k] = 1.0
            J[s.start + k, k + 1] = -2.0
            J[s.start + k, k + 2] = 1.0

        if self.binary_tol is not None:
            s = self.slices['binary']
            J[s.start + i, N + i] = 1 - 2 * c
        return J

    def _sparsity(self):
        N = self.N
        S = np.zeros((self.m, self.n), dtype=bool)
        i = np.arange(N - 1)
        s = self.slices['schw']; S[s.start + i, i] = S[s.start + i, i + 1] = True
        if self.slack_scales_with_c:
            S[s.start + i, N + i] = True
        if not self.allow_detached:
            s = self.slices['mono']; k = np.arange(N - 2)
            S[s.start + k, N + k] = S[s.start + k, N + k + 1] = True
        s = self.slices['flux']; S[s, :N] = True; S[s.start + np.arange(N), N + self.layer_of_row] = True
        s = self.slices['adia']; S[s.start + i, i] = S[s.start + i, i + 1] = S[s.start + i, N + i] = True
        if self.smoothness is not None:
            s = self.slices['smooth']; k = np.arange(N - 2)
            S[s.start + k, k] = S[s.start + k, k + 1] = S[s.start + k, k + 2] = True
        if self.binary_tol is not None:
            s = self.slices['binary']; S[s.start + i, N + i] = True
        return np.nonzero(S)

    def jacobianstructure(self):
        return self._structure

    def jacobian(self, x):
        return self._dense_jacobian(x)[self._structure]

    def intermediate(self, alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm,
                     regularization_size, alpha_du, alpha_pr, ls_trials):
        self.history.append(dict(iter=iter_count, obj=obj_value, inf_pr=inf_pr, inf_du=inf_du, mu=mu))

    # ---------------- bounds ----------------
    def variable_bounds(self):
        N = self.N
        lb = np.concatenate([np.full(N, np.log(self.tmin)), np.zeros(N - 1)])
        ub = np.concatenate([np.full(N, np.log(self.tmax)), np.ones(N - 1)])
        if self.pin_top_radiative:
            ub[N] = 0.0
        if self.pin_bottom_convective:
            lb[-1] = 1.0
        return lb, ub

    def constraint_bounds(self):
        inf = 1e20
        cl, cu = np.empty(self.m), np.empty(self.m)
        bounds = dict(schw=(-inf, 0.0 if self.slack_scales_with_c else self.schwarzschild_slack), mono=(0.0, inf),
                      flux=(-self.flux_tol, self.flux_tol), adia=(-inf, self.adiabat_tol),
                      smooth=(-(self.smoothness or 0), self.smoothness or 0),
                      binary=(-1e20, self.binary_tol or 0))
        for name, _ in self.blocks:
            cl[self.slices[name]], cu[self.slices[name]] = bounds[name]
        return cl, cu

    # ---------------- driver ----------------
    def initial_indicators(self, rcb_index, width=1.0):
        """Smooth step in c centred on layer rcb_index (layers below are convective)."""
        j = np.arange(self.N - 1)
        c = 1.0 / (1.0 + np.exp(-(j - rcb_index + 0.5) / width))
        lb, ub = self.variable_bounds()
        return np.clip(c, lb[self.N:], ub[self.N:])

    def solve(self, T0, c0=None, rcb_guess=None, ipopt_options=None):
        try:
            import cyipopt
        except ImportError as e:
            raise ImportError("RCNLP.solve needs cyipopt (conda install -c conda-forge cyipopt)") from e
        import time
        if c0 is None:
            if rcb_guess is None:
                raise ValueError("give c0 or rcb_guess")
            c0 = self.initial_indicators(rcb_guess)
        x0 = np.concatenate([np.log(np.asarray(T0, dtype=float)), np.asarray(c0, dtype=float)])
        lb, ub = self.variable_bounds()
        x0 = np.clip(x0, lb, ub)
        cl, cu = self.constraint_bounds()

        prob = cyipopt.Problem(n=self.n, m=self.m, problem_obj=self, lb=lb, ub=ub, cl=cl, cu=cu)
        opts = dict(hessian_approximation='limited-memory', mu_strategy='adaptive',
                    tol=1e-6, acceptable_tol=1e-4, max_iter=200, print_level=5 if self.verbose else 0)
        opts.update(ipopt_options or {})
        for k, v in opts.items():
            prob.add_option(k, v)

        self.history = []
        n_jac0 = self.n_flux_jacobians
        t0 = time.time()
        x, info = prob.solve(x0)
        elapsed = time.time() - t0
        return self.summarize(x, info=info, elapsed=elapsed, n_flux_jacobians=self.n_flux_jacobians - n_jac0)

    def summarize(self, x, info=None, **extra):
        N = self.N
        T, c = self.unpack(x)
        nabla = self._nabla(x[:N])[0]
        g = self._grad_ad(x[:N])[0]
        r = self.fr(T)
        conv = np.nonzero(c > 0.5)[0]
        rcb = int(conv[0]) if len(conv) else N - 1
        rad_rows = np.nonzero(c[self.layer_of_row] <= 0.5)[0]
        out = dict(temperature=T, pressure=self.P, convective_indicators=c, rcb_index=rcb,
                   dtdp=nabla, grad_ad=g, flux_residual=r,
                   max_flux_residual_radiative=float(np.max(np.abs(r[rad_rows]))) if len(rad_rows) else np.nan,
                   max_superadiabaticity=float(np.max(nabla - g)),
                   history=list(self.history))
        if info is not None:
            out.update(status=info['status'], status_msg=info['status_msg'], objective=info['obj_val'],
                       constraint_violation=float(np.max(np.maximum(info['g'] - self.constraint_bounds()[1], 0)
                                                         + np.maximum(self.constraint_bounds()[0] - info['g'], 0))))
        out.update(extra)
        return out


# ---------------------------------------------------------------------------------------
# Fixed-RCB radiative root (t_start-like), for building reference points
# ---------------------------------------------------------------------------------------

def convective_from_top(T, P, n1, adiabat):
    """
    Rebuild levels n1+1..N-1 from T[n1] downward exactly as climate.profile does:
    T_{j+1} = T_j (P_{j+1}/P_j)^grad_ad(T_j, sqrt(P_j P_{j+1})) for layers j >= n1.
    """
    T = np.array(T, dtype=float)
    for j in range(n1, len(P) - 1):
        g = float(adiabat(T[j], np.sqrt(P[j] * P[j + 1])))
        T[j + 1] = T[j] * (P[j + 1] / P[j]) ** g
    return T


def newton_radiative_root(fr, adiabat, T0, n1, tol=1e-10, max_iter=40, fd_rel=1e-6, verbose=False):
    """
    Solve r_k(T) = 0 for the radiative rows k = 0..n1 (layers 0..n1-1) in the n1+1 unknowns
    T[0..n1], with layers n1.. convective (convective_from_top). This is the square system
    t_start solves for nstr[1] = n1, but driven to a root instead of stopping at |r| < 5e-3.
    Forward-difference Jacobian (relative step fd_rel), Newton with backtracking.
    Returns (T, info).
    """
    P = fr.pressure
    u = np.array(T0[:n1 + 1], dtype=float)
    full = lambda u_: convective_from_top(np.concatenate([u_, T0[n1 + 1:]]), P, n1, adiabat)
    res = lambda u_: fr(full(u_))[:n1 + 1]
    r = res(u)
    hist = [float(np.max(np.abs(r)))]
    for it in range(max_iter):
        if hist[-1] < tol:
            break
        J = np.empty((n1 + 1, n1 + 1))
        for k in range(n1 + 1):
            du = fd_rel * u[k]
            up = u.copy(); up[k] += du
            J[:, k] = (res(up) - r) / du
        step = np.linalg.solve(J, -r)
        step *= min(1.0, 0.3 / np.max(np.abs(step / u)))   # at most 30% change per level
        alpha = 1.0
        while True:
            u_new = u + alpha * step
            r_new = res(u_new)
            if np.max(np.abs(r_new)) < (1 - 1e-4 * alpha) * hist[-1] or alpha < 1e-6:
                break
            alpha *= 0.5
        u, r = u_new, r_new
        hist.append(float(np.max(np.abs(r))))
        if verbose:
            print(f"  newton {it}: max|r| = {hist[-1]:.2e} (alpha {alpha:g})")
        if alpha < 1e-6:
            break
    return full(u), dict(max_abs_r=hist[-1], history=hist, iterations=len(hist) - 1)
