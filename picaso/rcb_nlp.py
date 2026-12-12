"""
Radiative-convective equilibrium with a continuous radiative-convective boundary (RCB) pressure.

See nlp_rcb_formulation.md and nlp_rcb_progress.md at the repo root.
- FluxResidual: the radiative flux residual r(T) with frozen opacities, in t_start's layout
- AdiabatBilinear: exactly PICASO's did_grad_cp lookup, with its piecewise derivatives
- RCBPressureSystem: G(ln T; s) = 0, continuous in the RCB log-pressure s, and its Newton solve
- RCBPressureNLP: the same problem as one full-space IPOPT solve (max s subject to stability)
- solve_rcb_pressure: the reduced-space search, bracketing the RCB level from a shallow start
- CoupledFluxResidual: r(T) with chemistry and opacities recomputed at T
- solve_rce: everything together
"""
import time
from collections import namedtuple

import numpy as np

from .climate import calculate_atm, get_fluxes, replace_temp, make_opagrid as _make_opagrid
from .fluxes import tidal_flux

InjectionBundleT = namedtuple('InjectionBundle', ['inject_energy', 'inject_beam', 'wave_in', 'pm', 'hratio', 'beam_profile'])

T_MAX = 5199.9        # upper temperature limit on solver iterates (K), as in main PICASO
SHALLOW_START = 40    # starting RCB level for the bracketing search (above any expected RCB)
MAX_DLNT = 0.3        # Newton step cap, max |d ln T|
WALK_TOL = 1e-4       # |G| tolerance for trial levels of the RCB search
MARGIN_FACTOR = 20.0  # re-solve a level to G_tol when its decision is within this * WALK_TOL of 0
S_TOL = 1e-3          # in-layer bisection tolerance, as a fraction of the layer's width in ln P
MAX_HALVINGS = 8      # step halvings in s along the path (bracket trials: BRACKET_HALVINGS)
BRACKET_HALVINGS = 3


def make_opagrid(opacityclass, teff):
    """Same Opagrid construction as `inputs.climate` in justdoit.py."""
    tmin = min(opacityclass.temps) * (1 - 0.3) if teff > 300 else 10
    return _make_opagrid(opacityclass.nwno, opacityclass.delta_wno, opacityclass.wno,
                    opacityclass.ngauss, opacityclass.gauss_wts, tmin, 10_000)


def make_tidal(teff, pressure, grav_cgs):
    """sigma*Teff^4 term (no energy injection), as in `inputs.climate`."""
    col_den = 1e6 * (pressure[1:] - pressure[:-1]) / grav_cgs
    return tidal_flux(teff, len(pressure), pressure, col_den, InjectionBundleT(False, False, 0, 1, 1, 0))


def _assemble(Flev, Fmid):
    """t_start's row layout: the top level, then the layer midpoints."""
    return np.concatenate([np.asarray(Flev)[:1], np.asarray(Fmid)[:-1]])


class FluxResidual:
    """
    Net radiative flux imbalance as a function of the level temperatures, with opacities held
    fixed (as in `climate.t_start`). r has length nlevel, in the `t_start` layout:

        r[0] = flux_net[0]  (top level),  r[j] = flux_net_midpt[j-1]  (layer j-1's midpoint),

    flux_net = rfaci*F_IR + rfacv*F_vis + tidal, normalized by |tidal[0]| = sigma Teff^4.
    Radiative layers have r ~ 0 (t_start stops at max|r| < 5e-3); in convective layers r is what
    convection carries. The visible part is computed once and held fixed, as in t_start.
    """

    def __init__(self, Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Opagrid,
                 F0PI, rfaci, rfacv, tidal, holes=(None, None), fhole=None):
        self.Atmosphere, self.OpacityWEd, self.OpacityNoEd = Atmosphere, OpacityWEd, OpacityNoEd
        self.ScatteringPhase, self.Disco, self.Opagrid, self.F0PI = ScatteringPhase, Disco, Opagrid, F0PI
        self.rfaci, self.rfacv, self.tidal = rfaci, rfacv, np.asarray(tidal)
        self.norm = abs(self.tidal[0])
        self.pressure = np.asarray(Atmosphere.p_level)
        self.nlevel = len(self.pressure)
        self.do_holes, self.holes, self.fhole = holes[0] is not None, holes, fhole
        self.compute_reflected = rfacv != 0
        self._vis = None                      # cached visible fluxes (levels, layers)
        self._cache_key = self._cache_val = None
        self._flux_args = None                # fused-kernel inputs, built on first use

    @classmethod
    def from_bundle(cls, bundle, opacityclass, temperature=None, verbose=False):
        """
        Build from a `jdi.inputs` bundle with gravity, effective_temp, inputs_climate and
        atmosphere (chemistry) set. Chemistry and opacities are evaluated at `temperature`
        (default: the climate guess) and then frozen.
        """
        inputs = bundle.inputs
        pressure = np.asarray(inputs['climate']['pressure'])
        T = np.asarray(inputs['climate']['guess_temp'] if temperature is None else temperature, dtype=float)
        teff, grav_cgs = inputs['planet']['T_eff'], inputs['planet']['gravity']
        if 'nostar' in inputs['star']['database']:
            rfacv, F0PI = 0.0, np.ones(opacityclass.nwno)
            opacityclass.relative_flux = F0PI
        else:
            rfacv, F0PI = inputs['climate']['rfacv'], opacityclass.relative_flux
        bundle.add_pt(T, pressure)
        bundle.premix_atmosphere(opa=opacityclass, quench_levels=None, verbose=verbose)
        OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Atmosphere, holes = calculate_atm(bundle, opacityclass)
        fhole = inputs['climate'].get('virga_kwargs', {}).get('patchy_fhole', None)
        return cls(Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, make_opagrid(opacityclass, teff),
                   F0PI, inputs['climate']['rfaci'], rfacv, make_tidal(teff, pressure, grav_cgs),
                   holes=holes, fhole=fhole)

    def _get_fluxes(self, T, reflected):
        Atm = replace_temp(self.Atmosphere, np.ascontiguousarray(T, dtype=float))
        holes = dict(do_holes=True, fhole=self.fhole, hole_OpacityWEd=self.holes[0],
                     hole_OpacityNoEd=self.holes[1]) if self.do_holes else {}
        return get_fluxes(Atm, self.OpacityWEd, self.OpacityNoEd, self.ScatteringPhase, self.Disco,
                          self.Opagrid, self.F0PI, reflected, True, **holes)

    def _thermal_fluxes(self, T):
        """Net thermal fluxes (levels, midpoints) from the fused kernel; same as get_fluxes' to ~1e-14."""
        if self._flux_args is None:
            from .flux_jacobian import thermal_net_fluxes
            A, O, D, G = self.Atmosphere, self.OpacityNoEd, self.Disco, self.Opagrid
            c = lambda a: np.ascontiguousarray(a, dtype=float)
            sr = np.broadcast_to(np.asarray(self.ScatteringPhase.surf_reflect, dtype=float), (G.nwno,))
            self._flux_args = (thermal_net_fluxes, (c(A.p_level), c(G.wno), c(G.delta_wno), c(O.DTAU),
                               c(self.OpacityWEd.W0_no_raman), c(O.COSB), c(G.gauss_wts), c(D.ubar1),
                               c(D.gweight), c(D.tweight), c(sr)))
        f, args = self._flux_args
        return f(np.ascontiguousarray(T, dtype=float), *args)[:2]

    def net_fluxes(self, T):
        """Unnormalized (flux_net at levels, flux_net at layer midpoints), in erg/cm^2/s."""
        T = np.asarray(T, dtype=float)
        if self.do_holes or (self.compute_reflected and self._vis is None):
            out = self._get_fluxes(T, self.compute_reflected and self._vis is None)
            if self._vis is None:
                self._vis = (out[1][0, 0, :].copy(), out[0][0, 0, :].copy())
            Flev, Fmid = out[5], out[4]
        else:
            Flev, Fmid = self._thermal_fluxes(T)
            if self._vis is None:
                self._vis = (np.zeros(self.nlevel),) * 2
        fv, fvl = self._vis
        flux_net = self.rfaci * Flev + self.rfacv * fv + self.tidal
        flux_net_midpt = self.rfaci * Fmid + self.rfacv * fvl + self.tidal
        return flux_net, flux_net_midpt[:-1]     # layer arrays have length nlevel; the last is unused

    def _seed(self, T, Flev, Fmid):
        """Cache r(T) from thermal net fluxes a Jacobian kernel computed in the same pass."""
        if self._vis is None and self.compute_reflected:
            return                               # the visible part needs one get_fluxes call first
        fv, fvl = self._vis if self._vis is not None else (np.zeros(self.nlevel),) * 2
        r = _assemble(self.rfaci * Flev + self.rfacv * fv + self.tidal,
                      self.rfaci * Fmid + self.rfacv * fvl + self.tidal) / self.norm
        self._cache_key, self._cache_val = np.asarray(T, dtype=float).tobytes(), r

    def __call__(self, T):
        """Normalized residual vector r(T), length nlevel."""
        T = np.asarray(T, dtype=float)
        if T.tobytes() != self._cache_key:
            flux_net, flux_net_midpt = self.net_fluxes(T)
            self._cache_key = T.tobytes()
            self._cache_val = np.concatenate([[flux_net[0]], flux_net_midpt]) / self.norm
        return self._cache_val.copy()

    def jacobian(self, T, method='fd'):
        """
        dr/dT (nlevel x nlevel). method='fd': forward differences with step max(1e-4 T, 3 K), as
        in t_start. method='analytic': exact (flux_jacobian.thermal_flux_jacobian); it also
        returns the fluxes, which seed r(T) when it isn't cached.
        """
        T = np.asarray(T, dtype=float)
        if method == 'analytic':
            from .flux_jacobian import thermal_flux_jacobian
            want = T.tobytes() != self._cache_key
            Jlev, Jmid, Flev, Fmid = thermal_flux_jacobian(
                self.Atmosphere, self.OpacityWEd, self.OpacityNoEd, self.ScatteringPhase, self.Disco,
                self.Opagrid, T=T, do_holes=self.do_holes, fhole=self.fhole or 0.0,
                hole_OpacityWEd=self.holes[0], hole_OpacityNoEd=self.holes[1],
                return_flux=True, compute_flux=want)
            if want:
                self._seed(T, Flev, Fmid)
            return self.rfaci * _assemble(Jlev, Jmid) / self.norm
        if method != 'fd':
            raise ValueError(method)
        r0 = self(T)
        J = np.empty((self.nlevel, self.nlevel))
        for k in range(self.nlevel):
            dT = max(1e-4 * T[k], 3.0)
            Tp = T.copy()
            Tp[k] += dT
            J[:, k] = (self(Tp) - r0) / dT
        self(T)                                  # restore the cache to the base point
        return J


class AdiabatBilinear:
    """
    Exactly PICASO's `did_grad_cp` lookup, vectorized, with its piecewise derivatives.

    Bilinear in (log10 T, log10 P), clamped at the table edges, and (as in did_grad_cp, because
    `locate` returns 0 there) constant inside the first cell of each axis. Derivatives are those
    of the active cell; at a node they are one-sided.
    """

    def __init__(self, t_table, p_table, grad):
        self.t_table, self.p_table = np.asarray(t_table, dtype=float), np.asarray(p_table, dtype=float)
        self.grad_table = np.asarray(grad, dtype=float)

    @classmethod
    def from_bundle(cls, AdiabatBundle):
        return cls(AdiabatBundle.t_table, AdiabatBundle.p_table, AdiabatBundle.grad)

    @staticmethod
    def _cell(table, v):
        n = len(table)
        pos = np.clip(np.searchsorted(table, v, side='right') - 1, 0, n - 1)   # == numerics.locate
        top, first = pos == n - 1, pos == 0
        pos = np.where(top, n - 2, pos)
        width = table[pos + 1] - table[pos]
        f = np.where(top, 1.0, np.where(first, 0.0, (v - table[pos]) / width))
        return pos, f, np.where(top | first, 0.0, 1.0 / width)               # df / d log10 v

    def derivatives(self, T, P):
        """(grad_ad, d grad_ad / d ln T, d grad_ad / d ln P)."""
        lt, lp = np.broadcast_arrays(np.log10(np.asarray(T, dtype=float)), np.log10(np.asarray(P, dtype=float)))
        it, ft, dft = self._cell(self.t_table, lt)
        ip, fp, dfp = self._cell(self.p_table, lp)
        G = self.grad_table
        g1, g2, g3, g4 = G[it, ip], G[it + 1, ip], G[it + 1, ip + 1], G[it, ip + 1]
        g = (1 - ft) * (1 - fp) * g1 + ft * (1 - fp) * g2 + ft * fp * g3 + (1 - ft) * fp * g4
        ln10 = np.log(10.0)
        return (g, ((1 - fp) * (g2 - g1) + fp * (g3 - g4)) * dft / ln10,
                ((1 - ft) * (g4 - g1) + ft * (g3 - g2)) * dfp / ln10)

    def __call__(self, T, P):
        return self.derivatives(T, P)[0]

    def layer(self, T_level, P_level):
        """
        grad_ad for each layer at its upper level's T and pbar = sqrt(P_j P_{j+1}), as profile /
        t_start build convective layers (T_{j+1} = T_j (P_{j+1}/P_j)^grad_ad(T_j, pbar)).
        Returns (grad_ad, d/dT_j, d/dT_{j+1}) per layer.
        """
        T_level, P_level = np.asarray(T_level, dtype=float), np.asarray(P_level, dtype=float)
        g, dg_dlnT, _ = self.derivatives(T_level[:-1], np.sqrt(P_level[:-1] * P_level[1:]))
        return g, dg_dlnT / T_level[:-1], np.zeros_like(g)


# ============================================================================================
# Continuous RCB pressure
# ============================================================================================
def radiative_fraction(s, lnP):
    """
    For an RCB at ln P_b = s: f_i, the fraction (in ln P) of layer i above the RCB, and df_i/ds.
    f = 1 for layers fully above the RCB, 0 fully below, linear in s inside its layer.
    """
    lo, hi = lnP[:-1], lnP[1:]
    return np.clip((s - lo) / (hi - lo), 0.0, 1.0), np.where((s > lo) & (s < hi), 1.0 / (hi - lo), 0.0)


class RCBPressureSystem:
    """
    Square system G(ln T; s) = 0, continuous in the RCB log-pressure s, whose solutions at
    s = ln P[n1] are exactly the fixed-RCB roots (RCB at level n1, as t_start with nstr[1] = n1):

        G_0     = r_0                                           (top level: radiative)
        G_{i+1} = f_i(s) r_{i+1} + (1 - f_i(s)) (nabla_i - grad_ad_i)    (layer i)

    A fully radiative layer (f = 1) balances flux; a fully convective one (f = 0) follows the
    local adiabat; the layer holding the RCB blends the two. In that layer
    nabla - grad_ad = -f r / (1 - f), so it is stable against convection exactly when r >= 0.
    Iterates are clipped to [the opacity grid's tmin, T_MAX].
    """

    def __init__(self, fr, adiabat):
        self.fr, self.adiabat = fr, adiabat
        # flux Jacobian: 'full' (with d(opacity)/dT) for a coupled residual, else frozen-opacity
        self.jacobian_method = 'full' if isinstance(fr, CoupledFluxResidual) else 'analytic'
        self.P = np.asarray(fr.pressure, dtype=float)
        self.lnP = np.log(self.P)
        self.dlnP = np.diff(self.lnP)
        self.N = len(self.P)
        self.n_flux = self.n_jac = 0
        opagrid = getattr(getattr(fr, '_fr', None) or fr, 'Opagrid', None)
        self.lnT_bounds = (np.log(max(float(opagrid.tmin) if opagrid is not None else 0.0, 1e-300)), np.log(T_MAX))

    def clip(self, lnT):
        return np.clip(lnT, *self.lnT_bounds)

    def parts(self, lnT, s):
        T = np.exp(lnT)
        r = self.fr(T)
        self.n_flux += 1
        g, dg_lo, dg_hi = self.adiabat.layer(T, self.P)
        f, df = radiative_fraction(s, self.lnP)
        return T, r, np.diff(lnT) / self.dlnP, g, dg_lo * T[:-1], dg_hi * T[1:], f, df

    @staticmethod
    def _G(r, nabla, g, f):
        return np.concatenate([[r[0]], f * r[1:] + (1 - f) * (nabla - g)])

    def residual(self, lnT, s):
        T, r, nabla, g, _, _, f, _ = self.parts(lnT, s)
        return self._G(r, nabla, g, f)

    def jacobian(self, lnT, s):
        """(G, dG/dlnT [N x N], dG/ds [N]) with the exact flux Jacobian."""
        # the Jacobian first: its kernel also computes r(T), so parts() below reuses it
        Jr = self.fr.jacobian(np.exp(lnT), method=self.jacobian_method) * np.exp(lnT)[None, :]   # dr/dlnT
        T, r, nabla, g, dg_lo, dg_hi, f, df = self.parts(lnT, s)
        self.n_jac += 1
        J = np.concatenate([Jr[:1], f[:, None] * Jr[1:]])
        i = np.arange(self.N - 1)
        J[i + 1, i] += (1 - f) * (-1.0 / self.dlnP - dg_lo)
        J[i + 1, i + 1] += (1 - f) * (1.0 / self.dlnP - dg_hi)
        return self._G(r, nabla, g, f), J, np.concatenate([[0.0], df * (r[1:] - (nabla - g))])

    def stability(self, lnT, s):
        """nabla - grad_ad per layer, the radiative fractions f, and r."""
        T, r, nabla, g, _, _, f, _ = self.parts(lnT, s)
        return nabla - g, f, r

    def tangent(self, lnT, s):
        """d lnT / ds along the solution curve: -(dG/dlnT)^{-1} dG/ds."""
        _, J, Gs = self.jacobian(lnT, s)
        return np.linalg.solve(J, -Gs)

    def _line_search(self, lnT, step, s, m0):
        """Backtrack from the full step until max|G| decreases; (alpha, G) or (None, None)."""
        alpha = 1.0
        while alpha >= 1e-6:
            G = self.residual(self.clip(lnT + alpha * step), s)
            if np.max(np.abs(G)) < (1 - 1e-4 * alpha) * m0:
                return alpha, G
            alpha *= 0.5
        return None, None

    def solve(self, s, lnT0, tol=1e-10, max_iter=30, broyden=False):
        """
        Newton on G(.; s) = 0 from lnT0, with the step capped at MAX_DLNT and backtracking on max|G|.

        broyden=True: after the first exact Jacobian, J is corrected after every step by the
        "good" Broyden update J += (dG - J dy) dy^T / (dy^T dy). Whenever the line search fails
        with a Broyden-updated J, the exact one is recomputed and the step retried; the solve
        gives up only when it fails with an exact Jacobian.
        """
        lnT = np.array(lnT0, dtype=float)
        G, J, _ = self.jacobian(lnT, s)       # Jacobian first: its kernel also returns r(lnT0)
        exact, its = True, 0
        while its < max_iter and np.max(np.abs(G)) >= tol:
            if J is None:
                G, J, _ = self.jacobian(lnT, s)
                exact = True
            step = np.linalg.solve(J, -G)
            step *= min(1.0, MAX_DLNT / np.max(np.abs(step)))
            alpha, G_new = self._line_search(lnT, step, s, np.max(np.abs(G)))
            if alpha is None:
                if exact:
                    break
                J = None                      # Broyden-updated Jacobian failed: recompute, retry
                continue
            its += 1
            dy = self.clip(lnT + alpha * step) - lnT
            if not broyden:
                J = None
            elif dy @ dy > 0:                 # dy = 0 if the step was clipped away entirely
                J = J + np.outer(G_new - G - J @ dy, dy) / (dy @ dy)
                exact = False
            lnT, G = lnT + dy, G_new
        return lnT, dict(max_abs_G=float(np.max(np.abs(G))), iterations=its)


class RCBPressureNLP:
    """
    cyipopt problem in x = [ln T (N), s]:

        maximize   s
        subject to G(ln T; s) = 0                        (N equalities, RCBPressureSystem)
                   f_i(s) (nabla_i - grad_ad_i) <= 0     (layers at least partly radiative are
                                                          stable against convection)
    """

    def __init__(self, system, s_bounds):
        self.sys, self.N, self.s_bounds = system, system.N, s_bounds
        self._key = self._val = None
        self.history = []

    def _eval(self, x):
        if x.tobytes() != self._key:
            N, lnT, s = self.N, x[:self.N], float(x[self.N])
            G, J, Gs = self.sys.jacobian(lnT, s)
            T, r, nabla, g, dg_lo, dg_hi, f, df = self.sys.parts(lnT, s)
            Jfull = np.zeros((2 * N - 1, N + 1))
            Jfull[:N, :N], Jfull[:N, N] = J, Gs
            i = np.arange(N - 1)
            Jfull[N + i, i] = f * (-1.0 / self.sys.dlnP - dg_lo)
            Jfull[N + i, i + 1] = f * (1.0 / self.sys.dlnP - dg_hi)
            Jfull[N:, N] = df * (nabla - g)
            self._key, self._val = x.tobytes(), (np.concatenate([G, f * (nabla - g)]), Jfull)
        return self._val

    def objective(self, x):
        return -x[self.N]

    def gradient(self, x):
        return np.concatenate([np.zeros(self.N), [-1.0]])

    def constraints(self, x):
        return self._eval(x)[0]

    def jacobian(self, x):
        return self._eval(x)[1].ravel()

    def intermediate(self, alg_mod, iter_count, obj_value, inf_pr, *args):
        self.history.append((iter_count, -obj_value, inf_pr))

    def solve(self, lnT0, s0, ipopt_options=None):
        import cyipopt
        N = self.N
        prob = cyipopt.Problem(n=N + 1, m=2 * N - 1, problem_obj=self,
                               lb=np.concatenate([np.full(N, np.log(50.0)), [self.s_bounds[0]]]),
                               ub=np.concatenate([np.full(N, np.log(1e4)), [self.s_bounds[1]]]),
                               cl=np.concatenate([np.zeros(N), np.full(N - 1, -1e19)]), cu=np.zeros(2 * N - 1))
        opts = {**dict(hessian_approximation='limited-memory', tol=1e-8, constr_viol_tol=1e-8, max_iter=200,
                       print_level=0, mu_strategy='adaptive'), **(ipopt_options or {})}
        for k, v in opts.items():
            prob.add_option(k, v)
        return prob.solve(np.concatenate([lnT0, [s0]]))


# ============================================================================================
# Reduced-space solver: T(s) by Newton, bracketing search on s
# ============================================================================================
def _rcb_state(system, lnT, s):
    """
    Stability at (lnT, s): (max nabla - grad_ad over fully radiative layers, the same for the
    layer holding the RCB (-inf if s is on a grid level), the flux residual r).
    """
    d, f, r = system.stability(lnT, s)
    rad, part = f >= 1.0, (f > 0.0) & (f < 1.0)
    return (float(np.max(d[rad])) if rad.any() else -np.inf,
            float(np.max(d[part])) if part.any() else -np.inf, r)


def solve_rcb_pressure(system, lnT0, s0, G_tol=1e-9, newton_max_iter=30, verbose=False):
    """
    Reduced-space solve of   max s  s.t.  G(y; s) = 0,  every (partly) radiative layer stable.

    y(s) is followed by a tangent predictor + Newton corrector (RCBPressureSystem.tangent /
    .solve, Broyden), halving the step in s if Newton fails. The search brackets the RCB level:

    * start at a shallow grid level (s0, snapped; e.g. SHALLOW_START), where the radiative zone
      is small and the starting solve is feasible; if its radiative layers are unstable, move up;
    * a level m is *good* if the curve can be followed to it from the deepest good level found so
      far (at most BRACKET_HALVINGS step halvings), its radiative layers are stable, and r in
      layer m is >= 0 (the RCB can enter layer m: there nabla - grad_ad = -f r / (1-f)).
      A failed continuation counts as too deep;
    * bisect on m between the start and the deepest level. Every trial starts from a good,
      feasible point. This assumes a single change from good to not good;
    * with good level lo and bad level lo + 1: if lo + 1 is stable (so r < 0 in its next layer)
      the answer is s = ln P[lo + 1] exactly; otherwise a radiative layer reaches the adiabat
      inside layer lo, and the answer is found by bisection in s (to S_TOL of the layer's width).

    Trial levels are only solved to |G| < WALK_TOL; a level is re-solved to G_tol when the
    quantity that decides it is within MARGIN_FACTOR * WALK_TOL of zero. The returned point is
    always solved to G_tol. Returns (lnT, s, info); info['bracket'] lists the trials' verdicts.
    """
    lnP, N = system.lnP, system.N
    stats = dict(newton_solves=0, newton_its=0, tangents=0, halvings=0, refinements=0, path=[], bracket=[])

    def newton_at(s, lnT_guess, tol):
        lnT, info = system.solve(s, lnT_guess, tol=0.1 * tol, max_iter=newton_max_iter, broyden=True)
        stats['newton_solves'] += 1
        stats['newton_its'] += info['iterations']
        return lnT, info['max_abs_G']

    def move(lnT, s_from, s_to, tol, depth=0, halvings=MAX_HALVINGS):
        """Follow the curve from (lnT, s_from) to s_to, solving to |G| < tol."""
        pred = system.clip(lnT + (s_to - s_from) * system.tangent(lnT, s_from))
        stats['tangents'] += 1
        lnT_new, G = newton_at(s_to, pred, tol)
        if G < tol:
            return lnT_new
        if depth >= halvings:
            raise RuntimeError(f'path following failed between s={s_from:.5f} and {s_to:.5f} (|G|={G:.1e})')
        stats['halvings'] += 1
        s_mid = 0.5 * (s_from + s_to)
        return move(move(lnT, s_from, s_mid, tol, depth + 1, halvings), s_mid, s_to, tol, depth + 1, halvings)

    def level(k, lnT):
        """State at grid level k; re-solve to G_tol if a decision there is marginal."""
        h_rad, _, r = _rcb_state(system, lnT, lnP[k])
        if min(abs(h_rad), abs(r[k + 1])) < MARGIN_FACTOR * WALK_TOL:
            lnT, G = newton_at(lnP[k], lnT, G_tol)
            stats['refinements'] += 1
            if G >= G_tol:
                raise RuntimeError(f'Newton failed refining level {k} (|G|={G:.1e})')
            h_rad, _, r = _rcb_state(system, lnT, lnP[k])
        stats['path'].append((k, h_rad, float(r[k + 1])))
        return lnT, h_rad, r

    k = int(np.clip(np.argmin(np.abs(lnP - s0)), 1, N - 2))
    lnT, G = newton_at(lnP[k], np.asarray(lnT0, dtype=float), WALK_TOL)
    if G >= WALK_TOL:
        raise RuntimeError(f'Newton failed at the starting RCB level {k} (|G|={G:.1e})')
    lnT, h_rad, r = level(k, lnT)
    while h_rad > 0:                     # unstable start: move up until the radiative layers are stable
        if k <= 1:
            raise RuntimeError('no stable RCB found above the start')
        lnT = move(lnT, lnP[k], lnP[k - 1], WALK_TOL)
        k -= 1
        lnT, h_rad, r = level(k, lnT)

    # bisect on the level: good(m) = continuation converges, stable, r[m+1] >= 0
    lo, lnT_lo, hi, hi_state = k, lnT, N - 1, None      # hi = N - 1: sentinel, never evaluated
    s_star = lnP[lo] if r[lo + 1] < 0.0 else None
    while s_star is None and hi - lo > 1:
        m = (lo + hi) // 2
        try:
            lnT_m, h_m, r_m = level(m, move(lnT_lo, lnP[lo], lnP[m], WALK_TOL, halvings=BRACKET_HALVINGS))
            is_stable = h_m <= 0
            good = is_stable and r_m[m + 1] >= 0.0
        except RuntimeError:
            is_stable = good = False
            lnT_m = None
            stats['path'].append((m, np.nan, np.nan))
        stats['bracket'].append((m, 'good' if good else ('r<0' if is_stable else 'too deep')))
        if good:
            lo, lnT_lo = m, lnT_m
        else:
            hi, hi_state = m, (is_stable, lnT_m)
    where = 'level (next layer would need negative convective flux)'
    if s_star is not None:
        pass
    elif hi_state is None:
        s_star, lnT, where = lnP[lo], lnT_lo, 'bottom of the grid'
    elif hi_state[0]:                    # level hi is stable, but its next layer has r < 0
        s_star, lnT = lnP[hi], hi_state[1]
    else:                                # a radiative layer reaches the adiabat inside layer lo
        a, b = lnP[lo], lnP[lo + 1]
        lnT, _ = newton_at(a, lnT_lo, G_tol)
        while b - a > S_TOL * (lnP[lo + 1] - lnP[lo]):
            mid = 0.5 * (a + b)
            lnT_mid = move(lnT, a, mid, G_tol)
            h_rad_m, h_part_m, _ = _rcb_state(system, lnT_mid, mid)
            if h_rad_m <= 0 and h_part_m <= 0:
                a, lnT = mid, lnT_mid
            else:
                b = mid
        s_star, where = a, 'inside a layer (a radiative layer reaches the adiabat)'

    # the answer is always solved to G_tol (and its decision re-checked there)
    lnT_star, G = newton_at(s_star, lnT, G_tol)
    if G >= G_tol:
        raise RuntimeError(f'final Newton solve failed at s = {s_star:.5f} (|G|={G:.1e})')
    if where.startswith('level'):
        h_rad, _, r = _rcb_state(system, lnT_star, s_star)
        kk = int(np.argmin(np.abs(lnP - s_star)))
        if h_rad > 0 or r[kk + 1] >= 0:
            raise RuntimeError(f'decision at level {kk} flipped at full accuracy '
                               f'(stab {h_rad:+.1e}, r {r[kk + 1]:+.1e}); lower WALK_TOL')
    i = int(np.clip(np.searchsorted(lnP, s_star, side='right') - 1, 0, N - 2))
    f = float(radiative_fraction(s_star, lnP)[0][i])
    info = dict(stats, s=float(s_star), P_rcb=float(np.exp(s_star)), rcb_layer=i, f=f, limited_by=where,
                max_abs_G=float(np.max(np.abs(system.residual(lnT_star, s_star)))))
    if verbose:
        print(f'  RCB at P = {info["P_rcb"]:.5g} bar (layer {i}, f = {f:.3f}; {where}); '
              f'{stats["newton_solves"]} Newton solves, {stats["newton_its"]} iterations, '
              f'{stats["tangents"]} tangents, {stats["refinements"]} refinements')
    return lnT_star, float(s_star), info


# ============================================================================================
# Chemistry and opacities at T
# ============================================================================================
class CoupledFluxResidual:
    """
    The flux residual r(T) with chemistry and opacities evaluated at T itself, which is what
    climate.profile's outer loop converges to. Same interface as FluxResidual.

    Every new T rebuilds the atmosphere (add_pt, premix_atmosphere, calculate_atm) via
    FluxResidual.from_bundle. jacobian() defaults to the full Jacobian, including d(opacity)/dT
    from the chemistry/opacity tables; method='analytic' gives the frozen-opacity one.
    """

    def __init__(self, bundle, opacityclass, T0):
        self.bundle, self.opacityclass = bundle, opacityclass
        self._T = self._fr = None
        self.n_rebuilds = 0
        fr = self._at(np.asarray(T0, dtype=float))
        self.pressure, self.nlevel = fr.pressure, fr.nlevel

    def _at(self, T):
        if self._T is None or not np.array_equal(T, self._T):
            self._fr = FluxResidual.from_bundle(self.bundle, self.opacityclass, temperature=T)
            self._T = np.array(T, dtype=float)
            self.n_rebuilds += 1
        return self._fr

    def __call__(self, T):
        T = np.asarray(T, dtype=float)
        return self._at(T)(T)

    def optical_derivatives(self, T, rel_step=1e-4):
        """
        d(DTAU, W0_no_raman, COSB)/dT for every layer with respect to its two bounding levels,
        through the whole chemistry/opacity pipeline (chemistry table, premixed k-table
        interpolation, continuum tables, layer averaging, column mass).

        Layer i depends only on levels i and i+1, so perturbing all even (or all odd) levels at
        once moves each layer through exactly one of its levels: central differences over the two
        colorings give every derivative from 4 table evaluations.
        Returns three arrays of shape (nlayer, nwno, ngauss, 2): [..., 0] = d/dT_i, [..., 1] = d/dT_{i+1}.
        """
        T = np.asarray(T, dtype=float)
        h = rel_step * T

        def props(Tp):
            fr = FluxResidual.from_bundle(self.bundle, self.opacityclass, temperature=Tp)
            return [np.array(a, dtype=float) for a in (fr.OpacityNoEd.DTAU, fr.OpacityWEd.W0_no_raman,
                                                       fr.OpacityNoEd.COSB)]
        out = None
        for parity in (0, 1):
            mask = (np.arange(len(T)) % 2 == parity).astype(float)
            plus, minus = props(T + h * mask), props(T - h * mask)
            self.n_rebuilds += 2
            out = out or [np.zeros(a.shape + (2,)) for a in plus]
            for i in range(len(T) - 1):
                k = i if i % 2 == parity else i + 1      # the level of layer i that moved
                for o, ap, am in zip(out, plus, minus):
                    o[i, ..., k - i] = (ap[i] - am[i]) / (2 * h[k])
        self._T = None   # the bundle now holds a perturbed T; force a rebuild on the next call
        return out

    def jacobian(self, T, method='full'):
        """dr/dT: 'full' (exact, with the optical properties' T-dependence) or 'analytic'/'fd' (frozen)."""
        T = np.asarray(T, dtype=float)
        if method != 'full':
            return self._at(T).jacobian(T, method=method)
        from .flux_jacobian import thermal_flux_jacobian_full
        dprops = self.optical_derivatives(T)
        fr = self._at(T)
        if fr.do_holes:
            raise NotImplementedError("full Jacobian with patchy clouds")
        Jlev, Jmid, Flev, Fmid = thermal_flux_jacobian_full(fr.Atmosphere, fr.OpacityWEd, fr.OpacityNoEd,
                                                            fr.ScatteringPhase, fr.Disco, fr.Opagrid, *dprops,
                                                            T=T, return_flux=True)
        fr._seed(T, Flev, Fmid)
        return fr.rfaci * _assemble(Jlev, Jmid) / fr.norm


def solve_rce(bundle, opacityclass, T0, rcb_level0, adiabat, G_tol=1e-7, newton_max_iter=80, verbose=True):
    """
    Radiative-convective equilibrium with a continuous RCB pressure and chemistry/opacities
    consistent with T, in one reduced-space solve: chemistry and opacities are recomputed at every
    T (CoupledFluxResidual), with the exact Jacobian (including d(opacity)/dT) and Broyden updates.

    `bundle` must have gravity, effective_temp, inputs_climate and atmosphere (chemistry) set.
    rcb_level0 is the shallow level the bracketing search starts from (SHALLOW_START); it should
    lie above the expected RCB, where the starting solve is feasible.
    """
    t0 = time.perf_counter()
    fr = CoupledFluxResidual(bundle, opacityclass, T0)
    system = RCBPressureSystem(fr, adiabat)
    lnT, s, info = solve_rcb_pressure(system, np.log(np.asarray(T0, dtype=float)), system.lnP[rcb_level0],
                                      G_tol=G_tol, newton_max_iter=newton_max_iter, verbose=verbose)
    keys = ('P_rcb', 'rcb_layer', 'f', 'limited_by', 'max_abs_G', 'newton_solves', 'refinements', 'newton_its',
            'tangents', 'halvings')
    return dict({k: info[k] for k in keys}, temperature=np.exp(lnT), pressure=system.P, s=s,
                converged=info['max_abs_G'] < G_tol, flux_calls=system.n_flux, jacobians=system.n_jac,
                chemistry_rebuilds=fr.n_rebuilds, wall=time.perf_counter() - t0)
