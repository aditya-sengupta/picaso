"""
Radiative-convective equilibrium with a continuous radiative-convective boundary (RCB) pressure.

See nlp_rcb_formulation.md and nlp_rcb_progress.md at the repo root.
- FluxResidual: the radiative flux residual r(T) with frozen opacities, in t_start's layout
- AdiabatBilinear: exactly PICASO's did_grad_cp lookup, with its piecewise derivatives
- RCBPressureSystem: G(ln T; s) = 0, continuous in the RCB log-pressure s, and its Newton solve
- RCBPressureNLP: the same problem as one full-space IPOPT solve (max s subject to stability)
- solve_rcb_pressure: the reduced-space search, bracketing the RCB level from a shallow start
- CoupledFluxResidual: r(T) with chemistry and opacities recomputed at T
- VirgaClouds: optional self-consistent virga clouds, recomputed with the chemistry at every T
- solve_rce: everything together
"""
import time
from collections import namedtuple

import os
import numpy as np

from .climate import calculate_atm, get_fluxes, replace_temp, make_opagrid as _make_opagrid
from .fluxes import tidal_flux

InjectionBundleT = namedtuple('InjectionBundle', ['inject_energy', 'inject_beam', 'wave_in', 'pm', 'hratio', 'beam_profile'])

T_MAX = 5199.9        # upper temperature limit on solver iterates (K), as in main PICASO
SHALLOW_START = 40    # starting RCB level for the bracketing search (above any expected RCB)
MAX_DLNT = 0.3        # Newton step cap, max |d ln T|
WALK_TOL = 1e-4       # |G| tolerance for trial levels of the RCB search
# Trial solves stop at TRIAL_FACTOR * WALK_TOL (refinements, at 0.1 G_tol): a trial only decides a
# level good or bad, and a decision within MARGIN_FACTOR * WALK_TOL of 0 is re-solved to G_tol.
TRIAL_FACTOR = 1.0
# Limited Newton reuses its device Jacobian dr/dT (with a "good" Broyden update from the change in
# r it has just evaluated) while limiting is inactive and the last step cut max|G| by at least
# 1/REUSE_RATIO; otherwise it evaluates it afresh. Convergence is judged on the exact residual.
REUSE_RATIO = 0.25
# The starlight's T-derivative (VisibleJacobian): forward differences of the visible fluxes at a
# step of VIS_REL_STEP T_k; levels whose layers get less than VIS_SKIP of the top's starlight are
# skipped. VISIBLE_JACOBIAN = False leaves the starlight out of the Jacobian (held fixed).
VIS_REL_STEP = 1e-4
VIS_SKIP = 1e-10
VISIBLE_JACOBIAN = os.environ.get('RCB_VISIBLE_JACOBIAN', '1') == '1'
# The cloud tangent's Kzz part includes Kzz's dependence on the clear-sky convective flux, which
# costs a whole clear-sky flux Jacobian per cloud tangent; False leaves that term out (the
# Jacobian is then approximate; convergence is still judged on the exact residual).
# The clear-sky flux Jacobian in Kzz's tangent (30 % of a cloudy Jacobian) depends on the gas only and varies slowly: it is
# kept until some level has moved by more than this in ln T. It enters the Jacobian only, never the residual.
KZZ_FLUX_LAG = float(os.environ.get('RCB_KZZ_FLUX_LAG', 0.02))
KZZ_FLUX_TANGENT = os.environ.get('RCB_KZZ_FLUX_TANGENT', '1') == '1'
TANGENT_REUSE = 1e-3
START_STEP = 4        # levels to move the RCB search's start down when Newton fails there
DEEP_PRED_MAX = 0.2   # largest |d ln T| the deep check's tangent predictor may move a level
# Clouds. The virga cloud is discontinuous in T: a layer has no condensate until T crosses its
# condensation curve, and get_kzz's flux-ratio clamps switch Kzz by large factors.
# LIMITED_NEWTON (the default with clouds; RCBPressureSystem.solve_limited): Newton with limiting
# of the device temperatures, as junction voltages are limited in circuit simulation (pnjlim).
# The flux residual (chemistry, opacities, cloud) is evaluated at limited level temperatures v.
# Each level moves at most ~T_LIMIT in ln T per iteration, with larger moves compressed
# logarithmically. The residual is corrected to first order back to the iterate, with the
# Jacobian J_v dh/dx.
LIMITED_NEWTON = True
T_LIMIT = 0.1
# Each level's limit shrinks by LIMIT_SHRINK whenever its move reverses direction, and grows back by
# LIMIT_GROW, up to T_LIMIT, when it does not. A 2-cycle across a discontinuity of the cloud then
# damps out, with the cloud's input converging to one point. If the corrected residual meets the
# tolerance while limiting is still active on levels whose limit has shrunk below LIMIT_FLOOR, the
# root lies on a discontinuity: the solve stops there and reports the residual on both sides
LIMIT_SHRINK = 0.5
LIMIT_GROW = 1.5
LIMIT_FLOOR = 1e-6
# Stopping sooner. A level is frozen (its input is then held fixed for the rest of the solve) when it is in a real period-2 cycle across a jump of r: its last three input moves a, b, c
# reverse twice (a b < 0, b c < 0), the input comes back where it was (|b + c| <= CYCLE_RETURN |c|),
# the amplitude is steady and small (CYCLE_RATIO |a| < |c| < CYCLE_AMP), and max|G| repeats
# (|m_k - m_k-2| <= CYCLE_REPEAT m_k, below CYCLE_G). A converging solve can reverse a few levels
# twice, but its max|G| does not repeat. Once every level limiting is active on is frozen and the
# corrected residual meets the tolerance, the solve stops on the discontinuity (a step or two after
# the freeze, instead of ~20 halvings of the limit). A solve stops, not converged, when the Newton
# step is clipped at the T bounds and max|G| is flat (to FLAT_RTOL) for PIN_ITS iterations (an
# infeasible trial pinned at the cap), when max|G| is flat for FLAT_ITS iterations, or when it has
# not halved in STALL_ITS (a cold start's max|G| first rises and can take ~8 iterations to come back).
CYCLE_RATIO = 0.25
CYCLE_RETURN = 0.2
CYCLE_REPEAT = 0.1
CYCLE_AMP = 1e-2
CYCLE_G = 3e-2
PIN_ITS = 2
STALL_ITS = 12
FLAT_ITS = 4
# Two earlier stops. A trial solve (RCBPressureSystem.near_ok) whose max|G| has not halved in NEAR_ITS iterations is accepted if its
# best iterate's exact residual is below NEAR_FACTOR times the tolerance: it only has to decide a level, and that decision then
# needs a margin NEAR_FACTOR times larger. A trial solve is given up after WILD_ITS iterations without halving, not STALL_ITS (first solves and
# refinements are not: the whole search fails with them),
# if limiting has cut the requested step by more than WILD_MOVE in ln T three times running.
NEAR_ITS = 3
NEAR_FACTOR = 5.0
WILD_ITS = 8
WILD_MOVE = 0.3
FLAT_RTOL = 1e-3
# With LIMITED_NEWTON = False, cloudy solves use the line-search Newton/Broyden solve, with the
# step capped at CLOUD_MAX_DLNT. CLOUD_LIMIT optionally limits only the cloud's input there: an
# anchor that moves at most CLOUD_LIMIT per step, continued to first order beyond it
# (RCBPressureSystem._line_search). At 0.02-0.1 that stalled on t1200g100f4 and t1400g3160f1,
# because the iterate outran the anchor. inf (off) gives every trial point its exact cloud.
CLOUD_MAX_DLNT = 0.1
CLOUD_LIMIT = np.inf
MARGIN_FACTOR = 20.0  # re-solve a level to G_tol when its decision is within this * WALK_TOL of 0
S_TOL = 1e-3          # in-layer bisection tolerance, as a fraction of the layer's width in ln P
MAX_HALVINGS = 8      # step halvings in s along the path (bracket trials: BRACKET_HALVINGS)
BRACKET_HALVINGS = 3
OVERSHOOT = 0.13      # _guess_level: the predicted RCB is too deep by about this fraction of its distance
# A solve that does not converge says nothing about where the RCB is. Such a level is an 'unknown' edge of the
# bracket: provisional, and retried from its neighbor before the RCB is placed against it, then with the limited
# Newton's step limit scaled by RETRY_LIMIT; if it still fails, up to UNKNOWN_SKIP levels beyond it are tried.
RETRY_LIMIT = 0.5
MAX_FLIPS = 5         # verdicts reversed by the final solve before the RCB search gives up
UNKNOWN_SKIP = 2
CONSISTENT = 1e-6     # max r in convective layers / nabla - nabla_ad in radiative ones for a consistent answer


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

    def _thermal_fluxes(self, T, with_top=False):
        """
        Net thermal fluxes (levels, midpoints) from the fused kernel; same as get_fluxes' to ~1e-14.
        with_top=True also returns the upward thermal flux per wavenumber at the top level.
        """
        if self._flux_args is None:
            from .flux_jacobian import thermal_net_fluxes
            A, O, D, G = self.Atmosphere, self.OpacityNoEd, self.Disco, self.Opagrid
            c = lambda a: np.ascontiguousarray(a, dtype=float)
            sr = np.broadcast_to(np.asarray(self.ScatteringPhase.surf_reflect, dtype=float), (G.nwno,))
            self._flux_args = (thermal_net_fluxes, (c(A.p_level), c(G.wno), c(G.delta_wno), c(O.DTAU),
                               c(self.OpacityWEd.W0_no_raman), c(O.COSB), c(G.gauss_wts), c(D.ubar1),
                               c(D.gweight), c(D.tweight), c(sr)))
        f, args = self._flux_args
        out = f(np.ascontiguousarray(T, dtype=float), *args)
        return out if with_top else out[:2]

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

    # optional hook, on_iterate(system, lnT, s, max_abs_G): called after every Newton iterate
    # (solve_limited: with the temperatures the residual was evaluated at). system.iter_info then
    # holds the iterate's limiter state: dict(limited=<levels limited>, frozen=<levels frozen>)
    on_iterate = None
    iter_info = None

    def __init__(self, fr, adiabat):
        self.fr, self.adiabat = fr, adiabat
        # flux Jacobian: 'full' (with d(opacity)/dT) for a coupled residual, else frozen-opacity
        self.jacobian_method = 'full' if isinstance(fr, CoupledFluxResidual) else 'analytic'
        self.P = np.asarray(fr.pressure, dtype=float)
        self.lnP = np.log(self.P)
        self.dlnP = np.diff(self.lnP)
        self.N = len(self.P)
        self.n_flux = self.n_jac = 0
        self.n_jac_reused = 0                 # Jacobians reused (Broyden in limited Newton, or cached for a tangent)
        self.limit_scale = 1.0                # scales T_LIMIT (retries of a failed solve)
        self.near_ok = False                  # accept near-misses in this solve (NEAR_FACTOR); set for trial solves
        self.cold_start = False               # True in solves from the caller's start profile (a limiter may use it)
        self._jac_cache = None                # (T, dr/dT, zone hint) of the latest limited-Newton Jacobian
        self.verbose = False                  # per-iteration output from solve(); solve_rcb_pressure sets it
        self.discontinuities = []             # solve_limited stops on a jump of r (with where and both sides)
        self.zones = None                     # fixed convective zones (set_zones), instead of s
        self.window = None                    # [s1, s2, s3]: two zones from three boundaries (set_window)
        self.moving = 0                       # which boundary the solver's s stands for
        opagrid = getattr(getattr(fr, '_fr', None) or fr, 'Opagrid', None)
        self.lnT_bounds = (np.log(max(float(opagrid.tmin) if opagrid is not None else 0.0, 1e-300)), np.log(T_MAX))

    def clip(self, lnT):
        return np.clip(lnT, *self.lnT_bounds)

    def set_zones(self, nstr):
        """
        Fix the convective zones instead of the continuous RCB (solve_zones): nstr in PICASO's
        layout (t_start / find_strat): one zone, layers nstr[1] .. nstr[2] convective; two zones,
        layers nstr[1] .. nstr[3]-1 and nstr[4] .. nstr[5] (t_start makes level nstr[3]+1 radiative);
        None returns to the continuous RCB pressure s.
        """
        if nstr is None:
            self.zones = None
            return
        nstr = tuple(int(k) for k in nstr)
        conv = np.zeros(self.N - 1, dtype=bool)
        if nstr[3] != 0:            # t_start: radiative levels 0..nstr[1] and nstr[3]+1..nstr[4]
            conv[nstr[1]:nstr[3]] = True
            conv[nstr[4]:nstr[5] + 1] = True
        else:                       # radiative levels 0..nstr[1]
            conv[nstr[1]:nstr[2] + 1] = True
        self.zones = (nstr, conv)

    def set_window(self, bounds=None, moving=0):
        """
        Two convective zones from three continuous boundaries bounds = [s1, s2, s3] (ln P,
        s1 <= s2 <= s3): radiative above s1, convective s1..s2, radiative s2..s3 (the window),
        convective below s3. The solver's `s` then stands for bounds[moving]; the others are
        held. None returns to one RCB at s.
        """
        self.window = None if bounds is None else [float(b) for b in bounds]
        self.moving = moving

    def fraction(self, s):
        """
        Radiative fraction per layer and its s-derivative: from s (one RCB), from the three
        boundaries of set_window, f = rf(s1) + rf(s3) - rf(s2), or 0/1 from fixed zones.
        """
        if self.zones is not None:
            f = (~self.zones[1]).astype(float)
            return f, np.zeros_like(f)
        if self.window is None:
            return radiative_fraction(s, self.lnP)
        b = list(self.window)
        b[self.moving] = s
        (f1, d1), (f2, d2), (f3, d3) = (radiative_fraction(x, self.lnP) for x in b)
        df = (d1, -d2, d3)[self.moving]
        return np.clip(f1 + f3 - f2, 0.0, 1.0), df

    def window_nstr(self, s):
        """PICASO's nstr for the current window with bounds[moving] = s (convective layers k1..k2-1, k3..)."""
        b = list(self.window)
        b[self.moving] = s
        k1, k2, k3 = (int(np.clip(np.searchsorted(self.lnP, x, side='right') - 1, 0, self.N - 2)) for x in b)
        return (0, k1, k2, k2, k3, self.N - 2) if k2 > k1 else (0, k3, self.N - 2, 0, 0, 0)

    def _hint_key(self):
        cl = getattr(self.fr, 'clouds', None)
        return repr(getattr(cl, 'rcb_layer', None))

    def _rcb_hint(self, s):
        """Tell a residual whose physics depends on the convective zone (VirgaClouds' Kzz) the RCB layer."""
        if hasattr(self.fr, 'set_rcb_layer'):
            if self.zones is not None:
                self.fr.set_rcb_layer(self.zones[0])
            elif self.window is not None:
                self.fr.set_rcb_layer(self.window_nstr(s))
            else:
                self.fr.set_rcb_layer(int(np.clip(np.searchsorted(self.lnP, s, side='right') - 1, 0, self.N - 2)))

    def parts(self, lnT, s, exact=False):
        self._rcb_hint(s)
        T = np.exp(lnT)
        r = self.fr(T, exact=True) if exact and isinstance(self.fr, CoupledFluxResidual) else self.fr(T)
        self.n_flux += 1
        g, dg_lo, dg_hi = self.adiabat.layer(T, self.P)
        f, df = self.fraction(s)
        return T, r, np.diff(lnT) / self.dlnP, g, dg_lo * T[:-1], dg_hi * T[1:], f, df

    @staticmethod
    def _G(r, nabla, g, f):
        return np.concatenate([[r[0]], f * r[1:] + (1 - f) * (nabla - g)])

    def residual(self, lnT, s, exact=False):
        T, r, nabla, g, _, _, f, _ = self.parts(lnT, s, exact)
        return self._G(r, nabla, g, f)

    def jacobian(self, lnT, s, approx=False):
        """
        (G, dG/dlnT [N x N], dG/ds [N]) with the exact flux Jacobian. approx=True (tangents, which
        only predict) accepts the latest limited-Newton device Jacobian if it was taken within
        TANGENT_REUSE in ln T of lnT, with the same zone hint.
        """
        # the Jacobian first: its kernel also computes r(T), so parts() below reuses it
        self._rcb_hint(s)
        T0 = np.exp(lnT)
        c = self._jac_cache
        if c is not None and c[2] == self._hint_key() and (
                np.array_equal(c[0], T0) or (approx and np.max(np.abs(np.log(c[0] / T0))) < TANGENT_REUSE)):
            Jr = c[1] * T0[None, :]          # the last limited-Newton iteration's, at this very point
            self.n_jac_reused += 1
        else:
            Jr = self.fr.jacobian(T0, method=self.jacobian_method) * T0[None, :]   # dr/dlnT
            self.n_jac += 1
        T, r, nabla, g, dg_lo, dg_hi, f, df = self.parts(lnT, s)
        J = np.concatenate([Jr[:1], f[:, None] * Jr[1:]])
        i = np.arange(self.N - 1)
        J[i + 1, i] += (1 - f) * (-1.0 / self.dlnP - dg_lo)
        J[i + 1, i + 1] += (1 - f) * (1.0 / self.dlnP - dg_hi)
        return self._G(r, nabla, g, f), J, np.concatenate([[0.0], df * (r[1:] - (nabla - g))])

    def stability(self, lnT, s):
        """nabla - grad_ad per layer, the radiative fractions f, and r."""
        T, r, nabla, g, _, _, f, _ = self.parts(lnT, s, exact=True)
        return nabla - g, f, r

    def tangent(self, lnT, s):
        """d lnT / ds along the solution curve: -(dG/dlnT)^{-1} dG/ds."""
        _, J, Gs = self.jacobian(lnT, s, approx=True)
        return np.linalg.solve(J, -Gs)

    def _line_search(self, lnT, step, s, m0, limit=False):
        """
        Backtrack from the full step until max|G| decreases; (alpha, G) or (None, None).

        limit=True (clouds): the step also moves the cloud's anchor v, scaled by alpha like the
        temperature step: trial alpha evaluates the cloud at ln v + alpha theta (lnT + step - ln v),
        theta = min(1, CLOUD_LIMIT / max|lnT + step - ln v|), and continues it to the trial point.
        A full step thus moves the cloud's input by at most CLOUD_LIMIT; as alpha -> 0 the trial
        tends to the current point and, the continuation being first order, the anchor's move
        changes G only at second order where the cloud is smooth, so the Newton step remains a
        descent direction. Where the cloud jumps, backtracking shrinks the anchor's move too.
        The accepted trial keeps its anchor.
        """
        cl = self.fr.clouds if limit else None
        if limit:
            old = cl.anchor
            lv = np.log(old['T'])
            d = self.clip(lnT + step) - lv
            theta = min(1.0, CLOUD_LIMIT / max(np.max(np.abs(d)), 1e-300))
            # the anchor at the current point and no limit: every trial has its exact cloud
            caught_up = theta >= 1.0 and np.array_equal(old['T'], np.exp(lnT))
        alpha = 1.0
        while alpha >= 1e-6:
            trial = self.clip(lnT + alpha * step)
            if limit:
                cl.anchor = old
                la = lv + alpha * theta * d
                self.fr.move_anchor(np.exp(trial) if caught_up or np.max(np.abs(la - trial)) < 1e-12
                                    else np.exp(la))
            G = self.residual(trial, s)
            if np.max(np.abs(G)) < (1 - 1e-4 * alpha) * m0:
                return alpha, G
            alpha *= 0.5
        if limit:
            cl.anchor = old
        return None, None

    def _limits_cloud(self):
        cl = getattr(self.fr, 'clouds', None)
        return cl is not None and cl.jacobian not in (False, None, 'fd')

    def _advance_cloud(self, lnT, s):
        """Move the cloud's anchor toward exp(lnT) by at most CLOUD_LIMIT; (G there, limited)."""
        limited = self.fr.advance(np.exp(lnT), CLOUD_LIMIT)
        return self.residual(lnT, s), limited

    @staticmethod
    def limit_lnT(lnT_new, lnv_old, delta):
        """
        pnjlim-style limiting of each level's ln T: a move d = lnT_new - lnv_old with |d| > delta
        is compressed to sign(d) delta (1 + ln(|d| / delta)) (continuous, monotone).
        """
        d = lnT_new - lnv_old
        a = np.abs(d)
        lim = np.sign(d) * delta * (1.0 + np.log(np.maximum(a, delta) / delta))
        return lnv_old + np.where(a > delta, lim, d)

    def solve_limited(self, s, lnT0, tol=1e-10, max_iter=30):
        """
        Newton on G(.; s) = 0 with limiting of the device temperatures, as in circuit simulation.

        The unknowns are x = ln T. The "device" is the flux residual r (chemistry, opacities and the
        cloud, all at the temperatures it is given); its input is v = h(x) = exp(x), level by level.
        Each iteration limits that input relative to the previous one, v_k = limit(h(x_k), v_{k-1})
        (limit_lnT, T_LIMIT), evaluates r and its full Jacobian J_v = dr/dT at v_k, and uses
            r_corr = r(v_k) + J_v (h(x_k) - v_k),     dr_corr/dx = J_v dh/dx = J_v diag(exp(x_k)),
        while the adiabat rows of G are evaluated at x_k itself. The full Newton step
        x_{k+1} = x_k - J^{-1} G is taken (no line search). The solve converges only when
        max|G| < tol with limiting inactive (v_k = h(x_k)), where r_corr = r.

        The limit is per level: level i's shrinks by LIMIT_SHRINK when its move reverses direction
        from its previous move, and grows by LIMIT_GROW (up to T_LIMIT) when it does not. A level in
        a real period-2 cycle across a jump of r is frozen at once (see the constants); if
        max|G| < tol while limiting is active only on frozen levels (or on levels whose limit has
        shrunk below LIMIT_FLOOR), the root lies on a discontinuity of r: the solve stops, with
        info['discontinuity'] holding max|G| evaluated exactly at both sides, v_k and h(x_k).
        Solves pinned at the T bounds, flat, or not halving stop early, not converged
        (info['stalled'] gives the reason).
        """
        v_out = self.verbose
        x = np.array(lnT0, dtype=float)
        lnv = None
        dv_prev = np.zeros(self.N)
        t_limit = T_LIMIT * self.limit_scale
        delta = np.full(self.N, t_limit)
        frozen = np.zeros(self.N, bool)
        its = 0
        disc = stop = None
        coupled = isinstance(self.fr, CoupledFluxResidual)
        dvs, ms, pinned = [], [], []
        best, best_it = np.inf, 0
        low, x_low, lags, near = np.inf, None, [], None
        Jv = vT_prev = rv_prev = None
        newly_frozen = False

        def fresh_jacobian(vT):
            J_ = self.fr.jacobian(vT, method=self.jacobian_method)       # dr/dT at v
            self.n_jac += 1
            self._jac_cache = (vT.copy(), J_, self._hint_key())
            return J_
        if v_out:
            print(f'      limited Newton at P_rcb = {np.exp(s):.4g} bar, tolerance {tol:.0e}', flush=True)
        while True:
            if lnv is None:
                lnv_new = x.copy()
            else:
                d = x - lnv
                rev = (d * dv_prev < 0) & (np.abs(d) > 1e-12)
                delta = np.where(rev, LIMIT_SHRINK * delta, np.minimum(LIMIT_GROW * delta, t_limit))
                delta = np.where(frozen, 0.5 * LIMIT_FLOOR, delta)
                # a frozen input is held exactly: if it could still creep by ~LIMIT_FLOOR per
                # iteration, the corrected residual would chase it, with a floor near 1e-7
                lnv_new = np.where(frozen, lnv, self.clip(self.limit_lnT(x, lnv, delta)))
                dv_prev = lnv_new - lnv
                dvs.append(dv_prev)
            limited = lnv_new != x
            active = bool(np.any(limited))
            lnv = lnv_new
            self._rcb_hint(s)
            vT = np.exp(lnv)
            rv = self.fr(vT, exact=True) if coupled else self.fr(vT)   # the exact cloud at v
            self.n_flux += 1
            T = np.exp(x)
            if active:                        # the correction needs dr/dT at v: always exact
                Jv = fresh_jacobian(vT)
                r = rv + Jv @ (T - vT)                                   # the correction term
            else:
                r = rv                        # v = h(x): no correction, and no Jacobian needed yet
            g, dg_lo, dg_hi = self.adiabat.layer(T, self.P)
            f, _ = self.fraction(s)
            G = self._G(r, np.diff(x) / self.dlnP, g, f)
            m = float(np.max(np.abs(G)))
            if v_out:
                lag = float(np.max(np.abs(x - lnv)))
                cl = getattr(self.fr, 'clouds', None)
                cloud = (f', cloud column opd {np.asarray(cl.last[3]["opd_per_layer"]).sum(axis=0).max():.2f}'
                         if cl is not None and cl.last is not None else '')
                print(f'      it {its:3d}: max|G| {m:.2e} (row {int(np.argmax(np.abs(G)))}), '
                      + (f'limiting active on {int(limited.sum())} levels (max|ln T - ln v| {lag:.3f})'
                         if active else 'limiting inactive')
                      + (f', {int(frozen.sum())} frozen' if frozen.any() else '')
                      + (f', min limit {delta[~frozen].min():.1e}' if (~frozen).any() and delta[~frozen].min() < t_limit else '')
                      + (', step clipped at the T bounds' if pinned and pinned[-1] else '')
                      + f', min/max T {T.min():.0f}/{T.max():.0f} K{cloud}', flush=True)
            if self.on_iterate is not None:
                self.iter_info = dict(limited=int(limited.sum()) if active else 0, frozen=int(frozen.sum()))
                self.on_iterate(self, lnv, s, m)
            if m < tol and not active:
                break
            ms.append(m)
            if m < 0.5 * best:
                best, best_it = m, its
            if m < low:
                low, x_low = m, x.copy()
            lags.append(float(np.max(np.abs(x - lnv))))
            if self.near_ok and near is None and its - best_it >= NEAR_ITS and low < NEAR_FACTOR * tol:
                m_low = float(np.max(np.abs(self.residual(x_low, s, exact=True))))
                if m_low < NEAR_FACTOR * tol:
                    x, m, near = x_low, m_low, True
                    if v_out:
                        print(f'      accepted for a trial: exact max|G| {m:.2e} at the best iterate, no longer falling', flush=True)
                    break
                near = False                      # not again in this solve
            if len(dvs) >= 3 and len(ms) >= 3 and m < CYCLE_G and abs(m - ms[-3]) <= CYCLE_REPEAT * m:
                a, b, c = dvs[-3], dvs[-2], dvs[-1]
                cyc = ((a * b < 0) & (b * c < 0) & (np.abs(b + c) <= CYCLE_RETURN * np.abs(c))
                       & (np.abs(c) > CYCLE_RATIO * np.abs(a)) & (np.abs(c) > 1e-9) & (np.abs(c) < CYCLE_AMP)
                       & ~frozen)
                if cyc.any():
                    frozen |= cyc
                    newly_frozen = True
                    best_it = its                     # a fresh start for the stall count
                    if v_out:
                        print(f'      {int(cyc.sum())} levels cycle across a jump of r (amplitude up to '
                              f'{np.abs(c[cyc]).max():.1e} in ln T, max|G| repeating at {m:.2e}): '
                              f'freezing their input', flush=True)
            if m < tol and np.all(frozen[limited] | (delta[limited] < LIMIT_FLOOR)):
                # the corrected residual's root sits on a jump of r: report both sides
                G_v = self.residual(lnv, s, exact=True)
                G_x = self.residual(x, s, exact=True)
                disc = dict(at_v=float(np.max(np.abs(G_v))), at_x=float(np.max(np.abs(G_x))),
                            levels=np.flatnonzero(limited).tolist(),
                            max_dlnT=float(np.max(np.abs(x - lnv))))
                if v_out:
                    print(f'      root on a discontinuity of r at levels {disc["levels"]}: max|G| '
                          f'{disc["at_v"]:.2e} at v, {disc["at_x"]:.2e} at h(x), '
                          f'{disc["max_dlnT"]:.1e} apart in ln T', flush=True)
                x = lnv                        # return the point the residual was evaluated at
                break
            flat = lambda k: len(ms) > k and np.ptp(ms[-k - 1:]) < FLAT_RTOL * m
            if len(pinned) >= PIN_ITS and all(pinned[-PIN_ITS:]) and flat(PIN_ITS):
                stop = 'pinned at the T bounds'
            elif its - best_it >= FLAT_ITS and flat(FLAT_ITS):
                stop = 'max|G| flat'
            elif (self.near_ok and not self.cold_start and its - best_it >= WILD_ITS
                  and min(lags[-3:]) > WILD_MOVE):
                stop = f'max|G| not halved in {WILD_ITS} iterations, with steps cut by over {WILD_MOVE}'
            elif its - best_it >= STALL_ITS:
                stop = f'max|G| not halved in {STALL_ITS} iterations'
            if its >= max_iter or stop:
                if active:                       # report the residual itself, not the corrected one
                    m = float(np.max(np.abs(self.residual(x, s, exact=True))))
                break
            if not active:
                if (Jv is not None and len(ms) >= 2 and ms[-1] <= REUSE_RATIO * ms[-2]
                        and not newly_frozen):
                    dT_ = vT - vT_prev        # good Broyden on the device Jacobian
                    nn = float(dT_ @ dT_)
                    if nn > 0:
                        Jv = Jv + np.outer(rv - rv_prev - Jv @ dT_, dT_) / nn
                    self.n_jac_reused += 1
                    self._jac_cache = (vT.copy(), Jv, self._hint_key())   # good enough for a tangent
                else:
                    Jv = fresh_jacobian(vT)
            Jr = Jv * T[None, :]                                          # J_v dh/dx
            J = np.concatenate([Jr[:1], f[:, None] * Jr[1:]])
            i = np.arange(self.N - 1)
            J[i + 1, i] += (1 - f) * (-1.0 / self.dlnP - dg_lo * T[:-1])
            J[i + 1, i + 1] += (1 - f) * (1.0 / self.dlnP - dg_hi * T[1:])
            x_raw = x + np.linalg.solve(J, -G)
            vT_prev, rv_prev = vT, rv
            newly_frozen = False
            x = self.clip(x_raw)
            pinned.append(bool(np.any(x != x_raw)))
            its += 1
        if v_out:
            print(f'      {"converged" if m < tol else "nearly converged" if near else "NOT converged"}'
                  + (' on a discontinuity' if disc else '')
                  + (f' (stopped early: {stop})' if stop and m >= tol else '')
                  + f' in {its} iterations, max|G| {m:.2e}', flush=True)
        if disc:
            self.discontinuities.append(dict(disc, s=float(s)))
        return x, dict(max_abs_G=m, iterations=its, discontinuity=disc, stalled=stop if m >= tol else None, near=bool(near))

    def solve(self, s, lnT0, tol=1e-10, max_iter=30, broyden=False):
        """
        Newton on G(.; s) = 0 from lnT0, with the step capped at MAX_DLNT (CLOUD_MAX_DLNT with
        clouds) and backtracking on max|G|.

        broyden=True: after the first exact Jacobian, J is corrected after every step by the
        "good" Broyden update J += (dG - J dy) dy^T / (dy^T dy). Whenever the line search fails
        with a Broyden-updated J, the exact one is recomputed and the step retried; the solve
        gives up only when it fails with an exact Jacobian.

        With clouds (CoupledFluxResidual + VirgaClouds with the analytic cloud Jacobian) and a
        finite CLOUD_LIMIT, the cloud is evaluated at an anchor and continued to first order from
        it. Each line-search trial moves the anchor toward the trial point by at most CLOUD_LIMIT
        (as junction voltages are limited in circuit simulation), and the Jacobian is corrected
        for the limited step: its cloud part is the cloud's response at the anchor
        (CoupledFluxResidual.jacobian). The solve converges only once the anchor has caught up
        with the iterate, where G is exact. With CLOUD_LIMIT = inf every trial has its exact cloud.
        """
        if LIMITED_NEWTON and getattr(self.fr, 'clouds', None) is not None:
            return self.solve_limited(s, lnT0, tol=tol, max_iter=max_iter)
        lnT = np.array(lnT0, dtype=float)
        v = self.verbose
        limit = self._limits_cloud()
        G, J, _ = self.jacobian(lnT, s)       # Jacobian first: its kernel also returns r(lnT0)
        exact, its = True, 0
        if v:
            print(f'      Newton at P_rcb = {np.exp(s):.4g} bar: start max|G| {np.max(np.abs(G)):.2e}, '
                  f'tolerance {tol:.0e}', flush=True)

        def cloud_note():
            if not limit:
                return ''
            cl = self.fr.clouds
            opd = np.asarray(cl.last[3]['opd_per_layer']).sum(axis=0).max()
            lag = self.fr.cloud_lag(np.exp(lnT))
            return f', cloud column opd {opd:.2f}' + (f', anchor lags by {lag:.3f} in ln T' if lag > 0 else '')

        while its < max_iter:
            m = np.max(np.abs(G))
            if m < tol and not (limit and self.fr.limiting):
                break
            if m < tol:
                # converged on the continued cloud: move the anchor on (G is exact once it arrives)
                G, limited = self._advance_cloud(lnT, s)
                its += 1
                if v:
                    print(f'      it {its:3d} (anchor move): max|G| {np.max(np.abs(G)):.2e}{cloud_note()}', flush=True)
                continue
            if J is None:
                G, J, _ = self.jacobian(lnT, s)
                exact = True
            step = np.linalg.solve(J, -G)
            step *= min(1.0, (CLOUD_MAX_DLNT if limit else MAX_DLNT) / np.max(np.abs(step)))
            alpha, G_new = self._line_search(lnT, step, s, m, limit)
            if alpha is None:
                if exact:
                    if v:
                        print(f'      line search failed with the exact Jacobian at max|G| '
                              f'{m:.2e}; giving up at this RCB', flush=True)
                    break
                if v:
                    print('      line search failed with the Broyden Jacobian; recomputing the exact one',
                          flush=True)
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
            if self.on_iterate is not None:
                self.iter_info = dict(limited=0, frozen=0)
                self.on_iterate(self, lnT, s, float(np.max(np.abs(G))))
            if v:
                T = np.exp(lnT)
                i = int(np.argmax(np.abs(G_new)))
                print(f'      it {its:3d} ({"exact" if exact else "Broyden"} J): max|G| {np.max(np.abs(G_new)):.2e} '
                      f'(row {i}), step {alpha:.3g} x {np.max(np.abs(step)):.3f} in ln T, '
                      f'min/max T {T.min():.0f}/{T.max():.0f} K, top flux balance {G_new[0]:+.1e}{cloud_note()}',
                      flush=True)
        if limit and self.fr.limiting:
            G = self.residual(lnT, s, exact=True)   # report and decide on the exact cloud
        if v:
            ok = np.max(np.abs(G)) < tol
            print(f'      {"converged" if ok else "NOT converged"} in {its} iterations, max|G| '
                  f'{np.max(np.abs(G)):.2e}', flush=True)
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


def _consistent(d, f, r):
    """Every radiative layer stable and no convective layer with r > 0 (to CONSISTENT)."""
    rad, conv = f > 0.0, f <= 0.0
    return not (rad.any() and np.max(d[rad]) > CONSISTENT) and not (conv.any() and np.max(r[1:][conv]) > CONSISTENT)


def _solve_or_retry(system, s, lnT0, tol, max_iter):
    """system.solve, and with clouds once more from lnT0 at RETRY_LIMIT if that fails; (lnT, info, solves used)."""
    can_retry = getattr(system.fr, 'clouds', None) is not None and system.limit_scale == 1.0
    try:
        lnT, info = system.solve(s, lnT0, tol=tol, max_iter=max_iter, broyden=True)
        if info['max_abs_G'] < 10 * tol or not can_retry:        # callers ask for a tenth of what they need
            return lnT, info, 1
    except ArithmeticError:
        if not can_retry:
            raise
    system.limit_scale = RETRY_LIMIT
    try:
        lnT, info = system.solve(s, lnT0, tol=tol, max_iter=max_iter, broyden=True)
    finally:
        system.limit_scale = 1.0
    return lnT, info, 2


def _guess_level(lo, hi, step, r, deepest, bad=None):
    """
    The next level to try between a good level lo and the bracket's other end hi (step: +1 or -1, from lo to hi).

    hi never tried (bad None): r, at lo's solution, is known in the convective layers beyond lo too. The boundary belongs at the
    level whose next layer is the first with r < 0 (deepest=False), or below every layer with r > 0 (True, for the RCB: a cloud
    can leave r < 0 above it). Turning the layers in between radiative lowers their r's, so the boundary falls short
    of that by about OVERSHOOT of the distance.
    hi bad, bad = (verdict, culprit, n): after 'r<0' the boundary is usually next to it: step back by 1, 2, 4... (n bad levels in a
    row). An unstable hi names the radiative layer at fault, which has to become convective: try the level that does that.
    Anything else: bisect.
    """
    mid = (lo + hi) // 2
    ks = list(range(lo + step, hi, step))
    if bad is not None:
        verdict, culprit, n = bad
        if n and verdict == 'r<0':
            back = hi - step * (1 << n - 1)
            return back if abs(hi - back) < abs(hi - mid) else mid
        return culprit if n and culprit in ks else mid
    nxt = [r[k + 1] if step > 0 else r[k] for k in ks]            # r in the layer the boundary enters after level k
    neg = [k for k, x in zip(ks, nxt) if x < 0.0]
    if not neg:
        return mid
    pos = [k for k, x in zip(ks, nxt) if x >= 0.0]
    k = neg[0] if not (deepest and pos) else min(pos[-1] + step, ks[-1])
    return lo + step * max(1, int(round(abs(k - lo) * (1.0 - OVERSHOOT))))


def _root_in_layer(a, x_a, phi_a, b, width, evaluate, b_unstable, say):
    """
    The boundary inside a layer: s in [a, b] (a good, with solution x_a; b not) to S_TOL * width. evaluate(s, x, s_x) continues the
    solution x at s_x to s and returns (its solution, good?, phi); phi, > 0 when not good, is only used to guess: secant steps, nudged
    past the root so that the bracket closes from both sides, and bisection whenever two steps have not halved it.
    Returns (a, x_a, b_unstable); b_unstable False: the last b had no converged solution.
    """
    tol, phi_b, slow = S_TOL * width, None, 0
    while abs(b - a) > tol:
        w = b - a
        frac = 0.5
        if phi_b is not None and phi_a < phi_b and phi_a <= 0.0 < phi_b and slow < 2:
            nudge = 0.4 * tol / abs(w)
            frac = min(max(phi_a / (phi_a - phi_b) + (nudge if slow and last_good else -nudge if slow else 0.0), nudge), 1.0 - nudge)
        s = a + frac * w
        try:
            x, last_good, phi = evaluate(s, x_a, a)
            b_unstable = b_unstable if last_good else True
        except RuntimeError as e:                # e.g. a cloud discontinuity between a and s: keep a
            say(f'    no converged solution at {np.exp(s):.5g} bar ({e}): a provisional edge')
            last_good = b_unstable = False
            phi = None
        if last_good:
            a, x_a, phi_a = s, x, phi
        else:
            b, phi_b = s, phi
        slow = slow + 1 if abs(b - a) > 0.5 * abs(w) else 0
        if slow > 2:
            slow = 0
        say(f'    boundary in [{np.exp(min(a, b)):.5g}, {np.exp(max(a, b)):.5g}] bar')
    return a, x_a, b_unstable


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
      A level where no solve converges is unknown, not too deep: it bounds the search only
      provisionally, and is retried from the level above it (see UNKNOWN_SKIP) before the RCB is
      placed against it;
    * bisect on m between the start and the deepest level. Every trial starts from a good,
      feasible point. This assumes a single change from good to not good;
    * with good level lo and bad level lo + 1: if lo + 1 is stable (so r < 0 in its next layer)
      the answer is s = ln P[lo + 1] exactly; otherwise a radiative layer reaches the adiabat
      inside layer lo, and the answer is found by bisection in s (to S_TOL of the layer's width).

    Trial levels are only solved to |G| < WALK_TOL; a level is re-solved to G_tol when the
    quantity that decides it is within MARGIN_FACTOR * WALK_TOL of zero. The returned point is
    always solved to G_tol; if that reverses its level's verdict, the search goes on from there (at most
    MAX_FLIPS times). Returns (lnT, s, info); info['bracket'] lists the trials' verdicts.
    info['unresolved'] is the pressure range (bar) the RCB could not be placed in, if the search ended
    against a level that never converged and the answer is not consistent in every layer; else None.
    """
    lnP, N = system.lnP, system.N
    stats = dict(newton_solves=0, newton_its=0, tangents=0, halvings=0, refinements=0, flips=0, path=[], bracket=[])
    system.verbose = verbose
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)

    last = dict(pinned=False, near=False)

    def newton_at(s, lnT_guess, tol):
        stats['newton_solves'] += 1
        last['pinned'] = False
        system.near_ok = tol == WALK_TOL and TRIAL_FACTOR == 1.0
        try:
            lnT, info = system.solve(s, lnT_guess, tol=(TRIAL_FACTOR if tol == WALK_TOL else 0.1) * tol,
                                     max_iter=newton_max_iter, broyden=True)
        except ArithmeticError as e:        # e.g. virga's Kzz at an absurd trial T: a failed solve
            say(f'    solve at P_rcb = {np.exp(s):.4g} bar failed ({type(e).__name__}: {e})')
            return np.asarray(lnT_guess, dtype=float), np.inf
        finally:
            system.near_ok = False
        stats['newton_its'] += info['iterations']
        last['near'] = info.get('near', False)
        last['pinned'] = info.get('stalled') == 'pinned at the T bounds'
        return lnT, info['max_abs_G'] / (NEAR_FACTOR if last['near'] else 1.0)     # against the tolerance it was accepted at

    def cold_solve(s):
        """Solve at s from the start profile, which may be far from the answer (e.g. cloudless)."""
        system.cold_start = True
        try:
            return newton_at(s, np.asarray(lnT0, dtype=float), WALK_TOL)
        finally:
            system.cold_start = False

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
        say(f'    continuation step failed (max|G| {G:.1e}); halving it in ln P_rcb')
        s_mid = 0.5 * (s_from + s_to)
        return move(move(lnT, s_from, s_mid, tol, depth + 1, halvings), s_mid, s_to, tol, depth + 1, halvings)

    def level(k, lnT):
        """State at grid level k; re-solve to G_tol if a decision there is marginal."""
        h_rad, _, r = _rcb_state(system, lnT, lnP[k])
        if min(abs(h_rad), abs(r[k + 1])) < MARGIN_FACTOR * WALK_TOL * (NEAR_FACTOR if last['near'] else 1.0):
            lnT, G = newton_at(lnP[k], lnT, G_tol)
            stats['refinements'] += 1
            if G >= G_tol:
                raise RuntimeError(f'Newton failed refining level {k} (|G|={G:.1e})')
            h_rad, _, r = _rcb_state(system, lnT, lnP[k])
        stats['path'].append((k, h_rad, float(r[k + 1])))
        r_at[k] = r
        say(f'    level {k} (P = {np.exp(lnP[k]):.4g} bar): max(nabla - nabla_ad) in the radiative zone '
            f'{h_rad:+.2e} ({"stable" if h_rad <= 0 else "UNSTABLE"}), r in the next layer {r[k + 1]:+.2e}, '
            f'min/max T {np.exp(lnT).min():.0f}/{np.exp(lnT).max():.0f} K')
        return lnT, h_rad, r

    r_at, culprit = {}, {}               # for _guess_level: r at each level's solution; the shallowest unstable layer's top
    k = int(np.clip(np.argmin(np.abs(lnP - s0)), 1, N - 2))
    say(f'  RCB search: starting at level {k} (P = {np.exp(lnP[k]):.4g} bar); {N} levels, '
        f'{np.exp(lnP[0]):.3g}-{np.exp(lnP[-1]):.3g} bar')
    k_req = k
    while True:
        lnT, G = cold_solve(lnP[k])
        if G < WALK_TOL:
            try:
                lnT, h_rad, r = level(k, lnT)
                break
            except RuntimeError as e:        # a near miss that is not close to a solution: also a failed start
                say(f'  {e}')
        # too shallow for this start: an adiabat from here overshoots
        if k >= N - 2:
            raise RuntimeError(f'Newton failed at every starting level from {k_req} down (|G|={G:.1e})')
        k_old, k = k, min(k + START_STEP, N - 2)
        say(f'  Newton failed at the starting level {k_old} (|G|={G:.1e}): starting deeper, at level {k} '
            f'(P = {np.exp(lnP[k]):.4g} bar)')

    def climb(k, lnT, h_rad, r):
        """From an unstable level, move up until the radiative layers are stable."""
        while h_rad > 0:
            if k <= 1:
                raise RuntimeError('no stable RCB found above the start')
            say(f'  radiative zone unstable at level {k}: moving the RCB up one level')
            lnT = move(lnT, lnP[k], lnP[k - 1], WALK_TOL)
            k -= 1
            lnT, h_rad, r = level(k, lnT)
        return k, lnT, r

    k, lnT, r = climb(k, lnT, h_rad, r)

    def attempt(m, direct=True):
        """Verdict at level m, continued from lo: 'good', 'r<0', 'too deep' or 'unknown'; and lnT there."""
        lnT_m = None
        try:
            lnT_m, h_m, r_m = level(m, move(lnT_lo, lnP[lo], lnP[m], WALK_TOL, halvings=BRACKET_HALVINGS))
        except RuntimeError as e:
            lnT_m = None
            if direct:
                # the path from lo can cross a jump the continuation cannot follow (a cloud base moving
                # through a level); the start profile may lie on the far side of it: solve there directly
                say(f'    continuation to level {m} failed ({e}); solving there from the start profile')
                lnT_d, G_d = cold_solve(lnP[m])
                if G_d < WALK_TOL:
                    try:
                        lnT_m, h_m, r_m = level(m, lnT_d)
                    except RuntimeError as e2:
                        say(f'    {e2}')
                else:
                    say(f'    no solution at level {m} from the start profile either (|G|={G_d:.1e})')
            else:
                say(f'    continuation to level {m} failed ({e})')
        if lnT_m is None:
            verdict = 'unknown'
            stats['path'].append((m, np.nan, np.nan))
        else:
            verdict = 'too deep' if h_m > 0 else ('good' if r_m[m + 1] >= 0.0 else 'r<0')
            if h_m > 0:
                d_m, f_m, _ = system.stability(lnT_m, lnP[m])
                culprit[m] = int(np.flatnonzero((f_m >= 1.0) & (d_m > 0.0))[0])
        stats['bracket'].append((m, verdict))
        say(f'  level {m}: ' + {'good': 'good (stable, r >= 0): the RCB is at or below it',
                                'r<0': 'stable but r < 0 below it: the RCB is above it',
                                'too deep': 'too deep (unstable radiative layer)',
                                'unknown': 'unknown (no converged solution): a provisional edge'}[verdict])
        return verdict, lnT_m

    # bisect on the level: good(m) = continuation converges, stable, r[m+1] >= 0
    lo, lnT_lo = k, lnT
    edges = [(N - 1, None, None)]        # (level, verdict, lnT) of the deep ends so far; N - 1: sentinel, never evaluated
    tried_from = {}
    s_star = lnP[lo] if r[lo + 1] < 0.0 else None
    if s_star is not None:
        say(f'  r < 0 just below the starting level: the RCB stays at level {lo}')
    while True:                          # until the answer's verdict holds at full accuracy
        beyond = None                        # the first level past an unknown edge that converged, if too deep
        n_bad = 0                                # bad levels in a row (_guess_level)
        while s_star is None:
            while edges[-1][0] - lo > 1:
                m = _guess_level(lo, edges[-1][0], 1, r_at[lo], True, (edges[-1][1], culprit.get(edges[-1][0]), n_bad) if edges[-1][1] else None)
                say(f'  bracket [{lo}, {edges[-1][0]}]: trying level {m} (P = {np.exp(lnP[m]):.4g} bar)')
                verdict, lnT_m = attempt(m)
                tried_from[m] = lo
                if verdict == 'good':
                    lo, lnT_lo = m, lnT_m
                    n_bad = 0
                else:
                    edges.append((m, verdict, lnT_m))
                    n_bad += 1
            hi = m = edges[-1][0]
            if edges[-1][1] != 'unknown':
                break
            # the RCB would be placed against a level that never converged: retry it from next door
            say(f'  level {hi} is the edge of the bracket but never converged: retrying it from level {lo}')
            verdict = 'unknown'
            if tried_from[hi] != lo:
                verdict, lnT_m = attempt(hi, direct=False)
                tried_from[hi] = lo
            if verdict == 'unknown' and not last['pinned'] and getattr(system.fr, 'clouds', None) is not None:
                say(f'  level {hi}: retrying with the step limit scaled by {RETRY_LIMIT}')
                system.limit_scale = RETRY_LIMIT
                try:
                    verdict, lnT_m = attempt(hi, direct=False)
                finally:
                    system.limit_scale = 1.0
            if verdict == 'unknown':
                for m in range(hi + 1, min(hi + 1 + UNKNOWN_SKIP, edges[-2][0])):
                    say(f'  level {hi} still has no solution: trying level {m} beyond it')
                    verdict, lnT_m = attempt(m, direct=False)
                    if verdict != 'unknown':
                        break
            if verdict == 'unknown' and len(edges) > 1 and edges[-2][1] == 'r<0':
                edges.pop()                  # nothing nearer converges, but this deeper level is already known to be an answer
                say(f'  level {hi} skipped: level {edges[-1][0]} is stable, with r < 0 in its next layer')
                break
            if verdict == 'good':            # past it: reopen the bracket to the next deeper edge
                lo, lnT_lo = m, lnT_m
                edges.pop()
                continue
            if verdict == 'r<0' or (verdict == 'too deep' and m == hi):
                edges[-1] = (m, verdict, lnT_m)
            elif verdict == 'too deep':
                beyond = m
            break
        unresolved = None
        where = 'level (next layer would need negative convective flux)'
        if s_star is not None:
            pass
        elif edges[-1][1] is None:
            s_star, lnT, where = lnP[lo], lnT_lo, 'bottom of the grid'
        elif edges[-1][1] == 'r<0':          # this level is stable, but its next layer has r < 0
            s_star, lnT = lnP[edges[-1][0]], edges[-1][2]
        else:                                # a radiative layer reaches the adiabat inside layer lo
            a, b = lnP[lo], lnP[lo + 1]
            say(f'  the RCB is inside layer {lo}: bisecting in ln P between {np.exp(a):.4g} and {np.exp(b):.4g} bar')
            b_unstable = edges[-1][1] == 'too deep'          # False: b only failed to converge
            lnT, _ = newton_at(a, lnT_lo, G_tol)

            def inside(s, x, s_x):
                x = move(x, s_x, s, G_tol)
                h_r, h_p, r_s = _rcb_state(system, x, s)
                return x, h_r <= 0 and h_p <= 0, max(h_r, -r_s[lo + 1])
            h_a, _, r_a = _rcb_state(system, lnT, a)
            a, lnT, b_unstable = _root_in_layer(a, lnT, max(h_a, -r_a[lo + 1]), b, b - a, inside, b_unstable, say)
            s_star, where = a, 'inside a layer (a radiative layer reaches the adiabat)'
            if not b_unstable:
                where = 'inside a layer (no converged solution just below it)'
                unresolved = (float(np.exp(a)), float(np.exp(lnP[lo + 1] if beyond is None else lnP[beyond])))

        # the answer is always solved to G_tol (and its decision re-checked there)
        say(f'  final solve at P_rcb = {np.exp(s_star):.5g} bar to max|G| < {G_tol:.0e}')
        lnT_star, G = newton_at(s_star, lnT, G_tol)
        if G >= G_tol and getattr(system.fr, 'clouds', None) is not None:
            say(f'  final solve failed (|G|={G:.1e}): retrying with the step limit scaled by {RETRY_LIMIT}')
            system.limit_scale = RETRY_LIMIT
            try:
                lnT_star, G = newton_at(s_star, lnT, G_tol)
            finally:
                system.limit_scale = 1.0
        if G >= G_tol:
            raise RuntimeError(f'final Newton solve failed at s = {s_star:.5f} (|G|={G:.1e})')
        if not where.startswith('level'):
            break
        h_rad, _, r = _rcb_state(system, lnT_star, s_star)
        kk = int(np.argmin(np.abs(lnP - s_star)))
        if h_rad <= 0 and r[kk + 1] < 0:
            break
        # the trial solve's verdict does not hold at full accuracy (e.g. it stopped on a jump of the cloud, where the
        # exact residual is far above WALK_TOL): take the accurate one and go on searching from there
        stats['flips'] += 1
        say(f'  the decision at level {kk} flipped at full accuracy (stability {h_rad:+.1e}, r in the next layer {r[kk + 1]:+.1e})')
        if stats['flips'] > MAX_FLIPS:
            raise RuntimeError(f'decision at level {kk} flipped at full accuracy (stab {h_rad:+.1e}, r {r[kk + 1]:+.1e}), '
                               f'after {MAX_FLIPS} earlier flips; lower WALK_TOL')
        if edges[-1][0] == kk:
            edges.pop()
        if h_rad <= 0:                       # good after all: the RCB is at or below it
            stats['bracket'].append((kk, 'good'))
            lo, lnT_lo, s_star = kk, lnT_star, None
            r_at[kk] = r
            continue
        stats['bracket'].append((kk, 'too deep'))
        edges.append((kk, 'too deep', lnT_star))
        s_star = None
        if lo == kk:                         # the starting level itself: find a stable one above it
            lo, lnT_lo, r = climb(kk, lnT_star, h_rad, r)
            edges[-1] = (lo + 1, 'too deep', None)
            if r[lo + 1] < 0.0:
                s_star, lnT = lnP[lo], lnT_lo
    i = int(np.clip(np.searchsorted(lnP, s_star, side='right') - 1, 0, N - 2))
    f = float(radiative_fraction(s_star, lnP)[0][i])
    if unresolved is not None:
        d, ff, r = system.stability(lnT_star, s_star)
        if _consistent(d, ff, r):
            unresolved = None                # every layer is consistent: a solution however it was found
        else:
            say(f'  RCB UNRESOLVED between {unresolved[0]:.4g} and {unresolved[1]:.4g} bar')
    info = dict(stats, unresolved=unresolved, s=float(s_star), P_rcb=float(np.exp(s_star)), rcb_layer=i, f=f, limited_by=where,
                max_abs_G=float(np.max(np.abs(system.residual(lnT_star, s_star)))))
    if verbose:
        print(f'  RCB at P = {info["P_rcb"]:.5g} bar (layer {i}, f = {f:.3f}; {where}); '
              f'{stats["newton_solves"]} Newton solves, {stats["newton_its"]} iterations, '
              f'{stats["tangents"]} tangents, {stats["refinements"]} refinements')
    return lnT_star, float(s_star), info


# ============================================================================================
# Chemistry and opacities at T
# ============================================================================================
class VirgaClouds:
    """
    Self-consistent virga clouds as a function of T alone, for CoupledFluxResidual.

    At each T: chemistry and clear-sky opacities at T; Kzz from PICASO's mixing-length get_kzz,
    fed with the clear-sky thermal fluxes at T; virga with that Kzz; the cloud is attached to the
    bundle and the opacities rebuilt. Unlike climate.profile, there is no rolling average over past
    clouds and no lag (profile uses the previous iteration's fluxes for Kzz), so r(T) is a
    function of T. The convective zone get_kzz needs (it sets the range over which Kzz is
    averaged in the radiative zone) is the solver's RCB layer, passed in through
    CoupledFluxResidual.set_rcb_layer, so it is fixed while Newton runs at one RCB. Without that
    hint it is the deepest block of layers with dlnT/dlnP >= conv_frac * the adiabat; that test
    can flip on a tiny change in T, which changes Kzz and the cloud discontinuously.

    `bundle` must have had bundle.virga(...) called, which stores the virga settings.
    """

    def __init__(self, bundle, adiabat_bundle, conv_frac=0.99, jacobian='analytic', engine='tangent'):
        from .climate import get_kzz
        from .grad import did_grad_cp
        import virga.justdoit as vj
        self._get_kzz, self._grad, self._vj = get_kzz, did_grad_cp, vj
        self.adiabat_bundle, self.conv_frac = adiabat_bundle, conv_frac
        self.grav = bundle.inputs['planet']['gravity'] / 100.0        # m/s^2, as get_kzz expects
        self.virga_kwargs = {k: v for k, v in bundle.inputs['climate']['virga_kwargs'].items()
                             if 'patchy' not in k}
        # the cloud's response in the full Jacobian: 'analytic' (virga_tangent), 'fd' (one virga
        # call per level), or False (cloud held fixed; left to Broyden)
        self.jacobian = jacobian
        import astropy.units as u
        self.grav_cgs = (bundle.inputs['planet']['gravity'] *
                         u.Unit(bundle.inputs['planet']['gravity_unit'])).to('cm/s^2').value
        self._tangent_setup = None
        # who computes the exact cloud: 'tangent' (virga_tangent's value pass, = virga to ~1e-9,
        # no pandas) or 'virga' itself
        self.engine = engine
        self.aux = None                     # (clear FluxResidual, Fmid, Ftop, mmw) at the latest exact update
        self.n_visible = 0                  # visible-flux evaluations (with a star)
        # anchor: the latest exact cloud (its T, the clear-sky residual and Kzz there). tangent:
        # the cloud's first-order response to T (virga_tangent), computed at an anchor by the
        # Jacobian; it may be older than the anchor. model() continues the anchor's cloud to
        # other T with it; the Newton solve moves the anchor toward its iterates by a limited
        # step (CoupledFluxResidual.advance), since the cloud is discontinuous in T
        self.anchor = self.tangent = None
        self._grid = None                   # (perm, M): virga's wavelengths -> the opacity grid
        self.n_calls, self.time = 0, 0.0
        self.n_linear = 0
        self.n_tangents, self.tangent_time = 0, 0.0
        self.jac_calls, self.jac_time = 0, 0.0
        self.rcb_layer = None               # set by CoupledFluxResidual.set_rcb_layer
        self.last = None                    # (T, kz, nstr, virga output) of the latest update

    @property
    def tangent_setup(self):
        if self._tangent_setup is None:
            from .virga_tangent import VirgaSetup
            self._tangent_setup = VirgaSetup(**self.virga_kwargs)
        return self._tangent_setup

    def _nstr(self, Atmosphere, T, P):
        tl, pl = 0.5 * (T[1:] + T[:-1]), np.sqrt(P[1:] * P[:-1])
        grad = np.array([self._grad(t, p, self.adiabat_bundle)[0] for t, p in zip(tl, pl)])
        conv = np.asarray(Atmosphere.dtdp) >= self.conv_frac * grad
        k = len(conv)
        while k > 0 and conv[k - 1]:
            k -= 1
        return np.array([0, max(k - 1, 0), len(T) - 2, 0, 0, 0])

    @staticmethod
    def clear_at(bundle, opacityclass, T):
        """Chemistry and clear-sky opacities at T (the bundle never holds a cloud here)."""
        bundle.inputs['clouds']['profile'] = bundle.inputs['clouds']['wavenumber'] = None
        return FluxResidual.from_bundle(bundle, opacityclass, temperature=T)

    def on_grid(self, cld, wno):
        """
        The cloud as PICASO attaches it: virga's (opd, w0, g0) spectra sorted by wavenumber and
        linearly interpolated onto the opacity grid, each separately (atmsetup.get_clouds).
        Also used on stacks of spectra (the cloud Jacobian's basis), wavelength last.
        """
        if self._grid is None:
            wno_v = 1e4 / np.asarray(cld['wave'], dtype=float)
            perm = np.argsort(wno_v)
            wno = np.asarray(wno, dtype=float)
            M = np.array([np.interp(wno, wno_v[perm], e) for e in np.eye(len(perm))]).T   # (nwno, nwave)
            self._grid = (perm, M)
        perm, M = self._grid
        return lambda a: np.asarray(a)[..., perm] @ M.T

    def attach(self, clear, cld):
        """
        A FluxResidual with the cloud added to the clear-sky opacities, as optics.compute_opacity
        adds it: DTAU = DTAU_gas+ray + tau_c, W0_no_raman = (0.99999 TAURAY + w_c tau_c)/DTAU,
        COSB = g_c. Only the thermal fields are replaced (the thermal residual and the fused
        kernels read nothing else). With a star (compute_reflected), the visible fluxes are not
        computed from these fields: the caller sets them (visible()), and they are then held
        fixed for this residual, as t_start holds them. No patchy clouds.
        """
        if clear.do_holes:
            raise NotImplementedError("VirgaClouds: no patchy clouds")
        rg = self.on_grid(cld, clear.Opagrid.wno)
        tau = rg(cld['opd_per_layer'])[..., None]
        w = rg(cld['single_scattering'])[..., None]
        g = rg(cld['asymmetry'])[..., None]
        D0, W0 = clear.OpacityNoEd.DTAU, clear.OpacityWEd.W0_no_raman
        D = D0 + tau
        W = (W0 * D0 + w * tau) / D
        C = np.broadcast_to(g, D.shape).copy()
        fr = FluxResidual(clear.Atmosphere, clear.OpacityWEd._replace(W0_no_raman=W),
                          clear.OpacityNoEd._replace(DTAU=D, COSB=C), clear.ScatteringPhase, clear.Disco,
                          clear.Opagrid, clear.F0PI, clear.rfaci, clear.rfacv, clear.tidal,
                          holes=clear.holes, fhole=clear.fhole)
        fr.thermal_only = True
        return fr

    def visible(self, bundle, opacityclass, T, cld):
        """
        The visible net fluxes (levels, midpoints) at T with the cloud cld, from PICASO's own
        cloudy opacities (the cloud attached as bundle.virga attaches it, then compute_opacity
        and get_fluxes with reflected light): the starlight absorbed in the cloudy atmosphere.
        """
        vj = self._vj
        ref = self.anchor['cld']
        wno = 1e4 / np.asarray(ref['wave'], dtype=float)
        df = vj.picaso_format(np.asarray(cld['opd_per_layer']), np.asarray(cld['single_scattering']),
                              np.asarray(cld['asymmetry']), pressure=np.asarray(ref['pressure']), wavenumber=wno)
        bundle.clouds(df=df)
        try:
            fr = FluxResidual.from_bundle(bundle, opacityclass, temperature=T)
            fr.net_fluxes(T)
        finally:
            bundle.inputs['clouds']['profile'] = bundle.inputs['clouds']['wavenumber'] = None
        self.n_visible += 1
        return fr._vis

    def model(self, T):
        """
        The cloud the residual at T uses: the exact cloud at the anchor v (where the cloud model
        was last evaluated) continued to first order with the latest tangent,
        cloud(v) + d(cloud)/dT (T - v), clipped to physical values. At T = v it is the exact cloud.
        """
        a, t = self.anchor, self.tangent
        T = np.asarray(T, dtype=float)
        c = a['cld']
        if np.array_equal(T, a['T']):
            cld = c
        else:
            dth = t['coef'] @ (T - a['T'])                                # (nz, ngas, 2)
            d = np.einsum('jgpqw,jgp->qjw', t['basis'], dth)
            raw = [np.asarray(c[k]) + d[q] for q, k in enumerate(('opd_per_layer', 'single_scattering', 'asymmetry'))]
            opd = np.maximum(raw[0], 0.0)
            # w0 = 1 or g0 = 1 is singular in the two-stream solution
            w0 = np.clip(raw[1], 0.0, 1 - 1e-6)
            g0 = np.clip(raw[2], 0.0, 1 - 1e-6)
            w0[opd == 0] = 0.0
            g0[opd == 0] = 0.0
            # where a value is clipped its derivative is 0: the Jacobian masks the basis there
            free = np.array([opd == raw[0], (w0 == raw[1]) & (opd > 0), (g0 == raw[2]) & (opd > 0)])
            cld = dict(opd_per_layer=opd, single_scattering=w0, asymmetry=g0, pressure=c['pressure'],
                       wave=c['wave'], free=None if free.all() else free)
            self.n_linear += 1
        self.last = (T.copy(), a['kz'], a['nstr'], cld)
        return cld

    def update(self, bundle, opacityclass, T):
        """
        The exact cloud at T: Kzz from the clear-sky fluxes at T, then the cloud model. T becomes
        the anchor (model() continues the cloud from it). Returns (clear-sky FluxResidual at T,
        cloud dict in virga's output form); attach() combines them.
        """
        t0 = time.perf_counter()
        clear = self.clear_at(bundle, opacityclass, T)
        Flev, Fmid, Ftop = clear._thermal_fluxes(T, with_top=True)
        A = clear.Atmosphere
        if self.rcb_layer is None:
            nstr = self._nstr(A, T, clear.pressure)
        elif isinstance(self.rcb_layer, tuple):                   # fixed zones, PICASO's nstr
            nstr = np.array(self.rcb_layer)
        else:
            nstr = np.array([0, self.rcb_layer, len(T) - 2, 0, 0, 0])
        kz = self._get_kzz(self.grav, clear.tidal, clear.rfaci * Fmid, Ftop, self.adiabat_bundle, nstr, A)
        mmw = float(np.mean(A.mmw_layer))
        if self.engine == 'virga':
            bundle.inputs['atmosphere']['profile']['kz'] = kz
            cld = bundle.virga(**dict(self.virga_kwargs, mmw=mmw))
            bundle.inputs['clouds']['profile'] = bundle.inputs['clouds']['wavenumber'] = None
        else:
            from .virga_tangent import eddysed_tangent
            N = len(T)
            out = eddysed_tangent(self.tangent_setup, T, clear.pressure, kz, self.grav_cgs, mmw,
                                  np.zeros((N, 0)), np.zeros((N, 0)))
            cld = dict(opd_per_layer=out['opd'], single_scattering=out['w0'], asymmetry=out['g0'],
                       pressure=out['pressure'], wave=out['wave'])
        T = np.array(T, dtype=float)
        self.anchor = dict(T=T, clear=clear, cld=cld, kz=kz, nstr=nstr, Fmid=Fmid, Ftop=Ftop, mmw=mmw)
        self.last = (T, kz, nstr, cld)
        self.aux = (clear, Fmid, Ftop, mmw)
        self.n_calls += 1
        self.time += time.perf_counter() - t0
        return clear, cld



# ---------------------------------------------------------------------------------------------
# the starlight (visible net fluxes) and its T-derivative
# ---------------------------------------------------------------------------------------------

def visible_optics(D0, R, SR, Tc, wc, gc):
    """
    optics.compute_opacity's mixing (stream 2, delta-Eddington), for the reflected-light solve,
    from the clear-sky DTAU (D0 = TAUGAS + TAURAY), R = 0.99999 TAURAY and SR = raman TAURAY,
    all (nlayer, nwno, ngauss), and the cloud's opd, w0, g0 (nlayer, nwno).
    Returns the OpacityWEd and OpacityNoEd fields get_reflected_1d reads, as two dicts.
    """
    Tc, wc, gc = Tc[..., None], wc[..., None], gc[..., None]
    tauray = R / 0.99999
    dtau = D0 + Tc
    sc = wc * Tc
    ftau_cld = sc / (sc + tauray)
    ftau_ray = tauray / (tauray + sc)
    cosb = np.broadcast_to(gc, dtau.shape)
    w0 = (SR + sc) / dtau
    z = np.zeros((1,) + dtau.shape[1:])
    f = cosb ** 2
    w0d = w0 * (1. - f) / (1. - w0 * f)
    cosbd = (cosb - f) / (1. - f)
    dtaud = dtau * (1. - w0 * f)
    wed = dict(DTAU=dtaud, TAU=np.concatenate([z, np.cumsum(dtaud, axis=0)]), W0=w0d, COSB=cosbd,
               ftau_cld=ftau_cld, ftau_ray=ftau_ray, GCOS2=0.5 * ftau_ray)
    noed = dict(DTAU=dtau, TAU=np.concatenate([z, np.cumsum(dtau, axis=0)]), W0=w0, COSB=cosb)
    return wed, noed


def visible_fluxes(fr, wed, noed):
    """climate.get_fluxes' visible net fluxes (levels, layer midpoints) for these optics."""
    from .fluxes import get_reflected_1d
    D, G, S = fr.Disco, fr.Opagrid, fr.ScatteringPhase
    nlev = fr.Atmosphere.nlevel
    u0, u1 = D.ubar0 * 0 + 0.5, D.ubar1 * 0 + 0.5
    c = np.ascontiguousarray
    lev, mid = np.zeros(nlev), np.zeros(nlev)
    for ig in range(G.ngauss):
        _, out = get_reflected_1d(nlev, G.wno, G.nwno, 1, 1,
                                  c(wed['DTAU'][:, :, ig]), c(wed['TAU'][:, :, ig]), c(wed['W0'][:, :, ig]),
                                  c(wed['COSB'][:, :, ig]), c(wed['GCOS2'][:, :, ig]), c(wed['ftau_cld'][:, :, ig]),
                                  c(wed['ftau_ray'][:, :, ig]), c(noed['DTAU'][:, :, ig]), c(noed['TAU'][:, :, ig]),
                                  c(noed['W0'][:, :, ig]), c(noed['COSB'][:, :, ig]),
                                  S.surf_reflect, u0, u1, D.cos_theta, fr.F0PI, S.single_phase, S.multi_phase,
                                  S.frac_a, S.frac_b, S.frac_c, S.constant_back, S.constant_forward,
                                  get_toa_intensity=0, get_lvl_flux=1)
        fm, fp, fmm, fpm = out
        lev += (np.sum(fp, axis=3) - np.sum(fm, axis=3))[0, 0] * G.gauss_wts[ig]
        mid += (np.sum(fpm, axis=3) - np.sum(fmm, axis=3))[0, 0] * G.gauss_wts[ig]
    return lev, mid


class VisibleJacobian:
    """
    d(visible net fluxes)/dT: the starlight does not depend on T directly, only through the
    optical properties: the gas's (chemistry and opacities, local: layer i moves with levels i and
    i+1) and, with clouds, the cloud's (every layer, through the cloud tangent). For each level k
    the optics are moved along their derivative with respect to T_k (linear, exact to first
    order) and the visible fluxes differenced forward, at a step of VIS_REL_STEP T_k. Levels whose
    perturbed layers get no starlight (downward visible flux below VIS_SKIP of the top's) are
    skipped: their columns are zero.
    """

    def __init__(self, fr, clear, dclear, dW0r, cloud=None, dcloud=None):
        """
        fr: the residual's FluxResidual (geometry, star, Disco); clear: the clear-sky one at the
        same T; dclear: optical_derivatives(T) (dDTAU, dW0_no_raman, .) and dW0r, the Raman W0's,
        each (nlayer, nwno, ngauss, 2); cloud: (opd, w0, g0) on the opacity grid (nlayer, nwno),
        or None; dcloud: their derivatives (3, nlayer, nwno, nlevel), or None.
        """
        self.fr = fr
        D0 = np.asarray(clear.OpacityNoEd.DTAU, dtype=float)
        W0nr = np.asarray(clear.OpacityWEd.W0_no_raman, dtype=float)
        W0r = np.asarray(clear.OpacityNoEd.W0, dtype=float)
        self.raw = [D0, W0nr * D0, W0r * D0]
        dD, dWnr = dclear[0], dclear[1]
        self.draw = [dD, dWnr * D0[..., None] + W0nr[..., None] * dD, dW0r * D0[..., None] + W0r[..., None] * dD]
        nl, nw = D0.shape[:2]
        self.cloud = cloud if cloud is not None else (np.zeros((nl, nw)),) * 3
        self.dcloud = dcloud

    def __call__(self, T):
        T = np.asarray(T, dtype=float)
        N = len(T)
        nl = N - 1
        wed, noed = visible_optics(*self.raw, *self.cloud)
        f0 = visible_fluxes(self.fr, wed, noed)
        # starlight reaching each layer: the downward visible flux at its top, all wavelengths
        down = np.abs(f0[0])
        reach = np.zeros(nl, bool)
        top = max(abs(f0[0][0]), 1e-300)
        reach[:] = (np.abs(f0[0][:-1] - f0[0][-1]) > VIS_SKIP * top) | (down[:-1] > VIS_SKIP * top)
        Jlev, Jmid = np.zeros((N, N)), np.zeros((N, N))
        for k in range(N):
            layers = [i for i in (k - 1, k) if 0 <= i < nl]
            dc = None
            if self.dcloud is not None:
                dc = self.dcloud[..., k]
                moved = np.flatnonzero(np.any(dc != 0, axis=(0, 2)))
                layers = sorted(set(layers) | set(moved.tolist()))
            if not any(reach[i] for i in layers):
                self.n_skipped += 1
                continue
            h = VIS_REL_STEP * T[k]
            raw = [a.copy() for a in self.raw]
            for a, da in zip(raw, self.draw):
                if k < nl:
                    a[k] += h * da[k, ..., 0]
                if k >= 1:
                    a[k - 1] += h * da[k - 1, ..., 1]
            cloud = self.cloud
            if dc is not None:
                cloud = [np.maximum(self.cloud[0] + h * dc[0], 0.0), self.cloud[1] + h * dc[1],
                         self.cloud[2] + h * dc[2]]
            f1 = visible_fluxes(self.fr, *visible_optics(*raw, *cloud))
            Jlev[:, k] = (f1[0] - f0[0]) / h
            Jmid[:, k] = (f1[1] - f0[1]) / h
            self.n_columns += 1
        return Jlev, Jmid, f0

    n_skipped = 0
    n_columns = 0


class CoupledFluxResidual:
    """
    The flux residual r(T) with chemistry and opacities evaluated at T itself, which is what
    climate.profile's outer loop converges to. Same interface as FluxResidual.

    Every new T rebuilds the atmosphere (add_pt, premix_atmosphere, calculate_atm) via
    FluxResidual.from_bundle. jacobian() defaults to the full Jacobian, including d(opacity)/dT
    from the chemistry/opacity tables; method='analytic' gives the frozen-opacity one.

    clouds: optional VirgaClouds. The cloud is evaluated exactly at an anchor v and continued to
    T to first order, cloud(v) + d(cloud)/dT (T - v) (VirgaClouds.model); at T = v the residual
    is exact. The anchor follows the Newton iterates by limited steps (advance), as junction
    voltages are limited in circuit simulation: the cloud model is discontinuous in T (a layer has
    no cloud until T crosses a condensation curve), and the first-order continuation is what the
    Newton step and the line search see between anchor moves. The full Jacobian is that of the
    continued residual: the gas part at T plus the cloud's response at the anchor
    (virga_tangent, chained through Kzz and the radiative transfer in one fused kernel pass).
    With VirgaClouds(jacobian='fd') or jacobian=False there is no tangent; the cloud is then
    exact at every T, and its response is finite-differenced or left out.
    """

    def __init__(self, bundle, opacityclass, T0, clouds=None):
        self.bundle, self.opacityclass, self.clouds = bundle, opacityclass, clouds
        self._T = self._fr = self._cld = self._clear = None
        self._key = None                    # (anchor, tangent) the cached residual used
        self.n_rebuilds = 0
        self.n_advances = self.n_limited = 0
        self.vis_jac_calls = self.vis_jac_columns = 0       # the starlight's Jacobian (with a star)
        self.vis_jac_time = 0.0
        fr = self._at(np.asarray(T0, dtype=float))
        self.pressure, self.nlevel = fr.pressure, fr.nlevel

    _kzz_flux, n_kzz_flux = None, 0            # the clear-sky flux Jacobian kept for Kzz's tangent (KZZ_FLUX_LAG)

    def set_rcb_layer(self, k):
        """
        The solver's current RCB layer, or with fixed zones PICASO's nstr as a tuple; the clouds'
        Kzz depends on it (no-op without clouds).
        """
        if self.clouds is not None and k != self.clouds.rcb_layer:
            self.clouds.rcb_layer = k
            self.clouds.anchor = self.clouds.tangent = None     # their Kzz used the old RCB layer
            self._T = None

    @property
    def limiting(self):
        """True if the cached residual's cloud is continued from an anchor other than its T."""
        cl = self.clouds
        return (cl is not None and cl.anchor is not None and self._T is not None
                and not np.array_equal(self._T, cl.anchor['T']))

    def cloud_lag(self, T):
        """max |ln T - ln v| to the cloud's anchor v (0 without clouds)."""
        cl = self.clouds
        if cl is None or cl.anchor is None:
            return 0.0
        return float(np.max(np.abs(np.log(T) - np.log(cl.anchor['T']))))

    def _clear_at(self, T):
        if self._T is not None and np.array_equal(T, self._T):
            return self._clear
        self.n_rebuilds += 1
        return self.clouds.clear_at(self.bundle, self.opacityclass, T)

    def _at(self, T, exact=False):
        """
        The FluxResidual at T (chemistry and opacities at T). With clouds: the anchor's cloud
        continued to T; exact=True first moves the anchor to T. Without an anchor, or without a
        tangent to continue it with, the anchor is moved to T too.
        """
        T = np.asarray(T, dtype=float)
        cl = self.clouds
        if cl is None:
            if self._T is not None and np.array_equal(T, self._T):
                return self._fr
            fr = FluxResidual.from_bundle(self.bundle, self.opacityclass, temperature=T)
            self.n_rebuilds += 1
            self._fr, self._T = fr, T.copy()
            return fr
        at_anchor = cl.anchor is not None and np.array_equal(T, cl.anchor['T'])
        if not at_anchor and (exact or cl.anchor is None or cl.tangent is None):
            cl.update(self.bundle, self.opacityclass, T)
            self.n_rebuilds += 1
            at_anchor = True
        a, t = cl.anchor, cl.tangent
        if self._T is not None and np.array_equal(T, self._T) and self._key == (id(a), id(t)):
            return self._fr
        clear = a['clear'] if at_anchor else self._clear_at(T)
        cld = cl.model(T)
        fr = cl.attach(clear, cld)
        if clear.compute_reflected:                  # starlight in the cloudy atmosphere at T
            fr._vis = cl.visible(self.bundle, self.opacityclass, T, cld)
        self._fr, self._T, self._cld, self._clear, self._key = fr, T.copy(), cld, clear, (id(a), id(t))
        return fr

    def __call__(self, T, exact=False):
        T = np.asarray(T, dtype=float)
        return self._at(T, exact)(T)

    def move_anchor(self, v):
        """Evaluate the cloud exactly at v and make it the anchor."""
        cl = self.clouds
        v = np.asarray(v, dtype=float)
        if cl.anchor is None or not np.array_equal(v, cl.anchor['T']):
            cl.update(self.bundle, self.opacityclass, v)
            self.n_rebuilds += 1

    def advance(self, T, delta):
        """
        Move the cloud's anchor v toward T, by at most delta in max |ln T - ln v|: the cloud is
        evaluated exactly at v + theta (T - v) in ln T, theta = min(1, delta / max|ln T - ln v|).
        The residual at T is then the new anchor's cloud continued to T. Returns theta < 1.
        """
        cl = self.clouds
        T = np.asarray(T, dtype=float)
        if cl.anchor is None:
            self._at(T, exact=True)
            return False
        lv = np.log(cl.anchor['T'])
        d = np.log(T) - lv
        m = float(np.max(np.abs(d)))
        v = T if m <= delta else np.exp(lv + (delta / m) * d)
        if not np.array_equal(v, cl.anchor['T']):
            cl.update(self.bundle, self.opacityclass, v)
            self.n_rebuilds += 1
        self.n_advances += 1
        self.n_limited += m > delta
        return m > delta

    def optical_derivatives(self, T, rel_step=1e-4):
        """
        d(DTAU, W0_no_raman, COSB)/dT for every layer with respect to its two bounding levels,
        through the whole chemistry/opacity pipeline (chemistry table, premixed k-table
        interpolation, continuum tables, layer averaging, column mass). With VirgaClouds these are
        the clear-sky (gas) properties' derivatives; _mix_cloud combines them with a fixed cloud.

        Layer i depends only on levels i and i+1, so perturbing all even (or all odd) levels at
        once moves each layer through exactly one of its levels: central differences over the two
        colorings give every derivative from 4 table evaluations.
        Returns three arrays of shape (nlayer, nwno, ngauss, 2): [..., 0] = d/dT_i, [..., 1] = d/dT_{i+1}.
        """
        T = np.asarray(T, dtype=float)
        h = rel_step * T

        def props(Tp):
            if self.clouds is not None:
                fr = self.clouds.clear_at(self.bundle, self.opacityclass, Tp)
            else:
                fr = FluxResidual.from_bundle(self.bundle, self.opacityclass, temperature=Tp)
            return [np.array(a, dtype=float) for a in (fr.OpacityNoEd.DTAU, fr.OpacityWEd.W0_no_raman,
                                                       fr.OpacityNoEd.COSB, fr.OpacityNoEd.W0)]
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
        self._dW0r = out.pop()            # the Raman-weighted W0's (visible light only)
        if self.clouds is None:
            self._T = None   # the bundle now holds a perturbed T; force a rebuild on the next call
        # with clouds, the cached residuals (and the anchor's clear-sky one) do not depend on
        # the bundle, and any other T rebuilds the bundle from scratch
        return out

    def _visible_jacobian(self, T, fr, clear, dclear, cloud=None, dcloud=None):
        """The starlight's part of dr/dT (VisibleJacobian), in the residual's normalization."""
        t0 = time.perf_counter()
        vjac = VisibleJacobian(fr, clear, dclear, self._dW0r, cloud, dcloud)
        Jlev, Jmid, _ = vjac(T)
        self.vis_jac_calls += 1
        self.vis_jac_columns += vjac.n_columns
        self.vis_jac_time += time.perf_counter() - t0
        return fr.rfacv * _assemble(Jlev, Jmid) / fr.norm

    def _mix_cloud(self, dclear, fr, clear):
        """
        The cloudy properties' local T-derivatives at fixed cloud, from the gas ones:
        DTAU = DTAU_gas + tau_c, DTAU W0 = DTAU_gas W0_gas + w_c tau_c, COSB = g_c.
        """
        D0, W0g = clear.OpacityNoEd.DTAU[..., None], clear.OpacityWEd.W0_no_raman[..., None]
        D, W = fr.OpacityNoEd.DTAU[..., None], fr.OpacityWEd.W0_no_raman[..., None]
        dD, dW0 = dclear[0], dclear[1]
        return [dD, (dW0 * D0 + (W0g - W) * dD) / D, np.zeros_like(dclear[2])]

    def _cloud_tangent(self):
        """
        The cloud's first-order response to T at the anchor v, stored as clouds.tangent.
        T -> Kzz: PICASO's mixing-length get_kzz differentiated (kzz_tangent), with the clear-sky
        flux Jacobian (gas opacity derivatives included) for its convective flux.
        (T, Kzz) -> cloud: virga_tangent.eddysed_tangent gives, for every layer j, condensate g
        and parameter p in (ln r_g, ln N dz), the derivative of layer j's (opd, w0, g0) spectrum
        ("basis") and the parameter's dependence on all of T ("coef").
        Returns the clear-sky optical derivatives at v.
        """
        from .flux_jacobian import thermal_flux_jacobian_full
        from . import virga_tangent as vt
        t0 = time.perf_counter()
        cl = self.clouds
        a = cl.anchor
        v, clear = a['T'], a['clear']
        N = len(v)
        I = np.eye(N)
        dclear = self.optical_derivatives(v)
        kept = self._kzz_flux
        if KZZ_FLUX_TANGENT and kept is not None and np.max(np.abs(np.log(v / kept[0]))) <= KZZ_FLUX_LAG:
            Jlev_c, Jmid_c = kept[1:]
        elif KZZ_FLUX_TANGENT:
            self.n_kzz_flux += 1
            Jlev_c, Jmid_c = thermal_flux_jacobian_full(clear.Atmosphere, clear.OpacityWEd, clear.OpacityNoEd,
                                                        clear.ScatteringPhase, clear.Disco, clear.Opagrid,
                                                        *dclear, T=v)
            self._kzz_flux = (v.copy(), Jlev_c, Jmid_c)
        else:                               # Kzz's convective-flux term left out of its tangent
            Jlev_c, Jmid_c = np.zeros((N, N)), np.zeros((len(a['Fmid']), N))
        A = clear.Atmosphere
        # d(sum of the top upward flux) ~ d(net flux at the top level): the downward IR at the
        # top is ~3e-4 of the upward
        kz2, dkz = vt.kzz_tangent(cl.grav, clear.tidal, clear.rfaci * a['Fmid'], np.sum(a['Ftop']),
                                  cl.adiabat_bundle, a['nstr'], v, clear.pressure, A.mmw_layer, A.dtdp,
                                  I, clear.rfaci * Jmid_c, Jlev_c[0], cl._grad)
        if not np.allclose(kz2, a['kz'], rtol=1e-10):
            raise RuntimeError("kzz_tangent does not reproduce get_kzz")
        out = vt.eddysed_tangent(cl.tangent_setup, v, clear.pressure, a['kz'], cl.grav_cgs, a['mmw'], I, dkz)
        coef = vt.coefficients(out)                                         # (nz, ngas, 2, N)
        bg = cl.on_grid(out, clear.Opagrid.wno)(out['basis'])               # (nz, ngas, 2, 3, nwno)
        nz = N - 1
        cl.tangent = dict(T=v.copy(), basis=out['basis'], coef=coef,
                          basis_grid=bg.reshape(nz, -1, 3, bg.shape[-1]), coef_flat=coef.reshape(nz, -1, N))
        cl.n_tangents += 1
        cl.tangent_time += time.perf_counter() - t0
        return dclear

    def jacobian(self, T, method='full'):
        """
        dr/dT: 'full' (exact, with the optical properties' T-dependence) or 'analytic'/'fd' (frozen).
        With clouds: the Jacobian of the residual as _at evaluates it, the anchor's cloud
        continued to T, so its cloud part is the cloud's response at the anchor; a tangent there
        is computed first if the latest one is older.
        """
        T = np.asarray(T, dtype=float)
        if method != 'full':
            if self.clouds is not None:
                raise NotImplementedError("with clouds, only the full Jacobian")
            return self._at(T).jacobian(T, method=method)
        from .flux_jacobian import thermal_flux_jacobian_full, thermal_flux_jacobian_cloud
        cl = self.clouds
        if cl is None:
            dprops = self.optical_derivatives(T)
            fr = self._at(T)
            if fr.do_holes:
                raise NotImplementedError("full Jacobian with patchy clouds")
            Jlev, Jmid, Flev, Fmid = thermal_flux_jacobian_full(fr.Atmosphere, fr.OpacityWEd, fr.OpacityNoEd,
                                                                fr.ScatteringPhase, fr.Disco, fr.Opagrid, *dprops,
                                                                T=T, return_flux=True)
            fr._seed(T, Flev, Fmid)
            J = fr.rfaci * _assemble(Jlev, Jmid) / fr.norm
            if fr.compute_reflected and VISIBLE_JACOBIAN:
                J = J + self._visible_jacobian(T, fr, fr, dprops)
            return J
        t0 = time.perf_counter()
        self._at(T)                                                          # makes sure there is an anchor
        dclear = None
        analytic = cl.jacobian not in (False, None, 'fd')
        if analytic and (cl.tangent is None or not np.array_equal(cl.tangent['T'], cl.anchor['T'])):
            dclear = self._cloud_tangent()
        fr = self._at(T)                                                     # with that tangent
        if dclear is None or not np.array_equal(T, cl.anchor['T']):
            dclear = self.optical_derivatives(T)
        dprops = self._mix_cloud(dclear, fr, self._clear)
        args = (fr.Atmosphere, fr.OpacityWEd, fr.OpacityNoEd, fr.ScatteringPhase, fr.Disco, fr.Opagrid, *dprops)
        if analytic:
            t = cl.tangent
            rg = cl.on_grid(self._cld, fr.Opagrid.wno)
            basis = t['basis_grid']
            if self._cld.get('free') is not None:                           # clipped values: no response
                b = rg(t['basis'] * np.moveaxis(self._cld['free'], 0, 1)[:, None, None])
                basis = b.reshape(basis.shape)
            Jlev, Jmid, Flev, Fmid = thermal_flux_jacobian_cloud(
                *args, basis, t['coef_flat'], rg(self._cld['opd_per_layer']),
                rg(self._cld['single_scattering']), T=T, return_flux=True)
        else:
            Jlev, Jmid, Flev, Fmid = thermal_flux_jacobian_full(*args, T=T, return_flux=True)
        fr._seed(T, Flev, Fmid)
        J = fr.rfaci * _assemble(Jlev, Jmid) / fr.norm
        if fr.compute_reflected and VISIBLE_JACOBIAN:
            rg = cl.on_grid(self._cld, fr.Opagrid.wno)
            cloud = [rg(self._cld[k]) for k in ('opd_per_layer', 'single_scattering', 'asymmetry')]
            dcloud = None
            if analytic:                     # the cloud's response along each level's T
                dcloud = np.einsum('jmqw,jmk->qjwk', basis, cl.tangent['coef_flat'])
            J = J + self._visible_jacobian(T, fr, self._clear, dclear, cloud, dcloud)
        if cl.jacobian == 'fd':
            J = J + self.cloud_jacobian_fd(T)
        cl.jac_calls += 1
        cl.jac_time += time.perf_counter() - t0
        return J

    def cloud_jacobian_fd(self, T, rel_step=1e-3):
        """
        The cloud's part of dr/dT by finite differences: column k is
        [r(T; cloud at T + h e_k) - r(T; cloud at T)] / h, with T, the chemistry and the gas
        opacities all at T. The cloud at a level depends on T at many levels (condensation,
        sedimentation, and Kzz through the fluxes), so every column takes one virga call.
        Forward differences, h = rel_step * T_k.
        """
        T = np.asarray(T, dtype=float)
        cl = self.clouds
        r0 = self._at(T, exact=True)(T)
        anchor, tangent = cl.anchor, cl.tangent
        clear = anchor['clear']                                            # gas at T
        J = np.empty((len(T), len(T)))
        for k in range(len(T)):
            Tp = T.copy()
            h = rel_step * T[k]
            Tp[k] += h
            _, cld = cl.update(self.bundle, self.opacityclass, Tp)          # cloud (and Kzz) at T + h e_k
            J[:, k] = (cl.attach(clear, cld)(T) - r0) / h
            self.n_rebuilds += 1
        cl.anchor, cl.tangent = anchor, tangent                            # back to the state at T
        return J


def solve_rce(bundle, opacityclass, T0, rcb_level0, adiabat, G_tol=1e-7, newton_max_iter=80, verbose=True,
              clouds=None, two_zones=False):
    """
    Radiative-convective equilibrium with a continuous RCB pressure and chemistry/opacities
    consistent with T, in one reduced-space solve: chemistry and opacities are recomputed at every
    T (CoupledFluxResidual), with the exact Jacobian (including d(opacity)/dT) and Broyden updates.

    `bundle` must have gravity, effective_temp, inputs_climate and atmosphere (chemistry) set.
    rcb_level0 is the shallow level the bracketing search starts from (SHALLOW_START); it should
    lie above the expected RCB, where the starting solve is feasible.
    clouds: optional VirgaClouds, recomputed with the chemistry at every T.
    two_zones: after the RCB, look for one radiative window inside the convective zone
    (solve_rcb_two_zones); the result then has 'nstr' (PICASO's layout) and 'bounds' (s1, s2, s3).
    """
    t0 = time.perf_counter()
    if verbose:
        print(f'solve_rce: Teff {bundle.inputs["planet"]["T_eff"]} K, '
              f'g {bundle.inputs["planet"]["gravity"] / 100:g} m/s^2; chemistry and opacities recomputed at every T'
              + ('; virga clouds recomputed at every T' if clouds is not None else ''), flush=True)
    fr = CoupledFluxResidual(bundle, opacityclass, T0, clouds=clouds)
    system = RCBPressureSystem(fr, adiabat)
    extra = {}
    if two_zones:
        lnT, bounds, info = solve_rcb_two_zones(system, np.log(np.asarray(T0, dtype=float)), system.lnP[rcb_level0],
                                                G_tol=G_tol, newton_max_iter=newton_max_iter, verbose=verbose)
        s = bounds[0]
        nstr = info['nstr']
        extra = dict(nstr=nstr, bounds=bounds, two_zones=info['two_zones'], note=info['note'],
                     max_r_conv=info['max_r_conv'], max_dnabla_rad=info['max_dnabla_rad'], bracket=info['bracket'],
                     rcb_layer=int(nstr[4] if nstr[3] != 0 else nstr[1]), P_rcb=float(np.exp(s)),
                     f=0.0, limited_by=info['note'])
        keys = ('max_abs_G', 'newton_solves', 'newton_its', 'tangents')
    else:
        lnT, s, info = solve_rcb_pressure(system, np.log(np.asarray(T0, dtype=float)), system.lnP[rcb_level0],
                                          G_tol=G_tol, newton_max_iter=newton_max_iter, verbose=verbose)
        keys = ('P_rcb', 'rcb_layer', 'f', 'limited_by', 'max_abs_G', 'newton_solves', 'refinements', 'newton_its',
                'tangents', 'halvings')
    if verbose:
        wall = time.perf_counter() - t0
        print(f'solve_rce: {"NOT CONVERGED" if info["max_abs_G"] >= G_tol else "RCB UNRESOLVED" if info["unresolved"] else "CONVERGED"} '
              f'(max|G| {info["max_abs_G"]:.1e}) in {wall:.1f} s: {system.n_jac} Jacobians ({system.n_jac_reused} more reused), '
              f'{system.n_flux} residuals, {fr.n_rebuilds} chemistry rebuilds'
              + (f'; clouds: {clouds.n_calls} exact evaluations ({clouds.engine}, {clouds.time:.1f} s), '
                 f'{clouds.n_linear} continued from an anchor, {fr.n_limited} of {fr.n_advances} anchor moves '
                 f'limited, {clouds.n_tangents} tangents ({clouds.tangent_time:.1f} s); Jacobians '
                 f'{clouds.jac_time:.1f} s in all' if clouds is not None else ''),
              flush=True)
    return dict({k: info[k] for k in keys}, **extra, temperature=np.exp(lnT), pressure=system.P, s=s,
                converged=info['max_abs_G'] < G_tol and not info['unresolved'], rcb_unresolved=info['unresolved'],
                flux_calls=system.n_flux, jacobians=system.n_jac,
                discontinuities=system.discontinuities,
                chemistry_rebuilds=fr.n_rebuilds, wall=time.perf_counter() - t0,
                cloud_updates=clouds.n_calls if clouds is not None else 0,
                cloud_linear=clouds.n_linear if clouds is not None else 0,
                cloud_time=clouds.time if clouds is not None else 0.0,
                cloud_jacobians=clouds.jac_calls if clouds is not None else 0,
                cloud_tangents=clouds.n_tangents if clouds is not None else 0,
                cloud_anchor_moves=fr.n_advances, cloud_limited_moves=fr.n_limited,
                cloud_jacobian_time=clouds.jac_time if clouds is not None else 0.0)


# ============================================================================================
# Detached convective zones: PICASO's level-by-level zone search, with limited Newton inside
# ============================================================================================
SUBAD = 0.98       # find_strat: a layer at >= SUBAD * the adiabat next to a zone joins it
SUPER = 0.02       # find_strat: a radiative layer this far above the adiabat starts a new zone
IFIRST = 9         # find_strat: no new zone in the top IFIRST + 1 layers
MAX_CONFIGS = 200  # zone configurations before giving up


def solve_zones(system, lnT0, nstr0, G_tol=1e-7, walk_tol=WALK_TOL, newton_max_iter=80, verbose=False,
                stale_adiabat=False, open_empty=False):
    """
    Convective zones found as PICASO's find_strat finds them, one layer at a time, with every
    fixed-zone configuration solved by RCBPressureSystem.solve_limited (chemistry, opacities and
    the cloud at T, limited Newton) instead of t_start + profile's outer loop.

    nstr is PICASO's layout (see RCBPressureSystem.set_zones); a second zone exists while
    nstr[3] != 0. As in find_strat:
    * grow the zone upward while the radiative layer above it is at >= SUBAD of the adiabat
      (two layers at once if it is at > 1.8 times the adiabat);
    * look upward from the zone for the first radiative layer >= SUPER above the adiabat (below
      layer IFIRST); if there is one, open a second (upper) zone covering it (as EGP does;
      find_strat opens it empty), or grow the zone to it if it is adjacent;
    * then, until nothing changes: grow the upper zone up or down, whichever side is more
      superadiabatic, while either side is at >= SUBAD of the adiabat; grow the lower zone up
      while the layer above it is; the zones merge when they meet;
    * finally solve the last configuration to G_tol.
    Intermediate configurations are solved to walk_tol. Returns (lnT, nstr, info).

    find_strat's quirks, as options: stale_adiabat evaluates nabla_ad once, at entry, and uses it
    for every decision (find_strat's grad_x); open_empty opens the upper zone with no layers
    (nstr[3] = i_max) instead of over layer i_max.
    """
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    system.verbose = verbose
    stats = dict(newton_solves=0, newton_its=0, configs=[])
    nstr = [int(k) for k in nstr0]
    lnP = system.lnP

    def solve(lnT, tol):
        if len(stats['configs']) >= MAX_CONFIGS:
            raise RuntimeError('zone search: too many configurations')
        system.set_zones(nstr)
        lnT, info = system.solve_limited(0.0, lnT, tol=0.1 * tol, max_iter=newton_max_iter)
        stats['newton_solves'] += 1
        stats['newton_its'] += info['iterations']
        if info['max_abs_G'] >= tol:
            raise RuntimeError(f'Newton failed with zones {nstr} (|G|={info["max_abs_G"]:.1e})')
        T = np.exp(lnT)
        d, c = np.diff(lnT) / system.dlnP, system.adiabat.layer(T, system.P)[0]
        if stale_adiabat:
            if 'c0' not in stats:
                stats['c0'] = c
            c = stats['c0']
        stats['configs'].append(tuple(nstr))
        zones = [(nstr[1], nstr[2])] + ([(nstr[4], nstr[5])] if nstr[3] != 0 else [])
        rad = ~system.zones[1]
        say(f'  zones {zones} (layers; P_top {", ".join(f"{np.exp(lnP[a]):.3g}" for a, _ in zones)} bar): '
            f'max|G| {info["max_abs_G"]:.1e}, max (nabla - nabla_ad) / nabla_ad in radiative layers below '
            f'{IFIRST} {np.max(((d - c) / c)[IFIRST:][rad[IFIRST:]]):+.3f}')
        return lnT, d, c

    def merge_if_met():
        nonlocal nofczns
        if nstr[2] == nstr[4]:
            nofczns = 1
            nstr[2], nstr[3] = nstr[5], 0
            say('  the zones met: one zone')
            return True
        return False

    nofczns = 2 if nstr[3] != 0 else 1
    say(f'  zone search from {nstr}')
    lnT, d, c = solve(np.asarray(lnT0, dtype=float), walk_tol)
    while d[nstr[1] - 1] >= SUBAD * c[nstr[1] - 1]:
        nstr[1] -= 2 if d[nstr[1] - 1] / c[nstr[1] - 1] > 1.8 else 1
        if nstr[1] < 5:
            raise RuntimeError('convection zone grew to the top of the atmosphere')
        lnT, d, c = solve(lnT, walk_tol)

    i_max = 0
    for i in range(nstr[1] - 1, IFIRST - 1, -1):
        if d[i] - c[i] > 0 and (d[i] - c[i]) / c[i] >= SUPER:
            i_max = i
            break
    if i_max != 0 and i_max + 1 >= nstr[1] and not open_empty:
        # next to the zone: grow it instead (EGP's upper zone would touch it, find_strat's 'overlap')
        say(f'  layer {i_max} is superadiabatic, next to the zone: growing it')
        nstr[1] = i_max
        lnT, d, c = solve(lnT, walk_tol)
        i_max = 0
    if i_max != 0:
        # The upper zone covers layer i_max, as in EGP (nstr[3] = i_max + 1). find_strat opens it
        # empty (nstr[3] = i_max), which changes Kzz (get_kzz sees two zones) without making any
        # layer convective; on t1300g100f4 that removed layer i_max's superadiabaticity, the zone
        # never grew, and a radiative layer was left 8% superadiabatic.
        say(f'  layer {i_max} is superadiabatic: opening an upper zone there')
        nofczns = 2
        nstr[4], nstr[5] = nstr[1], nstr[2]
        nstr[1] = i_max
        nstr[2] = nstr[3] = i_max if open_empty else i_max + 1
        lnT, d, c = solve(lnT, walk_tol)
        changed = True
        while changed:
            changed = False
            d1, d2, c1, c2 = d[nstr[1] - 1], d[nstr[3]], c[nstr[1] - 1], c[nstr[3]]
            while d1 > SUBAD * c1 or d2 > SUBAD * c2:
                if d1 - c1 >= d2 - c2 or nofczns == 1:
                    nstr[1] -= 1
                    if nstr[1] < 3:
                        raise RuntimeError('convection zone grew to the top of the atmosphere')
                else:
                    nstr[2] += 1
                    nstr[3] += 1
                    changed = merge_if_met() or changed
                lnT, d, c = solve(lnT, walk_tol)
                d1, d2, c1, c2 = d[nstr[1] - 1], d[nstr[3]], c[nstr[1] - 1], c[nstr[3]]
            while nofczns > 1 and d[nstr[4] - 1] >= SUBAD * c[nstr[4] - 1]:
                nstr[4] -= 1
                changed = merge_if_met() or changed
                lnT, d, c = solve(lnT, walk_tol)
    say(f'  final solve with zones {nstr} to max|G| < {G_tol:.0e}')
    lnT, d, c = solve(lnT, G_tol)
    G = system.residual(lnT, 0.0, exact=True)
    info = dict(stats, nstr=list(nstr), nofczns=nofczns, max_abs_G=float(np.max(np.abs(G))))
    return lnT, nstr, info


def solve_rce_zones(bundle, opacityclass, T0, rcb_level0, adiabat, G_tol=1e-7, newton_max_iter=80,
                    verbose=True, clouds=None, **zone_options):
    """
    solve_rce for atmospheres that may have a detached convective zone: PICASO's zone search
    (solve_zones) starting from one zone at layers rcb_level0 .. bottom, each configuration solved
    with limited Newton, chemistry and clouds recomputed at every T.
    """
    t0 = time.perf_counter()
    fr = CoupledFluxResidual(bundle, opacityclass, T0, clouds=clouds)
    system = RCBPressureSystem(fr, adiabat)
    N = system.N
    lnT, nstr, info = solve_zones(system, np.log(np.asarray(T0, dtype=float)),
                                  [0, rcb_level0, N - 2, 0, 0, 0], G_tol=G_tol,
                                  newton_max_iter=newton_max_iter, verbose=verbose, **zone_options)
    wall = time.perf_counter() - t0
    if verbose:
        print(f'solve_rce_zones: {"CONVERGED" if info["max_abs_G"] < G_tol else "NOT CONVERGED"} '
              f'(max|G| {info["max_abs_G"]:.1e}) in {wall:.1f} s, zones {nstr}: {len(info["configs"])} '
              f'configurations, {info["newton_its"]} Newton iterations, {system.n_jac} Jacobians, '
              f'{fr.n_rebuilds} chemistry rebuilds'
              + (f'; {clouds.n_calls} exact cloud evaluations' if clouds is not None else ''), flush=True)
    return dict(temperature=np.exp(lnT), pressure=system.P, nstr=nstr, nofczns=info['nofczns'],
                rcb_layer=nstr[4] if info['nofczns'] == 2 else nstr[1], max_abs_G=info['max_abs_G'],
                converged=info['max_abs_G'] < G_tol, configs=info['configs'], newton_its=info['newton_its'],
                jacobians=system.n_jac, flux_calls=system.n_flux, chemistry_rebuilds=fr.n_rebuilds,
                cloud_updates=clouds.n_calls if clouds is not None else 0,
                discontinuities=system.discontinuities, wall=wall)


# ============================================================================================
# Two convective zones from the bracketing solver: the RCB, then a radiative window below it


# ============================================================================================
# Two convective zones from the bracketing solver: the RCB, then a radiative window below it
# ============================================================================================
TWO_ZONE_ROUNDS = 4     # alternations of the three boundaries before giving up on a fixed point


def _level_of(lnP, s):
    """The grid level a boundary at s sits on or just above (its layer's top)."""
    return int(np.clip(np.searchsorted(lnP, s, side='right') - 1, 0, len(lnP) - 1))


def _bracket_boundary(system, slot, k0, lnT0, k_good_lim, k_bad_lim, region, G_tol, newton_max_iter,
                      say, stats):
    """
    Place boundary `slot` of system.window (0: s1, 1: s2, 2: s3) by bisection on the grid level,
    from level k0 (solved: lnT0), between k_good_lim (the level next to the other boundary, where
    the radiative layers it bounds are fewest) and k_bad_lim (exclusive; never evaluated).

    Moving toward k_bad_lim turns one more layer radiative. Level m is good if the continuation
    converges, the radiative layers in `region` (a layer mask: the ones this boundary answers for)
    are stable, and the layer it would enter next has r >= 0. From a good k0 it searches toward
    k_bad_lim; from an unstable k0, toward k_good_lim; a stable k0 whose next layer has r < 0 stays.
    A level that does not converge is only a provisional edge, retried as in solve_rcb_pressure; if the
    boundary still ends against one, stats['unresolved'][slot] holds the pressure range (else None).
    The final step is solve_rcb_pressure's: an exact level, or bisection in s inside the layer.
    Returns (s, lnT, how) with how in 'level', 'inside a layer', 'limit', 'collapsed'.
    """
    lnP = system.lnP
    system.moving = slot
    step = 1 if k_bad_lim > k_good_lim else -1
    culprit = {}
    solved, near = {k0: lnT0}, set()             # near: levels accepted by NEAR_FACTOR only
    last = dict(pinned=False, near=False)
    stats['unresolved'][slot] = None

    def newton_at(s, guess, tol):
        last['pinned'] = False
        system.near_ok = tol == WALK_TOL and TRIAL_FACTOR == 1.0
        try:
            lnT, info = system.solve(s, guess, tol=(TRIAL_FACTOR if tol == WALK_TOL else 0.1) * tol,
                                     max_iter=newton_max_iter, broyden=True)
        except ArithmeticError as e:        # e.g. virga's Kzz at an absurd trial T: a failed solve
            stats['newton_solves'] += 1
            say(f'    trial at s={s:.5f} failed ({type(e).__name__}: {e})')
            return np.asarray(guess, dtype=float), np.inf
        finally:
            system.near_ok = False
        stats['newton_solves'] += 1
        last['near'] = info.get('near', False)
        stats['newton_its'] += info['iterations']
        last['pinned'] = info.get('stalled') == 'pinned at the T bounds'
        return lnT, info['max_abs_G'] / (NEAR_FACTOR if last['near'] else 1.0)     # against the tolerance it was accepted at

    def move(lnT, s_from, s_to, tol, depth=0):
        pred = system.clip(lnT + (s_to - s_from) * system.tangent(lnT, s_from))
        stats['tangents'] += 1
        out, G = newton_at(s_to, pred, tol)
        if G < tol:
            return out
        if depth >= BRACKET_HALVINGS:
            raise RuntimeError(f'path following failed between s={s_from:.5f} and {s_to:.5f} (|G|={G:.1e})')
        mid = 0.5 * (s_from + s_to)
        return move(move(lnT, s_from, mid, tol, depth + 1), mid, s_to, tol, depth + 1)

    def at(m):
        if m not in solved:
            k = min(solved, key=lambda q: abs(q - m))
            last['near'] = False
            solved[m] = move(solved[k], lnP[k], lnP[m], WALK_TOL)
            near.discard(m)
            if last['near']:
                near.add(m)
        return solved[m]

    def judge(m, lnT, s=None):
        s = lnP[m] if s is None else s
        d, f, r = system.stability(lnT, s)
        sel = region & (f > 0.0)
        h = float(np.max(d[sel])) if sel.any() else -np.inf
        judge.where = int(np.flatnonzero(sel)[np.argmax(d[sel])]) if sel.any() else -1
        at_fault = np.flatnonzero(sel & (d > 0.0))      # the level that turns all of these convective, for _guess_level
        judge.culprit = None if at_fault.size == 0 else int(at_fault[0] if step > 0 else at_fault[-1] + 1)
        nl = m if step > 0 else m - 1              # the layer the boundary enters next
        r_next = float(r[nl + 1]) if 0 <= nl < system.N - 1 else -np.inf
        return h <= 0, h, r_next

    def trial(m):
        try:
            lnT_m = at(m)
            stable, h, r_next = judge(m, lnT_m)
            if m in near and min(abs(h), abs(r_next)) < MARGIN_FACTOR * WALK_TOL * NEAR_FACTOR:
                raise RuntimeError(f'only nearly converged, and the decision is marginal (h {h:+.1e}, r {r_next:+.1e})')
            verdict = 'good' if stable and r_next >= 0 else ('r<0' if stable else 'unstable')
            culprit[m] = judge.culprit
            say(f'    s{slot + 1} at level {m} (P = {np.exp(lnP[m]):.4g} bar): max(nabla - nabla_ad) '
                f'{h:+.2e} (layer {judge.where}), r in the next layer {r_next:+.2e}: {verdict}')
        except RuntimeError as e:
            verdict = 'failed'
            say(f'    s{slot + 1} at level {m}: continuation failed ({e})')
        stats['bracket'].append((slot, m, verdict))
        return verdict

    verdict = trial(k0)
    if verdict == 'r<0':
        return lnP[k0], lnT0, 'level'
    edges = [(k_bad_lim, None)]                  # (level, verdict) of the k_bad_lim ends so far
    if verdict == 'good':
        lo = k0
    else:
        lo = k_good_lim
        edges.append((k0, verdict))
    tried_from, beyond = {}, None
    n_bad = int(verdict != 'good')               # bad levels in a row (_guess_level)
    while True:
        while abs(edges[-1][0] - lo) > 1:
            hi, v_hi = edges[-1]
            m = _guess_level(lo, hi, step, system.stability(solved[lo], lnP[lo])[2] if v_hi is None else None, False,
                             None if v_hi is None else (v_hi, culprit.get(hi), n_bad))
            tried_from[m] = min(solved, key=lambda q: abs(q - m))
            verdict = trial(m)
            if verdict == 'good':
                lo = m
                n_bad = 0
            else:
                edges.append((m, verdict))
                n_bad += 1
        hi, verdict = edges[-1]
        if verdict in ('failed', 'unstable') and lo == k_good_lim and lo not in solved:
            v_lo = trial(lo)
            if v_lo != 'good':
                if v_lo == 'failed':
                    stats['unresolved'][0] = (float(np.exp(lnP[lo])), float(np.exp(lnP[hi])))
                return lnP[lo], solved.get(lo), 'collapsed'
        if verdict != 'failed':
            break
        # placed against a level that never converged: retry it from next door
        say(f'    s{slot + 1}: level {hi} never converged; retrying it from level {lo}')
        m = hi
        if tried_from.get(hi) != lo:
            tried_from[hi] = lo
            verdict = trial(hi)
        if verdict == 'failed' and not last['pinned']:
            system.limit_scale = RETRY_LIMIT
            try:
                verdict = trial(hi)
            finally:
                system.limit_scale = 1.0
        if verdict == 'failed':
            for m in range(hi + step, hi + step * (1 + min(UNKNOWN_SKIP, abs(edges[-2][0] - hi) - 1)), step):
                verdict = trial(m)
                if verdict != 'failed':
                    break
        if verdict == 'failed' and len(edges) > 1 and edges[-2][1] == 'r<0':
            edges.pop()                          # nothing nearer converges, but this level is already known to be an answer
            break
        if verdict == 'good':
            lo = m
            edges.pop()
            continue
        if verdict == 'r<0' or (verdict == 'unstable' and m == hi):
            edges[-1] = (m, verdict)
        elif verdict == 'unstable':
            beyond = m
        break
    hi, verdict = edges[-1]
    if verdict is None:
        return lnP[lo], solved[lo], 'limit'
    if verdict == 'r<0':                         # hi is stable but its next layer has r < 0
        return lnP[hi], solved[hi], 'level'
    b_unstable = verdict == 'unstable'           # False: b only failed to converge
    a, b = lnP[lo], lnP[hi]                      # a radiative layer reaches the adiabat in between
    width = abs(b - a)
    lnT, _ = newton_at(a, solved[lo], G_tol)

    def phi(x, s):
        d, f, r = system.stability(x, s)
        full, part = region & (f >= 1.0), region & (f > 0.0) & (f < 1.0)
        return max(float(np.max(d[full])) if full.any() else -np.inf, float(np.max(-r[1:][part])) if part.any() else -np.inf)

    def inside(s, x, s_x):
        x = move(x, s_x, s, G_tol)
        return x, judge(lo, x, s=s)[0], phi(x, s)
    a, lnT, b_unstable = _root_in_layer(a, lnT, phi(lnT, a), b, width, inside, b_unstable, lambda *q: None)
    if not b_unstable:
        stats['unresolved'][slot] = (float(np.exp(a)), float(np.exp(lnP[hi if beyond is None else beyond])))
    return a, lnT, 'inside a layer'


def _deep_one_zone(system, lnT1, s1, G_tol, newton_max_iter, say, stats):
    """
    Look below step 1's RCB s1 for a single RCB that is consistent: the bracket's bisection assumes
    "good" is monotonic in depth, which a cloud breaks (good above the cloud, unstable inside it, and
    possibly good again deeper), so step 1 can settle above the cloud while a deeper single RCB works.

    The shallowest level k below which no convective layer has r > 0 is found by bisection (that
    max r falls with depth: the convective zone shrinks), each level reached by continuation from
    the nearest one solved. If the radiative zone above k is stable, returns (lnT, k); else None.
    """
    lnP, N = system.lnP, system.N
    k1 = _level_of(lnP, s1)
    solved = {}

    def move(lnT, s_from, s_to, depth=0):
        dx = (s_to - s_from) * system.tangent(lnT, s_from)
        dx *= min(1.0, DEEP_PRED_MAX / max(float(np.max(np.abs(dx))), 1e-300))   # a long jump: trust the tangent less
        pred = system.clip(lnT + dx)
        stats['tangents'] += 1
        try:
            out, info = system.solve(s_to, pred, tol=TRIAL_FACTOR * WALK_TOL, max_iter=newton_max_iter, broyden=True)
            stats['newton_solves'] += 1
            stats['newton_its'] += info['iterations']
            if info['max_abs_G'] < WALK_TOL:
                return out
        except ArithmeticError as e:        # e.g. virga's Kzz at an absurd trial T: a failed step
            say(f'    deep check: trial at s={s_to:.5f} failed ({type(e).__name__}: {e})')
        if depth >= BRACKET_HALVINGS:
            raise RuntimeError(f'path following failed between s={s_from:.5f} and {s_to:.5f}')
        mid = 0.5 * (s_from + s_to)
        return move(move(lnT, s_from, mid, depth + 1), mid, s_to, depth + 1)

    def at(k):
        if k not in solved:
            src = min(solved, key=lambda q: abs(q - k)) if solved else None
            base, s_b = (solved[src], lnP[src]) if src is not None else (lnT1, s1)
            solved[k] = move(base, s_b, lnP[k])
        return solved[k]

    def max_r_below(k):
        _, f, r = system.stability(at(k), lnP[k])
        conv = f <= 0.0
        m = float(np.max(r[1:][conv])) if conv.any() else -np.inf
        say(f'    deep check, level {k} (P = {np.exp(lnP[k]):.4g} bar): max r over the convective layers '
            f'below {m:+.2e}')
        return m

    lo, hi = k1, N - 2
    try:
        # walk down in steps of at most 8 levels, so each continuation stays short
        for k in range(min(k1 + 8, hi), hi, 8):
            if max_r_below(k) <= 0.0:
                hi = k
                break
            lo = k
        else:
            if max_r_below(hi) > 0.0:
                say('    deep check: even the deepest single RCB leaves a convective layer with r > 0')
                return None
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if max_r_below(mid) > 0.0:
                lo = mid
            else:
                hi = mid
    except RuntimeError as e:
        say(f'    deep check abandoned: {e}')
        return None
    h_rad, h_part, _ = _rcb_state(system, solved[hi], lnP[hi])
    stats['bracket'].append((0, hi, 'deep check'))
    if max(h_rad, h_part) > 0.0:
        say(f'    deep check: at level {hi}, the shallowest with no convective r > 0 below, the radiative '
            f'zone is unstable (max(nabla - nabla_ad) {max(h_rad, h_part):+.2e}): no consistent single RCB')
        return None
    return solved[hi], hi


def solve_rcb_two_zones(system, lnT0, s0, G_tol=1e-9, newton_max_iter=30, verbose=False):
    """
    The RCB, then at most one radiative window inside the convective zone below it:

    1. solve_rcb_pressure: s1, with everything below convective;
    2. a convective layer with r > 0 would need negative convective flux (radiation alone carries
       more than the total at the adiabatic gradient): if there is none below s1, one zone. If there
       is, _deep_one_zone looks for a consistent single RCB deeper than s1 (step 1's bisection can
       settle above a cloud); if one exists, the RCB bracket is re-run from it, and the answer is
       one zone if it is consistent;
    3. otherwise open a one-layer window at the layer with the largest r (s2 = ln P[j],
       s3 = ln P[j+1]) and require that layer to be stable;
    4. place s3 (deeper) and s2 (shallower) in turn with _bracket_boundary until neither moves (at
       most TWO_ZONE_ROUNDS rounds); s1 stays where step 1 put it, unless the window makes the
       radiative zone above it unstable: then it is placed again, with the window open. The boundaries are coupled:
       moving s2 up warms the bottom of the window. So each answers only for the radiative layers
       on its own side of the window's middle (s2: below s1) and may move back if they go
       unstable; the radiative zone above s1 is checked in the final consistency report;
    5. the upper zone vanishes if s2 reaches s1 (one zone at s3); if the window closes, step 1's
       answer is returned;
    6. once, with the window in place: move s1 deeper as far as it stays good (opening the window
       can let the upper zone's top layers carry the flux radiatively).

    Returns (lnT, (s1, s2, s3), info); one zone has s2 = s3 = s1 = its RCB. info holds 'nstr' in
    PICASO's layout, 'bracket' (the trials, (slot, level, verdict); slot 0 includes step 1), and the
    answer's consistency over every layer: 'max_r_conv' (max r over fully convective layers; > 0 is
    a layer that would need negative convective flux) and 'max_dnabla_rad' (> 0: unstable).
    """
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    lnP, N = system.lnP, system.N
    stats = dict(newton_solves=0, newton_its=0, tangents=0, bracket=[], rounds=0, unresolved={})
    system.set_window(None)
    lnT, s1, info1 = solve_rcb_pressure(system, lnT0, s0, G_tol=G_tol, newton_max_iter=newton_max_iter,
                                        verbose=verbose)
    for k in ('newton_solves', 'newton_its', 'tangents'):
        stats[k] += info1[k]
    stats['bracket'] += [(0, m, v) for m, v in info1['bracket']]
    stats['step1'] = dict(s1=float(s1), lnT=lnT.copy())
    stats['unresolved'][0] = info1['unresolved']

    def finish(lnT, bounds, note):
        one = bounds[1] >= bounds[2] or bounds[1] <= bounds[0]
        if one:
            bounds = (bounds[2],) * 3 if bounds[1] <= bounds[0] else (bounds[0],) * 3
            system.set_window(None)
        else:
            system.set_window(bounds, moving=0)
        s = bounds[0]
        lnT, inf, n = _solve_or_retry(system, s, lnT, 0.1 * G_tol, newton_max_iter)
        stats['newton_solves'] += n
        d, f, r = system.stability(lnT, s)
        conv, rad = f <= 0.0, f >= 1.0
        max_r = float(np.max(r[1:][conv])) if conv.any() else -np.inf
        max_d = float(np.max(d[rad])) if rad.any() else -np.inf
        nstr = (0, _level_of(lnP, s), N - 2, 0, 0, 0) if one else system.window_nstr(s)
        # a boundary placed against a level that never converged is only reported if the answer is not consistent
        slots = (0, 1, 2) if not one else ((2,) if 'merged' in note or 'vanished' in note else (0,))
        ranges = [stats['unresolved'].get(k) for k in slots]
        ranges = [] if _consistent(d, f, r) else [u for u in ranges if u is not None]
        if ranges:
            note += '; UNRESOLVED: no converged solution in ' + ', '.join(f'{min(u):.4g}-{max(u):.4g} bar' for u in ranges)
        out = dict(stats, unresolved=ranges or None, nstr=tuple(int(k) for k in nstr), note=note, max_abs_G=inf['max_abs_G'],
                   max_r_conv=max_r, max_dnabla_rad=max_d, bounds=tuple(float(b) for b in bounds),
                   two_zones=not one)
        system.set_window(None)
        say(f'  two-zone search: {note}; boundaries {", ".join(f"{np.exp(b):.4g}" for b in bounds)} bar; '
            f'max r over convective layers {max_r:+.2e}, max (nabla - nabla_ad) radiative {max_d:+.2e}')
        return lnT, out['bounds'], out

    _, f, r = system.stability(lnT, s1)
    conv = np.flatnonzero(f <= 0.0)
    if conv.size == 0 or np.max(r[conv + 1]) <= 0.0:
        return finish(lnT, (s1, s1, s1), 'one zone (no convective layer with r > 0)')
    say(f'  step 1 leaves convective layers with r > 0 (up to {np.max(r[conv + 1]):+.2e}): looking for a '
        f'consistent single RCB deeper than {np.exp(s1):.4g} bar')
    deep = _deep_one_zone(system, lnT, s1, G_tol, newton_max_iter, say, stats)
    if deep is not None:
        lnT_d, k_d = deep
        say(f'  deep check: a single RCB at level {k_d} is consistent; re-running the RCB bracket from there')
        lnT_d, s_d, info_d = solve_rcb_pressure(system, lnT_d, lnP[k_d], G_tol=G_tol,
                                                newton_max_iter=newton_max_iter, verbose=verbose)
        for k in ('newton_solves', 'newton_its', 'tangents'):
            stats[k] += info_d[k]
        _, f_d, r_d = system.stability(lnT_d, s_d)
        conv_d = np.flatnonzero(f_d <= 0.0)
        if conv_d.size == 0 or np.max(r_d[conv_d + 1]) <= 0.0:
            stats['unresolved'][0] = info_d['unresolved']
            return finish(lnT_d, (s_d, s_d, s_d), 'one zone (deep RCB, below the cloud)')
        say(f'  the re-run RCB at {np.exp(s_d):.4g} bar leaves r > 0 again: back to step 1\'s answer')
    j = int(conv[np.argmax(r[conv + 1])])
    say(f'  window: layer {j} (P = {np.exp(lnP[j]):.4g} bar) has r = {r[j + 1]:+.2e} under the convective '
        f'zone: opening a radiative layer there')
    system.set_window([s1, lnP[j], lnP[j + 1]], moving=2)
    lnT, inf, n = _solve_or_retry(system, lnP[j + 1], lnT, 0.1 * WALK_TOL, newton_max_iter)
    stats['newton_solves'] += n
    if inf['max_abs_G'] >= WALK_TOL:
        say('  the one-layer window has no converged solution: one zone')
        system.set_window(None)
        stats['unresolved'][0] = (float(np.exp(lnP[j])), float(np.exp(lnP[j + 1])))
        return finish(stats['step1']['lnT'], (s1, s1, s1), 'one zone (the window seed did not converge)')
    layers = np.arange(N - 1)

    def unstable_above(lnT):
        """max(nabla - grad_ad) over the radiative zone above s1, with the window in place."""
        d, f, _ = system.stability(lnT, system.window[system.moving])
        sel = (f > 0.0) & (layers < _level_of(lnP, system.window[1]))
        return float(np.max(d[sel])) if sel.any() else -np.inf

    def raise_s1(lnT):
        """The window can tip the radiative zone above s1 over the adiabat: place s1 again (usually shallower)."""
        k1, k2 = _level_of(lnP, system.window[0]), _level_of(lnP, system.window[1])
        say(f'  with the window open, the radiative zone above s1 is unstable ({unstable_above(lnT):+.2e}): placing s1 again')
        keep = system.window[0]
        for span in (2, 4, 8, 16):
            k_lim = max(k1 - span, 1)
            try:
                system.moving = 0
                lnT_k, inf_k, n = _solve_or_retry(system, lnP[k1], lnT, 0.1 * WALK_TOL, newton_max_iter)
                stats['newton_solves'] += n
                if inf_k['max_abs_G'] >= WALK_TOL:
                    break
                s, lnT_s, how = _bracket_boundary(system, 0, k1, lnT_k, k_lim, k2, layers < k2, G_tol, newton_max_iter, say, stats)
            except (RuntimeError, ArithmeticError) as e:
                say(f'    {e}')
                break
            if how != 'collapsed':
                say(f'  s1 re-placed under the window: {np.exp(keep):.4g} -> {np.exp(s):.4g} bar')
                system.window[0] = float(s)
                return lnT_s, True
            if k_lim == 1:
                break
        system.window[0] = keep
        say('    no stable place for s1 found above it')
        return lnT, False

    d, f, _ = system.stability(lnT, lnP[j + 1])
    in_window = (f > 0.0) & (layers >= j)
    if np.max(d[in_window]) > 0:
        say(f'  the one-layer window is not stable (max(nabla - nabla_ad) {np.max(d[in_window]):+.2e}): one zone')
        system.set_window(None)
        stats['unresolved'][0] = (float(np.exp(lnP[j])), float(np.exp(lnP[j + 1])))
        return finish(stats['step1']['lnT'], (s1, s1, s1), 'one zone (the window seed is unstable)')

    note = 'two zones'
    follow = True                                # until s1 has nowhere stable to go
    for rnd in range(TWO_ZONE_ROUNDS):
        stats['rounds'] = rnd + 1
        if follow and unstable_above(lnT) > 0:
            lnT, follow = raise_s1(lnT)
        before = list(system.window)
        s1, s2, s3 = system.window
        k1, k2, k3 = _level_of(lnP, s1), _level_of(lnP, s2), _level_of(lnP, s3)
        mid = (k2 + k3) // 2
        say(f'  round {rnd + 1}: window {np.exp(s2):.4g}-{np.exp(s3):.4g} bar (levels {k2}-{k3})')
        # bottom of the window: s3; answers for the lower half of the window
        system.moving = 2
        s3, lnT, how3 = _bracket_boundary(system, 2, k3, _solve_or_retry(system, s3, lnT, 0.1 * WALK_TOL,
                                          newton_max_iter)[0],
                                          k2 + 1, N - 1, layers >= mid, G_tol, newton_max_iter, say, stats)
        system.window[2] = s3
        if how3 == 'collapsed' or s3 <= system.window[1] + 1e-12:
            note = 'one zone (the window closed)'
            system.window[1] = system.window[2] = system.window[0]
            break
        k3 = _level_of(lnP, s3)
        mid = (k2 + k3) // 2
        # top of the window: s2; answers for the upper half of the window
        k_top = int(np.searchsorted(lnP, system.window[0] - 1e-12))      # first level at or below s1
        system.moving = 1
        s2, lnT, how2 = _bracket_boundary(system, 1, k2, lnT, k3 - 1, k_top - 1, (layers < mid) & (layers >= k1),
                                          G_tol, newton_max_iter, say, stats)
        system.window[1] = s2
        if how2 == 'collapsed':
            note = 'one zone (the window closed)'
            system.window[1] = system.window[2] = system.window[0]
            break
        if s2 <= system.window[0] + 1e-12:
            note = 'one zone (the window merged with the radiative zone above)'
            break
        note = f'two zones (s2 {how2}, s3 {how3})'
        # settled when no boundary changes layer (a boundary refined inside the same layer, or moved
        # back onto that layer's top level, is the same decision; marginal layers near a cloud
        # jump otherwise flip it back and forth)
        # s3 was placed for the s1 and s2 this round began with, and s2 for that s3: if s1 and s2 are still there, s3 stands too
        if (all(_level_of(lnP, a) == _level_of(lnP, b) for a, b in zip(before[:2], system.window[:2]))
                and not (follow and unstable_above(lnT) > 0)):
            break
    else:
        note += f'; no fixed point after {TWO_ZONE_ROUNDS} rounds'
    if note.startswith('one zone (the window closed)'):
        system.set_window(None)                  # no window: step 1's answer stands
        return finish(stats['step1']['lnT'], (stats['step1']['s1'],) * 3, note)
    if note.startswith('two zones'):
        # once, with the window in place: the upper zone's top layers may now carry the flux
        # radiatively (r >= 0 below s1), so move s1 deeper as far as it stays good
        s1, s2 = system.window[0], system.window[1]
        k1, k2 = _level_of(lnP, s1), _level_of(lnP, s2)
        if s1 == lnP[k1] and k1 + 1 < k2:
            system.moving = 0
            s1_new, lnT_new, how1 = _bracket_boundary(system, 0, k1, lnT, k1, k2, layers < k2,
                                                      G_tol, newton_max_iter, say, stats)
            if s1_new != s1:
                say(f'  s1 moved deeper under the window: {np.exp(s1):.4g} -> {np.exp(s1_new):.4g} bar')
                system.window[0], lnT = s1_new, lnT_new
                note += f', s1 {how1}'
                if s1_new >= system.window[1] - 1e-12:
                    note = 'one zone (the upper zone vanished)'
                    return finish(lnT, (system.window[2],) * 3, note)
    return finish(lnT, tuple(system.window), note)
