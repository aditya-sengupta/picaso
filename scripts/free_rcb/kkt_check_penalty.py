# %%
# KKT check for RCNLP with the squared-residual penalty objective
#     f = sum_i w_i c_i^2 + lam * sum_k (1 - c_{l(k)})^2 r_k^2
# (FluxPenaltyObjective), no full solves.
#
# Reference points are exact radiative roots at a fixed RCB (newton_radiative_root: r = 0 on
# rows 0..n1, convective layers built down the adiabat exactly as climate.profile does):
#   - n1 = PICASO's nstr[1]                  -> should be optimal
#   - n1 = nstr[1] +- 2, +- 4                -> other members of the solution family; should not be
#   - PICASO's raw converged T (|r| < 5e-3, not a root)
#   - random smooth perturbations of the target root
# Each point gets the indicators that are optimal for its T (c-subproblem solved with SLSQP:
# with T fixed the problem is a separable quadratic in c with bounds and monotonicity).
#
# Same problem settings as kkt_check.py (bilinear adiabat at the upper level, no slack).
#
# usage: python kkt_check_penalty.py [tint,grav ...]   (default: 1000,1000 2000,100)
import os
import sys
import warnings
warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
from kkt_check import kkt, smooth_perturbation, rcb_of, PROBLEM
from nlp_fixed_point import load_restart, build
from picaso.rcb_nlp import RCNLP, FluxPenaltyObjective, newton_radiative_root

LAMBDAS = [float(v) for v in os.getenv('PENALTY_LAMBDAS', '0,1e2,1e3,1e4,1e5').split(',')]
SHIFTS = (-4, -2, 2, 4)
ROOT_CACHE = os.getenv('ROOT_CACHE', '/private/tmp/claude-501/s/923348091453/scratchpad/roots')


def c_bounds_given_T(nlp, T):
    """Per-layer bounds on c implied by the constraints with T fixed (flux band, adiabatic, pins)."""
    N = nlp.N
    lnT = np.log(T)
    r = nlp.fr(T)
    nabla = nlp._nabla(lnT)[0]
    g = nlp._grad_ad(lnT)[0]
    L, U = np.zeros(N - 1), np.ones(N - 1)
    big = np.abs(r) > nlp.flux_tol
    np.maximum.at(L, nlp.layer_of_row[big], 1 - nlp.flux_tol / np.abs(r[big]))
    if nlp.slack_scales_with_c:
        L = np.maximum(L, (nabla - g) / nlp.schwarzschild_slack)
    e = g - nabla
    U = np.where(e > 0, np.minimum(U, nlp.adiabat_tol / np.where(e > 0, e, 1)), U)
    if nlp.pin_top_radiative:
        U[0] = 0.0
    if nlp.pin_bottom_convective:
        L[-1] = 1.0
    return L, U, r


def optimal_c_penalty(nlp, T, lam):
    """argmin_c sum w c^2 + lam sum_l a_l (1-c_l)^2, a_l = sum_{k: l(k)=l} r_k^2, s.t. L<=c<=U, c monotone."""
    L, U, r = c_bounds_given_T(nlp, T)
    feasible = np.all(L <= U + 1e-12)
    a = np.zeros(nlp.N - 1)
    np.add.at(a, nlp.layer_of_row, r**2)
    w = nlp.w
    c_unc = lam * a / (w + lam * a)
    x0 = np.clip(np.maximum.accumulate(np.clip(c_unc, L, U)), L, np.maximum(U, L))
    if not nlp.allow_detached:
        cons = [dict(type='ineq', fun=lambda c: np.diff(c),
                     jac=lambda c: np.eye(len(c), k=1)[:-1] - np.eye(len(c))[:-1])]
    else:
        cons = []
    f = lambda c: np.sum(w * c**2) + lam * np.sum(a * (1 - c)**2)
    jac = lambda c: 2 * w * c - 2 * lam * a * (1 - c)
    res = minimize(f, x0, jac=jac, bounds=list(zip(L, np.maximum(U, L))), constraints=cons,
                   method='SLSQP', options=dict(ftol=1e-15, maxiter=500))
    return np.clip(res.x, 0, 1), feasible


def get_root(fr, adiabat, T0, n1, tag):
    os.makedirs(ROOT_CACHE, exist_ok=True)
    path = os.path.join(ROOT_CACHE, f"{tag}_n{n1}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d['T'], float(d['max_abs_r'])
    T, info = newton_radiative_root(fr, adiabat, T0, n1)
    np.savez(path, T=T, max_abs_r=info['max_abs_r'])
    return T, info['max_abs_r']


def main(cases):
    rng = np.random.default_rng(7)
    for tint, grav in cases:
        P, Tp, cvz, _ = load_restart(tint, grav)
        target = int(cvz[1])
        fr = build(tint, grav, P, Tp, target)
        base = RCNLP(fr, verbose=False, **PROBLEM)
        print(f"\n=== tint={tint} grav={grav}: PICASO nstr[1] = {target}")

        # reference points (T only), independent of lambda
        points = []
        T_root, rr = get_root(fr, base.adiabat, Tp, target, f"t{tint}g{grav}")
        points.append((f"root at target n1={target}", T_root, rr))
        for dk in SHIFTS:
            Tk, rk = get_root(fr, base.adiabat, Tp, target + dk, f"t{tint}g{grav}")
            points.append((f"root at n1={target + dk} ({dk:+d})", Tk, rk))
        points.append(("PICASO raw T (not a root)", Tp, np.max(np.abs(fr(Tp)[:target + 1]))))
        for amp in (1e-3, 1e-2):
            points.append((f"target root * exp(smooth, amp {amp:g})", T_root * np.exp(smooth_perturbation(P, amp, rng)), np.nan))
        for label, T, rmax in points:
            nabla = np.diff(np.log(T)) / np.diff(np.log(P))
            g = base._grad_ad(np.log(T))[0]
            print(f"  {label:40s} max|r| on its radiative rows={rmax:.1e}  max(nabla-gad)={np.max(nabla - g):+.1e}")

        # flux Jacobian cache shared across lambdas
        jcache = {}
        for lam in LAMBDAS:
            obj = FluxPenaltyObjective(lam) if lam > 0 else 'weighted_sq'
            nlp = RCNLP(fr, objective=obj, verbose=False, **PROBLEM)
            orig = nlp._flux_jacobian_lnT
            def cached(lnT, _orig=orig):
                key = lnT.tobytes()
                if key not in jcache:
                    jcache[key] = _orig(lnT)
                return jcache[key]
            nlp._flux_jacobian_lnT = cached
            print(f"  -- lambda = {lam:g}")
            for label, T, _ in points:
                c, feas = optimal_c_penalty(nlp, T, lam)
                x = np.concatenate([np.log(T), c])
                k = kkt(nlp, x)
                ok = k['viol'] < 1e-6 and k['stat_rel'] < 1e-2
                cs = ' '.join(f"{c[i]:.2f}" for i in range(target - 2, min(target + 4, nlp.N - 1)))
                print(f"     {label:40s} rcb={rcb_of(c):3d} obj={k['objective']:.5f} viol={k['viol']:.1e}"
                      f"{'(' + k['viol_block'] + ')' if k['viol_block'] else '':8s} stat={k['stat_rel']:.1e} "
                      f"[T {k['stat_rel_T']:.1e}, c {k['stat_rel_c']:.1e}] -> {'KKT' if ok else 'not optimal'}"
                      f"   c[{target - 2}:{target + 4}]={cs}")


if __name__ == "__main__":
    cases = [tuple(map(int, a.split(','))) for a in sys.argv[1:]] or [(1000, 1000), (2000, 100)]
    main(cases)
