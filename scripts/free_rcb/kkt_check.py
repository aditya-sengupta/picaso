# %%
# First-order optimality (KKT) check for RCNLP at chosen points, without solving.
#
# For a point x we report
#   - max constraint / bound violation (an infeasible point can't be optimal)
#   - stationarity: min over multipliers mu >= 0 on the active constraints of
#       || grad f(x) + sum_j mu_j * s_j * grad g_j(x) ||_inf / || grad f(x) ||_inf
#     where s_j = +1 for constraints active at their upper bound, -1 at their lower bound
#     (bounds on variables are handled the same way; pinned variables get a free multiplier).
# A point is a KKT point if it's feasible and the stationarity residual is ~0 (up to the
# ~0.35% error of the forward-difference flux Jacobian).
#
# Problem settings: frozen opacities at the PICASO-converged profile, continuous indicators,
# flux band +-5e-3, and grad_ad exactly as PICASO builds convective layers: did_grad_cp's
# bilinear table at (upper-level T, mid P) (AdiabatBilinear, adiabat_at='top'), so no
# Schwarzschild slack is needed (nabla - grad_ad <= 0).
# Set KKT_ADIABAT=spline for the earlier setting (bicubic spline at layer means, slack 3e-3*c).
#
# usage: python kkt_check.py [tint,grav ...]   (default: 1000,1000 2000,100)
import os
import sys
import json
import warnings
warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import nnls
from nlp_fixed_point import load_restart, build, adiabat, AdiabatBundle
from picaso.rcb_nlp import RCNLP, AdiabatBilinear

if os.getenv('KKT_ADIABAT', 'bilinear') == 'spline':
    PROBLEM = dict(adiabat=adiabat, schwarzschild_slack=3e-3, slack_scales_with_c=True, adiabat_at='mean')
else:
    PROBLEM = dict(adiabat=AdiabatBilinear.from_bundle(AdiabatBundle), schwarzschild_slack=0.0,
                   slack_scales_with_c=False, adiabat_at='top')

RECOVERY_DIR = os.getenv('RECOVERY_DIR', '/private/tmp/claude-501/s/923348091453/scratchpad/recovery')
ACT_TOL = float(os.getenv("KKT_ACT_TOL", 1e-4))  # validated: IPOPT optima pass at 1e-4, fail at 1e-6


def optimal_c_given_T(nlp, T):
    """
    With T fixed every constraint is linear in c, and each gives a per-layer lower or upper
    bound; the objective sum w c^2 is then minimized by the smallest monotone sequence above
    the lower bounds (running max). Returns (c, feasible, worst bound gap).
    """
    N = nlp.N
    lnT = np.log(T)
    r = nlp.fr(T)
    nabla = nlp._nabla(lnT)[0]
    g = nlp._grad_ad(lnT)[0]
    L = np.zeros(N - 1)
    U = np.ones(N - 1)
    big = np.abs(r) > nlp.flux_tol
    np.maximum.at(L, nlp.layer_of_row[big], 1 - nlp.flux_tol / np.abs(r[big]))
    if nlp.slack_scales_with_c:
        L = np.maximum(L, (nabla - g) / nlp.schwarzschild_slack)   # nabla - g <= s c
    e = g - nabla
    U = np.where(e > 0, np.minimum(U, nlp.adiabat_tol / np.where(e > 0, e, 1)), U)  # c (g - nabla) <= eps_A
    if nlp.pin_top_radiative:
        U[0] = 0.0
    if nlp.pin_bottom_convective:
        L[-1] = 1.0
    c = np.maximum.accumulate(np.clip(L, 0, None))
    gap = np.max(c - U)
    return np.minimum(c, 1.0), gap <= 1e-12 and c.max() <= 1.0, gap


def kkt(nlp, x, act_tol=ACT_TOL):
    N = nlp.N
    gradf = nlp.gradient(x)
    gx = nlp.constraints(x)
    cl, cu = nlp.constraint_bounds()
    lb, ub = nlp.variable_bounds()
    viol_c = np.maximum(gx - cu, 0) + np.maximum(cl - gx, 0)
    viol_x = np.maximum(x - ub, 0) + np.maximum(lb - x, 0)

    J = nlp._dense_jacobian(x)
    cols, names = [], []
    up = (cu < 1e19) & (gx >= cu - act_tol)
    lo = (cl > -1e19) & (gx <= cl + act_tol)
    block_of = np.empty(nlp.m, dtype=object)
    for name, sl in nlp.slices.items():
        block_of[sl] = name
    for j in np.nonzero(up)[0]:
        cols.append(J[j]); names.append((block_of[j], j - nlp.slices[block_of[j]].start, 'upper'))
    for j in np.nonzero(lo)[0]:
        cols.append(-J[j]); names.append((block_of[j], j - nlp.slices[block_of[j]].start, 'lower'))
    for k in range(nlp.n):
        e = np.zeros(nlp.n); e[k] = 1.0
        pinned = ub[k] - lb[k] < 1e-12
        if pinned or x[k] >= ub[k] - act_tol:
            cols.append(e); names.append(('bound', k, 'upper'))
        if pinned or x[k] <= lb[k] + act_tol:
            cols.append(-e); names.append(('bound', k, 'lower'))
    A = np.array(cols).T if cols else np.zeros((nlp.n, 0))
    mu, _ = nnls(A, -gradf, maxiter=50 * max(A.shape[1], 1))
    res = gradf + A @ mu
    scale = np.max(np.abs(gradf))
    active = {}
    for (b, _, side), m in zip(names, mu):
        if b != 'bound':
            key = f"{b}-{side}"
            active[key] = active.get(key, 0) + 1
    return dict(viol=float(max(viol_c.max(), viol_x.max())),
                viol_block=max(nlp.slices, key=lambda n: viol_c[nlp.slices[n]].max()) if viol_c.max() > 0 else None,
                stat_rel=float(np.max(np.abs(res)) / scale),
                stat_rel_T=float(np.max(np.abs(res[:N])) / scale),
                stat_rel_c=float(np.max(np.abs(res[N:])) / scale),
                objective=float(nlp.objective(x)),
                active=active)


def smooth_perturbation(P, amp, rng, nmodes=4):
    u = (np.log(P) - np.log(P[0])) / (np.log(P[-1]) - np.log(P[0]))
    d = sum(rng.normal() * np.sin(np.pi * (m + 1) * u + rng.uniform(0, 2 * np.pi)) for m in range(nmodes))
    return amp * d / np.max(np.abs(d))


def rcb_of(c):
    conv = np.nonzero(c > 0.5)[0]
    return int(conv[0]) if len(conv) else len(c)


def report(label, nlp, T, c, extra=""):
    x = np.concatenate([np.log(T), c])
    k = kkt(nlp, x)
    ok = k['viol'] < 1e-6 and k['stat_rel'] < 1e-2
    print(f"  {label:44s} rcb={rcb_of(c):3d} obj={k['objective']:.4f} viol={k['viol']:.1e}"
          f"{'(' + k['viol_block'] + ')' if k['viol_block'] else '':9s} stat={k['stat_rel']:.1e} "
          f"[T {k['stat_rel_T']:.1e}, c {k['stat_rel_c']:.1e}]  -> {'KKT' if ok else 'not optimal'} {extra}")
    return k


def main(cases):
    rng = np.random.default_rng(42)
    for tint, grav in cases:
        P, Tp, cvz, _ = load_restart(tint, grav)
        target = int(cvz[1])
        fr = build(tint, grav, P, Tp, target)
        nlp = RCNLP(fr, verbose=False, **PROBLEM)
        print(f"\n=== tint={tint} grav={grav}: PICASO nstr[1] = {target}")

        cstar, feas, gap = optimal_c_given_T(nlp, Tp)
        print(f"  c*(T_picaso) feasible={feas}; c* around target: "
              f"{ {i: round(float(cstar[i]), 4) for i in range(target - 3, min(target + 7, nlp.N - 1))} }")
        print("  desired points:")
        report("T_picaso, c*(T_picaso)", nlp, Tp, cstar)
        step = (np.arange(nlp.N - 1) >= target).astype(float)
        report("T_picaso, c = 0/1 step at target (literal)", nlp, Tp, step)

        print("  other points:")
        for dk in (-3, +3):
            st = (np.arange(nlp.N - 1) >= target + dk).astype(float)
            report(f"T_picaso, c = 0/1 step at target{dk:+d}", nlp, Tp, st)
        for f in sorted(os.listdir(RECOVERY_DIR)) if os.path.isdir(RECOVERY_DIR) else []:
            if not f.endswith('.json'):
                continue
            d = json.load(open(os.path.join(RECOVERY_DIR, f)))
            if (d['tint'], d['grav']) != (tint, grav) or d.get('binary_tol') is not None:
                continue
            T = np.array(d['temperature'])
            report(f"earlier NLP end ({f[:-5]}), own c", nlp, T, np.array(d['c']))
            c2, feas2, _ = optimal_c_given_T(nlp, T)
            report(f"earlier NLP end ({f[:-5]}), c*(T)", nlp, T, c2, "" if feas2 else "(c* infeasible)")
        for amp in (3e-3, 1e-2, 3e-2):
            for _ in range(2):
                T = Tp * np.exp(smooth_perturbation(P, amp, rng))
                c2, feas2, _ = optimal_c_given_T(nlp, T)
                report(f"random smooth dlnT, amp {amp:g}, c*(T)", nlp, T, c2, "" if feas2 else "(c* infeasible)")


if __name__ == "__main__":
    cases = [tuple(map(int, a.split(','))) for a in sys.argv[1:]] or [(1000, 1000), (2000, 100)]
    main(cases)
