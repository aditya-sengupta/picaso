"""
Continuous RCB pressure: test RCBPressureSystem / RCBPressureNLP (picaso/rcb_nlp.py).

For each reference model (PICASO's converged cloudless runs in data/unified_restart):
  1. derivative check of G(ln T; s) against finite differences;
  2. the solutions at s = ln P[n1] (the fixed-RCB roots, RCB at level n1) are exact roots of the
     radiative rows above n1, with the layers below on PICASO's adiabat;
  3. trace the solution curve T(s) through the RCB with Newton plus a tangent predictor, and
     record stability (nabla - grad_ad) of the fully radiative layers and of the layer holding
     the RCB;
  4. the largest stable s, by bisection on the curve;
  5. IPOPT on  max s  s.t.  G = 0, f (nabla - grad_ad) <= 0  from shallow and deep starts.

usage: python rcb_pressure.py [--models 1000,1000 2000,100] [--no-ipopt]
"""
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings('ignore')
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference_models import load_restart, build, adiabat  # noqa: E402
from picaso.rcb_nlp import RCBPressureSystem, RCBPressureNLP, radiative_fraction  # noqa: E402

_roots = {}


def root(sysm, T0, n1):
    """Fixed-RCB root at level n1: the solution of G(.; ln P[n1]) = 0, Newton from T0."""
    if n1 not in _roots:
        lnT, info = sysm.solve(sysm.lnP[n1], np.log(T0))
        assert info['max_abs_G'] < 1e-9, (n1, info)
        _roots[n1] = np.exp(lnT)
    return _roots[n1]


def layer_of(sysm, s):
    """(index of the layer holding the RCB, its radiative fraction); at a level, the layer below."""
    i = int(np.searchsorted(sysm.lnP, s, side='right') - 1)
    i = min(max(i, 0), sysm.N - 2)
    return i, float(radiative_fraction(s, sysm.lnP)[0][i])


def summary(sysm, lnT, s):
    """Stability of fully radiative layers, of the RCB layer, and r there."""
    d, f, r = sysm.stability(lnT, s)
    i, fi = layer_of(sysm, s)
    rad = f >= 1.0
    h_rad = float(np.max(d[rad])) if rad.any() else -np.inf
    h_part = float(d[i]) if 0.0 < fi < 1.0 else 0.0
    return h_rad, h_part, float(r[i + 1]), i, fi


def derivative_check(sysm, lnT, s):
    G, J, Gs = sysm.jacobian(lnT, s)
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(3):
        v = rng.standard_normal(sysm.N) * 1e-3
        h = 1e-4
        fd = (sysm.residual(lnT + h * v, s) - sysm.residual(lnT - h * v, s)) / (2 * h)
        errs.append(np.max(np.abs(fd - J @ v)) / np.max(np.abs(J @ v)))
    h = 1e-6
    fds = (sysm.residual(lnT, s + h) - sysm.residual(lnT, s - h)) / (2 * h)
    es = np.max(np.abs(fds - Gs)) / max(np.max(np.abs(Gs)), 1e-30)
    print(f'  derivative check at fractional s: dG/dlnT directional rel err {max(errs):.1e}, '
          f'dG/ds rel err {es:.1e}')


def trace(sysm, lnT, a, b, m=8):
    """Follow T(s) from level a to level b, m points per layer. Returns rows and lnT at b."""
    rows = []
    s_grid = np.concatenate([np.linspace(sysm.lnP[k], sysm.lnP[k + 1], m, endpoint=False)
                             for k in range(a, b)] + [[sysm.lnP[b]]])
    s_prev = s_grid[0]
    lnT, info = sysm.solve(s_prev, lnT)
    for s in s_grid:
        if s != s_prev:
            lnT_pred = lnT + (s - s_prev) * sysm.tangent(lnT, s_prev)
            lnT, info = sysm.solve(s, lnT_pred)
        h_rad, h_part, r_part, i, fi = summary(sysm, lnT, s)
        rows.append(dict(s=s, lnT=lnT.copy(), h_rad=h_rad, h_part=h_part, r_part=r_part, layer=i,
                         f=fi, its=info['iterations'], G=info['max_abs_G']))
        s_prev = s
    return rows


def feasible(row, tol=1e-9):
    return row['h_rad'] <= tol and row['h_part'] <= tol


def bisect_sup(sysm, lo_row, hi_row, iters=30):
    """Largest stable s between a feasible and an infeasible point of the curve."""
    lo, hi, lnT = lo_row['s'], hi_row['s'], lo_row['lnT']
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lnT_mid, _ = sysm.solve(mid, lnT)
        h_rad, h_part, *_ = summary(sysm, lnT_mid, mid)
        if h_rad <= 1e-9 and h_part <= 1e-9:
            lo, lnT = mid, lnT_mid
        else:
            hi = mid
    return lo, lnT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['1000,1000', '2000,100'])
    ap.add_argument('--no-ipopt', action='store_true')
    args = ap.parse_args()

    for m in args.models:
        tint, grav = (int(v) for v in m.split(','))
        P, Tp, cvz, _ = load_restart(tint, grav)
        n_star = int(cvz[1])
        fr = build(tint, grav, P, Tp, n_star)
        sysm = RCBPressureSystem(fr, adiabat, at='top')
        print(f'\n=== {tint} K, g={grav} m/s^2: PICASO RCB at level {n_star} (P = {P[n_star]:.3g} bar)')

        _roots.clear()
        # 1. derivatives at a fractional RCB inside layer n_star
        T_star = root(sysm, Tp, n_star)
        derivative_check(sysm, np.log(T_star), 0.5 * (sysm.lnP[n_star] + sysm.lnP[n_star + 1]))

        # 2. fixed-RCB roots: exact flux balance above n1, PICASO's adiabat below
        for n1 in (n_star - 4, n_star - 2, n_star, n_star + 2, n_star + 4):
            Tr = root(sysm, Tp, n1)
            r = fr(Tr)
            T_ad = Tr.copy()
            for j in range(n1, sysm.N - 1):   # rebuild below n1 as climate.profile does
                T_ad[j + 1] = T_ad[j] * (sysm.P[j + 1] / sysm.P[j]) ** float(
                    adiabat(T_ad[j], np.sqrt(sysm.P[j] * sysm.P[j + 1])))
            print(f'  root n1={n1}: max|r| radiative rows = {np.max(np.abs(r[:n1 + 1])):.1e}, '
                  f'convective layers vs PICASO adiabat rebuild = {np.max(np.abs(T_ad / Tr - 1)):.1e}, '
                  f'{abs(Tr / Tp - 1).max():.1e} from PICASO T')

        # 3. trace the curve
        a, b = n_star - 6, n_star + 3
        t0 = time.time()
        rows = trace(sysm, np.log(root(sysm, Tp, n_star - 4)), a, b)
        print(f'  traced {len(rows)} points from level {a} to {b} in {time.time() - t0:.0f} s; '
              f'max Newton its {max(r["its"] for r in rows)}, max|G| {max(r["G"] for r in rows):.1e}')
        print(f'  {"P_b [bar]":>10} {"layer":>5} {"f":>5} {"max stab rad":>13} {"stab RCB layer":>15} '
              f'{"r RCB layer":>12}  feasible')
        for r in rows:
            if abs(r['f'] - round(r['f'] * 4) / 4) < 1e-9:   # print f = 0, .25, .5, .75 only
                print(f'  {np.exp(r["s"]):>10.4g} {r["layer"]:>5d} {r["f"]:>5.2f} {r["h_rad"]:>+13.4f} '
                      f'{r["h_part"]:>+15.4f} {r["r_part"]:>+12.4f}  {"yes" if feasible(r) else "NO"}')
        # endpoint consistency along the traced curve
        for n1 in (n_star - 2, n_star, n_star + 2):
            r_ = next(r for r in rows if abs(r['s'] - sysm.lnP[n1]) < 1e-12)
            Tr = root(sysm, Tp, n1)
            print(f'  curve at s = ln P[{n1}] vs fixed-RCB root: max |dT/T| = '
                  f'{np.max(np.abs(np.exp(r_["lnT"]) / Tr - 1)):.1e}')

        # 4. largest stable s
        k = max(i for i, r in enumerate(rows) if feasible(r))
        if k + 1 < len(rows):
            s_sup, lnT_sup = bisect_sup(sysm, rows[k], rows[k + 1])
            i, fi = layer_of(sysm, s_sup)
            print(f'  largest stable RCB on the curve: P_b = {np.exp(s_sup):.5g} bar, layer {i}, f = {fi:.4f} '
                  f'(PICASO: level {n_star}, P = {P[n_star]:.5g} bar)')
        else:
            print('  every traced point is stable; extend the trace')
        infeas = [r for r in rows if not feasible(r)]
        print(f'  infeasible points: {len(infeas)}/{len(rows)}; first at P_b = '
              f'{np.exp(infeas[0]["s"]):.4g} bar' if infeas else '')

        if args.no_ipopt:
            continue
        # 5. IPOPT
        s_lo, s_hi = sysm.lnP[n_star - 15], sysm.lnP[sysm.N - 2]
        nlp_starts = [('shallow root n1-4', root(sysm, Tp, n_star - 4), sysm.lnP[n_star - 4]),
                      ('deep root n1+4 (unstable)', root(sysm, Tp, n_star + 4), sysm.lnP[n_star + 4]),
                      ('PICASO T, s at n1-10', Tp, sysm.lnP[n_star - 10])]
        for name, T0, s0 in nlp_starts:
            nlp = RCBPressureNLP(sysm, (s_lo, s_hi))
            nf0, nj0, t0 = sysm.n_flux, sysm.n_jac, time.time()
            x, info = nlp.solve(np.log(T0), s0)
            s = float(x[-1])
            i, fi = layer_of(sysm, s)
            h_rad, h_part, r_part, *_ = summary(sysm, x[:-1], s)
            print(f'  IPOPT from {name:<26}: status {info["status"]} ({info["status_msg"][:40].decode() if isinstance(info["status_msg"], bytes) else str(info["status_msg"])[:40]}), '
                  f'{len(nlp.history)} its, {time.time() - t0:.0f} s, {sysm.n_jac - nj0} Jacobians; '
                  f'P_b = {np.exp(s):.5g} bar (layer {i}, f = {fi:.3f}); max|G| = '
                  f'{np.max(np.abs(info["g"][:sysm.N])):.1e}, stab rad {h_rad:+.1e}, RCB layer {h_part:+.1e}')


if __name__ == '__main__':
    main()
