"""
Limited Newton with Jacobians consistent with the limiting function L, for compare_limiters' functions.
With x = ln T, v(x) = exp(L(x, ln v_old)) and w(x) = exp(x) - v(x), three modes:

  spice      residual r(v) + J_v w,   Jacobian J_v diag(e^x)          the solver's own scheme: v held
                                                                      fixed when differentiating
  direct     residual r(v(x)),        Jacobian J_v diag(v) L'         no correction term
  corrected  residual r(v) + J_v w,   Jacobian J_v diag(e^x) + H[w] diag(v) L'

L' = d ln v / dx is diagonal except for `scale`; it is 0 on frozen levels and at the T bounds. In
`corrected`, differentiating J_v diag(v) L' + J_v (diag(e^x) - diag(v) L') cancels L' to first order, and
what is left is dJ_v/dx applied to w. By the symmetry of second derivatives that matrix is the
derivative of J_v along w, H[w] = d J_v(v + e w)/de, so it costs one more Jacobian (forward difference,
largest change H_STEP in ln T). The per-level limits (which depend on x only through a sign) are
held fixed, and L' is one-sided at kinks. A singular Jacobian (e.g. direct with clip, where L' = 0) takes
the minimum-norm step.

install(mode, name, t_limit) swaps RCBPressureSystem.solve_limited at run time for the solver's own source
with those lines replaced, so all freezing and stopping rules are the same in every mode. picaso/ is not modified.

    python consistent_limiters.py          # check L' and both Jacobians against finite differences
"""
import inspect
import os
import sys
import textwrap

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_limiters as cl               # noqa: E402

MODES = ('spice', 'direct', 'corrected')
H_STEP = 1e-3
stats = dict(singular=0, extra_jac=0)


# d(limited move)/d(requested move) at u = |d|/delta > 1
_SLOPES = dict(pnjlim=lambda u: 1 / u, clip=np.zeros_like, sqrt=lambda u: 1 / np.sqrt(u),
               tanh=lambda u: 1 - np.tanh(u - 1) ** 2, pade=lambda u: 1 / u ** 2, none=np.ones_like)


def slope(name, x, lnv_old, delta):
    """dL/dx as a matrix."""
    import picaso.rcb_nlp as rn
    if name.startswith('cond'):
        import condensation_limiter as cn
        return np.diag(cn.slope(cn.VARIANTS[name])(x, lnv_old, delta))
    d = x - lnv_old
    if name == 'scale':
        a = np.abs(d)
        live = np.flatnonzero(delta > rn.LIMIT_FLOOR)
        k = live[np.argmax(a[live])] if len(live) else 0
        D = np.eye(len(d))
        moved = d
        if len(live) and a[k] > rn.T_LIMIT:
            c = rn.T_LIMIT / a[k]
            D = c * D
            D[:, k] -= c * d / d[k]
            moved = c * d
        D[np.abs(moved) > delta] = 0.0
        return D
    if name in ('cool', 'heat'):
        delta = np.where(np.sign(d) == (-1 if name == 'cool' else 1), delta, 4.0 * delta)
        name = 'pnjlim'
    a = np.abs(d)
    u = np.maximum(a, delta) / delta
    return np.diag(np.where(a > delta, _SLOPES[name](u), 1.0))


def _solve(J, b):
    try:
        y = np.linalg.solve(J, b)
        if np.all(np.isfinite(y)):
            return y
    except np.linalg.LinAlgError:
        pass
    stats['singular'] += 1
    return np.linalg.lstsq(J, b, rcond=1e-13)[0]


def second_order(system, vT, Jv, w):
    """H[w], the derivative of J_v along w."""
    eps = H_STEP / np.max(np.abs(w / vT))
    clouds = system.fr.clouds
    keep = clouds.anchor, clouds.tangent
    v2 = vT + eps * w
    system.fr(v2, exact=True)
    J2 = system.fr.jacobian(v2, method=system.jacobian_method)
    system.n_jac += 1
    stats['extra_jac'] += 1
    clouds.anchor, clouds.tangent = keep
    system.fr._T = None                     # its cached residual was at v2
    return (J2 - Jv) / eps


def _replace(src, old, new):
    assert src.count(old) == 1, f'solve_limited changed: {src.count(old)} x {old!r}'
    return src.replace(old, new)


def install(mode, name, t_limit):
    import picaso.rcb_nlp as rn
    if name.startswith('cond'):             # the caller must have run condensation_limiter.setup(model)
        import condensation_limiter as cn
        cn.register()
    if not hasattr(rn, '_solve_limited_original'):
        rn._solve_limited_original = rn.RCBPressureSystem.solve_limited
    rn.RCBPressureSystem.limit_lnT = staticmethod(cl.LIMITERS[name])
    rn.T_LIMIT = float(t_limit)
    if mode == 'spice':
        rn.RCBPressureSystem.solve_limited = rn._solve_limited_original
        return
    s = textwrap.dedent(inspect.getsource(rn._solve_limited_original))
    old = 'lnv_new = np.where(frozen, lnv, self.clip(self.limit_lnT(x, lnv, delta)))'
    s = _replace(s, old, '_raw = self.limit_lnT(x, lnv, delta); ' + old
                 + '; Lp = _slope(x, lnv, delta); Lp[frozen | (lnv_new != _raw)] = 0.0')
    if mode == 'direct':
        s = _replace(s, 'r = rv + Jv @ (T - vT)', 'r = rv')
        new = 'Jr = (Jv * vT[None, :]) @ Lp if active else Jv * T[None, :]'
    else:
        new = 'Jr = Jv * T[None, :] + ((_second(self, vT, Jv, T - vT) * vT[None, :]) @ Lp if active else 0.0)'
    s = _replace(s, 'Jr = Jv * T[None, :]', new)
    s = _replace(s, 'np.linalg.solve(J, -G)', '_solve(J, -G)')
    env = dict(vars(rn), _slope=lambda x, o, d: slope(name, x, o, d), _solve=_solve, _second=second_order)
    exec(compile(s, f'<solve_limited:{mode}>', 'exec'), env)
    rn.T_LIMIT = float(t_limit)
    rn.RCBPressureSystem.solve_limited = env['solve_limited']


def check_slopes():
    rng = np.random.default_rng(0)
    for name, L in cl.LIMITERS.items():
        worst = 0
        for _ in range(20):
            d, delta = rng.normal(0, 0.3, 30), rng.uniform(0.01, 0.1, 30)
            o, h = np.zeros(30), 1e-7
            fd = np.array([(L(d + h * e, o, delta) - L(d - h * e, o, delta)) / (2 * h) for e in np.eye(30)]).T
            worst = max(worst, np.abs(fd - slope(name, d, o, delta)).max())
        print(f"L' of {name:7s} against finite differences: max error {worst:.1e}", flush=True)


def check_jacobian(name='tanh', t_limit=0.1):
    """Both total derivatives along smooth directions, at a real limited iterate."""
    global H_STEP
    import benchmark_cloudy as bc
    import picaso.rcb_nlp as rn
    import quick_limiters as q
    T_cl, rcb = bc.cloudless_start(q.MODEL)
    bundle, P, _ = bc.setup(q.MODEL, rcb, T0=T_cl)
    s, lnv0, _ = q.saved_solves()[2]
    fr = rn.CoupledFluxResidual(bundle, bc.opacity_ck, np.exp(lnv0), clouds=rn.VirgaClouds(bundle, bc.AdiabatBundle))
    system = rn.RCBPressureSystem(fr, bc.cd.adiabat)
    system._rcb_hint(s)
    N = system.N
    delta = np.full(N, t_limit)
    lev = np.arange(N) / (N - 1)
    x = lnv0 + 0.25 * np.sin(2 * np.pi * lev) + 0.02

    def at(y):
        v = np.exp(cl.LIMITERS[name](y, lnv0, delta))
        r = fr(v, exact=True).copy()
        J = fr.jacobian(v, method=system.jacobian_method).copy()
        return v, r, J, r + J @ (np.exp(y) - v)
    v, r, J, _ = at(x)
    Lp, w = slope(name, x, lnv0, delta), np.exp(x) - v
    print(f'{name}: {int(np.sum(np.abs(x - lnv0) > delta))} of {N} levels limited, max|w/v| {np.abs(w / v).max():.2f}', flush=True)
    dirs = [np.ones(N), np.cos(np.pi * lev), np.exp(-((lev - 0.5) / 0.1) ** 2)]
    fds = []
    for p in dirs:
        h = 1e-4
        a, b = at(x + h * p), at(x - h * p)
        fds.append(((a[1] - b[1]) / (2 * h), (a[3] - b[3]) / (2 * h)))
    fr(v, exact=True)
    direct = (J * v) @ Lp
    err = lambda M, i: [float(np.abs(M @ p - f[i]).max() / np.abs(f[i]).max()) for p, f in zip(dirs, fds)]
    print("direct:    J_v v L'       relative error", ['%.1e' % e for e in err(direct, 0)], flush=True)
    print("corrected: v held fixed   relative error", ['%.1e' % e for e in err(J * np.exp(x), 1)], flush=True)
    for step in (1e-4, 1e-3, 1e-2):
        H_STEP = step
        M = J * np.exp(x) + (second_order(system, v, J, w) * v) @ Lp
        print(f"corrected: with H[w], step {step:.0e}, relative error", ['%.1e' % e for e in err(M, 1)], flush=True)


if __name__ == '__main__':
    check_slopes()
    check_jacobian()
    check_jacobian('pnjlim')
