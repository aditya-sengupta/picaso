"""
Where one cloudy Jacobian's time goes, at saved solutions: disjoint timers around its parts, then a cProfile listing.

    NUMBA_NUM_THREADS=1 python profile_jacobian.py t1500g3160f2 [--cprofile]
"""
import collections
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_cloudy as bc                # noqa: E402
import picaso.rcb_nlp as rn                  # noqa: E402


def problem(model, seed=0):
    z = np.load(os.path.join(bc.OUT, '..', 'benchmark_cond', f'{model}_two_cl.npz'), allow_pickle=True)
    T_cl, rcb = bc.cloudless_start(model)
    bundle, P, _ = bc.setup(model, rcb, T0=T_cl)
    fr = rn.CoupledFluxResidual(bundle, bc.opacity_ck, z['T'], clouds=rn.VirgaClouds(bundle, bc.AdiabatBundle))
    fr.set_rcb_layer(int(z['nstr'][1]))
    rng = np.random.default_rng(seed)
    lev = np.linspace(0, 1, len(P))
    # smooth 1 % changes of the solution: new temperatures each time, as in Newton
    Ts = [z['T'] * (1 + 0.01 * np.sin(np.pi * (k + 1) * lev + rng.uniform(0, 6))) for k in range(8)]
    return fr, Ts


def timed(owner, name, t, label):
    f = getattr(owner, name)

    def g(*a, **k):
        t0 = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            t[label] += time.perf_counter() - t0
    setattr(owner, name, g)


def main():
    model = sys.argv[1]
    fr, Ts = problem(model)
    for T in Ts[:2]:                         # compile, fill caches
        fr(T, exact=True)
        fr.jacobian(T)
    if '--cprofile' in sys.argv:
        import cProfile
        import pstats
        pr = cProfile.Profile()
        for T in Ts[2:]:
            fr(T, exact=True)
            pr.enable()
            fr.jacobian(T)
            pr.disable()
        for key in ('tottime', 'cumtime'):
            pstats.Stats(pr).sort_stats(key).print_stats(28)
        return
    import picaso.flux_jacobian as fj
    t = collections.Counter()
    timed(rn.CoupledFluxResidual, 'optical_derivatives', t, 'gas opacity derivatives')
    timed(rn.CoupledFluxResidual, '_cloud_tangent', t, 'cloud tangent (all of it)')
    timed(rn.CoupledFluxResidual, '_visible_jacobian', t, 'visible')
    for k in ('thermal_flux_jacobian_full', 'thermal_flux_jacobian_cloud'):
        timed(fj, k, t, k)
    tj = tr = 0
    for T in Ts[2:]:
        a = time.perf_counter()
        fr(T, exact=True)
        b = time.perf_counter()
        fr.jacobian(T)
        tj += time.perf_counter() - b
        tr += b - a
    n = len(Ts) - 2
    print(f'{model}: residual with exact cloud {1e3 * tr / n:.0f} ms, Jacobian {1e3 * tj / n:.0f} ms')
    for k, v in t.most_common():
        print(f'   {k:32s} {1e3 * v / n:6.0f} ms  {100 * v / tj:3.0f}%')


if __name__ == '__main__':
    main()
