# %%
# Validate and benchmark the exact thermal-flux Jacobian (picaso/flux_jacobian.py) against the
# forward-difference Jacobian FluxResidual (and t_start) use, on PICASO-converged restarts.
#
# usage: python benchmark_flux_jacobian.py [tint,grav ...]   (default: 1000,1000 2000,100)
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import numba
from reference_models import load_restart, build


def central_fd(fr, T, h=1e-2):
    J = np.empty((fr.nlevel, fr.nlevel))
    for k in range(fr.nlevel):
        Tp, Tm = T.copy(), T.copy()
        Tp[k] += h
        Tm[k] -= h
        J[:, k] = (fr(Tp) - fr(Tm)) / (2 * h)
    fr(T)
    return J


def timeit(f, n):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t0)
    return out, float(np.median(ts))


def analytic(fr, T, nblocks):
    """The exact frozen-opacity Jacobian with the kernel split over nblocks threads."""
    from picaso.flux_jacobian import thermal_flux_jacobian
    Jlev, Jmid = thermal_flux_jacobian(fr.Atmosphere, fr.OpacityWEd, fr.OpacityNoEd, fr.ScatteringPhase,
                                       fr.Disco, fr.Opagrid, T=T, nblocks=nblocks)
    return fr.rfaci * np.concatenate([Jlev[:1], Jmid[:-1]]) / fr.norm


def main(cases):
    nthreads = numba.get_num_threads()
    for tint, grav in cases:
        P, T, cvz, _ = load_restart(tint, grav)
        fr = build(tint, grav, P, T, int(cvz[1]))
        N = fr.nlevel
        print(f"\n=== tint={tint} grav={grav}: nlevel={N}, nwno={fr.Opagrid.nwno}, ngauss={len(fr.Opagrid.gauss_wts)}, "
              f"angles={fr.Disco.ng}x{fr.Disco.nt}, numba threads={nthreads}")

        # warm up numba (compilation excluded from timings)
        fr.jacobian(T, method='analytic')
        analytic(fr, T, nthreads)

        # ---- accuracy
        Jref = central_fd(fr, T)
        Ja = fr.jacobian(T, method='analytic')
        Jfd = fr.jacobian(T, method='fd')
        scale = np.max(np.abs(Jref))
        col = lambda A: np.linalg.norm(A - Jref, axis=0) / np.maximum(np.linalg.norm(Jref, axis=0), 1e-300)
        print(f"  accuracy vs central difference (h=0.01 K):")
        print(f"    analytic : max|dJ|/max|J| = {np.max(np.abs(Ja - Jref)) / scale:.1e}, worst column rel err = {col(Ja).max():.1e}")
        print(f"    fd (3 K) : max|dJ|/max|J| = {np.max(np.abs(Jfd - Jref)) / scale:.1e}, worst column rel err = {col(Jfd).max():.1e}, "
              f"median column rel err = {np.median(col(Jfd)):.1e}")
        Jp = analytic(fr, T, nthreads)
        print(f"    analytic parallel vs serial: max|d| = {np.max(np.abs(Jp - Ja)):.1e}")
        # singular values: does the exact Jacobian change the conditioning picture?
        n1 = int(cvz[1])
        for name, J in (("analytic", Ja), ("fd", Jfd)):
            s = np.linalg.svd(J[:n1 + 1, :n1 + 1], compute_uv=False)
            print(f"    radiative block ({n1 + 1}x{n1 + 1}) cond, {name:8s}: {s[0] / s[-1]:.2e} (smin {s[-1]:.2e})")

        # ---- timing (median of repeats)
        rng = np.random.default_rng(0)
        def one_flux():
            return fr(T * (1 + 1e-9 * rng.normal(size=N)))   # bypass the residual cache
        _, t_flux = timeit(one_flux, 20)
        _, t_fd = timeit(lambda: fr.jacobian(T, method='fd'), 3)
        _, t_an = timeit(lambda: fr.jacobian(T, method='analytic'), 10)
        _, t_anp = timeit(lambda: analytic(fr, T, nthreads), 10)
        print(f"  timing (median):")
        print(f"    one get_fluxes call         : {t_flux * 1e3:8.1f} ms")
        print(f"    fd Jacobian ({N + 1} calls)     : {t_fd * 1e3:8.1f} ms  (= {t_fd / t_flux:.0f} flux calls)")
        print(f"    analytic Jacobian, 1 thread : {t_an * 1e3:8.1f} ms  (= {t_an / t_flux:.1f} flux calls, {t_fd / t_an:.1f}x faster than fd)")
        print(f"    analytic Jacobian, {nthreads:2d} threads: {t_anp * 1e3:8.1f} ms  (= {t_anp / t_flux:.1f} flux calls, {t_fd / t_anp:.1f}x faster than fd)")


if __name__ == "__main__":
    cases = [tuple(map(int, a.split(','))) for a in sys.argv[1:]] or [(1000, 1000), (2000, 100)]
    main(cases)
