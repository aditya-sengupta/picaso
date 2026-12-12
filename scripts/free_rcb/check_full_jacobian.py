"""
Validate the full flux Jacobian (two-stream source terms + temperature dependence of the
optical properties through chemistry/opacity tables) against finite differences of the fully
coupled residual (chemistry and opacities recomputed at every perturbed T).

  1. locality: perturbing level k changes only layers k-1 and k
  2. the full kernel with zero property derivatives reproduces the frozen-opacity Jacobian
  3. optical_derivatives is insensitive to its step
  4. full Jacobian vs central differences of CoupledFluxResidual, column by column

Usage: python check_full_jacobian.py [tint grav ...]   (default 1000 1000 2000 100)
"""
import sys
import time

import numpy as np

from reference_models import load_restart, make_bundle, opacity_ck
from picaso.rcb_nlp import CoupledFluxResidual
from picaso.flux_jacobian import thermal_flux_jacobian_full


def colmax(A):
    return np.max(np.abs(A), axis=0)


def props(fr):
    """The optical properties the full Jacobian differentiates: DTAU, W0_no_raman, COSB."""
    return [np.array(a, dtype=float) for a in (fr.OpacityNoEd.DTAU, fr.OpacityWEd.W0_no_raman, fr.OpacityNoEd.COSB)]


def check(tint, grav, fd_rel=1e-4):
    P, T, cvz, _ = load_restart(tint, grav)
    T = np.asarray(T, float)
    bundle = make_bundle(tint, grav, P, T, int(cvz[1]))
    cr = CoupledFluxResidual(bundle, opacity_ck, T)
    nlev = len(T)
    print(f"=== Teff {tint} K, g {grav} m/s^2, {nlev} levels")

    # 1. locality
    base = props(cr._at(T))
    leaked = 0.0
    for k in (0, 20, nlev // 2, nlev - 1):
        Tp = T.copy(); Tp[k] *= 1 + 1e-3
        pert = props(cr._at(Tp))
        changed = [i for i in range(nlev - 1) if any(np.any(p[i] != b[i]) for p, b in zip(pert, base))]
        expect = [i for i in (k - 1, k) if 0 <= i < nlev - 1]
        other = [i for i in changed if i not in expect]
        if other:
            leaked = max(leaked, max(np.max(np.abs(p[other] / np.where(b[other] == 0, 1, b[other]) - 1))
                                     for p, b in zip(pert, base)))
        print(f"  locality: level {k:2d} changes layers {changed[:6]}{'...' if len(changed) > 6 else ''} "
              f"(expected {expect})")
    if leaked:
        print(f"  !! non-local dependence, max relative change {leaked:.1e}")

    # 2. zero property derivatives == frozen-opacity analytic Jacobian
    fr = cr._at(T)
    z = [np.zeros(b.shape + (2,)) for b in base]
    Jl, Jm = thermal_flux_jacobian_full(fr.Atmosphere, fr.OpacityWEd, fr.OpacityNoEd, fr.ScatteringPhase,
                                        fr.Disco, fr.Opagrid, *z, T=T)
    J0 = np.vstack([Jl[:1], Jm[:-1]]) * fr.rfaci / fr.norm
    Ja = cr.jacobian(T, method='analytic')
    print(f"  zero-derivative kernel vs frozen-opacity Jacobian: max rel diff "
          f"{np.max(np.abs(J0 - Ja)) / np.max(np.abs(Ja)):.1e}")

    # 3. step sensitivity of the optical-property derivatives
    t0 = time.perf_counter()
    d4 = cr.optical_derivatives(T, rel_step=1e-4)
    t_opt = time.perf_counter() - t0
    for rs in (1e-3, 1e-5):
        d = cr.optical_derivatives(T, rel_step=rs)
        rel = [np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300) for a, b in zip(d, d4)]
        print(f"  optical derivatives, step {rs:.0e} vs 1e-4: max rel diff "
              f"dtau {rel[0]:.1e}, w0 {rel[1]:.1e}, cosb {rel[2]:.1e}")

    # 4. full Jacobian vs central differences of the coupled residual
    t0 = time.perf_counter()
    Jf = cr.jacobian(T, method='full')
    t_full = time.perf_counter() - t0
    Jfd = np.empty((nlev, nlev))
    t0 = time.perf_counter()
    for k in range(nlev):
        h = fd_rel * T[k]
        Tp = T.copy(); Tp[k] += h
        Tm = T.copy(); Tm[k] -= h
        Jfd[:, k] = (cr(Tp) - cr(Tm)) / (2 * h)
    t_fd = time.perf_counter() - t0
    scale = colmax(Jfd)
    err_full = colmax(Jf - Jfd) / scale
    err_frozen = colmax(Ja - Jfd) / scale
    print(f"  coupled Jacobian, error per column relative to the column's max entry:")
    print(f"    full   : max {err_full.max():.1e}, median {np.median(err_full):.1e} (worst column {err_full.argmax()})")
    print(f"    frozen : max {err_frozen.max():.1e}, median {np.median(err_frozen):.1e}")
    print(f"  Newton direction (J^-1 r) vs FD Jacobian's: full {_dir_err(Jf, Jfd, cr(T)):.1e}, "
          f"frozen {_dir_err(Ja, Jfd, cr(T)):.1e}")
    print(f"  time: full Jacobian {t_full:.1f} s (property derivatives {t_opt:.1f} s), "
          f"central differences {t_fd:.1f} s")
    return err_full, err_frozen


def _dir_err(J, Jref, r):
    a = np.linalg.solve(J, r)
    b = np.linalg.solve(Jref, r)
    return np.linalg.norm(a - b) / np.linalg.norm(b)


if __name__ == '__main__':
    args = [int(a) for a in sys.argv[1:]] or [1000, 1000, 2000, 100]
    for tint, grav in zip(args[::2], args[1::2]):
        check(tint, grav)
