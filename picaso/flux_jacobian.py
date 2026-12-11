"""
Exact Jacobian of the climate thermal net fluxes with respect to the level temperatures,
with opacities held fixed.

With fixed opacities, temperature enters `climate.get_fluxes`' thermal branch only through
the Planck source `all_b = blackbody_integrated(T, wno, dwno)` in `fluxes.get_thermal_1d`,
and every flux it returns is *linear* in `all_b` (the tridiagonal matrix, the exponentials and
the angular terms depend only on dtau, w0, cosb, P). So

    d F / d T_k = (linear thermal operator) applied to  e_k * d all_b[k, :] / d T_k

This module evaluates that operator for all N source columns at once, reusing every
T-independent piece (exponentials, tridiagonal elimination factors, angle factors) instead of
re-running get_fluxes N times. It mirrors get_thermal_1d line by line (hard_surface=0,
calc_type=1), get_fluxes' correlated-k / angle / wavenumber sums, and the patchy-cloud mix.
"""
import numpy as np
from numba import njit, prange

PI = np.pi
MU1 = 0.5  # get_thermal_1d's hemispheric mean


@njit(cache=True)
def dplanck_integrated_dT(T, wave, dwave):
    """d/dT of fluxes.blackbody_integrated (nbb=1: 3 sub-bins averaged). Shape (nT, nwave)."""
    h = 6.62607004e-27
    c = 2.99792458e+10
    k = 1.38064852e-16
    c1 = 2 * h * c**2
    c2 = h * c / k
    nbb = 1
    out = np.zeros((len(T), len(wave)))
    for i in range(len(wave)):
        for j in range(len(T)):
            for kk in range(-nbb, nbb + 1):
                nu = wave[i] + kk * dwave[i] / (2.0 * nbb)
                x = c2 * nu / T[j]
                emx = np.exp(-x)  # e^x/(e^x-1)^2 = e^-x/(1-e^-x)^2, which doesn't overflow
                out[j, i] += c1 * nu**3 * emx * x / T[j] / (1.0 - emx)**2
    return out / (2 * nbb + 1.0)


@njit(cache=True)
def _jac_one_wavelength(dt, w0, cosb, dB, p0, p1, ubar1, ang_w, surf_reflect, Jlev, Jmid, scale):
    """
    Add  scale * d(F_net)/dT  for one wavenumber and one correlated-k point into
    Jlev (nlevel x nlevel; net flux at levels) and Jmid (nlevel x nlevel; net flux at layer
    midpoints, last row unused), following get_thermal_1d.
    dt, w0, cosb: (nlayer,);  dB: (nlevel,) = d all_b[:, w] / dT;  ang_w: (ng, nt) angle weights.
    """
    nlay = dt.shape[0]
    N = nlay + 1
    L = 2 * nlay
    twopi = 2.0 * PI

    # ---- T-independent layer quantities (Toon 89 table 1, eqns 21, 22, 27, 44)
    g1 = 2.0 - w0 * (1 + cosb)
    g2 = w0 * (1 - cosb)
    lam = np.sqrt(g1**2 - g2**2)
    gam = (g1 - lam) / g2
    gpg = 1.0 / (g1 + g2)
    ex = np.minimum(lam * dt, 35.0)  # slice_gt(exptrm, 35)
    ep = np.exp(ex)
    em = 1.0 / ep
    epm = np.exp(0.5 * ex)
    emm = 1.0 / epm
    tau_top = dt[0] * p0 / (p1 - p0)

    # ---- source derivatives: column k <-> unit perturbation of T_k. For layer i only columns
    # i (upper level) and i+1 (lower level) are nonzero; store as [:, 0] and [:, 1].
    b0 = np.zeros((nlay, 2))
    b1 = np.zeros((nlay, 2))
    for i in range(nlay):
        b0[i, 0] = dB[i]
        b1[i, 0] = -dB[i] / dt[i]
        b1[i, 1] = dB[i + 1] / dt[i]
    cpu = twopi * MU1 * (b0 + b1 * gpg.reshape(-1, 1))
    cmu = twopi * MU1 * (b0 - b1 * gpg.reshape(-1, 1))
    cpd = twopi * MU1 * (b0 + b1 * dt.reshape(-1, 1) + b1 * gpg.reshape(-1, 1))
    cmd = twopi * MU1 * (b0 + b1 * dt.reshape(-1, 1) - b1 * gpg.reshape(-1, 1))
    gm = (gpg - MU1).reshape(-1, 1)
    a1 = twopi * (b0 + b1 * gm)
    a2 = twopi * b1
    s1 = twopi * (b0 - b1 * gm)
    s2 = twopi * b1

    # ---- tridiagonal system (setup_tri_diag); A, B, C are T-independent, D' is (L, N)
    e1 = ep + gam * em
    e2 = ep - gam * em
    e3 = gam * ep + em
    e4 = gam * ep - em
    A = np.zeros(L)
    B = np.zeros(L)
    C = np.zeros(L)
    D = np.zeros((L, N))
    B[0] = gam[0] + 1.0
    C[0] = gam[0] - 1.0
    D[0, 0] += (1.0 - np.exp(-tau_top / MU1)) * dB[0] * PI   # b_top
    D[0, 0] -= cmu[0, 0]
    D[0, 1] -= cmu[0, 1]
    for i in range(nlay - 1):
        # odd rows 1,3,..: index 2i+1 couples layers i and i+1
        r = 2 * i + 1
        A[r] = (e1[i] + e3[i]) * (gam[i + 1] - 1.0)
        B[r] = (e2[i] + e4[i]) * (gam[i + 1] - 1.0)
        C[r] = 2.0 * (1.0 - gam[i + 1]**2)
        # (gam_{i+1}-1)(cpu_{i+1} - cpd_i) + (1-gam_{i+1})(cmd_i - cmu_{i+1})
        f1 = gam[i + 1] - 1.0
        f2 = 1.0 - gam[i + 1]
        D[r, i + 1] += f1 * cpu[i + 1, 0] - f2 * cmu[i + 1, 0]
        D[r, i + 2] += f1 * cpu[i + 1, 1] - f2 * cmu[i + 1, 1]
        D[r, i] += -f1 * cpd[i, 0] + f2 * cmd[i, 0]
        D[r, i + 1] += -f1 * cpd[i, 1] + f2 * cmd[i, 1]
        # even rows 2,4,..: index 2i+2
        r = 2 * i + 2
        A[r] = 2.0 * (1.0 - gam[i]**2)
        B[r] = (e1[i] - e3[i]) * (gam[i + 1] + 1.0)
        C[r] = (e1[i] + e3[i]) * (gam[i + 1] - 1.0)
        # e3_i (cpu_{i+1} - cpd_i) + e1_i (cmd_i - cmu_{i+1})
        D[r, i + 1] += e3[i] * cpu[i + 1, 0] - e1[i] * cmu[i + 1, 0]
        D[r, i + 2] += e3[i] * cpu[i + 1, 1] - e1[i] * cmu[i + 1, 1]
        D[r, i] += -e3[i] * cpd[i, 0] + e1[i] * cmd[i, 0]
        D[r, i + 1] += -e3[i] * cpd[i, 1] + e1[i] * cmd[i, 1]
    A[L - 1] = e1[nlay - 1] - surf_reflect * e3[nlay - 1]
    B[L - 1] = e2[nlay - 1] - surf_reflect * e4[nlay - 1]
    C[L - 1] = 0.0
    # b_surface = (all_b[-1] + b1[-1]*mu1)*pi  (non-hard surface)
    D[L - 1, N - 1] += (dB[N - 1] + b1[nlay - 1, 1] * MU1) * PI
    D[L - 1, N - 2] += b1[nlay - 1, 0] * MU1 * PI
    D[L - 1, N - 2] -= cpd[nlay - 1, 0] - surf_reflect * cmd[nlay - 1, 0]
    D[L - 1, N - 1] -= cpd[nlay - 1, 1] - surf_reflect * cmd[nlay - 1, 1]

    # ---- tri_diag_solve with N right-hand sides (same elimination order as fluxes.tri_diag_solve)
    AS = np.zeros(L)
    DS = np.zeros((L, N))
    AS[L - 1] = A[L - 1] / B[L - 1]
    for j in range(N):
        DS[L - 1, j] = D[L - 1, j] / B[L - 1]
    for i in range(L - 2, -1, -1):
        x = 1.0 / (B[i] - C[i] * AS[i + 1])
        AS[i] = A[i] * x
        for j in range(N):
            DS[i, j] = (D[i, j] - C[i] * DS[i + 1, j]) * x
    X = np.zeros((L, N))
    for j in range(N):
        X[0, j] = DS[0, j]
    for i in range(1, L):
        for j in range(N):
            X[i, j] = DS[i, j] - AS[i] * X[i - 1, j]

    # positive/negative and the source-function coefficients G, H, J, K (Toon table 3)
    Gc = 1.0 / MU1 - lam
    Hc = gam * (lam + 1.0 / MU1)
    Gp = np.zeros((nlay, N))
    Hn = np.zeros((nlay, N))
    Jp = np.zeros((nlay, N))
    Kn = np.zeros((nlay, N))
    for i in range(nlay):
        for j in range(N):
            pos = X[2 * i, j] + X[2 * i + 1, j]
            neg = X[2 * i, j] - X[2 * i + 1, j]
            Gp[i, j] = Gc[i] * pos
            Hn[i, j] = Hc[i] * neg
            Jp[i, j] = Hc[i] * pos
            Kn[i, j] = Gc[i] * neg

    ng, nt = ubar1.shape
    fm = np.zeros(N)
    fp = np.zeros(N)
    for ig in range(ng):
        for it in range(nt):
            wgt = ang_w[ig, it] * scale
            if wgt == 0.0:
                continue
            iu = ubar1[ig, it]
            # ---- downward sweep: flux_minus at levels and layer midpoints
            fm[:] = 0.0
            fm[0] = (1.0 - np.exp(-tau_top / iu)) * dB[0] * twopi
            Jlev[0, 0] -= wgt * fm[0]
            for i in range(nlay):
                ea = np.exp(-dt[i] / iu)
                eam = np.exp(-0.5 * dt[i] / iu)
                cJ = (ep[i] - ea) / (lam[i] * iu + 1.0)
                cK = (ea - em[i]) / (lam[i] * iu - 1.0)
                cJm = (epm[i] - eam) / (lam[i] * iu + 1.0)
                cKm = (emm[i] - eam) / (-lam[i] * iu + 1.0)
                q1, q2 = 1.0 - ea, iu * ea + dt[i] - iu
                q1m, q2m = 1.0 - eam, iu * eam + 0.5 * dt[i] - iu
                for j in range(N):
                    old = fm[j]
                    mid = old * eam + Jp[i, j] * cJm + Kn[i, j] * cKm
                    new = old * ea + Jp[i, j] * cJ + Kn[i, j] * cK
                    if j == i or j == i + 1:
                        c_ = j - i
                        mid += s1[i, c_] * q1m + s2[i, c_] * q2m
                        new += s1[i, c_] * q1 + s2[i, c_] * q2
                    fm[j] = new
                    Jmid[i, j] -= wgt * mid
                    Jlev[i + 1, j] -= wgt * new
            # ---- upward sweep: flux_plus at levels and layer midpoints
            fp[:] = 0.0
            fp[N - 1] = (dB[N - 1] + b1[nlay - 1, 1] * iu) * twopi
            fp[N - 2] = b1[nlay - 1, 0] * iu * twopi
            Jlev[N - 1, N - 1] += wgt * fp[N - 1]
            Jlev[N - 1, N - 2] += wgt * fp[N - 2]
            for i in range(nlay - 1, -1, -1):
                ea = np.exp(-dt[i] / iu)
                eam = np.exp(-0.5 * dt[i] / iu)
                cG = (ep[i] * ea - 1.0) / (lam[i] * iu - 1.0)
                cH = (1.0 - em[i] * ea) / (lam[i] * iu + 1.0)
                cGm = (ep[i] * eam - epm[i]) / (lam[i] * iu - 1.0)
                cHm = -(em[i] * eam - emm[i]) / (lam[i] * iu + 1.0)
                q1, q2 = 1.0 - ea, iu - (dt[i] + iu) * ea
                q1m, q2m = 1.0 - eam, iu + 0.5 * dt[i] - (dt[i] + iu) * eam
                for j in range(N):
                    old = fp[j]
                    mid = old * eam + Gp[i, j] * cGm + Hn[i, j] * cHm
                    new = old * ea + Gp[i, j] * cG + Hn[i, j] * cH
                    if j == i or j == i + 1:
                        c_ = j - i
                        mid += a1[i, c_] * q1m + a2[i, c_] * q2m
                        new += a1[i, c_] * q1 + a2[i, c_] * q2
                    fp[j] = new
                    Jmid[i, j] += wgt * mid
                    Jlev[i, j] += wgt * new


@njit(cache=True, parallel=True)
def _thermal_jacobian(T, P, wno, dwni, DTAU, W0, COSB, gauss_wts, ubar1, ang_w, surf_reflect, nthreads_blocks):
    nlevel = T.shape[0]
    nwno = wno.shape[0]
    ngauss = gauss_wts.shape[0]
    dB = dplanck_integrated_dT(T, wno, dwni)
    # per-block accumulators so wavelength blocks can run in parallel without races
    nb = nthreads_blocks
    Jlev_b = np.zeros((nb, nlevel, nlevel))
    Jmid_b = np.zeros((nb, nlevel, nlevel))
    for b in prange(nb):
        for w in range(b, nwno, nb):
            for g in range(ngauss):
                _jac_one_wavelength(DTAU[:, w, g].copy(), W0[:, w, g].copy(), COSB[:, w, g].copy(),
                                    dB[:, w].copy(), P[0], P[1], ubar1, ang_w, surf_reflect,
                                    Jlev_b[b], Jmid_b[b], gauss_wts[g] * dwni[w])
    Jlev = np.zeros((nlevel, nlevel))
    Jmid = np.zeros((nlevel, nlevel))
    for b in range(nb):
        Jlev += Jlev_b[b]
        Jmid += Jmid_b[b]
    return Jlev, Jmid


def thermal_flux_jacobian(Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Opagrid,
                          T=None, do_holes=False, fhole=0.0, hole_OpacityWEd=None, hole_OpacityNoEd=None,
                          nblocks=1):
    """
    Exact d(flux_net_ir)/dT and d(flux_net_ir_layer)/dT (each nlevel x nlevel, rows = levels /
    layer midpoints, columns = level temperatures) for climate.get_fluxes' thermal branch.
    nblocks > 1 splits the wavenumbers into that many blocks run in parallel (numba threads).
    """
    T = np.ascontiguousarray(Atmosphere.t_level if T is None else T, dtype=float)
    P = np.ascontiguousarray(Atmosphere.p_level, dtype=float)
    ng, nt = Disco.ng, Disco.nt
    sym = 1.0 if nt == 1 else 1.0 / (2 * np.pi)
    ang_w = np.outer(np.asarray(Disco.gweight, float), np.asarray(Disco.tweight, float)) * sym
    ubar1 = np.ascontiguousarray(np.asarray(Disco.ubar1, float).reshape(ng, nt))
    args = (P, np.asarray(Opagrid.wno, float), np.asarray(Opagrid.delta_wno, float))
    gw = np.asarray(Opagrid.gauss_wts, float)
    sr = float(np.asarray(ScatteringPhase.surf_reflect).ravel()[0]) if np.ndim(ScatteringPhase.surf_reflect) else float(ScatteringPhase.surf_reflect)
    Jlev, Jmid = _thermal_jacobian(T, *args, np.ascontiguousarray(OpacityNoEd.DTAU), np.ascontiguousarray(OpacityWEd.W0_no_raman),
                                   np.ascontiguousarray(OpacityNoEd.COSB), gw, ubar1, ang_w, sr, nblocks)
    if do_holes:
        Jl_c, Jm_c = _thermal_jacobian(T, *args, np.ascontiguousarray(hole_OpacityNoEd.DTAU),
                                       np.ascontiguousarray(hole_OpacityWEd.W0_no_raman),
                                       np.ascontiguousarray(hole_OpacityNoEd.COSB), gw, ubar1, ang_w, sr, nblocks)
        Jlev = (1 - fhole) * Jlev + fhole * Jl_c
        Jmid = (1 - fhole) * Jmid + fhole * Jm_c
    return Jlev, Jmid


# ---------------------------------------------------------------- for climate.t_start (nopython)
def jacobian_context(Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Opagrid,
                     do_holes=False, fhole=None, hole_OpacityWEd=None, hole_OpacityNoEd=None):
    """
    Pack everything thermal_flux_jacobian needs except T into a tuple of arrays/floats that a
    nopython function (climate.t_start) can take as an argument. Opacities are frozen inside
    t_start, so this is built once per t_start call (in climate.profile).
    """
    ng, nt = Disco.ng, Disco.nt
    sym = 1.0 if nt == 1 else 1.0 / (2 * np.pi)
    ang_w = np.ascontiguousarray(np.outer(np.asarray(Disco.gweight, float),
                                          np.asarray(Disco.tweight, float)) * sym)
    ubar1 = np.ascontiguousarray(np.asarray(Disco.ubar1, float).reshape(ng, nt))
    sr = float(np.asarray(ScatteringPhase.surf_reflect).ravel()[0])
    P = np.ascontiguousarray(Atmosphere.p_level, dtype=float)
    wno = np.ascontiguousarray(Opagrid.wno, dtype=float)
    dwni = np.ascontiguousarray(Opagrid.delta_wno, dtype=float)
    gw = np.ascontiguousarray(Opagrid.gauss_wts, dtype=float)
    dtau = np.ascontiguousarray(OpacityNoEd.DTAU, dtype=float)
    w0 = np.ascontiguousarray(OpacityWEd.W0_no_raman, dtype=float)
    cosb = np.ascontiguousarray(OpacityNoEd.COSB, dtype=float)
    if do_holes == True and fhole:
        dtau_c = np.ascontiguousarray(hole_OpacityNoEd.DTAU, dtype=float)
        w0_c = np.ascontiguousarray(hole_OpacityWEd.W0_no_raman, dtype=float)
        cosb_c = np.ascontiguousarray(hole_OpacityNoEd.COSB, dtype=float)
        f = float(fhole)
    else:
        dtau_c, w0_c, cosb_c, f = dtau, w0, cosb, 0.0
    return (P, wno, dwni, dtau, w0, cosb, gw, ubar1, ang_w, sr, dtau_c, w0_c, cosb_c, f)


@njit(cache=True)
def jacobian_from_context(T, ctx, nblocks):
    """(Jlev, Jmid) at level temperatures T, from a jacobian_context tuple. Callable in nopython."""
    P, wno, dwni, dtau, w0, cosb, gw, ubar1, ang_w, sr, dtau_c, w0_c, cosb_c, f = ctx
    Tc = np.ascontiguousarray(T)
    Jlev, Jmid = _thermal_jacobian(Tc, P, wno, dwni, dtau, w0, cosb, gw, ubar1, ang_w, sr, nblocks)
    if f > 0.0:
        Jl_c, Jm_c = _thermal_jacobian(Tc, P, wno, dwni, dtau_c, w0_c, cosb_c, gw, ubar1, ang_w, sr, nblocks)
        Jlev = (1 - f) * Jlev + f * Jl_c
        Jmid = (1 - f) * Jmid + f * Jm_c
    return Jlev, Jmid
