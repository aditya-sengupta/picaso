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
def _jac_one_wavelength(dt, w0, cosb, dB, p0, p1, ubar1, ang_w, surf_reflect, Jlev, Jmid, scale,
                        ratio, Flev, Fmid, want_flux):
    """
    Add  scale * d(F_net)/dT  for one wavenumber and one correlated-k point into
    Jlev (nlevel x nlevel; net flux at levels) and Jmid (nlevel x nlevel; net flux at layer
    midpoints, last row unused), following get_thermal_1d.
    Also adds scale * F_net itself into Flev, Fmid: with frozen opacities F_net is linear and
    homogeneous in the level Planck functions B_j, so F = sum_j (dF/dT_j) * B_j / (dB_j/dT);
    ratio[j] = B_j / (dB_j/dT) (0 where both underflow). Skipped unless want_flux (~18% of the cost).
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

    # per-layer sums over columns weighted by ratio, for the flux recursion (want_flux)
    JpR = np.zeros(nlay); KnR = np.zeros(nlay); GpR = np.zeros(nlay); HnR = np.zeros(nlay)
    s1R = np.zeros(nlay); s2R = np.zeros(nlay); a1R = np.zeros(nlay); a2R = np.zeros(nlay)
    if want_flux:
        for i in range(nlay):
            for j in range(N):
                JpR[i] += Jp[i, j] * ratio[j]
                KnR[i] += Kn[i, j] * ratio[j]
                GpR[i] += Gp[i, j] * ratio[j]
                HnR[i] += Hn[i, j] * ratio[j]
            for c in range(2):
                s1R[i] += s1[i, c] * ratio[i + c]
                s2R[i] += s2[i, c] * ratio[i + c]
                a1R[i] += a1[i, c] * ratio[i + c]
                a2R[i] += a2[i, c] * ratio[i + c]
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
            fmv = fm[0] * ratio[0]
            if want_flux:
                Flev[0] -= wgt * fmv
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
                if want_flux:   # the same recursion for sum_j (column j) * ratio[j]
                    vmid = fmv * eam + JpR[i] * cJm + KnR[i] * cKm + s1R[i] * q1m + s2R[i] * q2m
                    fmv = fmv * ea + JpR[i] * cJ + KnR[i] * cK + s1R[i] * q1 + s2R[i] * q2
                    Fmid[i] -= wgt * vmid
                    Flev[i + 1] -= wgt * fmv
            # ---- upward sweep: flux_plus at levels and layer midpoints
            fp[:] = 0.0
            fp[N - 1] = (dB[N - 1] + b1[nlay - 1, 1] * iu) * twopi
            fp[N - 2] = b1[nlay - 1, 0] * iu * twopi
            Jlev[N - 1, N - 1] += wgt * fp[N - 1]
            Jlev[N - 1, N - 2] += wgt * fp[N - 2]
            fpv = fp[N - 1] * ratio[N - 1] + fp[N - 2] * ratio[N - 2]
            if want_flux:
                Flev[N - 1] += wgt * fpv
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
                if want_flux:
                    vmid = fpv * eam + GpR[i] * cGm + HnR[i] * cHm + a1R[i] * q1m + a2R[i] * q2m
                    fpv = fpv * ea + GpR[i] * cG + HnR[i] * cH + a1R[i] * q1 + a2R[i] * q2
                    Fmid[i] += wgt * vmid
                    Flev[i] += wgt * fpv


@njit(cache=True, parallel=True)
def _thermal_jacobian(T, P, wno, dwni, DTAU, W0, COSB, gauss_wts, ubar1, ang_w, surf_reflect, nthreads_blocks,
                      want_flux=False):
    nlevel = T.shape[0]
    nwno = wno.shape[0]
    ngauss = gauss_wts.shape[0]
    dB = dplanck_integrated_dT(T, wno, dwni)
    ratio = np.zeros_like(dB)
    if want_flux:
        Bv = _blackbody_integrated(T, wno, dwni)
        for j in range(nlevel):
            for w in range(nwno):
                if dB[j, w] > 0.0:
                    ratio[j, w] = Bv[j, w] / dB[j, w]
    # per-block accumulators so wavelength blocks can run in parallel without races
    nb = nthreads_blocks
    Jlev_b = np.zeros((nb, nlevel, nlevel))
    Jmid_b = np.zeros((nb, nlevel, nlevel))
    Flev_b = np.zeros((nb, nlevel))
    Fmid_b = np.zeros((nb, nlevel))
    for b in prange(nb):
        for w in range(b, nwno, nb):
            for g in range(ngauss):
                _jac_one_wavelength(DTAU[:, w, g].copy(), W0[:, w, g].copy(), COSB[:, w, g].copy(),
                                    dB[:, w].copy(), P[0], P[1], ubar1, ang_w, surf_reflect,
                                    Jlev_b[b], Jmid_b[b], gauss_wts[g] * dwni[w],
                                    ratio[:, w].copy(), Flev_b[b], Fmid_b[b], want_flux)
    Jlev = np.zeros((nlevel, nlevel))
    Jmid = np.zeros((nlevel, nlevel))
    Flev = np.zeros(nlevel)
    Fmid = np.zeros(nlevel)
    for b in range(nb):
        Jlev += Jlev_b[b]
        Jmid += Jmid_b[b]
        Flev += Flev_b[b]
        Fmid += Fmid_b[b]
    return Jlev, Jmid, Flev, Fmid


def thermal_flux_jacobian(Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Opagrid,
                          T=None, do_holes=False, fhole=0.0, hole_OpacityWEd=None, hole_OpacityNoEd=None,
                          nblocks=1, return_flux=False, compute_flux=None):
    """
    Exact d(flux_net_ir)/dT and d(flux_net_ir_layer)/dT (each nlevel x nlevel, rows = levels /
    layer midpoints, columns = level temperatures) for climate.get_fluxes' thermal branch.
    nblocks > 1 splits the wavenumbers into that many blocks run in parallel (numba threads).
    return_flux=True also returns flux_net_ir and flux_net_ir_layer (length nlevel) at T, from the
    same pass; compute_flux=False (with return_flux) skips computing them (zeros are returned).
    """
    want = bool(return_flux if compute_flux is None else compute_flux)
    T = np.ascontiguousarray(Atmosphere.t_level if T is None else T, dtype=float)
    P = np.ascontiguousarray(Atmosphere.p_level, dtype=float)
    ng, nt = Disco.ng, Disco.nt
    sym = 1.0 if nt == 1 else 1.0 / (2 * np.pi)
    ang_w = np.outer(np.asarray(Disco.gweight, float), np.asarray(Disco.tweight, float)) * sym
    ubar1 = np.ascontiguousarray(np.asarray(Disco.ubar1, float).reshape(ng, nt))
    args = (P, np.asarray(Opagrid.wno, float), np.asarray(Opagrid.delta_wno, float))
    gw = np.asarray(Opagrid.gauss_wts, float)
    sr = float(np.asarray(ScatteringPhase.surf_reflect).ravel()[0]) if np.ndim(ScatteringPhase.surf_reflect) else float(ScatteringPhase.surf_reflect)
    Jlev, Jmid, Flev, Fmid = _thermal_jacobian(T, *args, np.ascontiguousarray(OpacityNoEd.DTAU), np.ascontiguousarray(OpacityWEd.W0_no_raman),
                                               np.ascontiguousarray(OpacityNoEd.COSB), gw, ubar1, ang_w, sr, nblocks,
                                               want)
    if do_holes:
        Jl_c, Jm_c, Fl_c, Fm_c = _thermal_jacobian(T, *args, np.ascontiguousarray(hole_OpacityNoEd.DTAU),
                                                   np.ascontiguousarray(hole_OpacityWEd.W0_no_raman),
                                                   np.ascontiguousarray(hole_OpacityNoEd.COSB), gw, ubar1, ang_w, sr, nblocks,
                                                   want)
        Jlev = (1 - fhole) * Jlev + fhole * Jl_c
        Jmid = (1 - fhole) * Jmid + fhole * Jm_c
        Flev = (1 - fhole) * Flev + fhole * Fl_c
        Fmid = (1 - fhole) * Fmid + fhole * Fm_c
    if return_flux:
        return Jlev, Jmid, Flev, Fmid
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
    Jlev, Jmid, _, _ = _thermal_jacobian(Tc, P, wno, dwni, dtau, w0, cosb, gw, ubar1, ang_w, sr, nblocks, False)
    if f > 0.0:
        Jl_c, Jm_c, _, _ = _thermal_jacobian(Tc, P, wno, dwni, dtau_c, w0_c, cosb_c, gw, ubar1, ang_w, sr, nblocks,
                                             False)
        Jlev = (1 - f) * Jlev + f * Jl_c
        Jmid = (1 - f) * Jmid + f * Jm_c
    return Jlev, Jmid


# ============================================================================================
# Full Jacobian: source (Planck) terms plus the temperature dependence of the optical
# properties (dtau, w0, cosb) from the chemistry/opacity tables
# ============================================================================================
@njit(cache=True)
def _tri_solve_multi(A, B, C, D):
    """fluxes.tri_diag_solve with several right-hand sides D (L x m), same elimination order."""
    L, m = D.shape
    AS = np.zeros(L)
    DS = np.zeros((L, m))
    AS[L - 1] = A[L - 1] / B[L - 1]
    for j in range(m):
        DS[L - 1, j] = D[L - 1, j] / B[L - 1]
    for i in range(L - 2, -1, -1):
        x = 1.0 / (B[i] - C[i] * AS[i + 1])
        AS[i] = A[i] * x
        for j in range(m):
            DS[i, j] = (D[i, j] - C[i] * DS[i + 1, j]) * x
    X = np.zeros((L, m))
    for j in range(m):
        X[0, j] = DS[0, j]
    for i in range(1, L):
        for j in range(m):
            X[i, j] = DS[i, j] - AS[i] * X[i - 1, j]
    return X


@njit(cache=True)
def _jac_full_one_wavelength(dt, w0, cb, Bv, dB, Ddt, Dw0, Dcb, p0, p1, ubar1, ang_w, sr,
                             Jlev, Jmid, scale, Flev, Fmid):
    """
    Add  scale * d(F_net)/dT  for one wavenumber and correlated-k point, by forward-mode
    differentiation of fluxes.get_thermal_1d (hard_surface = 0, calc_type = 1) with respect to
    every level temperature T_k, including the optical properties' temperature dependence.

    dt, w0, cb : (nlay,) optical depth, single-scattering albedo, asymmetry
    Bv, dB     : (nlevel,) integrated Planck function and its T-derivative at the levels
    Ddt, Dw0, Dcb : (nlay, 2) d(property of layer i)/dT_i ([:, 0]) and /dT_{i+1} ([:, 1])

    Every layer-local tangent is stored as (nlay, 2): column c of layer i is level i + c.
    With Ddt = Dw0 = Dcb = 0 this reproduces _jac_one_wavelength.
    """
    nlay = dt.shape[0]
    N = nlay + 1
    L = 2 * nlay
    twopi = 2.0 * PI
    mu = MU1

    # ---------------- layer quantities and their tangents (nlay, 2)
    g1 = 2.0 - w0 * (1 + cb)
    g2 = w0 * (1 - cb)
    lam = np.sqrt(g1**2 - g2**2)
    gam = (g1 - lam) / g2
    gpg = 1.0 / (g1 + g2)
    lt = lam * dt
    ex = np.minimum(lt, 35.0)
    ep = np.exp(ex)
    em = 1.0 / ep
    epm = np.exp(0.5 * ex)
    emm = 1.0 / epm
    b0 = Bv[:-1].copy()
    b1 = (Bv[1:] - Bv[:-1]) / dt

    g1_d = np.zeros((nlay, 2)); g2_d = np.zeros((nlay, 2)); lam_d = np.zeros((nlay, 2))
    gam_d = np.zeros((nlay, 2)); gpg_d = np.zeros((nlay, 2)); ex_d = np.zeros((nlay, 2))
    ep_d = np.zeros((nlay, 2)); em_d = np.zeros((nlay, 2)); epm_d = np.zeros((nlay, 2))
    emm_d = np.zeros((nlay, 2)); b0_d = np.zeros((nlay, 2)); b1_d = np.zeros((nlay, 2))
    for i in range(nlay):
        b0_d[i, 0] = dB[i]
        for c in range(2):
            g1_d[i, c] = -Dw0[i, c] * (1 + cb[i]) - w0[i] * Dcb[i, c]
            g2_d[i, c] = Dw0[i, c] * (1 - cb[i]) - w0[i] * Dcb[i, c]
            lam_d[i, c] = (g1[i] * g1_d[i, c] - g2[i] * g2_d[i, c]) / lam[i]
            gam_d[i, c] = ((g1_d[i, c] - lam_d[i, c]) * g2[i] - (g1[i] - lam[i]) * g2_d[i, c]) / g2[i]**2
            gpg_d[i, c] = -(g1_d[i, c] + g2_d[i, c]) * gpg[i]**2
            ex_d[i, c] = (lam_d[i, c] * dt[i] + lam[i] * Ddt[i, c]) if lt[i] < 35.0 else 0.0
            ep_d[i, c] = ep[i] * ex_d[i, c]
            em_d[i, c] = -em[i] * ex_d[i, c]
            epm_d[i, c] = 0.5 * epm[i] * ex_d[i, c]
            emm_d[i, c] = -0.5 * emm[i] * ex_d[i, c]
            dBc = -dB[i] if c == 0 else dB[i + 1]
            b1_d[i, c] = dBc / dt[i] - b1[i] * Ddt[i, c] / dt[i]

    gm = gpg - mu
    cpu = twopi * mu * (b0 + b1 * gpg)
    cmu = twopi * mu * (b0 - b1 * gpg)
    cpd = twopi * mu * (b0 + b1 * dt + b1 * gpg)
    cmd = twopi * mu * (b0 + b1 * dt - b1 * gpg)
    a1 = twopi * (b0 + b1 * gm)
    a2 = twopi * b1
    s1 = twopi * (b0 - b1 * gm)
    s2 = twopi * b1
    cpu_d = np.zeros((nlay, 2)); cmu_d = np.zeros((nlay, 2)); cpd_d = np.zeros((nlay, 2))
    cmd_d = np.zeros((nlay, 2)); a1_d = np.zeros((nlay, 2)); a2_d = np.zeros((nlay, 2))
    s1_d = np.zeros((nlay, 2)); s2_d = np.zeros((nlay, 2))
    for i in range(nlay):
        for c in range(2):
            bg = b1_d[i, c] * gpg[i] + b1[i] * gpg_d[i, c]
            bt = b1_d[i, c] * dt[i] + b1[i] * Ddt[i, c]
            cpu_d[i, c] = twopi * mu * (b0_d[i, c] + bg)
            cmu_d[i, c] = twopi * mu * (b0_d[i, c] - bg)
            cpd_d[i, c] = twopi * mu * (b0_d[i, c] + bt + bg)
            cmd_d[i, c] = twopi * mu * (b0_d[i, c] + bt - bg)
            bm = b1_d[i, c] * gm[i] + b1[i] * gpg_d[i, c]
            a1_d[i, c] = twopi * (b0_d[i, c] + bm)
            a2_d[i, c] = twopi * b1_d[i, c]
            s1_d[i, c] = twopi * (b0_d[i, c] - bm)
            s2_d[i, c] = twopi * b1_d[i, c]

    e1 = ep + gam * em
    e2 = ep - gam * em
    e3 = gam * ep + em
    e4 = gam * ep - em
    e1_d = ep_d + gam_d * em.reshape(-1, 1) + gam.reshape(-1, 1) * em_d
    e2_d = ep_d - gam_d * em.reshape(-1, 1) - gam.reshape(-1, 1) * em_d
    e3_d = gam_d * ep.reshape(-1, 1) + gam.reshape(-1, 1) * ep_d + em_d
    e4_d = gam_d * ep.reshape(-1, 1) + gam.reshape(-1, 1) * ep_d - em_d

    rho = p0 / (p1 - p0)
    tau_top = dt[0] * rho

    # ---------------- tridiagonal system values and tangents (columns are level indices)
    A = np.zeros(L); Bm = np.zeros(L); C = np.zeros(L); D = np.zeros(L)
    A_d = np.zeros((L, N)); B_d = np.zeros((L, N)); C_d = np.zeros((L, N)); D_d = np.zeros((L, N))
    ett = np.exp(-tau_top / mu)
    Bm[0] = gam[0] + 1.0
    C[0] = gam[0] - 1.0
    D[0] = (1.0 - ett) * Bv[0] * PI - cmu[0]
    for c in range(2):
        B_d[0, c] += gam_d[0, c]
        C_d[0, c] += gam_d[0, c]
        D_d[0, c] += ett * (Ddt[0, c] * rho / mu) * Bv[0] * PI - cmu_d[0, c]
    D_d[0, 0] += (1.0 - ett) * dB[0] * PI
    for i in range(nlay - 1):
        gp1 = gam[i + 1]
        # odd rows (index 2i+1)
        r = 2 * i + 1
        A[r] = (e1[i] + e3[i]) * (gp1 - 1.0)
        Bm[r] = (e2[i] + e4[i]) * (gp1 - 1.0)
        C[r] = 2.0 * (1.0 - gp1**2)
        D[r] = (gp1 - 1.0) * (cpu[i + 1] - cpd[i]) + (1.0 - gp1) * (cmd[i] - cmu[i + 1])
        for c in range(2):
            ji = i + c          # column of layer i's tangent
            jn = i + 1 + c      # column of layer i+1's tangent
            A_d[r, ji] += (e1_d[i, c] + e3_d[i, c]) * (gp1 - 1.0)
            A_d[r, jn] += (e1[i] + e3[i]) * gam_d[i + 1, c]
            B_d[r, ji] += (e2_d[i, c] + e4_d[i, c]) * (gp1 - 1.0)
            B_d[r, jn] += (e2[i] + e4[i]) * gam_d[i + 1, c]
            C_d[r, jn] += -4.0 * gp1 * gam_d[i + 1, c]
            D_d[r, jn] += (gam_d[i + 1, c] * (cpu[i + 1] - cpd[i]) + (gp1 - 1.0) * cpu_d[i + 1, c]
                           - gam_d[i + 1, c] * (cmd[i] - cmu[i + 1]) - (1.0 - gp1) * cmu_d[i + 1, c])
            D_d[r, ji] += -(gp1 - 1.0) * cpd_d[i, c] + (1.0 - gp1) * cmd_d[i, c]
        # even rows (index 2i+2)
        r = 2 * i + 2
        A[r] = 2.0 * (1.0 - gam[i]**2)
        Bm[r] = (e1[i] - e3[i]) * (gp1 + 1.0)
        C[r] = (e1[i] + e3[i]) * (gp1 - 1.0)
        D[r] = e3[i] * (cpu[i + 1] - cpd[i]) + e1[i] * (cmd[i] - cmu[i + 1])
        for c in range(2):
            ji = i + c
            jn = i + 1 + c
            A_d[r, ji] += -4.0 * gam[i] * gam_d[i, c]
            B_d[r, ji] += (e1_d[i, c] - e3_d[i, c]) * (gp1 + 1.0)
            B_d[r, jn] += (e1[i] - e3[i]) * gam_d[i + 1, c]
            C_d[r, ji] += (e1_d[i, c] + e3_d[i, c]) * (gp1 - 1.0)
            C_d[r, jn] += (e1[i] + e3[i]) * gam_d[i + 1, c]
            D_d[r, ji] += (e3_d[i, c] * (cpu[i + 1] - cpd[i]) - e3[i] * cpd_d[i, c]
                           + e1_d[i, c] * (cmd[i] - cmu[i + 1]) + e1[i] * cmd_d[i, c])
            D_d[r, jn] += e3[i] * cpu_d[i + 1, c] - e1[i] * cmu_d[i + 1, c]
    k = nlay - 1
    A[L - 1] = e1[k] - sr * e3[k]
    Bm[L - 1] = e2[k] - sr * e4[k]
    b_surf = (Bv[N - 1] + b1[k] * mu) * PI
    D[L - 1] = b_surf - cpd[k] + sr * cmd[k]
    for c in range(2):
        j = k + c
        A_d[L - 1, j] += e1_d[k, c] - sr * e3_d[k, c]
        B_d[L - 1, j] += e2_d[k, c] - sr * e4_d[k, c]
        D_d[L - 1, j] += b1_d[k, c] * mu * PI - cpd_d[k, c] + sr * cmd_d[k, c]
    D_d[L - 1, N - 1] += dB[N - 1] * PI

    # ---------------- solve: M X = D  and  M X_d = D_d - M_d X
    X = _tri_solve_multi(A, Bm, C, D.reshape(-1, 1))[:, 0]
    R = D_d.copy()
    for r in range(L):
        for j in range(N):
            v = B_d[r, j] * X[r]
            if r > 0:
                v += A_d[r, j] * X[r - 1]
            if r < L - 1:
                v += C_d[r, j] * X[r + 1]
            R[r, j] -= v
    Xd = _tri_solve_multi(A, Bm, C, R)

    # positive / negative and Toon table-3 coefficients, values and tangents (nlay, N)
    pos = X[0::2] + X[1::2]
    neg = X[0::2] - X[1::2]
    Gc = 1.0 / mu - lam
    Hc = gam * (lam + 1.0 / mu)
    Gv = Gc * pos; Hv = Hc * neg; Jv = Hc * pos; Kv = Gc * neg
    Gd = np.zeros((nlay, N)); Hd = np.zeros((nlay, N)); Jd = np.zeros((nlay, N)); Kd = np.zeros((nlay, N))
    for i in range(nlay):
        for j in range(N):
            pd = Xd[2 * i, j] + Xd[2 * i + 1, j]
            nd = Xd[2 * i, j] - Xd[2 * i + 1, j]
            Gd[i, j] = Gc[i] * pd
            Hd[i, j] = Hc[i] * nd
            Jd[i, j] = Hc[i] * pd
            Kd[i, j] = Gc[i] * nd
        for c in range(2):
            j = i + c
            Gc_d = -lam_d[i, c]
            Hc_d = gam_d[i, c] * (lam[i] + 1.0 / mu) + gam[i] * lam_d[i, c]
            Gd[i, j] += Gc_d * pos[i]
            Hd[i, j] += Hc_d * neg[i]
            Jd[i, j] += Hc_d * pos[i]
            Kd[i, j] += Gc_d * neg[i]

    # ---------------- angle sweeps (values and tangents)
    ng, nt = ubar1.shape
    fm_d = np.zeros(N)
    fp_d = np.zeros(N)
    for ig in range(ng):
        for it in range(nt):
            wgt = ang_w[ig, it] * scale
            if wgt == 0.0:
                continue
            iu = ubar1[ig, it]
            # downward
            et = np.exp(-tau_top / iu)
            fm = (1.0 - et) * Bv[0] * twopi
            fm_d[:] = 0.0
            fm_d[0] += (1.0 - et) * dB[0] * twopi
            for c in range(2):
                fm_d[c] += et * (Ddt[0, c] * rho / iu) * Bv[0] * twopi
            for j in range(N):
                Jlev[0, j] -= wgt * fm_d[j]
            Flev[0] -= wgt * fm
            for i in range(nlay):
                ea = np.exp(-dt[i] / iu)
                eam = np.exp(-0.5 * dt[i] / iu)
                dp = lam[i] * iu + 1.0
                dmn = lam[i] * iu - 1.0
                cJ = (ep[i] - ea) / dp
                cK = (ea - em[i]) / dmn
                cJm = (epm[i] - eam) / dp
                cKm = (emm[i] - eam) / (-dmn)
                q1, q2 = 1.0 - ea, iu * ea + dt[i] - iu
                q1m, q2m = 1.0 - eam, iu * eam + 0.5 * dt[i] - iu
                new_v = fm * ea + Jv[i] * cJ + Kv[i] * cK + s1[i] * q1 + s2[i] * q2
                mid_v = fm * eam + Jv[i] * cJm + Kv[i] * cKm + s1[i] * q1m + s2[i] * q2m
                Fmid[i] -= wgt * mid_v
                Flev[i + 1] -= wgt * new_v
                for j in range(N):
                    mid = fm_d[j] * eam + Jd[i, j] * cJm + Kd[i, j] * cKm
                    new = fm_d[j] * ea + Jd[i, j] * cJ + Kd[i, j] * cK
                    c = j - i
                    if c == 0 or c == 1:
                        ea_d = -ea * Ddt[i, c] / iu
                        eam_d = -0.5 * eam * Ddt[i, c] / iu
                        cJ_d = ((ep_d[i, c] - ea_d) * dp - (ep[i] - ea) * lam_d[i, c] * iu) / dp**2
                        cK_d = ((ea_d - em_d[i, c]) * dmn - (ea - em[i]) * lam_d[i, c] * iu) / dmn**2
                        cJm_d = ((epm_d[i, c] - eam_d) * dp - (epm[i] - eam) * lam_d[i, c] * iu) / dp**2
                        cKm_d = ((emm_d[i, c] - eam_d) * (-dmn) + (emm[i] - eam) * lam_d[i, c] * iu) / dmn**2
                        mid += (fm * eam_d + Jv[i] * cJm_d + Kv[i] * cKm_d
                                + s1_d[i, c] * q1m - s1[i] * eam_d
                                + s2_d[i, c] * q2m + s2[i] * (iu * eam_d + 0.5 * Ddt[i, c]))
                        new += (fm * ea_d + Jv[i] * cJ_d + Kv[i] * cK_d
                                + s1_d[i, c] * q1 - s1[i] * ea_d
                                + s2_d[i, c] * q2 + s2[i] * (iu * ea_d + Ddt[i, c]))
                    fm_d[j] = new
                    Jmid[i, j] -= wgt * mid
                    Jlev[i + 1, j] -= wgt * new
                fm = new_v
            # upward
            fp = (Bv[N - 1] + b1[nlay - 1] * iu) * twopi
            fp_d[:] = 0.0
            fp_d[N - 1] += dB[N - 1] * twopi
            for c in range(2):
                fp_d[nlay - 1 + c] += b1_d[nlay - 1, c] * iu * twopi
            for j in range(N):
                Jlev[N - 1, j] += wgt * fp_d[j]
            Flev[N - 1] += wgt * fp
            for i in range(nlay - 1, -1, -1):
                ea = np.exp(-dt[i] / iu)
                eam = np.exp(-0.5 * dt[i] / iu)
                dp = lam[i] * iu + 1.0
                dmn = lam[i] * iu - 1.0
                cG = (ep[i] * ea - 1.0) / dmn
                cH = (1.0 - em[i] * ea) / dp
                cGm = (ep[i] * eam - epm[i]) / dmn
                cHm = -(em[i] * eam - emm[i]) / dp
                q1, q2 = 1.0 - ea, iu - (dt[i] + iu) * ea
                q1m, q2m = 1.0 - eam, iu + 0.5 * dt[i] - (dt[i] + iu) * eam
                new_v = fp * ea + Gv[i] * cG + Hv[i] * cH + a1[i] * q1 + a2[i] * q2
                mid_v = fp * eam + Gv[i] * cGm + Hv[i] * cHm + a1[i] * q1m + a2[i] * q2m
                Fmid[i] += wgt * mid_v
                Flev[i] += wgt * new_v
                for j in range(N):
                    mid = fp_d[j] * eam + Gd[i, j] * cGm + Hd[i, j] * cHm
                    new = fp_d[j] * ea + Gd[i, j] * cG + Hd[i, j] * cH
                    c = j - i
                    if c == 0 or c == 1:
                        ea_d = -ea * Ddt[i, c] / iu
                        eam_d = -0.5 * eam * Ddt[i, c] / iu
                        cG_d = ((ep_d[i, c] * ea + ep[i] * ea_d) * dmn - (ep[i] * ea - 1.0) * lam_d[i, c] * iu) / dmn**2
                        cH_d = ((-em_d[i, c] * ea - em[i] * ea_d) * dp - (1.0 - em[i] * ea) * lam_d[i, c] * iu) / dp**2
                        cGm_d = ((ep_d[i, c] * eam + ep[i] * eam_d - epm_d[i, c]) * dmn
                                 - (ep[i] * eam - epm[i]) * lam_d[i, c] * iu) / dmn**2
                        cHm_d = -((em_d[i, c] * eam + em[i] * eam_d - emm_d[i, c]) * dp
                                  - (em[i] * eam - emm[i]) * lam_d[i, c] * iu) / dp**2
                        mid += (fp * eam_d + Gv[i] * cGm_d + Hv[i] * cHm_d
                                + a1_d[i, c] * q1m - a1[i] * eam_d
                                + a2_d[i, c] * q2m + a2[i] * (0.5 * Ddt[i, c] - Ddt[i, c] * eam - (dt[i] + iu) * eam_d))
                        new += (fp * ea_d + Gv[i] * cG_d + Hv[i] * cH_d
                                + a1_d[i, c] * q1 - a1[i] * ea_d
                                + a2_d[i, c] * q2 + a2[i] * (-Ddt[i, c] * ea - (dt[i] + iu) * ea_d))
                    fp_d[j] = new
                    Jmid[i, j] += wgt * mid
                    Jlev[i, j] += wgt * new
                fp = new_v


@njit(cache=True, parallel=True)
def _thermal_jacobian_full(T, P, wno, dwni, DTAU, W0, COSB, dDTAU, dW0, dCOSB, gauss_wts, ubar1,
                           ang_w, surf_reflect, nthreads_blocks):
    """As _thermal_jacobian, with the optical properties' T-derivatives d* of shape (nlay, nwno, ngauss, 2)."""
    nlevel = T.shape[0]
    nwno = wno.shape[0]
    ngauss = gauss_wts.shape[0]
    Bv = _blackbody_integrated(T, wno, dwni)
    dB = dplanck_integrated_dT(T, wno, dwni)
    nb = nthreads_blocks
    Jlev_b = np.zeros((nb, nlevel, nlevel))
    Jmid_b = np.zeros((nb, nlevel, nlevel))
    Flev_b = np.zeros((nb, nlevel))
    Fmid_b = np.zeros((nb, nlevel))
    for b in prange(nb):
        for w in range(b, nwno, nb):
            for g in range(ngauss):
                _jac_full_one_wavelength(DTAU[:, w, g].copy(), W0[:, w, g].copy(), COSB[:, w, g].copy(),
                                         Bv[:, w].copy(), dB[:, w].copy(),
                                         dDTAU[:, w, g, :].copy(), dW0[:, w, g, :].copy(), dCOSB[:, w, g, :].copy(),
                                         P[0], P[1], ubar1, ang_w, surf_reflect,
                                         Jlev_b[b], Jmid_b[b], gauss_wts[g] * dwni[w], Flev_b[b], Fmid_b[b])
    Jlev = np.zeros((nlevel, nlevel))
    Jmid = np.zeros((nlevel, nlevel))
    Flev = np.zeros(nlevel)
    Fmid = np.zeros(nlevel)
    for b in range(nb):
        Jlev += Jlev_b[b]
        Jmid += Jmid_b[b]
        Flev += Flev_b[b]
        Fmid += Fmid_b[b]
    return Jlev, Jmid, Flev, Fmid


@njit(cache=True)
def _blackbody_integrated(T, wave, dwave):
    """fluxes.blackbody_integrated (nbb = 1): mean of the Planck function at 3 sub-bins."""
    h = 6.62607004e-27
    c = 2.99792458e+10
    k = 1.38064852e-16
    nbb = 1
    out = np.zeros((len(T), len(wave)))
    for i in range(len(wave)):
        for j in range(len(T)):
            for kk in range(-nbb, nbb + 1):
                nu = wave[i] + kk * dwave[i] / (2.0 * nbb)
                out[j, i] += 2 * h * c**2 * nu**3 / (np.exp(h * c * nu / k / T[j]) - 1.0)
    return out / (2 * nbb + 1.0)


def thermal_flux_jacobian_full(Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Opagrid,
                               dDTAU, dW0, dCOSB, T=None, nblocks=1, return_flux=False):
    """
    As thermal_flux_jacobian, plus the optical properties' temperature dependence: dDTAU, dW0,
    dCOSB have shape (nlayer, nwno, ngauss, 2) (derivatives of each layer's DTAU, W0_no_raman,
    COSB with respect to its upper [..., 0] and lower [..., 1] level temperature).
    return_flux=True also returns flux_net_ir and flux_net_ir_layer at T.
    """
    T = np.ascontiguousarray(Atmosphere.t_level if T is None else T, dtype=float)
    P = np.ascontiguousarray(Atmosphere.p_level, dtype=float)
    ng, nt = Disco.ng, Disco.nt
    sym = 1.0 if nt == 1 else 1.0 / (2 * np.pi)
    ang_w = np.ascontiguousarray(np.outer(np.asarray(Disco.gweight, float), np.asarray(Disco.tweight, float)) * sym)
    ubar1 = np.ascontiguousarray(np.asarray(Disco.ubar1, float).reshape(ng, nt))
    sr = float(np.asarray(ScatteringPhase.surf_reflect).ravel()[0])
    c = np.ascontiguousarray
    out = _thermal_jacobian_full(T, P, c(Opagrid.wno, dtype=float), c(Opagrid.delta_wno, dtype=float),
                                 c(OpacityNoEd.DTAU, dtype=float), c(OpacityWEd.W0_no_raman, dtype=float),
                                 c(OpacityNoEd.COSB, dtype=float), c(dDTAU), c(dW0), c(dCOSB),
                                 c(Opagrid.gauss_wts, dtype=float), ubar1, ang_w, sr, nblocks)
    return out if return_flux else out[:2]
