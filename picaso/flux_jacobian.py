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
from .fluxes import blackbody_integrated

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
                        ratio, Flev, Fmid, want_flux, D, DS, X, Gp, Hn, Jp, Kn, EA, EAM, fm, fp):
    """
    Add  scale * d(F_net)/dT  for one wavenumber and one correlated-k point into
    Jlev (nlevel x nlevel; net flux at levels) and Jmid (nlevel x nlevel; net flux at layer
    midpoints, last row unused), following get_thermal_1d.
    Also adds scale * F_net itself into Flev, Fmid: with frozen opacities F_net is linear and
    homogeneous in the level Planck functions B_j, so F = sum_j (dF/dT_j) * B_j / (dB_j/dT);
    ratio[j] = B_j / (dB_j/dT) (0 where both underflow). Skipped unless want_flux (~18% of the cost).
    dt, w0, cosb: (nlayer,);  dB: (nlevel,) = d all_b[:, w] / dT;  ang_w: (ng, nt) angle weights.
    D ... fp: scratch reused across calls (see _thermal_jacobian). The column loops of the angle
    sweeps are branch-free (they vectorize); the two layer-local source columns are added after.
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
    D[:] = 0.0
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
    AS[L - 1] = A[L - 1] / B[L - 1]
    for j in range(N):
        DS[L - 1, j] = D[L - 1, j] / B[L - 1]
    for i in range(L - 2, -1, -1):
        x = 1.0 / (B[i] - C[i] * AS[i + 1])
        AS[i] = A[i] * x
        for j in range(N):
            DS[i, j] = (D[i, j] - C[i] * DS[i + 1, j]) * x
    for j in range(N):
        X[0, j] = DS[0, j]
    for i in range(1, L):
        for j in range(N):
            X[i, j] = DS[i, j] - AS[i] * X[i - 1, j]

    # positive/negative and the source-function coefficients G, H, J, K (Toon table 3)
    Gc = 1.0 / MU1 - lam
    Hc = gam * (lam + 1.0 / MU1)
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
    for ig in range(ng):
        for it in range(nt):
            wgt = ang_w[ig, it] * scale
            if wgt == 0.0:
                continue
            iu = ubar1[ig, it]
            for i in range(nlay):                       # shared by both sweeps
                EA[i] = np.exp(-dt[i] / iu)
                EAM[i] = np.exp(-0.5 * dt[i] / iu)
            # ---- downward sweep: flux_minus at levels and layer midpoints
            fm[:] = 0.0
            fm[0] = (1.0 - np.exp(-tau_top / iu)) * dB[0] * twopi
            Jlev[0, 0] -= wgt * fm[0]
            fmv = fm[0] * ratio[0]
            if want_flux:
                Flev[0] -= wgt * fmv
            for i in range(nlay):
                ea = EA[i]
                eam = EAM[i]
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
                    fm[j] = new
                    Jmid[i, j] -= wgt * mid
                    Jlev[i + 1, j] -= wgt * new
                for c_ in range(2):
                    j = i + c_
                    dmid = s1[i, c_] * q1m + s2[i, c_] * q2m
                    dnew = s1[i, c_] * q1 + s2[i, c_] * q2
                    fm[j] += dnew
                    Jmid[i, j] -= wgt * dmid
                    Jlev[i + 1, j] -= wgt * dnew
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
                ea = EA[i]
                eam = EAM[i]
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
                    fp[j] = new
                    Jmid[i, j] += wgt * mid
                    Jlev[i, j] += wgt * new
                for c_ in range(2):
                    j = i + c_
                    dmid = a1[i, c_] * q1m + a2[i, c_] * q2m
                    dnew = a1[i, c_] * q1 + a2[i, c_] * q2
                    fp[j] += dnew
                    Jmid[i, j] += wgt * dmid
                    Jlev[i, j] += wgt * dnew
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
    nlay = nlevel - 1
    L = 2 * nlay
    for b in prange(nb):
        # scratch reused across this block's wavenumbers
        D = np.zeros((L, nlevel)); DS = np.zeros((L, nlevel)); X = np.zeros((L, nlevel))
        Gp = np.zeros((nlay, nlevel)); Hn = np.zeros((nlay, nlevel))
        Jp = np.zeros((nlay, nlevel)); Kn = np.zeros((nlay, nlevel))
        EA = np.zeros(nlay); EAM = np.zeros(nlay); fm = np.zeros(nlevel); fp = np.zeros(nlevel)
        for w in range(b, nwno, nb):
            for g in range(ngauss):
                _jac_one_wavelength(DTAU[:, w, g].copy(), W0[:, w, g].copy(), COSB[:, w, g].copy(),
                                    dB[:, w].copy(), P[0], P[1], ubar1, ang_w, surf_reflect,
                                    Jlev_b[b], Jmid_b[b], gauss_wts[g] * dwni[w],
                                    ratio[:, w].copy(), Flev_b[b], Fmid_b[b], want_flux,
                                    D, DS, X, Gp, Hn, Jp, Kn, EA, EAM, fm, fp)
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
                             Jlev, Jmid, scale, Flev, Fmid, Ab, Bb, Cb, Db, DS, Xd, Gd, Hd, Jd, Kd,
                             EA, EAM, fm_d, fp_d):
    """
    Add  scale * d(F_net)/dT  for one wavenumber and correlated-k point, by forward-mode
    differentiation of fluxes.get_thermal_1d (hard_surface = 0, calc_type = 1) with respect to
    every level temperature T_k, including the optical properties' temperature dependence.

    dt, w0, cb : (nlay,) optical depth, single-scattering albedo, asymmetry
    Bv, dB     : (nlevel,) integrated Planck function and its T-derivative at the levels
    Ddt, Dw0, Dcb : (nlay, 2) d(property of layer i)/dT_i ([:, 0]) and /dT_{i+1} ([:, 1])
    Ab ... fp_d: scratch, reused across calls (see _thermal_jacobian_full).

    Every layer-local tangent is stored as (nlay, 2): column c of layer i is level i + c.
    The tangents of the tridiagonal matrix and right-hand side are banded: row r touches only
    columns lo(r) .. lo(r) + 2 with lo(r) = max(r - 1, 0) // 2, so they are stored as (L, 3).
    The column loops of the angle sweeps are branch-free (they vectorize); the two layer-local
    columns are corrected after each loop.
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

    # ---------------- tridiagonal system values and banded tangents: column j of row r is
    # stored at [r, j - lo(r)]
    A = np.zeros(L); Bm = np.zeros(L); C = np.zeros(L); D = np.zeros(L)
    Ab[:] = 0.0; Bb[:] = 0.0; Cb[:] = 0.0; Db[:] = 0.0
    ett = np.exp(-tau_top / mu)
    Bm[0] = gam[0] + 1.0
    C[0] = gam[0] - 1.0
    D[0] = (1.0 - ett) * Bv[0] * PI - cmu[0]
    for c in range(2):                                  # lo(0) = 0
        Bb[0, c] += gam_d[0, c]
        Cb[0, c] += gam_d[0, c]
        Db[0, c] += ett * (Ddt[0, c] * rho / mu) * Bv[0] * PI - cmu_d[0, c]
    Db[0, 0] += (1.0 - ett) * dB[0] * PI
    for i in range(nlay - 1):
        gp1 = gam[i + 1]
        # odd rows (index 2i+1), lo = i: layer i's tangent column i + c -> c, layer i+1's -> 1 + c
        r = 2 * i + 1
        A[r] = (e1[i] + e3[i]) * (gp1 - 1.0)
        Bm[r] = (e2[i] + e4[i]) * (gp1 - 1.0)
        C[r] = 2.0 * (1.0 - gp1**2)
        D[r] = (gp1 - 1.0) * (cpu[i + 1] - cpd[i]) + (1.0 - gp1) * (cmd[i] - cmu[i + 1])
        for c in range(2):
            ji = c
            jn = 1 + c
            Ab[r, ji] += (e1_d[i, c] + e3_d[i, c]) * (gp1 - 1.0)
            Ab[r, jn] += (e1[i] + e3[i]) * gam_d[i + 1, c]
            Bb[r, ji] += (e2_d[i, c] + e4_d[i, c]) * (gp1 - 1.0)
            Bb[r, jn] += (e2[i] + e4[i]) * gam_d[i + 1, c]
            Cb[r, jn] += -4.0 * gp1 * gam_d[i + 1, c]
            Db[r, jn] += (gam_d[i + 1, c] * (cpu[i + 1] - cpd[i]) + (gp1 - 1.0) * cpu_d[i + 1, c]
                          - gam_d[i + 1, c] * (cmd[i] - cmu[i + 1]) - (1.0 - gp1) * cmu_d[i + 1, c])
            Db[r, ji] += -(gp1 - 1.0) * cpd_d[i, c] + (1.0 - gp1) * cmd_d[i, c]
        # even rows (index 2i+2), lo = i
        r = 2 * i + 2
        A[r] = 2.0 * (1.0 - gam[i]**2)
        Bm[r] = (e1[i] - e3[i]) * (gp1 + 1.0)
        C[r] = (e1[i] + e3[i]) * (gp1 - 1.0)
        D[r] = e3[i] * (cpu[i + 1] - cpd[i]) + e1[i] * (cmd[i] - cmu[i + 1])
        for c in range(2):
            ji = c
            jn = 1 + c
            Ab[r, ji] += -4.0 * gam[i] * gam_d[i, c]
            Bb[r, ji] += (e1_d[i, c] - e3_d[i, c]) * (gp1 + 1.0)
            Bb[r, jn] += (e1[i] - e3[i]) * gam_d[i + 1, c]
            Cb[r, ji] += (e1_d[i, c] + e3_d[i, c]) * (gp1 - 1.0)
            Cb[r, jn] += (e1[i] + e3[i]) * gam_d[i + 1, c]
            Db[r, ji] += (e3_d[i, c] * (cpu[i + 1] - cpd[i]) - e3[i] * cpd_d[i, c]
                          + e1_d[i, c] * (cmd[i] - cmu[i + 1]) + e1[i] * cmd_d[i, c])
            Db[r, jn] += e3[i] * cpu_d[i + 1, c] - e1[i] * cmu_d[i + 1, c]
    k = nlay - 1                                        # last row, lo = nlay - 1
    A[L - 1] = e1[k] - sr * e3[k]
    Bm[L - 1] = e2[k] - sr * e4[k]
    b_surf = (Bv[N - 1] + b1[k] * mu) * PI
    D[L - 1] = b_surf - cpd[k] + sr * cmd[k]
    for c in range(2):
        Ab[L - 1, c] += e1_d[k, c] - sr * e3_d[k, c]
        Bb[L - 1, c] += e2_d[k, c] - sr * e4_d[k, c]
        Db[L - 1, c] += b1_d[k, c] * mu * PI - cpd_d[k, c] + sr * cmd_d[k, c]
    Db[L - 1, 1] += dB[N - 1] * PI

    # ---------------- solve M X = D, then M X_d = D_d - M_d X (banded right-hand side)
    AS = np.zeros(L)
    DSv = np.zeros(L)
    AS[L - 1] = A[L - 1] / Bm[L - 1]
    DSv[L - 1] = D[L - 1] / Bm[L - 1]
    for i in range(L - 2, -1, -1):
        x = 1.0 / (Bm[i] - C[i] * AS[i + 1])
        AS[i] = A[i] * x
        DSv[i] = (D[i] - C[i] * DSv[i + 1]) * x
    X = np.zeros(L)
    X[0] = DSv[0]
    for i in range(1, L):
        X[i] = DSv[i] - AS[i] * X[i - 1]
    # R = D_d - M_d X, banded like D_d (reuse Db)
    for r in range(L):
        for q in range(3):
            v = Bb[r, q] * X[r]
            if r > 0:
                v += Ab[r, q] * X[r - 1]
            if r < L - 1:
                v += Cb[r, q] * X[r + 1]
            Db[r, q] -= v
    # backward sweep: row r of DS is zero left of lo(r)
    lo = (L - 2) // 2
    x = 1.0 / Bm[L - 1]
    for j in range(N):
        DS[L - 1, j] = 0.0
    for q in range(3):
        if lo + q < N:
            DS[L - 1, lo + q] = Db[L - 1, q] * x
    for i in range(L - 2, -1, -1):
        lo = (i - 1) // 2 if i > 0 else 0
        for j in range(lo, i // 2):                     # row i+1 is zero left of lo(i+1) = i // 2
            DS[i + 1, j] = 0.0
        x = 1.0 / (Bm[i] - C[i] * AS[i + 1])
        for j in range(lo, N):
            DS[i, j] = -C[i] * DS[i + 1, j] * x
        for q in range(3):
            if lo + q < N:
                DS[i, lo + q] += Db[i, q] * x
    # forward sweep (dense)
    for j in range(N):
        Xd[0, j] = DS[0, j]
    for i in range(1, L):
        lo = (i - 1) // 2
        a_ = AS[i]
        for j in range(lo):
            Xd[i, j] = -a_ * Xd[i - 1, j]
        for j in range(lo, N):
            Xd[i, j] = DS[i, j] - a_ * Xd[i - 1, j]

    # positive / negative and Toon table-3 coefficients, values and tangents (nlay, N)
    pos = X[0::2] + X[1::2]
    neg = X[0::2] - X[1::2]
    Gc = 1.0 / mu - lam
    Hc = gam * (lam + 1.0 / mu)
    Gv = Gc * pos; Hv = Hc * neg; Jv = Hc * pos; Kv = Gc * neg
    for i in range(nlay):
        gci = Gc[i]; hci = Hc[i]
        for j in range(N):
            pd = Xd[2 * i, j] + Xd[2 * i + 1, j]
            nd = Xd[2 * i, j] - Xd[2 * i + 1, j]
            Gd[i, j] = gci * pd
            Hd[i, j] = hci * nd
            Jd[i, j] = hci * pd
            Kd[i, j] = gci * nd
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
    for ig in range(ng):
        for it in range(nt):
            wgt = ang_w[ig, it] * scale
            if wgt == 0.0:
                continue
            iu = ubar1[ig, it]
            for i in range(nlay):                      # shared by both sweeps
                EA[i] = np.exp(-dt[i] / iu)
                EAM[i] = np.exp(-0.5 * dt[i] / iu)
            # downward
            et = np.exp(-tau_top / iu)
            fm = (1.0 - et) * Bv[0] * twopi
            for j in range(N):
                fm_d[j] = 0.0
            fm_d[0] += (1.0 - et) * dB[0] * twopi
            for c in range(2):
                fm_d[c] += et * (Ddt[0, c] * rho / iu) * Bv[0] * twopi
            for j in range(N):
                Jlev[0, j] -= wgt * fm_d[j]
            Flev[0] -= wgt * fm
            for i in range(nlay):
                ea = EA[i]
                eam = EAM[i]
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
                for j in range(N):                     # branch-free: vectorizes
                    mid = fm_d[j] * eam + Jd[i, j] * cJm + Kd[i, j] * cKm
                    new = fm_d[j] * ea + Jd[i, j] * cJ + Kd[i, j] * cK
                    fm_d[j] = new
                    Jmid[i, j] -= wgt * mid
                    Jlev[i + 1, j] -= wgt * new
                for c in range(2):                     # layer-local columns i, i+1
                    j = i + c
                    ea_d = -ea * Ddt[i, c] / iu
                    eam_d = -0.5 * eam * Ddt[i, c] / iu
                    cJ_d = ((ep_d[i, c] - ea_d) * dp - (ep[i] - ea) * lam_d[i, c] * iu) / dp**2
                    cK_d = ((ea_d - em_d[i, c]) * dmn - (ea - em[i]) * lam_d[i, c] * iu) / dmn**2
                    cJm_d = ((epm_d[i, c] - eam_d) * dp - (epm[i] - eam) * lam_d[i, c] * iu) / dp**2
                    cKm_d = ((emm_d[i, c] - eam_d) * (-dmn) + (emm[i] - eam) * lam_d[i, c] * iu) / dmn**2
                    dmid = (fm * eam_d + Jv[i] * cJm_d + Kv[i] * cKm_d
                            + s1_d[i, c] * q1m - s1[i] * eam_d
                            + s2_d[i, c] * q2m + s2[i] * (iu * eam_d + 0.5 * Ddt[i, c]))
                    dnew = (fm * ea_d + Jv[i] * cJ_d + Kv[i] * cK_d
                            + s1_d[i, c] * q1 - s1[i] * ea_d
                            + s2_d[i, c] * q2 + s2[i] * (iu * ea_d + Ddt[i, c]))
                    fm_d[j] += dnew
                    Jmid[i, j] -= wgt * dmid
                    Jlev[i + 1, j] -= wgt * dnew
                fm = new_v
            # upward
            fp = (Bv[N - 1] + b1[nlay - 1] * iu) * twopi
            for j in range(N):
                fp_d[j] = 0.0
            fp_d[N - 1] += dB[N - 1] * twopi
            for c in range(2):
                fp_d[nlay - 1 + c] += b1_d[nlay - 1, c] * iu * twopi
            for j in range(N):
                Jlev[N - 1, j] += wgt * fp_d[j]
            Flev[N - 1] += wgt * fp
            for i in range(nlay - 1, -1, -1):
                ea = EA[i]
                eam = EAM[i]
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
                    fp_d[j] = new
                    Jmid[i, j] += wgt * mid
                    Jlev[i, j] += wgt * new
                for c in range(2):
                    j = i + c
                    ea_d = -ea * Ddt[i, c] / iu
                    eam_d = -0.5 * eam * Ddt[i, c] / iu
                    cG_d = ((ep_d[i, c] * ea + ep[i] * ea_d) * dmn - (ep[i] * ea - 1.0) * lam_d[i, c] * iu) / dmn**2
                    cH_d = ((-em_d[i, c] * ea - em[i] * ea_d) * dp - (1.0 - em[i] * ea) * lam_d[i, c] * iu) / dp**2
                    cGm_d = ((ep_d[i, c] * eam + ep[i] * eam_d - epm_d[i, c]) * dmn
                             - (ep[i] * eam - epm[i]) * lam_d[i, c] * iu) / dmn**2
                    cHm_d = -((em_d[i, c] * eam + em[i] * eam_d - emm_d[i, c]) * dp
                              - (em[i] * eam - emm[i]) * lam_d[i, c] * iu) / dp**2
                    dmid = (fp * eam_d + Gv[i] * cGm_d + Hv[i] * cHm_d
                            + a1_d[i, c] * q1m - a1[i] * eam_d
                            + a2_d[i, c] * q2m + a2[i] * (0.5 * Ddt[i, c] - Ddt[i, c] * eam - (dt[i] + iu) * eam_d))
                    dnew = (fp * ea_d + Gv[i] * cG_d + Hv[i] * cH_d
                            + a1_d[i, c] * q1 - a1[i] * ea_d
                            + a2_d[i, c] * q2 + a2[i] * (-Ddt[i, c] * ea - (dt[i] + iu) * ea_d))
                    fp_d[j] += dnew
                    Jmid[i, j] += wgt * dmid
                    Jlev[i, j] += wgt * dnew
                fp = new_v


@njit(cache=True, parallel=True)
def _thermal_jacobian_full(T, P, wno, dwni, DTAU, W0, COSB, dDTAU, dW0, dCOSB, gauss_wts, ubar1,
                           ang_w, surf_reflect, nthreads_blocks):
    """As _thermal_jacobian, with the optical properties' T-derivatives d* of shape (nlay, nwno, ngauss, 2)."""
    nlevel = T.shape[0]
    nlay = nlevel - 1
    L = 2 * nlay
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
        # scratch reused across this block's wavenumbers (allocated once, not per wavenumber)
        Ab = np.zeros((L, 3)); Bb = np.zeros((L, 3)); Cb = np.zeros((L, 3)); Db = np.zeros((L, 3))
        DS = np.zeros((L, nlevel)); Xd = np.zeros((L, nlevel))
        Gd = np.zeros((nlay, nlevel)); Hd = np.zeros((nlay, nlevel))
        Jd = np.zeros((nlay, nlevel)); Kd = np.zeros((nlay, nlevel))
        EA = np.zeros(nlay); EAM = np.zeros(nlay); fm_d = np.zeros(nlevel); fp_d = np.zeros(nlevel)
        for w in range(b, nwno, nb):
            for g in range(ngauss):
                _jac_full_one_wavelength(DTAU[:, w, g].copy(), W0[:, w, g].copy(), COSB[:, w, g].copy(),
                                         Bv[:, w].copy(), dB[:, w].copy(),
                                         dDTAU[:, w, g, :].copy(), dW0[:, w, g, :].copy(), dCOSB[:, w, g, :].copy(),
                                         P[0], P[1], ubar1, ang_w, surf_reflect,
                                         Jlev_b[b], Jmid_b[b], gauss_wts[g] * dwni[w], Flev_b[b], Fmid_b[b],
                                         Ab, Bb, Cb, Db, DS, Xd, Gd, Hd, Jd, Kd, EA, EAM, fm_d, fp_d)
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


@njit(cache=True)
def thermal_net_fluxes(T, P, wno, dwni, DTAU, W0, COSB, gauss_wts, ubar1, gweight, tweight, surf_reflect):
    """
    Net thermal fluxes (levels, layer midpoints) and the upward spectrum at the top level: the same
    as climate.get_fluxes -> get_thermal_1d (calc_type=1, no hard surface) returns as flux_net_ir,
    flux_net_ir_layer and flux_plus_ir[0, :], to ~1e-14.

    One fused pass over (wavenumber, gauss point): Planck once rather than once per gauss point, the
    per-layer coefficients and exponentials shared by every angle and both sweeps, and the
    source-function recursion accumulated straight into the net fluxes. Nothing of shape
    (angles, nlevel, nwno) is stored, so it is ~3x faster than get_fluxes and touches far less memory.
    DTAU, W0 (no Raman), COSB: (nlayer, nwno, ngauss); surf_reflect: (nwno,).
    """
    nlevel = T.shape[0]
    nlayer = nlevel - 1
    nwno = wno.shape[0]
    ngauss = gauss_wts.shape[0]
    numg, numt = ubar1.shape
    mu1 = 0.5
    twopi = 2 * np.pi
    sym = 1.0 if numt == 1 else 1 / (2 * np.pi)
    all_b = blackbody_integrated(T, wno, dwni)          # once, not once per gauss point
    Flev = np.zeros(nlevel)
    Fmid = np.zeros(nlevel)
    Ftop = np.zeros(nwno)
    L = 2 * nlayer
    b0 = np.empty(nlayer); b1 = np.empty(nlayer); lam = np.empty(nlayer); gam = np.empty(nlayer)
    cpu = np.empty(nlayer); cmu = np.empty(nlayer); cpd = np.empty(nlayer); cmd = np.empty(nlayer)
    ex = np.empty(nlayer); ep = np.empty(nlayer); em = np.empty(nlayer); dt = np.empty(nlayer)
    g1pg2 = np.empty(nlayer)
    A = np.empty(L); B = np.empty(L); C = np.empty(L); D = np.empty(L)
    AS = np.empty(L); DS = np.empty(L); X = np.empty(L)
    pos = np.empty(nlayer); neg = np.empty(nlayer)
    cJ = np.empty(nlayer); cK = np.empty(nlayer); cG = np.empty(nlayer); cH = np.empty(nlayer)
    s1 = np.empty(nlayer); a1 = np.empty(nlayer); a2 = np.empty(nlayer)
    epm = np.empty(nlayer); emm = np.empty(nlayer); ea = np.empty(nlayer); eam = np.empty(nlayer)
    ptop = P[0] / (P[1] - P[0])
    for w in range(nwno):
        sr = surf_reflect[w]
        for ig in range(ngauss):
            for i in range(nlayer):
                d = DTAU[i, w, ig]; w0 = W0[i, w, ig]; cb = COSB[i, w, ig]
                dt[i] = d
                b0[i] = all_b[i, w]
                b1[i] = (all_b[i + 1, w] - all_b[i, w]) / d
                g1 = 2.0 - w0 * (1 + cb); g2 = w0 * (1 - cb)
                lam[i] = np.sqrt(g1 ** 2 - g2 ** 2)
                gam[i] = (g1 - lam[i]) / g2
                g1pg2[i] = 1.0 / (g1 + g2)
                cpu[i] = twopi * mu1 * (b0[i] + b1[i] * g1pg2[i])
                cmu[i] = twopi * mu1 * (b0[i] - b1[i] * g1pg2[i])
                cpd[i] = twopi * mu1 * (b0[i] + b1[i] * d + b1[i] * g1pg2[i])
                cmd[i] = twopi * mu1 * (b0[i] + b1[i] * d - b1[i] * g1pg2[i])
                e = lam[i] * d
                if e > 35.0:
                    e = 35.0
                ex[i] = e
                ep[i] = np.exp(e)
                em[i] = 1.0 / ep[i]
            tau_top = dt[0] * ptop
            b_top = (1.0 - np.exp(-tau_top / mu1)) * all_b[0, w] * np.pi
            b_surface = (all_b[nlayer, w] + b1[nlayer - 1] * mu1) * np.pi
            # tridiagonal system (setup_tri_diag)
            A[0] = 0.0; B[0] = gam[0] + 1.0; C[0] = gam[0] - 1.0; D[0] = b_top - cmu[0]
            for i in range(nlayer - 1):
                e1 = ep[i] + gam[i] * em[i]; e2 = ep[i] - gam[i] * em[i]
                e3 = gam[i] * ep[i] + em[i]; e4 = gam[i] * ep[i] - em[i]
                gn = gam[i + 1]
                k = 2 * i + 1                                      # A[1::2][:-1]
                A[k] = (e1 + e3) * (gn - 1.0)
                B[k] = (e2 + e4) * (gn - 1.0)
                C[k] = 2.0 * (1.0 - gn ** 2)
                D[k] = (gn - 1.0) * (cpu[i + 1] - cpd[i]) + (1.0 - gn) * (cmd[i] - cmu[i + 1])
                k = 2 * i + 2                                      # A[::2][1:]
                A[k] = 2.0 * (1.0 - gam[i] ** 2)
                B[k] = (e1 - e3) * (gn + 1.0)
                C[k] = (e1 + e3) * (gn - 1.0)
                D[k] = e3 * (cpu[i + 1] - cpd[i]) + e1 * (cmd[i] - cmu[i + 1])
            i = nlayer - 1
            e1 = ep[i] + gam[i] * em[i]; e2 = ep[i] - gam[i] * em[i]
            e3 = gam[i] * ep[i] + em[i]; e4 = gam[i] * ep[i] - em[i]
            A[L - 1] = e1 - sr * e3; B[L - 1] = e2 - sr * e4; C[L - 1] = 0.0
            D[L - 1] = b_surface - cpd[i] + sr * cmd[i]
            # tri_diag_solve
            AS[L - 1] = A[L - 1] / B[L - 1]; DS[L - 1] = D[L - 1] / B[L - 1]
            for j in range(L - 2, -1, -1):
                xx = 1.0 / (B[j] - C[j] * AS[j + 1])
                AS[j] = A[j] * xx
                DS[j] = (D[j] - C[j] * DS[j + 1]) * xx
            X[0] = DS[0]
            for j in range(1, L):
                X[j] = DS[j] - AS[j] * X[j - 1]
            for i in range(nlayer):
                pos[i] = X[2 * i] + X[2 * i + 1]
                neg[i] = X[2 * i] - X[2 * i + 1]
            # per-layer coefficients shared by every angle and both sweeps
            for i in range(nlayer):
                la = lam[i]
                cJ[i] = gam[i] * (la + 1 / mu1) * pos[i]; cK[i] = (1 / mu1 - la) * neg[i]
                cG[i] = (1 / mu1 - la) * pos[i]; cH[i] = gam[i] * (la + 1 / mu1) * neg[i]
                s1[i] = twopi * (b0[i] - b1[i] * (g1pg2[i] - mu1)); a1[i] = twopi * (b0[i] + b1[i] * (g1pg2[i] - mu1))
                a2[i] = twopi * b1[i]
                epm[i] = np.exp(0.5 * ex[i]); emm[i] = 1 / epm[i]
            # source-function angle loop, accumulated straight into net fluxes
            for a in range(numg):
                for t in range(numt):
                    iu = ubar1[a, t]
                    wt = gauss_wts[ig] * gweight[a] * tweight[t] * sym * dwni[w]
                    for i in range(nlayer):
                        ea[i] = np.exp(-dt[i] / iu); eam[i] = np.exp(-0.5 * dt[i] / iu)
                    fm = (1 - np.exp(-tau_top / iu)) * all_b[0, w] * twopi
                    Flev[0] -= wt * fm
                    for i in range(nlayer):
                        d = dt[i]; la = lam[i]; e_ = ea[i]; e2_ = eam[i]
                        jj = cJ[i] / (la * iu + 1.0)
                        fm_mid = (fm * e2_ + jj * (epm[i] - e2_) + (cK[i] / (-la * iu + 1.0)) * (emm[i] - e2_) +
                                  s1[i] * (1. - e2_) + a2[i] * (iu * e2_ + 0.5 * d - iu))
                        fm = (fm * e_ + jj * (ep[i] - e_) + (cK[i] / (la * iu - 1.0)) * (e_ - em[i]) +
                              s1[i] * (1. - e_) + a2[i] * (iu * e_ + d - iu))
                        Fmid[i] -= wt * fm_mid
                        Flev[i + 1] -= wt * fm
                    fp = (all_b[nlayer, w] + b1[nlayer - 1] * iu) * twopi
                    Flev[nlayer] += wt * fp
                    for i in range(nlayer - 1, -1, -1):
                        d = dt[i]; la = lam[i]; e_ = ea[i]; e2_ = eam[i]
                        gg = cG[i] / (la * iu - 1.0); hh = cH[i] / (la * iu + 1.0)
                        fp_mid = (fp * e2_ + gg * (ep[i] * e2_ - epm[i]) - hh * (em[i] * e2_ - emm[i]) +
                                  a1[i] * (1. - e2_) + a2[i] * (iu + 0.5 * d - (d + iu) * e2_))
                        fp = (fp * e_ + gg * (ep[i] * e_ - 1.0) + hh * (1.0 - em[i] * e_) + a1[i] * (1. - e_) +
                              a2[i] * (iu - (d + iu) * e_))
                        Fmid[i] += wt * fp_mid
                        Flev[i] += wt * fp
                    Ftop[w] += wt * fp
    return Flev, Fmid, Ftop


# ============================================================================================
# Full Jacobian with a cloud that depends on the whole temperature profile
# ============================================================================================
# Every layer quantity of get_thermal_1d depends on five per-layer "primitives": the layer's dtau,
# w0 and cosb, and the Planck function at its top and bottom levels. _jac_full_one_wavelength
# carries tangents whose layer part is local (layer i moves only with T_i and T_{i+1}). A cloud
# computed from the whole profile (virga: condensation, sedimentation, Kzz from the fluxes) makes
# layer i's dtau, w0 and cosb depend on every T_j. Here the layer-level derivatives are taken with
# respect to the five primitives, and every place a layer feeds the dense (one column per level)
# tangents contracts them with the primitives' derivatives: the local ones as before, plus the
# cloud's dense E[q, i, :] for the layers that have cloud. One pass over the spectrum gives the
# whole Jacobian, cloud included, for about the cost of one _thermal_jacobian_full call.
NPRIM = 5   # dtau, w0, cosb, B(top level), B(bottom level)


@njit(cache=True)
def _contract(out, f, s, i, E, cloudy, Ddt, Dw0, Dcb, dB):
    """out[j] += f * sum_p s[p] * d(primitive p of layer i)/dT_j, for every level j."""
    if cloudy[i]:
        a0 = f * s[0]
        a1 = f * s[1]
        a2 = f * s[2]
        for j in range(out.shape[0]):
            out[j] += a0 * E[0, i, j] + a1 * E[1, i, j] + a2 * E[2, i, j]
    for c in range(2):
        out[i + c] += f * (s[0] * Ddt[i, c] + s[1] * Dw0[i, c] + s[2] * Dcb[i, c])
    out[i] += f * s[3] * dB[i]
    out[i + 1] += f * s[4] * dB[i + 1]


@njit(cache=True)
def _jac_cloud_one_wavelength(dt, w0, cb, Bv, dB, Ddt, Dw0, Dcb, E, cloudy, p0, p1, ubar1, ang_w, sr,
                              Jlev, Jmid, scale, Flev, Fmid, Rd, DS, Xd, Gd, Hd, Jd, Kd, EA, EAM, fm_d, fp_d):
    """
    As _jac_full_one_wavelength, with layer i's (dtau, w0, cosb) also moving with every level T_j
    by E[:, i, j] (layers with cloudy[i] only). Ddt, Dw0, Dcb: (nlay, 2) local derivatives at
    fixed cloud; E: (3, nlay, nlevel). Same accumulation into Jlev, Jmid, Flev, Fmid.
    """
    nlay = dt.shape[0]
    N = nlay + 1
    L = 2 * nlay
    NP = NPRIM
    twopi = 2.0 * PI
    mu = MU1

    # ---------------- layer quantities and their derivatives w.r.t. the primitives (nlay, NP)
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

    U = np.zeros((nlay, NP))                 # d dtau / d primitive
    g1_d = np.zeros((nlay, NP)); g2_d = np.zeros((nlay, NP)); lam_d = np.zeros((nlay, NP))
    gam_d = np.zeros((nlay, NP)); gpg_d = np.zeros((nlay, NP)); ex_d = np.zeros((nlay, NP))
    ep_d = np.zeros((nlay, NP)); em_d = np.zeros((nlay, NP)); epm_d = np.zeros((nlay, NP))
    emm_d = np.zeros((nlay, NP)); b0_d = np.zeros((nlay, NP)); b1_d = np.zeros((nlay, NP))
    for i in range(nlay):
        U[i, 0] = 1.0
        b0_d[i, 3] = 1.0
        for p in range(NP):
            dw = 1.0 if p == 1 else 0.0
            dc = 1.0 if p == 2 else 0.0
            g1_d[i, p] = -dw * (1 + cb[i]) - w0[i] * dc
            g2_d[i, p] = dw * (1 - cb[i]) - w0[i] * dc
            lam_d[i, p] = (g1[i] * g1_d[i, p] - g2[i] * g2_d[i, p]) / lam[i]
            gam_d[i, p] = ((g1_d[i, p] - lam_d[i, p]) * g2[i] - (g1[i] - lam[i]) * g2_d[i, p]) / g2[i]**2
            gpg_d[i, p] = -(g1_d[i, p] + g2_d[i, p]) * gpg[i]**2
            ex_d[i, p] = (lam_d[i, p] * dt[i] + lam[i] * U[i, p]) if lt[i] < 35.0 else 0.0
            ep_d[i, p] = ep[i] * ex_d[i, p]
            em_d[i, p] = -em[i] * ex_d[i, p]
            epm_d[i, p] = 0.5 * epm[i] * ex_d[i, p]
            emm_d[i, p] = -0.5 * emm[i] * ex_d[i, p]
            dBp = -1.0 if p == 3 else (1.0 if p == 4 else 0.0)
            b1_d[i, p] = dBp / dt[i] - b1[i] * U[i, p] / dt[i]

    gm = gpg - mu
    cpu = twopi * mu * (b0 + b1 * gpg)
    cmu = twopi * mu * (b0 - b1 * gpg)
    cpd = twopi * mu * (b0 + b1 * dt + b1 * gpg)
    cmd = twopi * mu * (b0 + b1 * dt - b1 * gpg)
    a1 = twopi * (b0 + b1 * gm)
    a2 = twopi * b1
    s1 = twopi * (b0 - b1 * gm)
    s2 = twopi * b1
    cpu_d = np.zeros((nlay, NP)); cmu_d = np.zeros((nlay, NP)); cpd_d = np.zeros((nlay, NP))
    cmd_d = np.zeros((nlay, NP)); a1_d = np.zeros((nlay, NP)); a2_d = np.zeros((nlay, NP))
    s1_d = np.zeros((nlay, NP)); s2_d = np.zeros((nlay, NP))
    for i in range(nlay):
        for p in range(NP):
            bg = b1_d[i, p] * gpg[i] + b1[i] * gpg_d[i, p]
            bt = b1_d[i, p] * dt[i] + b1[i] * U[i, p]
            cpu_d[i, p] = twopi * mu * (b0_d[i, p] + bg)
            cmu_d[i, p] = twopi * mu * (b0_d[i, p] - bg)
            cpd_d[i, p] = twopi * mu * (b0_d[i, p] + bt + bg)
            cmd_d[i, p] = twopi * mu * (b0_d[i, p] + bt - bg)
            bm = b1_d[i, p] * gm[i] + b1[i] * gpg_d[i, p]
            a1_d[i, p] = twopi * (b0_d[i, p] + bm)
            a2_d[i, p] = twopi * b1_d[i, p]
            s1_d[i, p] = twopi * (b0_d[i, p] - bm)
            s2_d[i, p] = twopi * b1_d[i, p]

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

    # ---------------- tridiagonal system: values, and the derivatives of each row w.r.t. the
    # primitives of its two layers lo(r) (slots 0..NP-1) and lo(r) + 1 (slots NP..2NP-1),
    # lo(r) = max(r - 1, 0) // 2
    A = np.zeros(L); Bm = np.zeros(L); C = np.zeros(L); D = np.zeros(L)
    Ab = np.zeros((L, 2 * NP)); Bb = np.zeros((L, 2 * NP)); Cb = np.zeros((L, 2 * NP)); Db = np.zeros((L, 2 * NP))
    ett = np.exp(-tau_top / mu)
    Bm[0] = gam[0] + 1.0
    C[0] = gam[0] - 1.0
    D[0] = (1.0 - ett) * Bv[0] * PI - cmu[0]
    for p in range(NP):
        Bb[0, p] += gam_d[0, p]
        Cb[0, p] += gam_d[0, p]
        Db[0, p] += ett * (U[0, p] * rho / mu) * Bv[0] * PI - cmu_d[0, p]
    Db[0, 3] += (1.0 - ett) * PI
    for i in range(nlay - 1):
        gp1 = gam[i + 1]
        r = 2 * i + 1
        A[r] = (e1[i] + e3[i]) * (gp1 - 1.0)
        Bm[r] = (e2[i] + e4[i]) * (gp1 - 1.0)
        C[r] = 2.0 * (1.0 - gp1**2)
        D[r] = (gp1 - 1.0) * (cpu[i + 1] - cpd[i]) + (1.0 - gp1) * (cmd[i] - cmu[i + 1])
        for p in range(NP):
            ji = p
            jn = NP + p
            Ab[r, ji] += (e1_d[i, p] + e3_d[i, p]) * (gp1 - 1.0)
            Ab[r, jn] += (e1[i] + e3[i]) * gam_d[i + 1, p]
            Bb[r, ji] += (e2_d[i, p] + e4_d[i, p]) * (gp1 - 1.0)
            Bb[r, jn] += (e2[i] + e4[i]) * gam_d[i + 1, p]
            Cb[r, jn] += -4.0 * gp1 * gam_d[i + 1, p]
            Db[r, jn] += (gam_d[i + 1, p] * (cpu[i + 1] - cpd[i]) + (gp1 - 1.0) * cpu_d[i + 1, p]
                          - gam_d[i + 1, p] * (cmd[i] - cmu[i + 1]) - (1.0 - gp1) * cmu_d[i + 1, p])
            Db[r, ji] += -(gp1 - 1.0) * cpd_d[i, p] + (1.0 - gp1) * cmd_d[i, p]
        r = 2 * i + 2
        A[r] = 2.0 * (1.0 - gam[i]**2)
        Bm[r] = (e1[i] - e3[i]) * (gp1 + 1.0)
        C[r] = (e1[i] + e3[i]) * (gp1 - 1.0)
        D[r] = e3[i] * (cpu[i + 1] - cpd[i]) + e1[i] * (cmd[i] - cmu[i + 1])
        for p in range(NP):
            ji = p
            jn = NP + p
            Ab[r, ji] += -4.0 * gam[i] * gam_d[i, p]
            Bb[r, ji] += (e1_d[i, p] - e3_d[i, p]) * (gp1 + 1.0)
            Bb[r, jn] += (e1[i] - e3[i]) * gam_d[i + 1, p]
            Cb[r, ji] += (e1_d[i, p] + e3_d[i, p]) * (gp1 - 1.0)
            Cb[r, jn] += (e1[i] + e3[i]) * gam_d[i + 1, p]
            Db[r, ji] += (e3_d[i, p] * (cpu[i + 1] - cpd[i]) - e3[i] * cpd_d[i, p]
                          + e1_d[i, p] * (cmd[i] - cmu[i + 1]) + e1[i] * cmd_d[i, p])
            Db[r, jn] += e3[i] * cpu_d[i + 1, p] - e1[i] * cmu_d[i + 1, p]
    k = nlay - 1
    A[L - 1] = e1[k] - sr * e3[k]
    Bm[L - 1] = e2[k] - sr * e4[k]
    b_surf = (Bv[N - 1] + b1[k] * mu) * PI
    D[L - 1] = b_surf - cpd[k] + sr * cmd[k]
    for p in range(NP):
        Ab[L - 1, p] += e1_d[k, p] - sr * e3_d[k, p]
        Bb[L - 1, p] += e2_d[k, p] - sr * e4_d[k, p]
        Db[L - 1, p] += b1_d[k, p] * mu * PI - cpd_d[k, p] + sr * cmd_d[k, p]
    Db[L - 1, 4] += PI

    # ---------------- solve M X = D; then M X_d = D_d - M_d X, contracted to one column per level
    AS = np.zeros(L)
    XF = np.zeros(L)
    DSv = np.zeros(L)
    XF[L - 1] = 1.0 / Bm[L - 1]
    AS[L - 1] = A[L - 1] * XF[L - 1]
    DSv[L - 1] = D[L - 1] * XF[L - 1]
    for i in range(L - 2, -1, -1):
        XF[i] = 1.0 / (Bm[i] - C[i] * AS[i + 1])
        AS[i] = A[i] * XF[i]
        DSv[i] = (D[i] - C[i] * DSv[i + 1]) * XF[i]
    X = np.zeros(L)
    X[0] = DSv[0]
    for i in range(1, L):
        X[i] = DSv[i] - AS[i] * X[i - 1]
    Rs = np.zeros(2 * NP)
    for r in range(L):
        for s_ in range(2 * NP):
            v = Bb[r, s_] * X[r]
            if r > 0:
                v += Ab[r, s_] * X[r - 1]
            if r < L - 1:
                v += Cb[r, s_] * X[r + 1]
            Rs[s_] = Db[r, s_] - v
        lo = (r - 1) // 2 if r > 0 else 0
        for j in range(N):
            Rd[r, j] = 0.0
        _contract(Rd[r], 1.0, Rs[:NP], lo, E, cloudy, Ddt, Dw0, Dcb, dB)
        if r > 0 and r < L - 1:
            _contract(Rd[r], 1.0, Rs[NP:], lo + 1, E, cloudy, Ddt, Dw0, Dcb, dB)
    for j in range(N):
        DS[L - 1, j] = Rd[L - 1, j] * XF[L - 1]
    for i in range(L - 2, -1, -1):
        c_ = C[i]
        x = XF[i]
        for j in range(N):
            DS[i, j] = (Rd[i, j] - c_ * DS[i + 1, j]) * x
    for j in range(N):
        Xd[0, j] = DS[0, j]
    for i in range(1, L):
        a_ = AS[i]
        for j in range(N):
            Xd[i, j] = DS[i, j] - a_ * Xd[i - 1, j]

    # ---------------- Toon table-3 coefficients and their dense tangents
    pos = X[0::2] + X[1::2]
    neg = X[0::2] - X[1::2]
    Gc = 1.0 / mu - lam
    Hc = gam * (lam + 1.0 / mu)
    Gv = Gc * pos; Hv = Hc * neg; Jv = Hc * pos; Kv = Gc * neg
    sG = np.zeros(NP)
    sH = np.zeros(NP)
    for i in range(nlay):
        gci = Gc[i]; hci = Hc[i]
        for j in range(N):
            pd = Xd[2 * i, j] + Xd[2 * i + 1, j]
            nd = Xd[2 * i, j] - Xd[2 * i + 1, j]
            Gd[i, j] = gci * pd
            Hd[i, j] = hci * nd
            Jd[i, j] = hci * pd
            Kd[i, j] = gci * nd
        for p in range(NP):
            sG[p] = -lam_d[i, p]
            sH[p] = gam_d[i, p] * (lam[i] + 1.0 / mu) + gam[i] * lam_d[i, p]
        _contract(Gd[i], pos[i], sG, i, E, cloudy, Ddt, Dw0, Dcb, dB)
        _contract(Hd[i], neg[i], sH, i, E, cloudy, Ddt, Dw0, Dcb, dB)
        _contract(Jd[i], pos[i], sH, i, E, cloudy, Ddt, Dw0, Dcb, dB)
        _contract(Kd[i], neg[i], sG, i, E, cloudy, Ddt, Dw0, Dcb, dB)

    # ---------------- angle sweeps
    sn = np.zeros(NP)
    sm = np.zeros(NP)
    ng, nt = ubar1.shape
    for ig in range(ng):
        for it in range(nt):
            wgt = ang_w[ig, it] * scale
            if wgt == 0.0:
                continue
            iu = ubar1[ig, it]
            for i in range(nlay):
                EA[i] = np.exp(-dt[i] / iu)
                EAM[i] = np.exp(-0.5 * dt[i] / iu)
            # downward
            et = np.exp(-tau_top / iu)
            fm = (1.0 - et) * Bv[0] * twopi
            for j in range(N):
                fm_d[j] = 0.0
            for p in range(NP):
                sn[p] = 0.0
            sn[0] = et * (rho / iu) * Bv[0] * twopi
            sn[3] = (1.0 - et) * twopi
            _contract(fm_d, 1.0, sn, 0, E, cloudy, Ddt, Dw0, Dcb, dB)
            for j in range(N):
                Jlev[0, j] -= wgt * fm_d[j]
            Flev[0] -= wgt * fm
            for i in range(nlay):
                ea = EA[i]
                eam = EAM[i]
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
                for p in range(NP):                    # d(new, mid)/d(primitive p of layer i)
                    u = U[i, p]
                    ea_d = -ea * u / iu
                    eam_d = -0.5 * eam * u / iu
                    cJ_d = ((ep_d[i, p] - ea_d) * dp - (ep[i] - ea) * lam_d[i, p] * iu) / dp**2
                    cK_d = ((ea_d - em_d[i, p]) * dmn - (ea - em[i]) * lam_d[i, p] * iu) / dmn**2
                    cJm_d = ((epm_d[i, p] - eam_d) * dp - (epm[i] - eam) * lam_d[i, p] * iu) / dp**2
                    cKm_d = ((emm_d[i, p] - eam_d) * (-dmn) + (emm[i] - eam) * lam_d[i, p] * iu) / dmn**2
                    sm[p] = (fm * eam_d + Jv[i] * cJm_d + Kv[i] * cKm_d
                             + s1_d[i, p] * q1m - s1[i] * eam_d
                             + s2_d[i, p] * q2m + s2[i] * (iu * eam_d + 0.5 * u))
                    sn[p] = (fm * ea_d + Jv[i] * cJ_d + Kv[i] * cK_d
                             + s1_d[i, p] * q1 - s1[i] * ea_d
                             + s2_d[i, p] * q2 + s2[i] * (iu * ea_d + u))
                if cloudy[i]:
                    n0 = sn[0]; n1 = sn[1]; n2 = sn[2]; m0 = sm[0]; m1 = sm[1]; m2 = sm[2]
                    for j in range(N):
                        e0 = E[0, i, j]; e1_ = E[1, i, j]; e2_ = E[2, i, j]
                        mid = fm_d[j] * eam + Jd[i, j] * cJm + Kd[i, j] * cKm + m0 * e0 + m1 * e1_ + m2 * e2_
                        new = fm_d[j] * ea + Jd[i, j] * cJ + Kd[i, j] * cK + n0 * e0 + n1 * e1_ + n2 * e2_
                        fm_d[j] = new
                        Jmid[i, j] -= wgt * mid
                        Jlev[i + 1, j] -= wgt * new
                else:
                    for j in range(N):
                        mid = fm_d[j] * eam + Jd[i, j] * cJm + Kd[i, j] * cKm
                        new = fm_d[j] * ea + Jd[i, j] * cJ + Kd[i, j] * cK
                        fm_d[j] = new
                        Jmid[i, j] -= wgt * mid
                        Jlev[i + 1, j] -= wgt * new
                for c in range(2):                     # local: columns i, i+1
                    j = i + c
                    dnew = sn[0] * Ddt[i, c] + sn[1] * Dw0[i, c] + sn[2] * Dcb[i, c] + sn[3 + c] * dB[j]
                    dmid = sm[0] * Ddt[i, c] + sm[1] * Dw0[i, c] + sm[2] * Dcb[i, c] + sm[3 + c] * dB[j]
                    fm_d[j] += dnew
                    Jmid[i, j] -= wgt * dmid
                    Jlev[i + 1, j] -= wgt * dnew
                fm = new_v
            # upward
            fp = (Bv[N - 1] + b1[nlay - 1] * iu) * twopi
            for j in range(N):
                fp_d[j] = 0.0
            for p in range(NP):
                sn[p] = b1_d[nlay - 1, p] * iu * twopi
            sn[4] += twopi
            _contract(fp_d, 1.0, sn, nlay - 1, E, cloudy, Ddt, Dw0, Dcb, dB)
            for j in range(N):
                Jlev[N - 1, j] += wgt * fp_d[j]
            Flev[N - 1] += wgt * fp
            for i in range(nlay - 1, -1, -1):
                ea = EA[i]
                eam = EAM[i]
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
                for p in range(NP):
                    u = U[i, p]
                    ea_d = -ea * u / iu
                    eam_d = -0.5 * eam * u / iu
                    cG_d = ((ep_d[i, p] * ea + ep[i] * ea_d) * dmn - (ep[i] * ea - 1.0) * lam_d[i, p] * iu) / dmn**2
                    cH_d = ((-em_d[i, p] * ea - em[i] * ea_d) * dp - (1.0 - em[i] * ea) * lam_d[i, p] * iu) / dp**2
                    cGm_d = ((ep_d[i, p] * eam + ep[i] * eam_d - epm_d[i, p]) * dmn
                             - (ep[i] * eam - epm[i]) * lam_d[i, p] * iu) / dmn**2
                    cHm_d = -((em_d[i, p] * eam + em[i] * eam_d - emm_d[i, p]) * dp
                              - (em[i] * eam - emm[i]) * lam_d[i, p] * iu) / dp**2
                    sm[p] = (fp * eam_d + Gv[i] * cGm_d + Hv[i] * cHm_d
                             + a1_d[i, p] * q1m - a1[i] * eam_d
                             + a2_d[i, p] * q2m + a2[i] * (0.5 * u - u * eam - (dt[i] + iu) * eam_d))
                    sn[p] = (fp * ea_d + Gv[i] * cG_d + Hv[i] * cH_d
                             + a1_d[i, p] * q1 - a1[i] * ea_d
                             + a2_d[i, p] * q2 + a2[i] * (-u * ea - (dt[i] + iu) * ea_d))
                if cloudy[i]:
                    n0 = sn[0]; n1 = sn[1]; n2 = sn[2]; m0 = sm[0]; m1 = sm[1]; m2 = sm[2]
                    for j in range(N):
                        e0 = E[0, i, j]; e1_ = E[1, i, j]; e2_ = E[2, i, j]
                        mid = fp_d[j] * eam + Gd[i, j] * cGm + Hd[i, j] * cHm + m0 * e0 + m1 * e1_ + m2 * e2_
                        new = fp_d[j] * ea + Gd[i, j] * cG + Hd[i, j] * cH + n0 * e0 + n1 * e1_ + n2 * e2_
                        fp_d[j] = new
                        Jmid[i, j] += wgt * mid
                        Jlev[i, j] += wgt * new
                else:
                    for j in range(N):
                        mid = fp_d[j] * eam + Gd[i, j] * cGm + Hd[i, j] * cHm
                        new = fp_d[j] * ea + Gd[i, j] * cG + Hd[i, j] * cH
                        fp_d[j] = new
                        Jmid[i, j] += wgt * mid
                        Jlev[i, j] += wgt * new
                for c in range(2):
                    j = i + c
                    dnew = sn[0] * Ddt[i, c] + sn[1] * Dw0[i, c] + sn[2] * Dcb[i, c] + sn[3 + c] * dB[j]
                    dmid = sm[0] * Ddt[i, c] + sm[1] * Dw0[i, c] + sm[2] * Dcb[i, c] + sm[3 + c] * dB[j]
                    fp_d[j] += dnew
                    Jmid[i, j] += wgt * dmid
                    Jlev[i, j] += wgt * dnew
                fp = new_v


@njit(cache=True, parallel=True)
def _thermal_jacobian_cloud(T, P, wno, dwni, DTAU, W0, COSB, dDTAU, dW0, dCOSB, gauss_wts, ubar1,
                            ang_w, surf_reflect, nthreads_blocks, cloudy, basis, coef, tau_c, w_c):
    """
    _thermal_jacobian_full plus a cloud that depends on every level: layer i's cloud optical
    depth, albedo and asymmetry move by sum_m basis[i, m, (0, 1, 2), w] * coef[i, m, j] with T_j
    (cloudy[i] layers only). The cloud is mixed with the gas as optics.compute_opacity mixes it:
    DTAU = DTAU_gas + tau_c, W0 = (W0_gas DTAU_gas + w_c tau_c) / DTAU, COSB = g_c, so
    dDTAU = dtau_c, dW0 = (w_c dtau_c + tau_c dw_c - W0 dtau_c) / DTAU, dCOSB = dg_c.
    DTAU, W0, COSB are the cloudy (mixed) properties; tau_c, w_c (nlay, nwno) the cloud's own.
    """
    nlevel = T.shape[0]
    nlay = nlevel - 1
    L = 2 * nlay
    nwno = wno.shape[0]
    ngauss = gauss_wts.shape[0]
    M = basis.shape[1]
    Bv = _blackbody_integrated(T, wno, dwni)
    dB = dplanck_integrated_dT(T, wno, dwni)
    nb = nthreads_blocks
    Jlev_b = np.zeros((nb, nlevel, nlevel))
    Jmid_b = np.zeros((nb, nlevel, nlevel))
    Flev_b = np.zeros((nb, nlevel))
    Fmid_b = np.zeros((nb, nlevel))
    for b in prange(nb):
        Rd = np.zeros((L, nlevel)); DS = np.zeros((L, nlevel)); Xd = np.zeros((L, nlevel))
        Gd = np.zeros((nlay, nlevel)); Hd = np.zeros((nlay, nlevel))
        Jd = np.zeros((nlay, nlevel)); Kd = np.zeros((nlay, nlevel))
        EA = np.zeros(nlay); EAM = np.zeros(nlay); fm_d = np.zeros(nlevel); fp_d = np.zeros(nlevel)
        Ec = np.zeros((3, nlay, nlevel))     # the cloud's own (tau, w, g) tangents at this wavenumber
        E = np.zeros((3, nlay, nlevel))      # the mixed (DTAU, W0, COSB) tangents at a gauss point
        for w in range(b, nwno, nb):
            for i in range(nlay):
                if cloudy[i]:
                    for q in range(3):
                        for j in range(nlevel):
                            acc = 0.0
                            for m in range(M):
                                acc += basis[i, m, q, w] * coef[i, m, j]
                            Ec[q, i, j] = acc
            for g in range(ngauss):
                for i in range(nlay):
                    if cloudy[i]:
                        tc = tau_c[i, w]
                        wd = w_c[i, w] - W0[i, w, g]
                        inv = 1.0 / DTAU[i, w, g]
                        for j in range(nlevel):
                            E[0, i, j] = Ec[0, i, j]
                            E[1, i, j] = (tc * Ec[1, i, j] + wd * Ec[0, i, j]) * inv
                            E[2, i, j] = Ec[2, i, j]
                _jac_cloud_one_wavelength(DTAU[:, w, g].copy(), W0[:, w, g].copy(), COSB[:, w, g].copy(),
                                          Bv[:, w].copy(), dB[:, w].copy(),
                                          dDTAU[:, w, g, :].copy(), dW0[:, w, g, :].copy(), dCOSB[:, w, g, :].copy(),
                                          E, cloudy, P[0], P[1], ubar1, ang_w, surf_reflect,
                                          Jlev_b[b], Jmid_b[b], gauss_wts[g] * dwni[w], Flev_b[b], Fmid_b[b],
                                          Rd, DS, Xd, Gd, Hd, Jd, Kd, EA, EAM, fm_d, fp_d)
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


def thermal_flux_jacobian_cloud(Atmosphere, OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Opagrid,
                                dDTAU, dW0, dCOSB, basis, coef, tau_c, w_c, T=None, nblocks=1, return_flux=False):
    """
    thermal_flux_jacobian_full with a cloud that depends on the whole profile, in one pass.
    The opacities are the cloudy (mixed) ones and dDTAU, dW0, dCOSB their local T-derivatives at
    fixed cloud, as for thermal_flux_jacobian_full. The cloud's own (opd, w0, g0) on the opacity
    grid are tau_c, w_c (nlayer, nwno; g0 enters only through basis); their derivatives are
    sum_m basis[i, m, :, w] * coef[i, m, j] with basis (nlayer, M, 3, nwno), coef (nlayer, M, nlevel).
    """
    T = np.ascontiguousarray(Atmosphere.t_level if T is None else T, dtype=float)
    P = np.ascontiguousarray(Atmosphere.p_level, dtype=float)
    ng, nt = Disco.ng, Disco.nt
    sym = 1.0 if nt == 1 else 1.0 / (2 * np.pi)
    ang_w = np.ascontiguousarray(np.outer(np.asarray(Disco.gweight, float), np.asarray(Disco.tweight, float)) * sym)
    ubar1 = np.ascontiguousarray(np.asarray(Disco.ubar1, float).reshape(ng, nt))
    sr = float(np.asarray(ScatteringPhase.surf_reflect).ravel()[0])
    c = np.ascontiguousarray
    basis, coef = c(basis, dtype=float), c(coef, dtype=float)
    cloudy = c(np.any(basis != 0, axis=(1, 2, 3)) & np.any(coef != 0, axis=(1, 2)))
    out = _thermal_jacobian_cloud(T, P, c(Opagrid.wno, dtype=float), c(Opagrid.delta_wno, dtype=float),
                                  c(OpacityNoEd.DTAU, dtype=float), c(OpacityWEd.W0_no_raman, dtype=float),
                                  c(OpacityNoEd.COSB, dtype=float), c(dDTAU), c(dW0), c(dCOSB),
                                  c(Opagrid.gauss_wts, dtype=float), ubar1, ang_w, sr, nblocks,
                                  cloudy, basis, coef, c(tau_c, dtype=float), c(w_c, dtype=float))
    return out if return_flux else out[:2]
