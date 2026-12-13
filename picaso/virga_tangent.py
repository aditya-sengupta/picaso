"""
Forward sensitivities (tangent-linear model) of a self-consistent virga cloud with respect to
the temperature profile, for the cloud's columns of the RCE Jacobian (rcb_nlp.CoupledFluxResidual).

virga's eddysed marches each condensate up from the bottom of the grid, solving

    dq_t/dz = -f_sed q_c / L,   q_c = max(0, q_t - q_vs(T)),   L = H (the mixing length),

over sublayers in which q_vs is held at its sublayer-midpoint value. Over a sublayer the ODE is
linear, and virga integrates it exactly:

    q_t,top = q_vs + (q_t,bot - q_vs) E,   E = exp(-f_sed dz / L) = (p_top/p_bot)^f_sed,

since dz/L = d ln p. This is the forward-sensitivity method for ODEs applied to virga's own
discretization: the sensitivity s = dq_t/dT_k obeys the variational equation of each step,

    s_top = E s_bot + (1 - E) dq_vs/dT_k,

which is the exact derivative of the step (E does not depend on T). Every T_k (and every
level's Kzz) is propagated at once: each scalar carries a tangent vector over the K input
directions. On top of the march, per condensing sublayer:

  * the fall-speed radius r_w solves v_fall(r_w; T, p) = w = Kzz / L; implicit
    differentiation gives d ln r_w = (d ln w - sum_x (dlnv/dlnx) d ln x) / (dlnv/dlnr);
  * the power-law exponent alpha is virga's one-parameter least-squares fit of ln v_fall(r)
    against ln(r / r_w), whose closed form alpha = sum(x y) / sum(x^2) is differentiated directly;
  * r_g = f_sed^(1/alpha) r_w exp(-(alpha + 6) ln^2(sigma)/2) and n dz follow algebraically.

The layer's (r_g, N dz) for each condensate then set the Mie optics (lognormal over virga's
radius grid); their tangents are linear in d ln r_g and d ln(N dz). The output is in a factored
form: for each layer j, condensate g and parameter p in (ln r_g, ln N dz), the derivative of the
layer's (opd, w0, g0) spectrum with respect to that parameter ("basis"), and the parameter's
tangent over the K input directions ("coef"). A layer's cloud spectrum moves in at most
2 x n_condensates directions, which is what lets the flux side be done in a handful of kernel
calls instead of one per level.

Kzz enters through w = Kzz/L; its own temperature dependence (PICASO's get_kzz: mixing length
theory, fed by the convective flux) is in kzz_tangent.

Assumptions (checked by the caller or asserted): param='const', spherical particles,
og_vfall=True, latent_heat=False, gas abundances fixed (their mmw dependence is dropped), and
no virtual cloud below the grid. The sublayer count virga picks in each layer is held fixed,
as is the set of condensing sublayers: the derivative is that of the piecewise-smooth map virga
evaluates, on the piece the current T is on.
"""
import numpy as np

R_GAS = 8.3143e7
AVOGADRO = 6.02e23
K_BOLTZ = R_GAS / AVOGADRO
NSUB_MAX = 128


# ---------------------------------------------------------------------------------------------
# setup shared by every call: condensate properties and Mie tables, loaded once
# ---------------------------------------------------------------------------------------------

class VirgaSetup:
    """The parts of a virga run that do not depend on T: gases, Mie tables, radius grid."""

    def __init__(self, condensates, directory, fsed=1.0, mh=1.0, sig=2.0, supsat=0.0,
                 kz_min=1e5, param='const', latent_heat=False, aggregates=False,
                 do_virtual=False, gas_mmr=None, **ignored):
        import virga.justdoit as vj
        from virga import gas_properties, pvaps
        if param != 'const' or latent_heat or aggregates:
            raise NotImplementedError("virga tangent: param='const', latent_heat=False, spheres only")
        self.vj, self.pvaps = vj, pvaps
        self.condensates = list(condensates)
        self.fsed, self.mh, self.sig, self.supsat, self.kz_min = float(fsed), mh, float(sig), supsat, kz_min
        self.do_virtual = do_virtual
        self.gas_mmr_in = gas_mmr or {g: None for g in self.condensates}
        self._gas_properties = gas_properties
        ngas = len(self.condensates)
        for i, g in enumerate(self.condensates):
            qe, qs, cq, nwave, radius, wave = vj.get_mie(g, directory, False, None)
            if i == 0:
                nr = len(radius)
                rmin, rmax = np.min(radius), np.max(radius)
                logspace = not (((radius[2] - radius[1]) - (radius[1] - radius[0])) < 1e-10)
                radius, _, _, dr = vj.get_r_grid(rmin, rmax, nr, logspace)
                self.qext = np.zeros((nwave, nr, ngas))
                self.qscat = np.zeros((nwave, nr, ngas))
                self.cos_qscat = np.zeros((nwave, nr, ngas))
                self.radius, self.dr, self.rmin, self.rmax = radius, dr, rmin, rmax
                self.wave, self.nwave = np.asarray(wave, dtype=float).reshape(nwave, -1)[:, 0], nwave
            self.qext[:, :, i], self.qscat[:, :, i], self.cos_qscat[:, :, i] = qe, qs, cq

    def gases(self, mmw):
        out = []
        for g in self.condensates:
            mw, mmr, rho_p = getattr(self._gas_properties, g)(mmw, mh=self.mh, gas_mmr=self.gas_mmr_in[g])
            out.append((g, mw, mmr, rho_p))
        return out

    def pvap(self, gas, t, p):
        f = getattr(self.pvaps, gas)
        if gas in ('Mg2SiO4', 'CaTiO3', 'CaAl12O19', 'FakeHaze', 'H2SO4', 'KhareHaze',
                   'SteamHaze300K', 'SteamHaze400K'):
            return f(t, p, mh=self.mh)
        return f(t, mh=self.mh)

    def dlnpvap_dt(self, gas, t, p):
        """d ln p_vap / dT by complex step (exact to rounding for these closed forms)."""
        h = 1e-20 * t
        return np.imag(np.log(self.pvap(gas, t + 1j * h, p))) / h


# ---------------------------------------------------------------------------------------------
# fall speed of spheres (virga.root_functions.vfall with aggregates=False), complex-step safe
# ---------------------------------------------------------------------------------------------

def _vfall(r, grav, mw_atmos, mfp, visc, t, p, rhop):
    knudsen = mfp / r
    rho_atmos = p / ((R_GAS / mw_atmos) * t)
    free = np.real(knudsen) > 10
    sound_speed = np.sqrt(3 * 1.38e-16 * t / (mw_atmos / 6.02e23))
    v_free = ((2.0 / 3.0) * grav * rhop / (sound_speed * rho_atmos)) * r
    beta = 1. + knudsen * (1.257 + 0.4 * np.exp(-1.1 / knudsen))
    v_cont = (2.0 * beta * grav * r ** 2 * rhop / (9.0 * visc)) * \
        (1.0 + (0.45 * grav * r ** 3 * rho_atmos * rhop / (54.0 * visc ** 2)) ** (2.0 / 5.0)) ** (-5.0 / 4.0)
    return np.where(free, v_free, v_cont)


def _dlnv(r, grav, mw_atmos, mfp, visc, t, p, rhop):
    """ln v_fall and its log-derivatives with respect to r, t, mfp, visc (complex step)."""
    h = 1e-20
    v = _vfall(r, grav, mw_atmos, mfp, visc, t, p, rhop)
    # the four complex-step perturbations in one evaluation: A[i] perturbs argument i
    A = np.repeat(np.asarray(np.broadcast_arrays(r, mfp, visc, t), dtype=complex)[None], 4, axis=0)
    A[np.arange(4), np.arange(4)] *= 1 + 1j * h
    d = np.imag(np.log(_vfall(A[:, 0], grav, mw_atmos, A[:, 1], A[:, 2], A[:, 3], p, rhop))) / h
    return np.log(v), list(d)      # [dlnv/dlnr, dlnv/dlnmfp, dlnv/dlnvisc, dlnv/dlnt]


# ---------------------------------------------------------------------------------------------
# eddysed with tangents
# ---------------------------------------------------------------------------------------------

def _calc_qc_value(S, gas, gas_mw, rho_p, t_sub, p_sub, r_atmos, r_cloud, q_below, mixl, dz,
                   grav, mw_atmos, mfp, visc, w_convect, need=True):
    """virga.calc_qc (param='const', spheres): values, plus what the tangent pass needs
    (need=False: values only, no complex-step derivatives)."""
    from scipy import optimize
    from virga.root_functions import vfall_find_root
    pvap = S.pvap(gas, t_sub, p_sub)
    fs = S.supsat + 1
    rho_atmos = p_sub / (r_atmos * t_sub)
    qvs = fs * pvap / (r_cloud * t_sub) / rho_atmos
    if q_below < qvs:
        return dict(cond=False, qt_top=q_below, qc=0.0, reff=0.0, ndz=0.0)
    E = np.exp(-S.fsed * dz / mixl)
    qt_top = qvs + (q_below - qvs) * E
    qt_layer = 0.5 * (q_below + qt_top)
    qc = max(0., qt_layer - qvs)
    rlo, rhi = 1.e-8, 1.0
    while True:
        try:
            rw = optimize.brentq(vfall_find_root, rlo, rhi,       # as root_scalar's brentq, minus its wrapper
                                 args=(grav, mw_atmos, mfp, visc, t_sub, p_sub, rho_p, w_convect,
                                       False, 0, 0, 0, 0))
            break
        except ValueError:
            rhi *= 10
            if rhi > 1e10:
                raise
    lnsig2 = 0.5 * np.log(S.sig) ** 2
    if need:
        lnv, dv = _dlnv(S.radius, grav, mw_atmos, mfp, visc, t_sub, p_sub, rho_p)
    else:
        lnv = np.log(_vfall(S.radius, grav, mw_atmos, mfp, visc, t_sub, p_sub, rho_p))
        dv = [np.zeros_like(lnv)] * 4
    x = np.log(S.radius / rw)
    y = lnv - np.log(w_convect)
    alpha = np.dot(x, y) / np.dot(x, x)
    rg = S.fsed ** (1. / alpha) * rw * np.exp(-(alpha + 6) * lnsig2)
    reff = rg * np.exp(5 * lnsig2)
    ndz = 3 * rho_atmos * qc * dz / (4 * np.pi * rho_p * rg ** 3) * np.exp(-9 * lnsig2)
    dw = _dlnv(rw, grav, mw_atmos, mfp, visc, t_sub, p_sub, rho_p)[1] if need else (1.0, 0.0, 0.0, 0.0)
    return dict(cond=True, qt_top=qt_top, qc=qc, reff=reff, ndz=ndz, qvs=qvs, E=E, rw=rw,
                alpha=alpha, rg=rg, x=x, y=y, dv=dv, dw=dw, lnsig2=lnsig2)


def eddysed_tangent(S, t_level, p_level_bar, kz_level, grav_cgs, mmw, dT, dkz):
    """
    virga's cloud at (t_level, kz_level) and its tangents.

    dT, dkz: (nlevel, K) input tangents of the level temperatures and level Kzz (the K
    directions are usually the K = nlevel unit vectors in T; K = 0 gives the values alone,
    without the derivative work). Returns a dict with, per layer and
    condensate, rg and ndz, the tangents dlnrg, dlnndz (nlayer, ngas, K), and the opd/w0/g0
    spectra (nlayer, nwave), virga's own output to rounding.
    """
    vj = S.vj
    t_level = np.asarray(t_level, dtype=float)
    K = dT.shape[1]
    nlev = len(t_level)
    nz = nlev - 1
    p_level = np.asarray(p_level_bar, dtype=float) * 1e6

    # Kzz as virga reads it from PICASO's dataframe: clipped at kz_min, averaged onto layers
    kz_level = np.asarray(kz_level, dtype=float)
    clip = kz_level < S.kz_min
    kzl = np.where(clip, S.kz_min, kz_level)
    dkzl = np.where(clip[:, None], 0.0, dkz)
    kz = 0.5 * (kzl[1:] + kzl[:-1])
    dkz_lay = 0.5 * (dkzl[1:] + dkzl[:-1])

    # Atmosphere.get_atmo_parameters
    r_atmos = R_GAS / mmw
    dlnp_l = np.log(p_level[1:] / p_level[:-1])
    p_mid = 0.5 * (p_level[1:] + p_level[:-1])
    cmid = np.log(p_level[1:] / p_mid) / dlnp_l             # t_mid = t[1:] + cmid (t[:-1] - t[1:])
    t_mid = t_level[1:] + cmid * (t_level[:-1] - t_level[1:])
    dt_mid = (1 - cmid)[:, None] * dT[1:] + cmid[:, None] * dT[:-1]
    scale_h = r_atmos * t_mid / grav_cgs
    mixl = scale_h
    lnsig2 = 0.5 * np.log(S.sig) ** 2

    gases = S.gases(mmw)
    ngas = len(gases)
    rg_out = np.zeros((nz, ngas)); ndz_out = np.zeros((nz, ngas)); qc_out = np.zeros((nz, ngas))
    dlnrg = np.zeros((nz, ngas, K)); dlnndz = np.zeros((nz, ngas, K))

    for ig, (gas, gas_mw, gas_mmr, rho_p) in enumerate(gases):
        r_cloud = R_GAS / gas_mw
        if S.do_virtual:
            t_bot, p_bot = t_level[-1], p_level[-1]
            qvs = (S.supsat + 1) * gas_mw / mmw * S.pvap(gas, t_bot, p_bot) / p_bot
            if qvs <= gas_mmr:
                raise NotImplementedError("virga tangent: virtual cloud below the grid (do_virtual)")
        q_below, dq_below = gas_mmr, np.zeros(K)
        for iz in range(nz - 1, -1, -1):
            t_top, t_bot = t_level[iz], t_level[iz + 1]
            p_top, p_bot = p_level[iz], p_level[iz + 1]
            dp_layer = p_bot - p_top
            dlnp = np.log(p_bot / p_top)
            dtdlnp = (t_top - t_bot) / dlnp
            tm = t_mid[iz]
            n_atmos = p_mid[iz] / (K_BOLTZ * tm)
            mfp = 1. / (np.sqrt(2.) * n_atmos * np.pi * 2.827e-8 ** 2)
            visc = (5. / 16. * np.sqrt(np.pi * K_BOLTZ * tm * (mmw / AVOGADRO)) /
                    (np.pi * 2.827e-8 ** 2) / (1.22 * (tm / 59.7) ** (-0.16)))
            w_convect = kz[iz] / mixl[iz]
            sh = r_atmos * tm / grav_cgs

            # adaptive sublayer count, exactly as virga.layer
            nsub = 1
            while True:
                subs = []
                qt_bot_sub, p_bot_sub = q_below, p_bot
                dp_sub = dp_layer / nsub
                opd_layer = 0.
                for isub in range(nsub):
                    p_top_sub = p_bot_sub - dp_sub
                    dz_sub = sh * np.log(p_bot_sub / p_top_sub)
                    p_sub = 0.5 * (p_bot_sub + p_top_sub)
                    t_sub = t_bot + np.log(p_bot / p_sub) * dtdlnp
                    o = _calc_qc_value(S, gas, gas_mw, rho_p, t_sub, p_sub, r_atmos, r_cloud,
                                       qt_bot_sub, mixl[iz], dz_sub, grav_cgs, mmw, mfp, visc, w_convect,
                                       need=K > 0)
                    o.update(p_sub=p_sub, t_sub=t_sub, dz=dz_sub, dp=dp_sub,
                             bsub=np.log(p_bot / p_sub) / dlnp, q_in=qt_bot_sub)
                    if o['reff'] > 0.:
                        opd_layer += 1.5 * o['qc'] * dp_sub / grav_cgs / (rho_p * o['reff'])
                    subs.append(o)
                    qt_bot_sub, p_bot_sub = o['qt_top'], p_top_sub
                if nsub == 1:
                    opd_test = opd_layer
                elif opd_layer == 0. or nsub >= NSUB_MAX:
                    break
                elif abs(1. - opd_test / opd_layer) <= 1e-2:
                    break
                else:
                    opd_test = opd_layer
                nsub *= 2

            # tangent pass over the final sublayers
            dlnt_mid = dt_mid[iz] / tm
            dlnmfp = dlnt_mid                      # mfp ~ T / p at the layer midpoint
            dlnvisc = 0.66 * dlnt_mid              # visc ~ T^0.5 / T^-0.16
            dlnw = dkz_lay[iz] / kz[iz] - dlnt_mid  # w = Kzz / (R T / g)
            qc_acc = opd_acc = ndz_acc = 0.
            dqc_acc = np.zeros(K); dopd_acc = np.zeros(K); dndz_acc = np.zeros(K)
            dq = dq_below
            for o in subs:
                if not o['cond']:
                    continue                        # q_t passes through: dq unchanged
                b = o['bsub']
                dt_sub = (1 - b) * dT[iz + 1] + b * dT[iz]
                dlnt_sub = dt_sub / o['t_sub']
                dqvs = (o['qvs'] * S.dlnpvap_dt(gas, o['t_sub'], o['p_sub']) * dt_sub) if K else dt_sub
                E = o['E']
                dq_top = E * dq + (1 - E) * dqvs                       # variational equation
                dqc = 0.5 * (dq + dq_top) - dqvs
                er, em, ev, et = o['dw']                                # at r = r_w
                dlnrw = (dlnw - em * dlnmfp - ev * dlnvisc - et * dlnt_sub) / er
                vr, vm, vv, vt = o['dv']                                # at every grid radius
                x, y, alpha = o['x'], o['y'], o['alpha']
                dy = np.outer(vm, dlnmfp) + np.outer(vv, dlnvisc) + np.outer(vt, dlnt_sub) - dlnw
                sxx = np.dot(x, x)
                # dx_j = -dlnrw for every j
                dalpha = (x @ dy - np.sum(y) * dlnrw + 2 * alpha * np.sum(x) * dlnrw) / sxx
                dlnrg_s = -np.log(S.fsed) / alpha ** 2 * dalpha + dlnrw - lnsig2 * dalpha
                # ndz = 3 rho qc dz / (4 pi rho_p rg^3) e^{-9 lnsig2};  rho ~ 1/t_sub, dz ~ t_mid
                kq = o['ndz'] / o['qc'] if o['qc'] > 0 else (
                    3 * o['p_sub'] / (r_atmos * o['t_sub']) * o['dz'] /
                    (4 * np.pi * rho_p * o['rg'] ** 3) * np.exp(-9 * lnsig2))
                dndz_s = kq * dqc + o['ndz'] * (-dlnt_sub + dlnt_mid - 3 * dlnrg_s)
                w_opd = 1.5 * o['dp'] / grav_cgs / (rho_p * o['reff'])
                qc_acc += o['qc'] * o['dp'] / grav_cgs
                dqc_acc += dqc * o['dp'] / grav_cgs
                opd_acc += w_opd * o['qc']
                dopd_acc += w_opd * (dqc - o['qc'] * dlnrg_s)
                ndz_acc += o['ndz']
                dndz_acc += dndz_s
                dq = dq_top
            q_below, dq_below = subs[-1]['qt_top'], dq
            if opd_acc > 0:
                reff_l = 1.5 * qc_acc / (rho_p * opd_acc)
                rg_out[iz, ig] = reff_l * np.exp(-5 * lnsig2)
                dlnrg[iz, ig] = dqc_acc / qc_acc - dopd_acc / opd_acc
                ndz_out[iz, ig] = ndz_acc
                dlnndz[iz, ig] = dndz_acc / ndz_acc if ndz_acc > 0 else 0.
                qc_out[iz, ig] = qc_acc * grav_cgs / dp_layer
    out = dict(rg=rg_out, ndz=ndz_out, qc=qc_out, dlnrg=dlnrg, dlnndz=dlnndz,
               pressure=p_mid / 1e6, wave=S.wave)
    out.update(optics_tangent(S, rg_out, ndz_out))
    return out


def optics_tangent(S, rg, ndz):
    """
    virga.calc_optics (as in fast_virga) plus, for each layer j, condensate g and parameter
    p in (ln rg, ln ndz) of layer src[j, g], the derivative of layer j's (opd, w0, g0).

    Returns opd, w0, g0 (nz, nwave); basis (nz, ngas, 2, 3, nwave); src (nz, ngas) — the layer
    whose parameters drive layer j's condensate g (j itself, or the cloud base it was copied
    from by virga's sublayer patch below each cloud base).
    """
    nz, ngas = rg.shape
    nw = S.nwave
    radius, dr = S.radius, S.dr
    lsig = np.log(S.sig)
    X = np.zeros((nz, ngas, 3, nw))      # (ext, scat, cqs) of each condensate
    D = np.zeros((nz, ngas, 3, nw))      # their derivative with respect to ln rg
    for iz in range(nz):
        for ig in range(ngas):
            if ndz[iz, ig] > 0:
                u = np.log(radius / rg[iz, ig]) / lsig ** 2
                e = np.exp(-np.log(radius / rg[iz, ig]) ** 2 / (2 * lsig ** 2))
                wts = dr / (np.sqrt(2. * np.pi) * radius * lsig) * e
                norm = ndz[iz, ig] / np.sum(wts)
                ubar = np.dot(wts, u) / np.sum(wts)
                pir2ndz = norm * np.pi * radius * (dr / (np.sqrt(2. * np.pi) * lsig)) * e
                dp = pir2ndz * (u - ubar)
                for k, q in enumerate((S.qext, S.qscat, S.cos_qscat)):
                    X[iz, ig, k] = q[:, :, ig] @ pir2ndz
                    D[iz, ig, k] = q[:, :, ig] @ dp
    src = np.tile(np.arange(nz)[:, None], (1, ngas))
    for ig in range(ngas):
        has = np.nonzero(X[:, ig, 0].sum(axis=1) > 0)[0]
        ibot = has[-1] if len(has) else 0
        if ibot < nz - 3:
            for k, fac in ((1, 0.1), (2, 0.05), (3, 0.01)):
                X[ibot + k, ig] = X[ibot, ig] * fac
                D[ibot + k, ig] = D[ibot, ig] * fac
                src[ibot + k, ig] = ibot
    ext, scat, cqs = X[:, :, 0].sum(axis=1), X[:, :, 1].sum(axis=1), X[:, :, 2].sum(axis=1)
    on = scat > 0
    safe_e, safe_s = np.where(on, ext, 1.0), np.where(on, scat, 1.0)
    opd = np.where(on, ext, 0.0)
    w0 = np.where(on, scat / safe_e, 0.0)
    g0 = np.where(on, cqs / safe_s, 0.0)
    basis = np.zeros((nz, ngas, 2, 3, nw))
    for p, T_ in enumerate((D, X)):          # p = 0: d/d ln rg, p = 1: d/d ln ndz (= X itself)
        de, ds, dc = T_[:, :, 0], T_[:, :, 1], T_[:, :, 2]
        basis[:, :, p, 0] = np.where(on[:, None], de, 0.0)
        basis[:, :, p, 1] = np.where(on[:, None], (ds - w0[:, None] * de) / safe_e[:, None], 0.0)
        basis[:, :, p, 2] = np.where(on[:, None], (dc - g0[:, None] * ds) / safe_s[:, None], 0.0)
    return dict(opd=opd, w0=w0, g0=g0, basis=basis, src=src)


def coefficients(out):
    """coef (nz, ngas, 2, K): tangent of the parameters that drive each layer's condensate."""
    src = out['src']
    ig = np.arange(src.shape[1])[None, :]
    return np.stack([out['dlnrg'][src, ig], out['dlnndz'][src, ig]], axis=2)


def dense_tangent(out):
    """d(opd, w0, g0)/dx as (3, nz, nwave, K), for checks."""
    c = coefficients(out)
    return np.einsum('jgpqw,jgpk->qjwk', out['basis'], c)


# ---------------------------------------------------------------------------------------------
# PICASO's mixing-length Kzz (climate.get_kzz) with tangents
# ---------------------------------------------------------------------------------------------

def kzz_tangent(grav, tidal, flux_net_ir_layer, f_sum, Adiabat, nstr, t_level, p_level_bar,
                mmw_layer, dtdp, dT, dflux_layer, df_sum, grad_fn):
    """
    climate.get_kzz (moist=False) and its tangent. dT (nlevel, K), dflux_layer (nlevel, K) =
    d(flux_net_ir_layer), df_sum (K,) = d(sum of the top upward thermal flux). mmw is held fixed;
    the averaging windows in the radiative zone (picked by argmin on heights) are held fixed.
    """
    T = np.asarray(t_level, dtype=float)
    P = np.asarray(p_level_bar, dtype=float)
    K = dT.shape[1]
    nlevel = len(T)
    nz = nlevel - 1
    grav_cgs = grav * 1e2
    p_cgs = P * 1e6
    r_atmos = 8.3143e7 / np.asarray(mmw_layer, dtype=float)
    p_layer = np.sqrt(p_cgs[1:] * p_cgs[:-1])
    t_layer = 0.5 * (T[1:] + T[:-1])
    dt_layer = 0.5 * (dT[1:] + dT[:-1])
    p_layer_bar = np.sqrt(P[1:] * P[:-1])
    sigmab = 0.56687e-4
    target_teff = (abs(tidal[0]) / sigmab) ** 0.25
    flx_min = sigmab * ((target_teff * 0.05) ** 4)

    chf = np.zeros(nlevel); dchf = np.zeros((nlevel, K))
    chf[nz - 1] = f_sum; dchf[nz - 1] = df_sum
    for iz in range(nz - 2, -1, -1):
        chf[iz] = f_sum - flux_net_ir_layer[iz]
        dchf[iz] = df_sum - dflux_layer[iz]
        ratio_min = (1. / 3.) * p_layer[iz] / p_layer[iz + 1]
        if chf[iz] < ratio_min * chf[iz + 1]:
            chf[iz] = ratio_min * chf[iz + 1]
            dchf[iz] = ratio_min * dchf[iz + 1]
    f_target = abs(tidal[0])
    f_actual = chf[nz - 1]
    ratio = f_target / f_actual
    dlnratio = -df_sum / f_actual
    for iz in range(nz - 1, -1, -1):
        v = chf[iz] * ratio
        if v > flx_min:
            dchf[iz] = ratio * dchf[iz] + v * dlnratio
            chf[iz] = v
        else:
            chf[iz] = flx_min
            dchf[iz] = 0.

    lapse_ratio = np.zeros(nz); dlr = np.zeros((nz, K))
    lnP = np.log(P)
    for j in range(nz):
        g, _ = grad_fn(t_layer[j], p_layer_bar[j], Adiabat)
        h = 1e-6 * t_layer[j]
        dg = (grad_fn(t_layer[j] + h, p_layer_bar[j], Adiabat)[0] -
              grad_fn(t_layer[j] - h, p_layer_bar[j], Adiabat)[0]) / (2 * h)
        x = dtdp[j] / g
        if x < 1.0:
            ddtdp = (dT[j] / T[j] - dT[j + 1] / T[j + 1]) / (lnP[j] - lnP[j + 1])
            lapse_ratio[j] = x
            dlr[j] = (ddtdp - x * dg * dt_layer[j]) / g
        else:
            lapse_ratio[j] = 1.0
    rho_atmos = p_layer / (r_atmos * t_layer)
    c_p = (7. / 2.) * r_atmos
    scale_h = r_atmos * t_layer / grav_cgs
    m = np.maximum(0.1, lapse_ratio)
    dm = np.where((lapse_ratio > 0.1)[:, None], dlr, 0.0)
    mixl = m * scale_h
    kz = (1. / 3.) * scale_h * (mixl / scale_h) ** (4. / 3.) * ((r_atmos * chf[:-1]) / (rho_atmos * c_p)) ** (1. / 3.)
    # kz ~ t^(4/3) m^(4/3) chf^(1/3)
    with np.errstate(divide='ignore', invalid='ignore'):
        dlnchf = np.where(chf[:-1, None] > 0, dchf[:-1] / chf[:-1, None], 0.0)
    dkz = kz[:, None] * ((4. / 3.) * dt_layer / t_layer[:, None] + (4. / 3.) * dm / m[:, None]
                         + (1. / 3.) * dlnchf)
    kz = np.append(kz, kz[-1])
    dkz = np.vstack([dkz, dkz[-1:]])

    dz = scale_h[1:] * (np.log((p_layer[:-1] / 1e6) / (p_layer[1:] / 1e6)))
    z = np.zeros(nlevel - 1)
    z[0] = dz[0]
    for i in range(1, nlevel - 2):
        z[i] = z[i - 1] + dz[i]

    def windows(lo, hi):
        vals, ders = [], []
        for i in range(lo, hi):
            above = np.abs(i - (np.abs(z - (z[i] + 2 * scale_h[i]))).argmin())
            below = np.abs(i - (np.abs(z - (z[i] - 2 * scale_h[i]))).argmin())
            s, e = np.maximum(lo, i - above), np.minimum(hi, i + below)
            vals.append(np.mean(kz[s:e])); ders.append(np.mean(dkz[s:e], axis=0))
        return np.array(vals), np.array(ders).reshape(len(vals), K)
    ku, dku = windows(nstr[0], nstr[1])
    if nstr[3] != 0:
        kz[nstr[0]:nstr[1]] = ku; dkz[nstr[0]:nstr[1]] = dku
        kl, dkl = windows(nstr[3], nstr[4])
        kz[nstr[3]:nstr[4]] = kl; dkz[nstr[3]:nstr[4]] = dkl
    else:
        kz[nstr[0]:nstr[1]] = ku; dkz[nstr[0]:nstr[1]] = dku
    return kz, dkz
