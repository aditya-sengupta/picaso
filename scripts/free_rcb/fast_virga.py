"""
Drop-ins for virga, swapped in by install() for this process only (the checkout is untouched):

* calc_optics, vectorized (same arguments, same results to rounding);
* eddysed, the condensate march, compiled: picaso.virga_tangent._march_gas with no tangent
  directions, for param='const' spheres with og_vfall and no virtual cloud, and condensates
  whose vapour pressure it has (PVAP_COEF); anything else falls back to virga's own eddysed.

virga's calc_optics loops over (layer, gas, radius bin, wavelength) in Python and takes ~1.5 s for
91 levels x 4 condensates x 196 wavelengths, which is most of a virga call. Here the wavelength
and radius loops are matrix products. install() swaps it into virga for this process only.
"""
import numpy as np
import virga.justdoit as vj

_original = vj.calc_optics


def calc_optics(nwave, qc, qt, rg, reff, ndz, radius, dr, qext, qscat, cos_qscat, sig, rmin, rmax,
                verbose=False):
    PI = np.pi
    nz, ngas = qc.shape
    opd_layer = np.zeros((nz, ngas))
    scat_gas = np.zeros((nz, nwave, ngas))
    ext_gas = np.zeros((nz, nwave, ngas))
    cqs_gas = np.zeros((nz, nwave, ngas))
    lsig = np.log(sig)
    out_of_grid = False
    for iz in range(nz):
        for igas in range(ngas):
            if ndz[iz, igas] > 0:
                out_of_grid |= (rg[iz, igas] < rmin) or (rg[iz, igas] > rmax)
                r2 = rg[iz, igas] ** 2 * np.exp(2 * lsig ** 2)
                opd_layer[iz, igas] = 2. * PI * r2 * ndz[iz, igas]
                e = np.exp(-np.log(radius / rg[iz, igas]) ** 2 / (2 * lsig ** 2))
                norm = ndz[iz, igas] / np.sum(dr / (np.sqrt(2. * PI) * radius * lsig) * e)
                pir2ndz = norm * PI * radius * (dr / (np.sqrt(2. * PI) * lsig)) * e
                scat_gas[iz, :, igas] = qscat[:, :, igas] @ pir2ndz
                ext_gas[iz, :, igas] = qext[:, :, igas] @ pir2ndz
                cqs_gas[iz, :, igas] = cos_qscat[:, :, igas] @ pir2ndz
    # sublayer kluge below each cloud base, as in virga
    for igas in range(ngas):
        has = np.nonzero(ext_gas[:, :, igas].sum(axis=1) > 0)[0]
        ibot = has[-1] if len(has) else 0
        if ibot >= nz - 3:
            print("Not doing sublayer as cloud deck at the bottom of pressure grid")
        else:
            for k, fac in ((1, 0.1), (2, 0.05), (3, 0.01)):
                opd_layer[ibot + k, igas] = opd_layer[ibot, igas] * fac
                scat_gas[ibot + k, :, igas] = scat_gas[ibot, :, igas] * fac
                ext_gas[ibot + k, :, igas] = ext_gas[ibot, :, igas] * fac
                cqs_gas[ibot + k, :, igas] = cqs_gas[ibot, :, igas] * fac
    scat, ext, cqs = scat_gas.sum(axis=2), ext_gas.sum(axis=2), cqs_gas.sum(axis=2)
    on = scat > 0
    opd = np.where(on, ext, 0.0)
    w0 = np.where(on, scat / np.where(on, ext, 1.0), 0.0)
    g0 = np.where(on, cqs / np.where(on, scat, 1.0), 0.0)
    opd_gas = np.cumsum(opd_layer, axis=0)
    if out_of_grid and verbose:
        print('Take caution in analyzing results: particle radii outside the .mieff grid.')
    return opd, w0, g0, opd_gas


_original_eddysed = vj.eddysed


def eddysed(t_top, p_top, t_mid, p_mid, condensibles, gas_mw, gas_mmr, rho_p, mw_atmos, gravity, kz, mixl,
            fsed, b, eps, scale_h, z_top, z_alpha, z_min, param, mh, sig, rmin, nrad, radius, d_molecule, eps_k,
            c_p_factor, aggregates, Df, N_mon, r_mon, k0, og_vfall=True, do_virtual=True, supsat=0,
            verbose=False):
    from picaso import virga_tangent as vt
    args = (t_top, p_top, t_mid, p_mid, condensibles, gas_mw, gas_mmr, rho_p, mw_atmos, gravity, kz, mixl,
            fsed, b, eps, scale_h, z_top, z_alpha, z_min, param, mh, sig, rmin, nrad, radius, d_molecule, eps_k,
            c_p_factor, aggregates, Df, N_mon, r_mon, k0)
    if (param != 'const' or aggregates or not og_vfall or do_virtual
            or any(g not in vt.PVAP_COEF for g in condensibles)):
        return _original_eddysed(*args, og_vfall=og_vfall, do_virtual=do_virtual, supsat=supsat, verbose=verbose)
    c = lambda a: np.ascontiguousarray(a, dtype=float)
    nz, ngas = len(t_mid), len(condensibles)
    qc, qt, rg, reff, ndz = (np.zeros((nz, ngas)) for _ in range(5))
    qc_path, z_cld_out = np.zeros(ngas), np.zeros(ngas)
    lnsig2 = 0.5 * np.log(sig) ** 2
    e0 = np.zeros((nz, 0))
    for i, gas in enumerate(condensibles):
        A_, B_, CP_, CM_ = vt.PVAP_COEF[gas]
        res = vt._march_gas(c(t_top), c(p_top), c(t_mid), e0, np.zeros((nz + 1, 0)), c(kz), e0, c(mixl), c(p_mid),
                            vt.R_GAS / mw_atmos, float(gravity), float(mw_atmos), float(gas_mw[i]),
                            float(gas_mmr[i]), float(rho_p[i]), A_, B_, CP_, CM_ * np.log10(mh), float(supsat),
                            float(fsed), lnsig2, c(radius), vt.NSUB_MAX, c(z_top))
        if res[5] != 0:
            return _original_eddysed(*args, og_vfall=og_vfall, do_virtual=do_virtual, supsat=supsat,
                                     verbose=verbose)
        rg[:, i], ndz[:, i], qc[:, i] = res[0], res[1], res[2]
        qt[:, i] = res[6]
        reff[:, i] = rg[:, i] * np.exp(5 * lnsig2)
        z_cld_out[i] = res[7]
        qc_path[i] = np.sum(qc[:, i] * (p_top[1:] - p_top[:-1]) / gravity)
    return qc, qt, rg, reff, ndz, qc_path, mixl, z_cld_out


def install():
    vj.calc_optics = calc_optics
    vj.eddysed = eddysed
