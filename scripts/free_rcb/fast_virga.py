"""
A vectorized drop-in for virga.justdoit.calc_optics (same arguments, same results to rounding).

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


def install():
    vj.calc_optics = calc_optics
