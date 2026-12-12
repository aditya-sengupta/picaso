# %%
# Where the time goes inside one thermal get_fluxes call (the residual the RCE solver evaluates).
# Times PICASO's get_fluxes as a whole, then each stage of get_thermal_1d separately: the stages are
# copied verbatim into their own numba functions so each can be timed from Python on real inputs.
#
# usage: python profile_get_fluxes.py [--model 1000,1000]
import argparse
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from numba import njit
from reference_models import load_initial_guess, make_bundle, opacity_ck
from picaso.rcb_nlp import FluxResidual
from picaso.climate import get_fluxes, replace_temp
from picaso.fluxes import blackbody_integrated, setup_tri_diag, tri_diag_solve, get_thermal_1d, slice_gt
from picaso.disco import compress_thermal


def best(f, n=20):
    f()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))


@njit(cache=False)
def coefficients(all_b, dtau, w0, cosb):
    mu1 = 0.5
    b0 = all_b[0:-1, :]
    b1 = (all_b[1:, :] - b0) / dtau
    g1 = 2.0 - w0 * (1 + cosb); g2 = w0 * (1 - cosb)
    lamda = np.sqrt(g1 ** 2 - g2 ** 2)
    gama = (g1 - lamda) / g2
    g1_plus_g2 = 1.0 / (g1 + g2)
    c_plus_up = 2 * np.pi * mu1 * (b0 + b1 * g1_plus_g2)
    c_minus_up = 2 * np.pi * mu1 * (b0 - b1 * g1_plus_g2)
    c_plus_down = 2 * np.pi * mu1 * (b0 + b1 * dtau + b1 * g1_plus_g2)
    c_minus_down = 2 * np.pi * mu1 * (b0 + b1 * dtau - b1 * g1_plus_g2)
    exptrm = slice_gt(lamda * dtau, 35.0)
    exptrm_positive = np.exp(exptrm)
    exptrm_minus = 1.0 / exptrm_positive
    return b0, b1, lamda, gama, c_plus_up, c_minus_up, c_plus_down, c_minus_down, exptrm, exptrm_positive, exptrm_minus


@njit(cache=False)
def tri_solves(A, B, C, D, nlayer, nwno):
    positive = np.zeros((nlayer, nwno)); negative = np.zeros((nlayer, nwno))
    L = nlayer + nlayer
    for w in range(nwno):
        X = tri_diag_solve(L, A[:, w], B[:, w], C[:, w], D[:, w])
        positive[:, w] = X[::2] + X[1::2]
        negative[:, w] = X[::2] - X[1::2]
    return positive, negative


@njit(cache=False)
def angle_loop(numg, numt, nlevel, nwno, ubar1, all_b, b0, b1, dtau, lamda, gama, positive, negative,
               exptrm, exptrm_positive, exptrm_minus, tau_top):
    mu1 = 0.5
    nlayer = nlevel - 1
    G = (1 / mu1 - lamda) * positive
    H = gama * (lamda + 1 / mu1) * negative
    J = gama * (lamda + 1 / mu1) * positive
    K = (1 / mu1 - lamda) * negative
    g1 = 0.0
    alpha1 = 2 * np.pi * (b0 + b1 * (0.0 - mu1))   # placeholder shape; values don't matter for timing
    alpha2 = 2 * np.pi * b1
    sigma1 = alpha1; sigma2 = alpha2
    flux_minus = np.zeros((numg, numt, nlevel, nwno)); flux_plus = np.zeros((numg, numt, nlevel, nwno))
    flux_minus_mdpt = np.zeros((numg, numt, nlevel, nwno)); flux_plus_mdpt = np.zeros((numg, numt, nlevel, nwno))
    exptrm_positive_mdpt = np.exp(0.5 * exptrm)
    exptrm_minus_mdpt = 1 / exptrm_positive_mdpt
    for ng in range(numg):
        for nt in range(numt):
            iubar = ubar1[ng, nt]
            flux_plus[ng, nt, -1, :] = (all_b[-1, :] + b1[-1, :] * iubar) * 2 * np.pi
            flux_minus[ng, nt, 0, :] = (1 - np.exp(-tau_top / iubar)) * all_b[0, :] * 2 * np.pi
            exptrm_angle = np.exp(- dtau / iubar)
            exptrm_angle_mdpt = np.exp(-0.5 * dtau / iubar)
            for itop in range(nlayer):
                flux_minus[ng, nt, itop + 1, :] = (flux_minus[ng, nt, itop, :] * exptrm_angle[itop, :] +
                    (J[itop, :] / (lamda[itop, :] * iubar + 1.0)) * (exptrm_positive[itop, :] - exptrm_angle[itop, :]) +
                    (K[itop, :] / (lamda[itop, :] * iubar - 1.0)) * (exptrm_angle[itop, :] - exptrm_minus[itop, :]) +
                    sigma1[itop, :] * (1. - exptrm_angle[itop, :]) +
                    sigma2[itop, :] * (iubar * exptrm_angle[itop, :] + dtau[itop, :] - iubar))
                flux_minus_mdpt[ng, nt, itop, :] = (flux_minus[ng, nt, itop, :] * exptrm_angle_mdpt[itop, :] +
                    (J[itop, :] / (lamda[itop, :] * iubar + 1.0)) * (exptrm_positive_mdpt[itop, :] - exptrm_angle_mdpt[itop, :]) +
                    (K[itop, :] / (-lamda[itop, :] * iubar + 1.0)) * (exptrm_minus_mdpt[itop, :] - exptrm_angle_mdpt[itop, :]) +
                    sigma1[itop, :] * (1. - exptrm_angle_mdpt[itop, :]) +
                    sigma2[itop, :] * (iubar * exptrm_angle_mdpt[itop, :] + 0.5 * dtau[itop, :] - iubar))
                ibot = nlayer - 1 - itop
                flux_plus[ng, nt, ibot, :] = (flux_plus[ng, nt, ibot + 1, :] * exptrm_angle[ibot, :] +
                    (G[ibot, :] / (lamda[ibot, :] * iubar - 1.0)) * (exptrm_positive[ibot, :] * exptrm_angle[ibot, :] - 1.0) +
                    (H[ibot, :] / (lamda[ibot, :] * iubar + 1.0)) * (1.0 - exptrm_minus[ibot, :] * exptrm_angle[ibot, :]) +
                    alpha1[ibot, :] * (1. - exptrm_angle[ibot, :]) +
                    alpha2[ibot, :] * (iubar - (dtau[ibot, :] + iubar) * exptrm_angle[ibot, :]))
                flux_plus_mdpt[ng, nt, ibot, :] = (flux_plus[ng, nt, ibot + 1, :] * exptrm_angle_mdpt[ibot, :] +
                    (G[ibot, :] / (lamda[ibot, :] * iubar - 1.0)) * (exptrm_positive[ibot, :] * exptrm_angle_mdpt[ibot, :] - exptrm_positive_mdpt[ibot, :]) -
                    (H[ibot, :] / (lamda[ibot, :] * iubar + 1.0)) * (exptrm_minus[ibot, :] * exptrm_angle_mdpt[ibot, :] - exptrm_minus_mdpt[ibot, :]) +
                    alpha1[ibot, :] * (1. - exptrm_angle_mdpt[ibot, :]) +
                    alpha2[ibot, :] * (iubar + 0.5 * dtau[ibot, :] - (dtau[ibot, :] + iubar) * exptrm_angle_mdpt[ibot, :]))
    return flux_minus, flux_plus, flux_minus_mdpt, flux_plus_mdpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='1000,1000')
    args = ap.parse_args()
    tint, grav = map(int, args.model.split(','))
    P, T, n0 = load_initial_guess(tint, grav)
    fr = FluxResidual.from_bundle(make_bundle(tint, grav, P, T, n0), opacity_ck, temperature=T)
    Atm = replace_temp(fr.Atmosphere, np.ascontiguousarray(T))
    Op, Dc, Og = fr.OpacityNoEd, fr.Disco, fr.Opagrid
    nlevel, nwno, ngauss = Atm.nlevel, Og.nwno, Og.ngauss
    nlayer = nlevel - 1
    print(f'model {tint},{grav}: nlevel {nlevel}, nwno {nwno}, ngauss {ngauss}, angles {Dc.ng} x {Dc.nt}; '
          f'DTAU {Op.DTAU.shape}, C-contiguous {Op.DTAU.flags.c_contiguous}')

    t_all = best(lambda: get_fluxes(Atm, fr.OpacityWEd, Op, fr.ScatteringPhase, Dc, Og, fr.F0PI, False, True))
    t_th = best(lambda: [get_thermal_1d(nlevel, Og.wno, nwno, Dc.ng, Dc.nt, Atm.t_level, Op.DTAU[:, :, ig],
                                        fr.OpacityWEd.W0_no_raman[:, :, ig], Op.COSB[:, :, ig], Atm.p_level,
                                        Dc.ubar1, fr.ScatteringPhase.surf_reflect, 0, Og.delta_wno, 1)
                         for ig in range(ngauss)])

    ig = 0
    dtau = np.ascontiguousarray(Op.DTAU[:, :, ig]); w0 = np.ascontiguousarray(fr.OpacityWEd.W0_no_raman[:, :, ig])
    cosb = np.ascontiguousarray(Op.COSB[:, :, ig])
    t_bb = best(lambda: blackbody_integrated(Atm.t_level, Og.wno, Og.delta_wno))
    all_b = blackbody_integrated(Atm.t_level, Og.wno, Og.delta_wno)
    t_co = best(lambda: coefficients(all_b, dtau, w0, cosb))
    b0, b1, lamda, gama, cpu, cmu, cpd, cmd, exptrm, ep, em = coefficients(all_b, dtau, w0, cosb)
    tau_top = dtau[0, :] * Atm.p_level[0] / (Atm.p_level[1] - Atm.p_level[0])
    b_top = (1.0 - np.exp(-tau_top / 0.5)) * all_b[0, :] * np.pi
    b_surface = (all_b[-1, :] + b1[-1, :] * 0.5) * np.pi
    sr = fr.ScatteringPhase.surf_reflect
    t_su = best(lambda: setup_tri_diag(nlayer, nwno, cpu, cmu, cpd, cmd, b_top, b_surface, sr, gama, dtau, ep, em))
    A, B, C, D = setup_tri_diag(nlayer, nwno, cpu, cmu, cpd, cmd, b_top, b_surface, sr, gama, dtau, ep, em)
    t_tri = best(lambda: tri_solves(A, B, C, D, nlayer, nwno))
    pos, neg = tri_solves(A, B, C, D, nlayer, nwno)
    t_ang = best(lambda: angle_loop(Dc.ng, Dc.nt, nlevel, nwno, Dc.ubar1, all_b, b0, b1, dtau, lamda, gama, pos, neg,
                                    exptrm, ep, em, tau_top))
    fm = np.zeros((Dc.ng, Dc.nt, nlevel, nwno))
    t_cmp = best(lambda: compress_thermal(nwno, fm, Dc.gweight, Dc.tweight))

    per_g = t_bb + t_co + t_su + t_tri + t_ang
    print(f'\nget_fluxes (thermal only)           {t_all:7.2f} ms')
    print(f'  {ngauss} x get_thermal_1d                {t_th:7.2f} ms  ({t_th / ngauss:.2f} ms each)')
    print(f'  accumulation + compress_thermal x4 {t_all - t_th:7.2f} ms  (compress_thermal alone {t_cmp:.2f} ms)')
    print(f'\none get_thermal_1d, by stage (sum {per_g:.2f} ms):')
    for name, t in [('Planck (blackbody_integrated)', t_bb), ('two-stream coefficients + exp', t_co),
                    ('setup_tri_diag', t_su), (f'{nwno} tridiagonal solves', t_tri),
                    (f'source-function angle loop ({Dc.ng}x{Dc.nt} angles)', t_ang)]:
        print(f'  {name:<44}{t:7.2f} ms  {100 * t / per_g:5.1f}%')


if __name__ == '__main__':
    main()
