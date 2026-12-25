"""
A limiting function built from the condensation curves, for limited Newton with clouds.

In a diode the current goes as exp(V / V_t), so V_t = kT/q is the natural scale of a voltage move. In a cloud the
saturation vapor pressure goes as exp(-L / RT), so near a condensation curve the natural scale of a move in ln T is
delta_s = 1 / (d ln p_sat / d ln T) = RT / L, about 0.02-0.03 for silicates, iron and corundum. The condensed fraction below the
curve T_c is 1 - exp(z), z = (ln T - ln T_c) / delta_s: it changes by one e-fold over delta_s just below T_c and is flat
far from it. Away from every curve the fluxes vary on the much longer scale delta_gas of the gas opacity and Planck function.

So the move is limited in a stretched coordinate y instead of in ln T,
    dy/d(ln T) = rho = 1/delta_gas + K sum_s exp(-|z_s|) / delta_s,
    y          = ln T / delta_gas  + K sum_s sign(z_s) (1 - exp(-|z_s|)),
which counts e-folds of the local physics: crossing a curve completely costs 2K units, wherever it starts. With u = y(x) - y(v_old)
and per-level cap c (1, reduced by the solver's shrink rule), the limited input v solves
    y(v) = y(v_old) + c g(u / c),    g(u) = u for |u| <= 1, sign(u) (1 + tanh(|u| - 1)) beyond.
v is continuous in x with a continuous slope, dv/dx = g'(u/c) rho(x) / rho(v) (ln T throughout), except that rho has a kink at T_c.
K = 0 is a plain tanh limiter in ln T.

setup(model) sets the pressure grid and curves; limiter(K) is the limiting function (K = 1: the condensation limiter).
"""
import inspect
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CURVES = {}                                 # lnTc and delta_s, (species, level)
MMW = 2.34


def setup(model):
    import cloudy_diamondback as cd
    import virga.justdoit as vj
    import virga.pvaps as pv
    P, _ = cd.load_pt(f'{model}_m0.0_co1.0')
    lnTc, dls = [], []
    for gas in cd.CONDENSATES:
        f = getattr(pv, gas)
        has_p = 'p' in inspect.signature(f).parameters
        lnp = lambda T: np.log(f(T, P * 1e6) if has_p else f(T))
        Tc = vj.condensation_t(gas, 1, MMW, pressure=P)[1]
        lnTc.append(np.log(Tc))
        dls.append(2e-4 / (lnp(Tc * np.exp(1e-4)) - lnp(Tc * np.exp(-1e-4))))
    CURVES.update(lnTc=np.array(lnTc), dls=np.array(dls), names=list(cd.CONDENSATES), P=P)


def _z(theta):
    return (theta - CURVES['lnTc']) / CURVES['dls']


def rho(theta, dgas, K):
    return 1 / dgas + K * np.sum(np.exp(-np.abs(_z(theta))) / CURVES['dls'], axis=0)


def coordinate(theta, dgas, K):
    z = _z(theta)
    return theta / dgas + K * np.sum(np.sign(z) * -np.expm1(-np.abs(z)), axis=0)


def _parts(x, v_old, delta, K):
    import picaso.rcb_nlp as rn
    dgas = rn.T_LIMIT
    cap = delta / dgas
    y0 = coordinate(v_old, dgas, K)
    u = (coordinate(x, dgas, K) - y0) / cap
    return dgas, cap, y0, u


def limiter(K):
    def limit(x, v_old, delta):
        dgas, cap, y0, u = _parts(x, v_old, delta, K)
        a = np.abs(u)
        target = y0 + cap * np.sign(u) * (1 + np.tanh(np.maximum(a, 1) - 1))
        lo, hi = np.minimum(x, v_old), np.maximum(x, v_old)          # y is monotone: bisect
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            up = coordinate(mid, dgas, K) < target
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return np.where(a > 1, 0.5 * (lo + hi), x)
    return limit
