# %%
# Check rcb_nlp.AdiabatSpline against grad.did_grad_cp (the bilinear lookup PICASO uses).
import os
import sys
import json
import warnings
from collections import namedtuple
warnings.filterwarnings('ignore')
os.environ.setdefault('picaso_refdata', os.path.expanduser('~/picaso/reference/'))
os.environ.setdefault('PYSYN_CDBS', os.path.join(os.environ['picaso_refdata'], 'grp/redcat/trds'))

import numpy as np
from picaso.grad import did_grad_cp
from picaso.rcb_nlp import AdiabatSpline

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from load_diamondback import diamondback_pt

cp_grad = json.load(open(os.path.join(os.environ['picaso_refdata'], 'climate_INPUTS', 'specific_heat_p_adiabat_grad.json')))
AdiabatBundle = namedtuple('AdiabatBundle', ['t_table', 'p_table', 'grad', 'cp'])(
    np.array(cp_grad['temperature']), np.array(cp_grad['pressure']),
    np.array(cp_grad['adiabat_grad']), np.array(cp_grad['specific_heat']))
lt_tab, lp_tab, G = AdiabatBundle.t_table, AdiabatBundle.p_table, AdiabatBundle.grad

spline = AdiabatSpline.from_bundle(AdiabatBundle)


def bilinear(T, P):
    T, P = np.broadcast_arrays(np.asarray(T, float), np.asarray(P, float))
    return np.array([did_grad_cp(t, p, AdiabatBundle)[0] for t, p in zip(T.ravel(), P.ravel())]).reshape(T.shape)


def report(name, diff, lt=None, lp=None):
    i = np.argmax(np.abs(diff))
    where = f" at log10T={lt.ravel()[i]:.3f}, log10P={lp.ravel()[i]:.3f}" if lt is not None else ""
    print(f"{name:52s} max|d|={np.max(np.abs(diff)):.2e}  rms={np.sqrt(np.mean(diff**2)):.2e}{where}")


rng = np.random.default_rng(0)
print(f"table: log10T in [{lt_tab[0]}, {lt_tab[-1]}] ({len(lt_tab)}), log10P in [{lp_tab[0]}, {lp_tab[-1]}] ({len(lp_tab)}); "
      f"grad_ad in [{G.min():.4f}, {G.max():.4f}]")

# 1) table nodes: both should reproduce the table exactly
LT, LP = np.meshgrid(lt_tab, lp_tab, indexing='ij')
report("1) nodes: spline - table", spline(10**LT, 10**LP) - G)
report("   nodes: did_grad_cp - table", bilinear(10**LT, 10**LP) - G)

# 2) random points across the table
lt = rng.uniform(lt_tab[0], lt_tab[-1], 20000)
lp = rng.uniform(lp_tab[0], lp_tab[-1], 20000)
d = spline(10**lt, 10**lp) - bilinear(10**lt, 10**lp)
report("2) random, whole table: spline - did_grad_cp", d, lt, lp)
# did_grad_cp doesn't interpolate inside the first cell in each axis (locate() returns 0 there),
# so separate that region out
interior = (lt >= lt_tab[1]) & (lp >= lp_tab[1])
report("   random, excluding first T/P cells", d[interior], lt[interior], lp[interior])
for thr in (1e-3, 3e-3, 1e-2):
    print(f"   fraction of interior points with |d| > {thr:g}: {np.mean(np.abs(d[interior]) > thr):.3f}")

# 3) cell centres (largest bilinear-vs-cubic disagreement), compared with the local table variation
ltc = 0.5 * (lt_tab[1:-1] + lt_tab[2:])
lpc = 0.5 * (lp_tab[1:-1] + lp_tab[2:])
LTc, LPc = np.meshgrid(ltc, lpc, indexing='ij')
dc = spline(10**LTc, 10**LPc) - bilinear(10**LTc, 10**LPc)
report("3) interior cell centres: spline - did_grad_cp", dc, LTc, LPc)
cell_range = np.maximum.reduce([G[1:-1, 1:-1], G[2:, 1:-1], G[1:-1, 2:], G[2:, 2:]]) - \
             np.minimum.reduce([G[1:-1, 1:-1], G[2:, 1:-1], G[1:-1, 2:], G[2:, 2:]])
print(f"   median |d| / (corner spread in that cell): {np.median(np.abs(dc) / np.maximum(cell_range, 1e-12)):.3f}")

# 4) overshoot: does the spline leave [min, max] of each cell's corners?
n_sub = 9
over = np.zeros((len(lt_tab) - 1, len(lp_tab) - 1))
for i in range(len(lt_tab) - 1):
    for j in range(len(lp_tab) - 1):
        a = np.linspace(lt_tab[i], lt_tab[i + 1], n_sub)
        b = np.linspace(lp_tab[j], lp_tab[j + 1], n_sub)
        A, B = np.meshgrid(a, b, indexing='ij')
        s = spline(10**A, 10**B)
        corners = G[i:i + 2, j:j + 2]
        over[i, j] = max(s.max() - corners.max(), corners.min() - s.min(), 0.0)
i, j = np.unravel_index(np.argmax(over), over.shape)
print(f"4) overshoot beyond cell corners: max={over.max():.2e} (cell log10T={lt_tab[i]:.2f}, log10P={lp_tab[j]:.2f}); "
      f"cells overshooting > 1e-3: {np.sum(over > 1e-3)}/{over.size}")

# 5) analytic derivatives vs central differences of the spline itself
T = 10**rng.uniform(lt_tab[0] + 0.01, lt_tab[-1] - 0.01, 2000)
P = 10**rng.uniform(lp_tab[0] + 0.01, lp_tab[-1] - 0.01, 2000)
g, dT, dP = spline.derivatives(T, P)
h = 1e-6
fdT = (spline(T * np.exp(h), P) - spline(T * np.exp(-h), P)) / (2 * h)
fdP = (spline(T, P * np.exp(h)) - spline(T, P * np.exp(-h))) / (2 * h)
report("5) d/dlnT: analytic - finite difference", dT - fdT)
report("   d/dlnP: analytic - finite difference", dP - fdP)

# layer() Jacobian vs finite differences on a real profile
pP, pT = diamondback_pt(1000, 1000, "nc")
gl, dlo, dhi = spline.layer(pT, pP)
k = 40
Tp, Tm = pT.copy(), pT.copy(); Tp[k] += 1e-3; Tm[k] -= 1e-3
fd = (spline.layer(Tp, pP)[0] - spline.layer(Tm, pP)[0]) / 2e-3
print(f"   layer(): d g[{k}]/dT[{k}] analytic {dlo[k]:.4e} vs fd {fd[k]:.4e}; "
      f"d g[{k-1}]/dT[{k}] analytic {dhi[k-1]:.4e} vs fd {fd[k-1]:.4e}")

# 6) clamping outside the table matches did_grad_cp
Tout = np.array([5.0, 5.0, 1e4, 1e4, 1000., 1000.])
Pout = np.array([1e-4, 1e4, 1e-4, 1e4, 1e-5, 1e5])
report("6) outside table (clamped): spline - did_grad_cp", spline(Tout, Pout) - bilinear(Tout, Pout))
_, dT_out, dP_out = spline.derivatives(Tout, Pout)
print(f"   derivatives where clamped: max|dg/dlnT|={np.abs(dT_out[:4]).max():.1e}, max|dg/dlnP|={np.abs(dP_out).max():.1e}")

# 7) along real cloud-free Diamondback profiles, at the convec()-style layer means
print("7) Diamondback nc profiles, layer means (tbar, pbar):")
print(f"   {'teff':>5} {'g':>5} {'max|d|':>9} {'rms':>9} {'max|d|/grad_ad':>14} {'Schwarzschild flips':>20}")
for teff in (900, 1300, 1600, 2000, 2400):
    for grav in (31, 1000, 3160):
        pP, pT = diamondback_pt(teff, grav, "nc")
        tbar = 0.5 * (pT[:-1] + pT[1:]); pbar = np.sqrt(pP[:-1] * pP[1:])
        gs = spline.layer(pT, pP)[0]
        gb = bilinear(tbar, pbar)
        nabla = np.diff(np.log(pT)) / np.diff(np.log(pP))
        flips = np.sum((nabla > gs) != (nabla > gb))
        dd = gs - gb
        print(f"   {teff:5d} {grav:5d} {np.max(np.abs(dd)):9.2e} {np.sqrt(np.mean(dd**2)):9.2e} "
              f"{np.max(np.abs(dd) / gb):14.2e} {flips:20d}")
