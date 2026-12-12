"""
Why does the first Newton solve stall from an isothermal 1000 K profile (Teff 1000 K, g 1000)?

Uses CoupledFluxResidual (chemistry/opacities recomputed at every T), the full
Jacobian, and plain Newton (no Broyden) with the same step cap and max-norm backtracking as
RCBPressureSystem.solve. Then, at the stall point:
  A. the history: |G|, worst row, step length;
  B. directional derivative check: (G(y + h d) - G(y - h d)) / 2h against J d, for several h,
     along the Newton direction d: a mismatch that does not shrink with h means G is not smooth;
  C. the merit along d: max|G| and ||G||_2 for alpha from 1e-6 to 1;
  D. the root at the same RCB from the stored initial guess, and |G| along the straight line
     from the stall point to it.

Usage: python diagnose_isothermal_stall.py [tint grav] [--level 40] [--tiso T]
"""
import argparse

import numpy as np

from reference_models import load_initial_guess, make_bundle, opacity_ck, adiabat
from picaso.rcb_nlp import CoupledFluxResidual, RCBPressureSystem

ap = argparse.ArgumentParser()
ap.add_argument('model', nargs='*', type=int, default=[1000, 1000])
ap.add_argument('--level', type=int, default=40)
ap.add_argument('--tiso', type=float, default=None)
ap.add_argument('--iters', type=int, default=40)
args = ap.parse_args()
tint, grav = args.model
P, Tg, n0 = load_initial_guess(tint, grav)
T0 = np.full(len(P), args.tiso or float(tint))
fr = CoupledFluxResidual(make_bundle(tint, grav, P, T0, args.level), opacity_ck, T0)
system = RCBPressureSystem(fr, adiabat)
s = np.log(P[args.level])
N = len(P)


def G_of(lnT):
    return system.residual(lnT, s)


print(f'=== A. plain Newton, full Jacobian, chemistry at every T, RCB at level {args.level}', flush=True)
lnT = np.log(T0)
for it in range(args.iters):
    G, J, _ = system.jacobian(lnT, s)
    step = np.linalg.solve(J, -G)
    cap = min(1.0, 0.3 / np.max(np.abs(step)))
    step *= cap
    m0 = np.max(np.abs(G))
    alpha = 1.0
    while alpha >= 1e-6:
        Gn = G_of(system.clip(lnT + alpha * step))
        if np.max(np.abs(Gn)) < (1 - 1e-4 * alpha) * m0:
            break
        alpha *= 0.5
    w = int(np.argmax(np.abs(G)))
    print(f'  it {it:2d}: max|G| {m0:.2e} (row {w}, T {np.exp(lnT[w]):.0f} K), ||G||2 {np.linalg.norm(G):.2e}, '
          f'cond(J) {np.linalg.cond(J):.1e}, cap {cap:.2f}, alpha {alpha:.1e}', flush=True)
    if alpha < 1e-6 or m0 < 1e-9:
        break
    lnT = system.clip(lnT + alpha * step)
lnT_stall = lnT
G, J, _ = system.jacobian(lnT_stall, s)
d = np.linalg.solve(J, -G)
rows = np.argsort(-np.abs(G))[:5]
print(f'  stall: worst rows {rows.tolist()}, G there {np.round(G[rows], 5).tolist()}, '
      f'T there {np.round(np.exp(lnT_stall[rows])).tolist()} K, P {np.round(P[rows], 5).tolist()} bar', flush=True)
print(f'  Newton step: max|d| {np.max(np.abs(d)):.2e} at level {int(np.argmax(np.abs(d)))}', flush=True)

print('\n=== B. directional derivative along the Newton step: |(G(y+hd)-G(y-hd))/2h - J d| / |J d|', flush=True)
Jd = J @ d
dn = d / np.max(np.abs(d))
Jdn = J @ dn
for h in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
    fd = (G_of(lnT_stall + h * dn) - G_of(lnT_stall - h * dn)) / (2 * h)
    err = np.abs(fd - Jdn)
    print(f'  h {h:.0e}: max rel err {np.max(err) / np.max(np.abs(Jdn)):.2e} (row {int(np.argmax(err))}); '
          f'worst G row {rows[0]}: fd {fd[rows[0]]:+.4e}, J d {Jdn[rows[0]]:+.4e}', flush=True)

print('\n=== C. merit along the (uncapped) Newton step', flush=True)
for a in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0):
    Ga = G_of(system.clip(lnT_stall + a * d))
    print(f'  alpha {a:.0e}: max|G| {np.max(np.abs(Ga)):.4e} (row {int(np.argmax(np.abs(Ga)))}), '
          f'||G||2 {np.linalg.norm(Ga):.4e}', flush=True)

print('\n=== D. root from the stored initial guess at the same RCB', flush=True)
lnT_root, info = system.solve(s, np.log(Tg), tol=1e-9, max_iter=60, broyden=True)
print(f'  stored guess -> |G| {info["max_abs_G"]:.1e} in {info["iterations"]} its', flush=True)
dT = np.exp(lnT_stall) / np.exp(lnT_root) - 1
print(f'  stall vs root: max|dT/T| {np.max(np.abs(dT)):.3f} at level {int(np.argmax(np.abs(dT)))}; '
      f'levels with |dT/T| > 1%: {np.flatnonzero(np.abs(dT) > 0.01).tolist()}', flush=True)
print('  T (K) at levels 0..10, stall / root:', flush=True)
print('   ', np.round(np.exp(lnT_stall[:11])).astype(int).tolist())
print('   ', np.round(np.exp(lnT_root[:11])).astype(int).tolist())
print('  max|G| along the straight line stall -> root:', flush=True)
for t in np.linspace(0, 1, 11):
    Gt = G_of((1 - t) * lnT_stall + t * lnT_root)
    print(f'    t {t:.1f}: max|G| {np.max(np.abs(Gt)):.2e} (row {int(np.argmax(np.abs(Gt)))})', flush=True)
np.savez('/private/tmp/claude-501/s/923348091453/scratchpad/stall.npz', P=P, lnT_stall=lnT_stall,
         lnT_root=lnT_root, level=args.level)
