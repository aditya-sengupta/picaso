# %%
# Check RCNLP's constraint Jacobian and objective gradients against finite differences
# (no IPOPT solve), at the cloud-free Diamondback 1000 K / 1000 m/s^2 state.
import os
import sys
import json
import warnings
from collections import namedtuple
warnings.filterwarnings('ignore')
os.environ.setdefault('picaso_refdata', os.path.expanduser('~/picaso/reference/'))
os.environ.setdefault('PYSYN_CDBS', os.path.join(os.environ['picaso_refdata'], 'grp/redcat/trds'))
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from check_flux_residual_diamondback import residual_for
from picaso.rcb_nlp import AdiabatSpline, RCNLP, OBJECTIVES

cp_grad = json.load(open(os.path.join(os.environ['picaso_refdata'], 'climate_INPUTS', 'specific_heat_p_adiabat_grad.json')))
AdiabatBundle = namedtuple('AdiabatBundle', ['t_table', 'p_table', 'grad', 'cp'])(
    np.array(cp_grad['temperature']), np.array(cp_grad['pressure']),
    np.array(cp_grad['adiabat_grad']), np.array(cp_grad['specific_heat']))

pressure, temperature, rcb, fr, _ = residual_for(1000, 1000)
nlp = RCNLP(fr, AdiabatSpline.from_bundle(AdiabatBundle), smoothness=0.05, binary_tol=1e-3, slack_scales_with_c=True)
# smooth c so that every term of every block is exercised
x = np.concatenate([np.log(temperature), nlp.initial_indicators(rcb - 1, width=2.0)])
print(f"n={nlp.n}, m={nlp.m}, nnz={len(nlp.jacobianstructure()[0])}, blocks={nlp.blocks}")

J = nlp._dense_jacobian(x)
Jsp = np.zeros_like(J)
Jsp[nlp.jacobianstructure()] = nlp.jacobian(x)
print(f"sparse jacobian reproduces dense: {np.array_equal(J, Jsp)}")
outside = J.copy(); outside[nlp.jacobianstructure()] = 0
print(f"no nonzeros outside declared structure: {not np.any(outside)}")

# central differences. Flux rows w.r.t. ln T need a get_fluxes call per column, and RCNLP
# itself uses forward differences there, so those are checked separately below.
h = 1e-6
non_flux = [s for name, s in nlp.slices.items() if name != 'flux']
Jfd = np.zeros_like(J)
for k in range(nlp.n):
    xp, xm = x.copy(), x.copy()
    xp[k] += h; xm[k] -= h
    if k >= nlp.N:  # c columns: constraints(x) is cheap enough to diff whole (flux is cached by T)
        Jfd[:, k] = (nlp.constraints(xp) - nlp.constraints(xm)) / (2 * h)
    else:
        for s in non_flux:
            Jfd[s, k] = (nlp._constraints_no_flux(xp)[s] - nlp._constraints_no_flux(xm)[s]) / (2 * h)

for name, s in nlp.slices.items():
    if name == 'flux':
        d = J[s, nlp.N:] - Jfd[s, nlp.N:]
        print(f"  {name:6s} d/dc only  max|analytic - fd| = {np.max(np.abs(d)):.2e}  (max|J|={np.max(np.abs(J[s, nlp.N:])):.2e})")
    else:
        d = J[s] - Jfd[s]
        print(f"  {name:6s} all vars   max|analytic - fd| = {np.max(np.abs(d)):.2e}  (max|J|={np.max(np.abs(J[s])):.2e})")

# flux block w.r.t. ln T: forward-FD Jacobian (as used) vs directional central differences
for scale in (1e-3, 3e-3):
    v = np.random.default_rng(1).normal(size=nlp.N) * scale
    xp, xm = x.copy(), x.copy()
    xp[:nlp.N] += v; xm[:nlp.N] -= v
    s = nlp.slices['flux']
    dir_fd = (nlp.constraints(xp)[s] - nlp.constraints(xm)[s]) / 2
    dir_an = J[s, :nlp.N] @ v
    print(f"  flux   d/dlnT, random direction |dlnT|~{scale:g}: "
          f"|J v - fd| / |fd| = {np.linalg.norm(dir_an - dir_fd) / np.linalg.norm(dir_fd):.2e}")

for name, f in OBJECTIVES.items():
    val, grad = f(nlp, x)
    gfd = np.array([(f(nlp, x + h * e)[0] - f(nlp, x - h * e)[0]) / (2 * h) for e in np.eye(nlp.n)])
    print(f"  objective {name:16s} max|grad - fd| = {np.max(np.abs(grad - gfd)):.2e}  (max|grad|={np.max(np.abs(grad)):.2e})")

g = nlp.constraints(x)
cl, cu = nlp.constraint_bounds()
print("constraint violation at the Diamondback start (expect flux ~5% from the opacity mismatch):")
for name, s in nlp.slices.items():
    viol = np.maximum(g[s] - cu[s], 0) + np.maximum(cl[s] - g[s], 0)
    print(f"  {name:6s} max={viol.max():.2e}  rows violated={np.sum(viol > 0)}/{s.stop - s.start}")
