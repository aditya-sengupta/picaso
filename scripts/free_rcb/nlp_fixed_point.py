# %%
# Fixed-point test for RCNLP: start IPOPT at a PICASO-converged cloud-free profile from
# data/unified_restart (made by scripts/unified.py with this version of PICASO) and check
# that it stays there: T barely moves and the RCB doesn't change.
#
# usage: python nlp_fixed_point.py [tint,grav ...]
import os
import sys
import json
import time
import warnings
from collections import namedtuple
warnings.filterwarnings('ignore')
os.environ.setdefault('picaso_refdata', os.path.expanduser('~/picaso/reference/'))
os.environ.setdefault('PYSYN_CDBS', os.path.join(os.environ['picaso_refdata'], 'grp/redcat/trds'))

import h5py
import numpy as np
import astropy.units as u
import picaso.justdoit as jdi
from picaso.rcb_nlp import FluxResidual, AdiabatSpline, RCNLP

PICASO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESTART = os.path.join(PICASO_ROOT, 'data', 'unified_restart')

# same opacities / chemistry as scripts/unified.py
ck_db = os.path.join(os.environ['picaso_refdata'], 'opacities', 'preweighted', 'sonora_2121grid_feh0.0_co0.46.hdf5')
opacity_ck = jdi.opannection(ck_db=ck_db, method='preweighted')

cp_grad = json.load(open(os.path.join(os.environ['picaso_refdata'], 'climate_INPUTS', 'specific_heat_p_adiabat_grad.json')))
AdiabatBundle = namedtuple('AdiabatBundle', ['t_table', 'p_table', 'grad', 'cp'])(
    np.array(cp_grad['temperature']), np.array(cp_grad['pressure']),
    np.array(cp_grad['adiabat_grad']), np.array(cp_grad['specific_heat']))
adiabat = AdiabatSpline.from_bundle(AdiabatBundle)


def load_restart(tint, grav):
    with h5py.File(os.path.join(RESTART, f"unified_tint{tint}_grav{grav}_ns_nc.h5")) as f:
        return (np.array(f['pressure']), np.array(f['temperature']), np.array(f['cvz_locs']),
                int(f['converged'][()]))


def build(tint, grav, pressure, temperature, nstr1):
    bundle = jdi.inputs(calculation="browndwarf", climate=True)
    bundle.gravity(gravity=grav, gravity_unit=u.Unit('m/(s**2)'))
    bundle.effective_temp(tint)
    bundle.inputs_climate(temp_guess=temperature, pressure=pressure, rcb_guess=nstr1, rfacv=0.0)
    bundle.atmosphere(mh=1, cto_relative=1, chem_method='visscher')
    return FluxResidual.from_bundle(bundle, opacity_ck, temperature=temperature)


def violations(nlp, x):
    g = nlp.constraints(x)
    cl, cu = nlp.constraint_bounds()
    out = {}
    for name, s in nlp.slices.items():
        v = np.maximum(g[s] - cu[s], 0) + np.maximum(cl[s] - g[s], 0)
        out[name] = (float(v.max()), int(np.sum(v > 0)))
    return out


def run(tint, grav, ipopt_options=None, **nlp_kwargs):
    P, T0, cvz, converged = load_restart(tint, grav)
    nstr1 = int(cvz[1])
    print(f"\n=== tint={tint} grav={grav}: PICASO converged={converged}, cvz_locs={cvz.tolist()}, "
          f"P=[{P[0]:.2e}, {P[-1]:.2e}] bar, N={len(P)}")
    fr = build(tint, grav, P, T0, nstr1)
    nlp = RCNLP(fr, adiabat, **nlp_kwargs)

    # PICASO's state as an NLP point: c = 0 above nstr[1], 1 from layer nstr[1] down
    c0 = np.zeros(nlp.N - 1)
    c0[nstr1:] = 1.0
    x0 = np.concatenate([np.log(T0), c0])
    r0 = fr(T0)
    print(f"start: max|r| on t_start radiative rows r[0..{nstr1}] = {np.max(np.abs(r0[:nstr1 + 1])):.2e}; "
          f"first convective row r[{nstr1 + 1}] = {r0[nstr1 + 1]:+.3f}")
    print("start violations (max, rows):", {k: (f"{v[0]:.1e}", v[1]) for k, v in violations(nlp, x0).items()})
    print(f"start objective = {nlp.objective(x0):.5f}")

    opts = dict(max_iter=100, print_level=4, bound_push=1e-8, bound_frac=1e-8, mu_init=1e-4)
    opts.update(ipopt_options or {})
    t0 = time.time()
    res = nlp.solve(T0, c0=c0, ipopt_options=opts)
    T, c = res['temperature'], res['convective_indicators']
    nfuzzy = int(np.sum((c > 0.05) & (c < 0.95)))
    print(f"--> status {res['status']} ({res['status_msg'].decode() if isinstance(res['status_msg'], bytes) else res['status_msg']})")
    print(f"    iterations={len(res['history'])}, flux jacobians={res['n_flux_jacobians']}, wall={time.time() - t0:.1f}s")
    print(f"    RCB: PICASO nstr[1]={nstr1} -> NLP first c>0.5 = {res['rcb_index']}; layers with 0.05<c<0.95: {nfuzzy}")
    print(f"    max|T/T0 - 1| = {np.max(np.abs(T / T0 - 1)):.2e} (at level {np.argmax(np.abs(T / T0 - 1))})")
    print(f"    max|r| radiative rows = {res['max_flux_residual_radiative']:.2e}; max(nabla - grad_ad) = {res['max_superadiabaticity']:.2e}")
    print(f"    objective {nlp.objective(x0):.5f} -> {res['objective']:.5f}; max constraint violation = {res['constraint_violation']:.2e}")
    return res, nlp, T0, c0


if __name__ == "__main__":
    args = sys.argv[1:]
    binary_tol = None
    if '--binary' in args:
        i = args.index('--binary')
        binary_tol = float(args[i + 1])
        del args[i:i + 2]
    cases = [tuple(map(int, a.split(','))) for a in args] or [(1000, 1000), (2000, 100)]
    for tint, grav in cases:
        run(tint, grav, schwarzschild_slack=3e-3, binary_tol=binary_tol)
