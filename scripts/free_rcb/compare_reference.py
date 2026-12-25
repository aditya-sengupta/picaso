"""
Compare runs of one cloudy model from the same cloudless start with a reference PICASO solution (find_reference.py) that passes the
three tests (radiative flux 1e-3, superadiabaticity 1%, downward convection 0.5%). Every saved iterate is scored at its own T and zones, with the cloud
and Kzz made consistent there.

    python compare_reference.py t1700g100f8 name=path.npz [name=path.npz ...]     # the first path is the reference
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                                                      # noqa: E402
import benchmark_cloudy as bc                                           # noqa: E402
import cloudy_diamondback as cd                                         # noqa: E402
from accuracy import zones                                              # noqa: E402
import picaso.rcb_nlp as rn                                             # noqa: E402
from check_picaso_convergence import metrics                            # noqa: E402
from picaso.rce_free_zones import CloudyModel                           # noqa: E402
from reference_models import AdiabatBundle, opacity_ck                  # noqa: E402

LIMITS = dict(flux_max=1e-3, super_max=1e-2, conv_down=5e-3)
model, runs = sys.argv[1], [x.split('=', 1) for x in sys.argv[2:]]
ref = np.load(runs[0][1])
P = ref['P']
bundle = bc.setup(model, int(ref['nstr'][4]), T0=ref['T'])[0]
M = CloudyModel(bundle, opacity_ck, ref['T'], rn.VirgaClouds(bundle, AdiabatBundle), cd.adiabat)
out = {}
for name, path in runs:
    z = np.load(path)

    def score(T, nstr):
        e = M.errors(T, nstr)
        m = metrics(T, P, e['r'], nstr)
        return [m[k] for k in LIMITS] + [np.abs(T / ref['T'] - 1).max(), e['loop']]
    f = score(z['T'], z['nstr'])
    ok = all(v < l for v, l in zip(f, LIMITS.values()))
    dT = np.abs(z['T'] - ref['T'])
    print(f"RESULT {name}: {'PASS' if ok else 'FAIL'} zones {[int(x) for x in z['nstr']]} flux {f[0]:.1e} super {f[1]:+.3f} down {f[2]:+.1e} "
          f"loop {f[4]:.0e}; vs reference {dT.max():.1f} K at layer {dT.argmax()} ({f[3]:.2%}); wall {float(z['wall']):.1f} s, "
          f"{len(z['t'])} records, flag {int(z['converged'])}", flush=True)
    if name == 'reference':
        continue
    S = np.array([score(T, n) for T, n in zip(z['T_hist'], z['nstr_hist'] if 'nstr_hist' in z.files else [zones(b, np.log(P)) for b in z['bounds_hist']])])
    good = np.all(S[:, :3] < list(LIMITS.values()), axis=1)
    i = next((k for k in range(len(good)) if good[k:].all()), None)      # passes from here to the end
    print(f"  passes for good from record {i}" + (f" at {z['t'][i]:.1f} s" if i is not None else ''), flush=True)
    out |= {f'{name}_t': z['t'], f'{name}_score': S}
    print('  t, flux, super, down, dT/T:', *(f"{t:.1f}: {s[0]:.0e} {s[1]:+.3f} {s[2]:+.0e} {s[3]:.1e} |" for t, s in zip(z['t'], S)))
np.savez(os.path.join(os.path.dirname(runs[0][1]), f'{model}_compare.npz'), **out)
