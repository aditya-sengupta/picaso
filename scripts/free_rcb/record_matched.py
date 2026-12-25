"""
The free-zone solver and PICASO on one model from the same cloudless start, one after the other in one process, with every
iterate recorded for animate_matched.py. Setup, kernels and scoring are sweep_diamondback.py's.

    python -u record_matched.py t900g1000f3        # -> figures/cloudy/iterations/matched/<model>_{picaso_cl,two_cl,iterates}.npz
"""
import os
import sys

model = sys.argv.pop(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                              # noqa: E402
import benchmark_cloudy as bc                   # noqa: E402
import picaso.climate as climate                # noqa: E402
import picaso.rce_free_zones as fz              # noqa: E402
import sweep_diamondback as sd                  # noqa: E402

OUT = os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'iterations', 'matched')
climate.JACOBIAN_METHOD, climate.FLUX_METHOD = 'analytic', 'fused'
sd.run(sd.WARM_UP, record=False)                # compile everything first

P, _ = sd.cd.load_pt(f'{model}_{sd.M_TAG}_co1.0')
T0, rcb = sd.cloudless(model)
steps, masks, limit, call = [], [], fz.limit_lnT, fz.CloudyModel.__call__
zones = []


def limit_lnT(x, v, delta):
    out = limit(x, v, delta)
    steps.append((np.array(x), np.array(out)))
    return out


def recorded(self, T, w, conv):
    zones.append((np.array(T), np.array(conv)))
    return call(self, T, w, conv)


fz.limit_lnT, fz.CloudyModel.__call__ = limit_lnT, recorded
new = bc.run_new(sd.setup(model, T0, rcb), np.array(T0, float), rcb, two_zones=True)
fz.limit_lnT, fz.CloudyModel.__call__ = limit, call
old = bc.run_picaso(sd.setup(model, T0, rcb))
assert len(zones) == len(new['t'])              # one residual per iterate

x, lim, f = [], [], []
for v, (T, conv) in zip(new['T_hist'], zones):
    assert np.allclose(v, T)
    s = next((y for y, o in reversed(steps) if np.allclose(np.exp(o), v, rtol=1e-12)), np.log(v))   # the step that led here
    x.append(np.exp(s))
    lim.append(np.abs(s - np.log(v)) > 1e-10)
    f.append(~conv)
common = dict(model=model, P=P, T_db=T0, db_rcb=rcb)        # T_db: the start, as animate_matched.py calls it
os.makedirs(OUT, exist_ok=True)
for name, r, both in (('two_cl', new, False), ('picaso_cl', old, True)):
    s = sd.score(sd.setup(model, r['T'], int(r['nstr'][1])), P, r['T'], r['nstr'], both)
    print(f"{name}: {r['wall']:.2f} s, {len(r['t'])} states, zones {list(map(int, r['nstr']))}, flag {r['converged']}, {s}", flush=True)
    np.savez(os.path.join(OUT, f'{model}_{name}.npz'), **common, **r, **{k: s[k] for k in ('flux_max', 'super_max', 'conv_down', 'worst')})
np.savez(os.path.join(OUT, f'{model}_iterates.npz'), v=new['T_hist'], T=np.array(x), limited=np.array(lim), f=np.array(f, float))
