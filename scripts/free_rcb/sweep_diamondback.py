"""
The free-zone solver against PICASO over Sonora Diamondback's grid: accuracy and time, model by model.

    python -u sweep_diamondback.py --part 0/4 [--feh 0.0] [--models t1700g100f8 ...]     # one process per part; finished models are skipped

For each model, in one process and back to back (in random order):
  new        the new solver from our cloudless solution
  picaso     PICASO, its own tolerances, from the same cloudless solution
  picaso_db  PICASO, its own tolerances, from Diamondback's cloudy profile and zones
PICASO uses the new solver's Jacobian and flux kernels, so times compare the algorithms. Compilation is excluded, and each process first runs one
model that is not recorded. Each answer is then scored at its own T and zones with chemistry, clouds and Kzz recomputed: largest flux error in the radiative
levels, superadiabaticity, downward convection. PICASO is scored with midpoint and with level fluxes in Kzz (climate() uses either,
depending on how t_start ended) and keeps the better. Results: figures/cloudy/<out>/<model>_m<feh>.npz and a RESULT line for each.
"""
import argparse
import itertools
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument('--part', default='0/1')
ap.add_argument('--feh', type=float, default=0.0)
ap.add_argument('--out', default='sweep_diamondback')
ap.add_argument('--models', nargs='*')
ap.add_argument('--reuse', help='run only the new solver, and take PICASO\'s runs from this earlier --out')
a = ap.parse_args()
os.environ['RCB_FEH'] = str(a.feh)

import numpy as np                                                     # noqa: E402
import benchmark_cloudy as bc                                          # noqa: E402
import cloudy_diamondback as cd                                        # noqa: E402
import fast_virga                                                      # noqa: E402
import picaso.climate as climate                                       # noqa: E402
import picaso.rcb_nlp as rn                                            # noqa: E402
from check_picaso_convergence import metrics                           # noqa: E402
from check_picaso_convergence_cloudy import level_errors               # noqa: E402
from picaso.rce_free_zones import CloudyModel                          # noqa: E402
from reference_models import AdiabatBundle, make_bundle, opacity_ck    # noqa: E402

LIMITS = dict(flux_max=1e-3, super_max=1e-2, conv_down=5e-3)
KEYS = ('flux_max', 'flux_med', 'super_max', 'conv_down', 'empty_zone')
M_TAG = 'm0.0' if a.feh == 0 else f'm{a.feh:+.1f}'
OUT = os.path.join(HERE, '..', '..', 'figures', 'cloudy', a.out)
CACHE = os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'benchmark')
WARM_UP = 't1600g100f8'


def split(model):
    t, rest = model[1:].split('g')
    g, f = rest.split('f')
    return int(t), int(g), int(f)


def setup(model, T0, rcb):
    t, g, f = split(model)
    P, _ = cd.load_pt(f'{model}_{M_TAG}_co1.0')
    fast_virga.install()
    b = make_bundle(t, g, P, np.array(T0, dtype=float), rcb)
    b.virga(condensates=cd.CONDENSATES, directory=cd.VIRGA_DIR, fsed=f, mh=10 ** a.feh if a.feh else 1, verbose=False)
    return b


def egp_rcb(name, P):
    """Diamondback's RCB as a layer of the grid P. Its logs are solar only: other metallicities take the solar model's RCB pressure."""
    Ps, _ = cd.load_pt(f'{name}_m0.0_co1.0')
    p = Ps[cd.egp_rcb_layer(cd.egp_zones(f'{name}_m0.0_co1.0'))]
    return int(np.clip(np.abs(np.log(P / p)).argmin(), 30, 85))


def cloudless(model):
    """Our cloudless solution on the model's own pressure grid: (T, rcb layer)"""
    t, g, f = split(model)
    P, _ = cd.load_pt(f'{model}_{M_TAG}_co1.0')
    old = os.path.join(CACHE, f't{t}g{g}_cloudless.npz')
    if a.feh == 0:
        z = np.load(old)
        if np.abs(np.log(P / z['P'])).max() < 1e-3:
            return z['T'], int(z['rcb_layer'])
    path = os.path.join(OUT, 'starts', f't{t}g{g}_{M_TAG}_top{P[0]:.3e}_bot{P[-1]:.3e}.npz')
    if os.path.exists(path):
        z = np.load(path)
        return z['T'], int(z['rcb_layer'])
    nc = f't{t}g{g}nc_{M_TAG}_co1.0'
    Pnc, Tnc = cd.load_pt(nc)
    slope = np.log(Tnc[-1] / Tnc[-2]) / np.log(Pnc[-1] / Pnc[-2])
    T0 = np.exp(np.interp(np.log(P), np.log(Pnc), np.log(Tnc)))
    T0 = np.where(P > Pnc[-1], Tnc[-1] * (P / Pnc[-1]) ** slope, T0)
    rcb = egp_rcb(f't{t}g{g}nc', P)
    b = setup(model, T0, rcb)
    b.inputs['clouds']['profile'] = b.inputs['clouds']['wavenumber'] = None
    out = rn.solve_rce(b, opacity_ck, T0, rcb, cd.adiabat, verbose=False, two_zones=True)
    if not out['converged']:
        raise RuntimeError('the cloudless solve did not converge')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, T=out['temperature'], P=P, rcb_layer=int(out['rcb_layer']), nstr=np.array(out['nstr']))
    return out['temperature'], int(out['rcb_layer'])


def score(b, P, T, nstr, both):
    M = CloudyModel(b, opacity_ck, T, rn.VirgaClouds(b, AdiabatBundle), cd.adiabat)
    best = None
    for name, fn in (('midpoint', lambda: M.errors(T, nstr)), ('level', lambda: level_errors(M, T, nstr)))[:2 if both else 1]:
        try:
            e = fn()
        except (ArithmeticError, ValueError):
            continue
        m = {k: float(v) for k, v in metrics(T, P, e['r'], nstr).items() if k in KEYS}
        m |= dict(loop=e['loop'], worst=max(m[k] / v for k, v in LIMITS.items()), kzz=name)
        if best is None or m['worst'] < best['worst']:
            best = m
    return best


def run(model, record=True):
    P, T_db = cd.load_pt(f'{model}_{M_TAG}_co1.0')
    T0, rcb = cloudless(model)
    rcb_db = egp_rcb(model, P)
    jobs = [('new', T0, rcb), ('picaso', T0, rcb), ('picaso_db', T_db, rcb_db)]
    np.random.default_rng(sum(map(ord, model))).shuffle(jobs)
    save = dict(model=model, feh=a.feh, P=P, T_db=T_db, rcb_db=rcb_db, egp=cd.egp_zones(f'{model}_m0.0_co1.0'), T0=T0, rcb0=rcb)
    if a.reuse:
        z = np.load(os.path.join(OUT, '..', a.reuse, f'{model}_{M_TAG}.npz'))
        if np.abs(z['T0'] / T0 - 1).max() > 1e-12 or int(z['rcb0']) != rcb:
            raise RuntimeError(f'{a.reuse} started from another profile')
        save |= {x: z[x] for x in z.files if x.startswith('picaso')}
        jobs = [q for q in jobs if q[0] == 'new']
    for name, T, k in jobs:
        try:
            b = setup(model, T, k)
            c0 = time.process_time()
            r = bc.run_new(b, np.array(T, dtype=float), k, two_zones=True) if name == 'new' else bc.run_picaso(b)
            cpu = time.process_time() - c0
            r = {x: r[x] for x in ('T', 'nstr', 'wall', 'converged', 't')} | dict(cpu=cpu, steps=len(r['t']) - (name == 'new'))
            save |= {f'{name}_{x}': v for x, v in r.items()}
            s = score(b, P, r['T'], r['nstr'], both=name != 'new')
            if s is None:
                raise ArithmeticError('no finite score')
            save |= {f'{name}_{x}': v for x, v in s.items()}
            line = (f"flag {r['converged']} zones {[int(x) for x in r['nstr']]} {'PASS' if s['worst'] <= 1 else 'fail'} flux {s['flux_max']:.1e} super {s['super_max']:+.3f} "
                    f"down {s['conv_down']:+.1e} loop {s['loop']:.0e} {r['wall']:.1f} s {r['steps']} steps")
        except Exception as e:
            save[f'{name}_error'] = f'{type(e).__name__}: {e}'[:200]
            line = save[f'{name}_error']
            traceback.print_exc()
        if record:
            print(f'RESULT {model} {M_TAG} {name}: {line}', flush=True)
    return save


if __name__ == '__main__':
    climate.JACOBIAN_METHOD, climate.FLUX_METHOD = 'analytic', 'fused'
    os.makedirs(OUT, exist_ok=True)
    grid = [f't{t}g{g}f{f}' for t, g, f in itertools.product(*((range(900, 2401, 100), (31, 100, 316, 1000, 3160), (1, 2, 3, 4, 8)) if a.feh == 0 else
                                                               ((900, 1300, 1600, 2000, 2400), (31, 316, 3160), (1, 3, 8))))]
    grid = a.models or list(np.random.default_rng(1).permutation(grid))
    i, n = map(int, a.part.split('/'))
    run(WARM_UP, record=False)
    print('warm-up done', flush=True)
    for model in grid[i::n]:
        path = os.path.join(OUT, f'{model}_{M_TAG}.npz')
        if os.path.exists(path):
            continue
        try:
            out = run(str(model))
        except Exception as e:                            # no start: nothing to compare
            traceback.print_exc()
            out = dict(model=model, feh=a.feh, error=f'{type(e).__name__}: {e}'[:200])
            print(f'RESULT {model} {M_TAG} start: {out["error"]}', flush=True)
        np.savez(path[:-4] + '.tmp.npz', **out)
        os.replace(path[:-4] + '.tmp.npz', path)
