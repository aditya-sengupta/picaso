"""
Limiting functions for the cloudy limited Newton (RCBPressureSystem.solve_limited): pnjlim against
alternatives, on the full two-zone solve from our cloudless solutions.

    python -u compare_limiters.py --model t2400g316f4 --variants pnjlim:0.1 clip:0.1 none
    python compare_limiters.py --table                  # every saved run

A variant is <function>:<T_LIMIT>. Only the limiting function and T_LIMIT are swapped (at run time;
picaso/rcb_nlp.py is not modified): the per-level shrink/grow rule, freezing, the stopping rules and
the correction term are the solver's own. d is a level's requested move in ln T.
Every function except scale leaves a level alone when |d| <= delta.

  pnjlim   delta (1 + ln(|d|/delta))             the solver's default; unbounded, slow growth
  sqrt     delta (2 sqrt(|d|/delta) - 1)         unbounded, faster growth than pnjlim
  tanh     delta (1 + tanh(|d|/delta - 1))       smooth, at most 2 delta
  pade     delta (2 - delta/|d|)                 smooth, at most 2 delta, saturating more slowly
  clip     delta                                 hard clamp
  scale    one factor for the whole profile, min(1, T_LIMIT/max|d|), then clip at each level's delta:
           keeps the step's shape across levels
  cool     pnjlim for cooling moves (condensation switches on); heating may go to 4 delta first
  heat     the reverse: pnjlim for heating moves, cooling may go to 4 delta first
  none     no limiting (plain full Newton steps; the T bounds, freezing and stopping rules stay)

Each run stops after --cap seconds (compilation excluded) and is then recorded as capped.
"""
import argparse
import glob
import json
import os
import re
import sys
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'limiters')


def _compress(fn):
    def limit(lnT_new, lnv_old, delta):
        d = lnT_new - lnv_old
        a = np.abs(d)
        u = np.maximum(a, delta) / delta                       # >= 1
        return np.where(a > delta, lnv_old + np.sign(d) * delta * fn(u), lnT_new)
    return limit


pnjlim = _compress(lambda u: 1 + np.log(u))
clip = _compress(lambda u: np.ones_like(u))


def _one_sided(sign, loose=4.0):
    def limit(lnT_new, lnv_old, delta):
        return pnjlim(lnT_new, lnv_old, np.where(np.sign(lnT_new - lnv_old) == sign, delta, loose * delta))
    return limit


def scale(lnT_new, lnv_old, delta):
    import picaso.rcb_nlp as rn
    d = lnT_new - lnv_old
    live = delta > rn.LIMIT_FLOOR                              # frozen levels don't set the scale
    m = np.max(np.abs(d[live])) if live.any() else 0.0
    if m <= rn.T_LIMIT:
        return clip(lnT_new, lnv_old, delta)
    return clip(lnv_old + d * (rn.T_LIMIT / m), lnv_old, delta)


LIMITERS = dict(pnjlim=pnjlim, clip=clip, scale=scale, cool=_one_sided(-1), heat=_one_sided(1),
                sqrt=_compress(lambda u: 2 * np.sqrt(u) - 1),
                tanh=_compress(lambda u: 1 + np.tanh(u - 1)),
                pade=_compress(lambda u: 2 - 1 / u),
                none=lambda lnT_new, lnv_old, delta: lnT_new)


class Capped(Exception):
    pass


def run(model, variant, cap):
    import picaso.rcb_nlp as rn
    import benchmark_cloudy as bc
    name, _, lim = variant.partition(':')
    T_cl, rcb = bc.cloudless_start(model)
    bundle, P, T0 = bc.setup(model, rcb, T0=T_cl)
    count = dict(n=0, limited=0, frozen=0)
    old = rn.RCBPressureSystem.limit_lnT, rn.T_LIMIT, rn.RCBPressureSystem.on_iterate
    rn.RCBPressureSystem.limit_lnT = staticmethod(LIMITERS[name])
    rn.T_LIMIT = float(lim or 0.1)
    res = dict(model=model, variant=variant)
    try:
        with bc.CompileClock() as clock:
            def on_iterate(system, lnT, s, G):
                i = system.iter_info or {}
                count['n'] += 1
                count['limited'] += i.get('limited', 0) > 0
                count['frozen'] += i.get('frozen', 0) > 0
                if clock.now()[1] > cap:
                    raise Capped
            rn.RCBPressureSystem.on_iterate = staticmethod(on_iterate)
            try:
                out = rn.solve_rce(bundle, bc.opacity_ck, T0, 40, bc.cd.adiabat, verbose=True, two_zones=True,
                                   clouds=rn.VirgaClouds(bundle, bc.AdiabatBundle))
                res.update(status='ok' if out['converged'] else 'not converged', nstr=[int(k) for k in out['nstr']],
                           its=int(out['newton_its']), jac=int(out['jacobians']), clouds=int(out['cloud_updates']),
                           solves=int(out['newton_solves']), disc=len(out['discontinuities']), note=out['note'],
                           r_conv=float(out['max_r_conv']), dn_rad=float(out['max_dnabla_rad']),
                           T=[float(t) for t in out['temperature']])
            except Capped:
                res.update(status='capped')
            except Exception as e:                              # a failed search is a result
                traceback.print_exc()
                res.update(status=f'{type(e).__name__}: {e}')
            res['wall'] = clock.now()[1]
    finally:
        rn.RCBPressureSystem.limit_lnT, rn.T_LIMIT = staticmethod(old[0]), old[1]
        rn.RCBPressureSystem.on_iterate = old[2]
    res.update(iterates=count['n'], limited=count['limited'], frozen=count['frozen'])
    if 'T' in res:                          # the independent check: cloud and chemistry recomputed at the answer
        r = np.abs(bc.evaluate(bundle, np.array(res['T']), P, res['nstr'])['r'])
        n, rad = res['nstr'], np.zeros(len(P), bool)
        rad[:n[1] + 1] = True
        if n[3]:
            rad[n[3] + 1:n[4] + 1] = True
        res['r_rad'] = float(r[rad].max())
    print('LIMITER ' + json.dumps({k: v for k, v in res.items() if k != 'T'}), flush=True)
    return res


def table():
    runs = {}
    for f in sorted(glob.glob(os.path.join(OUT, '*.json'))):
        z = json.load(open(f))
        runs[z['model'], z['variant']] = z
    for m in sorted({k[0] for k in runs}, key=lambda s: [int(x) for x in re.findall(r'\d+', s)]):
        base = runs.get((m, 'pnjlim:0.1'), {})
        print(f'\n{m}\n  {"variant":12s} {"status":14s} {"its":>5s} {"jac":>5s} {"iters":>5s} {"lim%":>5s} {"disc":>4s} '
              f'{"wall":>6s} {"jac/base":>8s}  zones, r_rad, r_conv, dn_rad, max|dT/T| vs pnjlim')
        for (mm, v), z in runs.items():
            if mm != m:
                continue
            ok = 'T' in z
            dT = (np.max(np.abs(np.array(z['T']) / np.array(base['T']) - 1)) if ok and 'T' in base else np.nan)
            print(f'  {v:12s} {z["status"][:14]:14s} {z.get("its", 0):5d} {z.get("jac", 0):5d} {z["iterates"]:5d} '
                  f'{100 * z["limited"] / max(z["iterates"], 1):5.0f} {z.get("disc", 0):4d} {z["wall"]:6.0f} '
                  f'{z["jac"] / base["jac"] if ok and "jac" in base else np.nan:8.2f}  '
                  + (f'{z["nstr"]} {z["r_rad"]:.0e} {z["r_conv"]:+.1e} {z["dn_rad"]:+.1e} {dT:.0e}' if ok else ''))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model')
    ap.add_argument('--variants', nargs='+')
    ap.add_argument('--cap', type=float, default=400.0)
    ap.add_argument('--table', action='store_true')
    a = ap.parse_args()
    if a.table:
        return table()
    os.makedirs(OUT, exist_ok=True)
    for v in a.variants:
        res = run(a.model, v, a.cap)
        with open(os.path.join(OUT, f'{a.model}_{v.replace(":", "_")}.json'), 'w') as f:
            json.dump(res, f)


if __name__ == '__main__':
    main()
