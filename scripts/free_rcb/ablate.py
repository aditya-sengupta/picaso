"""
What each feature of the shared solver (picaso/rce_free_zones.py) does for convergence: one change at a time, by source substitution.

    python ablate.py --part i/n --kind clear|iso|cloudy|table [--smoke]

clear: 80 cloudless models from the Diamondback cloudless profiles; iso: 27 of them from isothermal profiles at Teff;
cloudy: 24 sweep models drawn at random (stratified in Teff), from our cloudless solutions; table: 5 cloudless reference models from
the stored initial guesses, run alone for timing. Every answer is scored by sweep_diamondback.py's limits. Lines: ABL kind model variant ...
"""
import argparse
import sys
import types

ap = argparse.ArgumentParser()
ap.add_argument('--part', default='0/1')
ap.add_argument('--kind', default='clear')
ap.add_argument('--smoke', action='store_true')
args = ap.parse_args()
sys.argv = sys.argv[:1]

import numpy as np                                    # noqa: E402
import benchmark_cloudy as bc                         # noqa: E402
import sweep_diamondback as sd                        # noqa: E402
import picaso.climate as climate                      # noqa: E402
import picaso.rcb_nlp as rn                           # noqa: E402
import picaso.rce_free_zones as fz                    # noqa: E402
import reference_models as rm                         # noqa: E402

climate.JACOBIAN_METHOD, climate.FLUX_METHOD = 'analytic', 'fused'
SRC = open(fz.__file__).read()


def sub(*pairs):
    s = SRC
    for a, b in pairs:
        assert s.count(a) == 1, (s.count(a), a)
        s = s.replace(a, b)
    return s


LIMIT = 'x_new = clip(limit_lnT(y, x, delta))'
CLIP = 'y = x + np.clip(clip(_newton(Ar, br, Ad, bd, c)) - x, -MAX_STEP, MAX_STEP)'
DAMP = 'step = damp_heating(y - x)'
SPLIT = 'cT, cw = coef[..., :N], coef[..., N:]'
V = dict(
    base=SRC,
    no_limiter=sub((LIMIT, 'x_new = clip(y)'), (CLIP, 'y = clip(_newton(Ar, br, Ad, bd, c))'), (DAMP, 'step = y - x')),
    no_t4=sub((DAMP, 'step = y - x')),
    uniform=sub((LIMIT, 'x_new = clip(x + step * min(1.0, 2 * t_limit / max(np.abs(step).max(), 1e-300)))'),
                (CLIP, 'y = _newton(Ar, br, Ad, bd, c); y = x + (y - x) * min(1.0, MAX_STEP / np.abs(y - x).max())'), (DAMP, 'step = y - x')),
    # PICASO's order: solve T with the zones held, then move each boundary by one layer
    zones_after=sub(('free = not final and (not settled or m < SETTLE)', 'free = m < 1e-3'), ('REPEATS = 2 ', 'REPEATS = 10**9 '),
                    ('c = two_zones(lcp(Ar, br, Ad, bd, c)[1])', 'c = _shift(conv, two_zones(lcp(Ar, br, Ad, bd, c)[1]))')),
    # opacities and chemistry held during each Newton step, as in PICASO
    fixed_opacity=sub(('        self.P = np.asarray(self.fr.pressure', '        od = self.fr.optical_derivatives\n        self.fr.optical_derivatives = '
                       'lambda T: [0 * a for a in od(T)]\n        self.P = np.asarray(self.fr.pressure')),
    fixed_cloud=sub((SPLIT, SPLIT + '\n        cT, cw = 0 * cT, 0 * cw')),
    lagged_kzz=sub(("a['mmw'], dT, dkz)", "a['mmw'], dT, 0 * dkz)")),
    no_reuse=sub(('m <= 0.25 * m_prev', 'False')))
MOD = {}
for k, s in V.items():
    m = types.ModuleType('picaso.fz_' + k)
    m.__package__ = 'picaso'
    exec(compile(s, k, 'exec'), m.__dict__)
    MOD[k] = m
CLEAR = ['base', 'search', 'no_limiter', 'no_t4', 'uniform', 'zones_after', 'fixed_opacity', 'no_reuse', 'picaso']
CLOUD = ['base', 'no_limiter', 'no_t4', 'uniform', 'zones_after', 'fixed_opacity', 'fixed_cloud', 'lagged_kzz', 'no_reuse']


def score(b, P, T, nstr, clouds):
    if clouds:
        return sd.score(b, P, T, nstr, False)
    M = fz.Model(b, rm.opacity_ck, T, None, sd.cd.adiabat)
    e = M.errors(T, nstr)
    m = {k: float(v) for k, v in sd.metrics(T, M.P, e['r'], nstr).items() if k in sd.KEYS}
    return m | dict(worst=max(m[k] / v for k, v in sd.LIMITS.items()))


def one(kind, name, variant, make, P, T0, rcb, clouds):
    b = make()
    rn.RCBPressureSystem.on_iterate = None
    try:
        if variant == 'picaso':
            r = bc.run_picaso(b)
            T, n, conv, its, jac, wall = r['T'], r['nstr'], r['converged'], len(r['t']), 0, r['wall']
        else:
            if variant == 'search':
                o = rn.solve_rce(b, rm.opacity_ck, np.array(T0, float), rcb, sd.cd.adiabat, verbose=False, method='search')
                n = (0, o['rcb_layer'] + (o['f'] > 0), len(T0) - 2, 0, 0, 0)
            else:
                cl = rn.VirgaClouds(b, sd.AdiabatBundle) if clouds else None
                o = MOD[variant].solve(b, rm.opacity_ck, np.array(T0, float), rcb, sd.cd.adiabat, cl, verbose=False,
                                       max_iter=40 if clouds else 100)
                n = o['nstr']
            T, conv, its, jac, wall = o['temperature'], o['converged'], o['newton_its'], o['jacobians'], o['wall']
        s = score(b, P, T, n, clouds)
        w = s['worst'] if s else np.inf
        print('ABL', kind, name, variant, int(conv), int(w <= 1), f'{w:.3g}', its, jac, f'{wall:.2f}', *[int(x) for x in n[1:5]], flush=True)
    except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as e:
        print('ABL', kind, name, variant, 0, 0, 'inf', 'nan', 'nan', 'nan', 0, 0, 0, 0, type(e).__name__, flush=True)


i, n = map(int, args.part.split('/'))
grid = [(t, g) for t in range(900, 2401, 100) for g in (31, 100, 316, 1000, 3160)]
jobs = []
if args.kind in ('clear', 'iso'):
    for t, g in (grid if args.kind == 'clear' else grid[::3]):
        nc = f't{t}g{g}nc_m0.0_co1.0'
        P, T = sd.cd.load_pt(nc)
        k = sd.egp_rcb(f't{t}g{g}nc', P)
        if args.kind == 'iso':
            T, k = np.full(len(P), float(t)), 80
        jobs.append((f't{t}g{g}', P, T, k, False, lambda t=t, g=g, P=P, T=T, k=k: rm.make_bundle(t, g, P, T, k)))
    names = CLEAR if args.kind == 'clear' else ['base', 'search', 'no_limiter', 'no_t4', 'uniform']
elif args.kind == 'table':
    for t, g in ((400, 1000), (700, 316), (1000, 1000), (1500, 100), (2000, 100)):
        P, T, k = rm.load_initial_guess(t, g)
        jobs.append((f't{t}g{g}', P, T, k, False, lambda t=t, g=g, P=P, T=T, k=k: rm.make_bundle(t, g, P, T, k)))
    jobs, names = jobs[:1] + jobs, ['base', 'search', 'picaso']           # the first is repeated: its first pass compiles
else:
    rng = np.random.default_rng(1225)
    done = sorted(f't{t}g{g}f{f}' for t, g in grid for f in (1, 2, 3, 4, 8))
    for t in range(900, 2401, 100):
        for mo in rng.choice([m for m in done if m.startswith(f't{t}g')], 2 if t % 200 else 1, replace=False):
            T, k = sd.cloudless(mo)
            jobs.append((str(mo), sd.cd.load_pt(f'{mo}_m0.0_co1.0')[0], T, k, True, lambda mo=mo, T=T, k=k: sd.setup(mo, T, k)))
    names = CLOUD
for name, P, T, k, clouds, make in jobs[i::n][:1 if args.smoke else None]:
    for v in names:
        one(args.kind, name, v, make, P, T, k, clouds)
