# %%
# How solve_rce scales when independent solves run in parallel, one single-threaded process each.
#
# The 10 solves are the five reference models, each from PICASO's stored guess and from an
# isothermal start at Teff. For each worker count the script runs all 10 through a process pool.
# Every worker first compiles the numba kernels (excluded from the timings), then waits until all
# workers are ready. It reports:
#   - the makespan (first start to last finish);
#   - each solve's own wall time;
#   - the speedup over running the same solves one after another, and its efficiency.
#
# usage: python parallel_solves.py [--workers 1 2 4 6 8 10]
import os
for _v in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'          # one thread per process; inherited by the spawned workers
import argparse
import multiprocessing as mp
import resource
import sys
import time
import warnings
warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np

MODELS = [(400, 1000), (700, 316), (1000, 1000), (1500, 100), (2000, 100)]
JOBS = [(t, g, start) for t, g in MODELS for start in ('stored', 'isothermal')]


def _init(barrier):
    global load_initial_guess, make_bundle, opacity_ck, adiabat, solve_rce, SHALLOW_START
    import warnings
    warnings.filterwarnings('ignore')
    from reference_models import load_initial_guess, make_bundle, opacity_ck, adiabat
    from picaso.rcb_nlp import solve_rce, SHALLOW_START, CoupledFluxResidual
    P, Tg, n0 = load_initial_guess(1000, 1000)          # compile get_fluxes and the Jacobian kernels
    cr = CoupledFluxResidual(make_bundle(1000, 1000, P, Tg, n0), opacity_ck, Tg)
    cr(Tg); cr.jacobian(Tg)
    barrier.wait()


def _solve(job):
    tint, grav, start = job
    P, Tg, n0 = load_initial_guess(tint, grav)
    T0 = Tg if start == 'stored' else np.full_like(Tg, float(tint))
    t0 = time.time()
    out = solve_rce(make_bundle(tint, grav, P, T0, n0), opacity_ck, T0, SHALLOW_START, adiabat, verbose=False)
    t1 = time.time()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30    # bytes on macOS
    return dict(job=job, start=t0, end=t1, wall=t1 - t0, layer=out['rcb_layer'], conv=bool(out['converged']),
                pid=os.getpid(), rss_gb=rss)


def run(nworkers):
    ctx = mp.get_context('spawn')
    barrier = ctx.Manager().Barrier(nworkers)
    with ctx.Pool(nworkers, initializer=_init, initargs=(barrier,)) as pool:
        res = pool.map(_solve, JOBS, chunksize=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', nargs='+', type=int, default=[1, 2, 4, 6, 8, 10])
    args = ap.parse_args()
    serial = per_job_serial = None
    print(f'{len(JOBS)} solves; cores: {os.cpu_count()}', flush=True)
    print(f'{"workers":>7} {"makespan":>9} {"sum of walls":>13} {"median wall":>12} {"max wall":>9} '
          f'{"speedup":>8} {"efficiency":>10} {"peak RSS/worker":>16}  all converged', flush=True)
    layers = set()
    for n in args.workers:
        res = run(n)
        walls = np.array([r['wall'] for r in res])
        span = max(r['end'] for r in res) - min(r['start'] for r in res)
        if n == 1:
            serial, per_job_serial = span, {r['job']: r['wall'] for r in res}
        speedup = serial / span if serial else float('nan')
        print(f'{n:>7} {span:8.1f}s {walls.sum():12.1f}s {np.median(walls):11.1f}s {walls.max():8.1f}s '
              f'{speedup:7.2f}x {speedup / n:9.0%} {max(r["rss_gb"] for r in res):14.2f} GB  '
              f'{all(r["conv"] for r in res)}', flush=True)
        if per_job_serial and n > 1:
            print('         per-solve slowdown vs serial: ' + ', '.join(
                f'{r["job"][0]}K/{r["job"][2][:3]} {r["wall"] / per_job_serial[r["job"]]:.1f}x' for r in res), flush=True)
        layers |= {(r['job'][0], r['job'][2], r['layer']) for r in res}
    print('RCB layers (all runs):', ', '.join(f'{t}K/{s[:3]}:{l}' for t, s, l in sorted(layers)))


if __name__ == '__main__':
    main()
