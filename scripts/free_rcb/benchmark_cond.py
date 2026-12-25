"""
benchmark_cloudy.py's two-zone solve with the condensation limiter (condensation_limiter.py) and the solver's own Jacobian.

    python -u benchmark_cond.py --model t1700g3160f2

Same start (our cloudless solution, level 40), stopping rules and output fields as `benchmark_cloudy.py --solver two
--start-level 40`; results go to figures/cloudy/<out>/<model>_two_cl.npz (default benchmark_cond).
--warm-only leaves the condensation term out (K = 0, a plain tanh limiter) in solves from the cloudless start profile
(RCBPressureSystem.cold_start), where the profile has to cross condensation curves to get near the answer.
"""
import argparse
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_cloudy as bc               # noqa: E402
import condensation_limiter as cn           # noqa: E402
import consistent_limiters as con           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--delta', default='0.1', help='limit away from the condensation curves, in ln T')
    ap.add_argument('--out', default='benchmark_cond')
    ap.add_argument('--warm-only', action='store_true')
    a = ap.parse_args()
    import picaso.rcb_nlp as rn
    start = bc.cloudless_start(a.model)      # cached beside the pnjlim runs
    bc.cloudless_start = lambda model: start
    bc.OUT = os.path.join(HERE, '..', '..', 'figures', 'cloudy', a.out)
    cn.setup(a.model)
    con.install('spice', 'cond', a.delta)
    if a.warm_only:
        warm, cold = cn.limiter(1.0), cn.limiter(0.0)
        rn.RCBPressureSystem.limit_lnT = lambda self, x, v, delta: (cold if self.cold_start else warm)(x, v, delta)
    print(f'limiter: cond:{a.delta}{" (tanh in solves from the start profile)" if a.warm_only else ""}, spice Jacobian; {rn.__file__} sha1 '
          f'{hashlib.sha1(open(rn.__file__, "rb").read()).hexdigest()[:10]}', flush=True)
    sys.argv = ['benchmark_cloudy.py', '--model', a.model, '--solver', 'two', '--start-level', '40']
    bc.main()


if __name__ == '__main__':
    main()
