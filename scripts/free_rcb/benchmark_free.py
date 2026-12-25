"""
The free-zone solver (picaso/rce_free_zones.py) on a cloudy model, from our cloudless solution: benchmark_cloudy.py --solver two.

    python -u benchmark_free.py --model t900g316f4 [--out benchmark_free]      # figures/cloudy/<out>/<model>_two_cl.npz
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_cloudy as bc               # noqa: E402

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', default='benchmark_free')
    a = ap.parse_args()
    start = bc.cloudless_start(a.model)     # cached in figures/cloudy/benchmark
    bc.cloudless_start = lambda model: start
    bc.OUT = os.path.join(HERE, '..', '..', 'figures', 'cloudy', a.out)
    os.makedirs(bc.OUT, exist_ok=True)
    sys.argv = ['benchmark_cloudy.py', '--model', a.model, '--solver', 'two']
    bc.main()
