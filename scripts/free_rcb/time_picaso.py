"""
PICASO climate() from the same cloudless start as
benchmark_cond.py, one record per opacity update against wall time: figures/cloudy/<out>/<model>_picaso_cl.npz.
PICASO uses the new solver's kernels (exact analytic Jacobian, fused fluxes), so that a comparison shows the algorithms;
--default-kernels keeps its own finite-difference Jacobian and flux routine.

    python -u time_picaso.py --model t1200g3160f2 --out iterations/matched
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_cloudy as bc               # noqa: E402
import picaso.climate as climate            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--out', default='iterations')
ap.add_argument('--default-kernels', action='store_true')
ap.add_argument('--start', default='cloudless', choices=['cloudless', 'f'],
                help="f: Diamondback's cloudy profile and RCB (saved as <model>_picaso.npz)")
a = ap.parse_args()
if not a.default_kernels:
    climate.JACOBIAN_METHOD, climate.FLUX_METHOD = 'analytic', 'fused'
print(f'PICASO kernels: Jacobian {climate.JACOBIAN_METHOD}, fluxes {climate.FLUX_METHOD}', flush=True)
if a.start == 'cloudless':
    start = bc.cloudless_start(a.model)     # cached beside the pnjlim runs
    bc.cloudless_start = lambda model: start
bc.OUT = os.path.join(HERE, '..', '..', 'figures', 'cloudy', a.out)
sys.argv = ['benchmark_cloudy.py', '--model', a.model, '--solver', 'picaso', '--start', a.start]
bc.main()
