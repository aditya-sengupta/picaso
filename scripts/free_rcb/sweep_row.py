"""One line per saved run: python sweep_row.py <benchmark folder> model ..."""
import os
import sys

import numpy as np

B = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures', 'cloudy')
for m in sys.argv[2:]:
    f = os.path.join(B, sys.argv[1], f'{m}_two_cl.npz')
    if not os.path.exists(f):
        print(m, 'missing')
        continue
    z = np.load(f, allow_pickle=True)
    n, N = z['nstr'], len(z['P'])
    conv, rad = np.zeros(N - 1, bool), np.zeros(N, bool)
    conv[n[1]:(n[3] if n[3] else n[2] + 1)] = True
    rad[:n[1] + 1] = True
    if n[3]:
        conv[n[4]:n[5] + 1] = True
        rad[n[3] + 1:n[4] + 1] = True
    print(f"{m:14s} converged {int(z['converged'])} zones {n[1:5].tolist()} J {int(z['jacobians'])} its {int(z['newton_its'])} max r conv {z['r'][1:][conv].max():+.1e} "
          f"max|r| rad {np.abs(z['r'][rad]).max():.1e} wall {float(z['wall']):.0f}s")
