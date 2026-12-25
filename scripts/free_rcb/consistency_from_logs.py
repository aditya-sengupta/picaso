"""
Each sweep model's consistency by the solver's own test, from its log's last 'two-zone search' line: max r over
fully convective layers (a layer a boundary cuts through may have r > 0) and max(nabla - nabla_ad) over radiative ones.

    python consistency_from_logs.py logs/cloudy_sweep_f2 logs/cloudy_sweep_cond
"""
import collections
import glob
import os
import re
import sys

for d in sys.argv[1:]:
    c, bad = collections.Counter(), []
    for f in sorted(glob.glob(os.path.join(d, 't*f2.log'))):
        t, m = open(f).read(), os.path.basename(f)[:-6]
        q = re.findall(r'two-zone search: (.*?); boundaries.*?max r over convective layers (\S+), max \(nabla - nabla_ad\) radiative (\S+)', t)
        if not q or 'RESULT' not in t:
            c['failed'] += 1
            bad.append((m, 'failed'))
            continue
        r, h = float(q[-1][1]), float(q[-1][2])
        k = 'consistent' if r <= 1e-6 and h <= 1e-6 else 'inconsistent > 5%' if max(r, h) > .05 else 'inconsistent 0.5-5%' if max(r, h) > 5e-3 else 'inconsistent < 0.5%'
        c[k] += 1
        if k != 'consistent':
            bad.append((m, f'r {r:+.1e} dn {h:+.1e}'))
    print(d, dict(c))
    for b in bad:
        print('   ', *b)
