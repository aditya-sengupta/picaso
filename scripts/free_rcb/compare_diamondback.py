"""Saved two-zone solutions against the Sonora Diamondback profiles they share a pressure grid with."""
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cloudy_diamondback as cd                      # noqa: E402

BENCH = os.path.join(HERE, '..', '..', 'figures', 'cloudy', 'benchmark')


def main():
    rows = []
    for f in glob.glob(os.path.join(BENCH, '*_two_cl.npz')):
        m = os.path.basename(f)[:-len('_two_cl.npz')]
        z = np.load(f, allow_pickle=True)
        P, Td = cd.load_pt(f'{m}_m0.0_co1.0')
        T, n = z['T'], z['nstr']
        assert np.allclose(P, z['P'])
        teff = int(re.match(r't(\d+)', m)[1])
        d = T / Td - 1
        k = int(np.argmax(np.abs(d)))
        ph = int(np.argmin(np.abs(T - teff)))        # roughly the photosphere
        conv = np.zeros(len(P) - 1, bool)
        conv[n[1]:(n[3] if n[3] else n[2] + 1)] = True
        if n[3]:
            conv[n[4]:n[5] + 1] = True
        rc = float(z['r'][1:][conv].max())
        rp = None
        g = f.replace('_two_cl', '_picaso_cl')
        if os.path.exists(g):
            rp = np.load(g, allow_pickle=True)['T'] / Td - 1
        rows.append((*map(int, re.findall(r'\d+', m)), 100 * np.sqrt(np.mean(d ** 2)), 100 * d[k], P[k], 100 * d[ph], 100 * d[-1], n.tolist(), rc, rp))
    print('T_ours/T_Diamondback - 1 in %:  rms, largest (at P bar), near the photosphere, bottom of the grid')
    for r in sorted(rows, key=lambda r: (r[2], r[0], r[1])):
        print(f't{r[0]} g{r[1]} f{r[2]}: rms {r[3]:5.1f}  max {r[4]:+6.1f} at {r[5]:8.2g} bar  phot {r[6]:+5.1f}  deep {r[7]:+5.1f}  {r[8]}'
              + (f'  conv r>0 {r[9]:+.1e}' if r[9] > 1e-6 else '')
              + (f'  | PICASO: rms {100 * np.sqrt(np.mean(r[10] ** 2)):.1f} max {100 * r[10][np.argmax(np.abs(r[10]))]:+.1f}' if r[10] is not None else ''))
    a = np.array([[r[3], abs(r[4]), abs(r[6]), abs(r[7])] for r in rows])
    ok = np.array([r[9] <= 1e-6 for r in rows])
    for name, s in (('all', ok | True), ('consistent zones', ok), ('convective r > 0', ~ok)):
        print(f'{name}: {s.sum()} models; median rms {np.median(a[s, 0]):.1f}%, median max {np.median(a[s, 1]):.1f}%, within 5% everywhere {np.sum(a[s, 1] < 5)}, within 10% {np.sum(a[s, 1] < 10)}, worst {a[s, 1].max():.0f}%')


if __name__ == '__main__':
    main()
