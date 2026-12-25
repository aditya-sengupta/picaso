"""Table of ablate.py's results: each variant against the base solver on the models where both ran. python summarize_ablation.py logs..."""
import sys
import pandas as pd

R = [x.split()[1:14] for f in sys.argv[1:] for x in open(f) if x.startswith('ABL')]
D = pd.DataFrame([r[:9] for r in R], columns='kind model v conv ok worst its jac wall'.split())
D[['conv', 'ok', 'worst', 'its', 'jac', 'wall']] = D[['conv', 'ok', 'worst', 'its', 'jac', 'wall']].astype(float)
for kind, d in D.groupby('kind'):
    b = d[d.v == 'base'].set_index('model')
    print(f'\n{kind}: {len(b)} models')
    out = []
    for v, q in d.groupby('v'):
        q = q.set_index('model')
        m = q.index.intersection(b.index)
        q, c = q.loc[m], b.loc[m]
        both = (q.ok == 1) & (c.ok == 1)
        out.append(dict(variant=v, n=len(m), crashed=int(q.its.isna().sum()), conv=int(q.conv.sum()), base_conv=int(c.conv.sum()), ok=int(q.ok.sum()), base_ok=int(c.ok.sum()),
                        n_both=int(both.sum()), steps=q.its[both].median(), base_steps=c.its[both].median(), jac=q.jac[both].mean(), base_jac=c.jac[both].mean(),
                        wall=q.wall[both].mean(), base_wall=c.wall[both].mean(), wall_ratio=(q.wall[both] / c.wall[both]).median(), steps_ratio=(q.its[both] / c.its[both]).median()))
    print(pd.DataFrame(out).round(2).to_string(index=False))
