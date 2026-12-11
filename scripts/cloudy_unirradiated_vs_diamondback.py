# %%
# this isolates the effect of not having the thermal feedback on the cloud structure

import sys
import json
from scipy.integrate import ode
from picaso.grad import did_grad_cp
from collections import namedtuple
__refdata__ = os.environ['picaso_refdata']
sys.path.append(".")
from load_diamondback import diamondback_pt, find_cloudbase_diamondback

cp_grad = json.load(open(os.path.join(__refdata__,'climate_INPUTS','specific_heat_p_adiabat_grad.json')))

AdiabatBundle = namedtuple('AdiabatBundle', ['t_table', 'p_table', 'grad','cp'])
AdiabatBundle = AdiabatBundle(
    np.array(cp_grad['temperature']),
    np.array(cp_grad['pressure']),
    np.array(cp_grad['adiabat_grad']),
    np.array(cp_grad['specific_heat'])
)

bobcat_path = os.path.join(os.getenv('picaso_refdata'),'sonora_grids','bobcat')

def _dTdp(p, t):
    grad_x, _ = did_grad_cp(np.asarray(t).item(), np.asarray(p).item(), AdiabatBundle)
    return float(grad_x) * t / p

def t10(p_col, t_col):
    solver = ode(_dTdp).set_integrator('dopri5', rtol=1e-8, atol=1e-8, nsteps=5000)
    idx = np.where(t_col < 5199)[0][-1]
    solver.set_initial_value(t_col[idx], p_col[idx])
    solver.integrate(10.0)
    return float(solver.y[0])

fseds = [1, 2, 3, 4, 8]
gravs = [31, 100, 316, 1000, 3160]
teffs = np.arange(900, 2401, 100)

grav, fsed = 316, 1
def t10_diff(tint, grav, fsed):
    with h5py.File(__refdata__ + f"../data/unified_restart/unified_tint{tint}_grav{grav}_ns_f{fsed}.h5") as f:
        return f.attrs["t10"] - t10(*diamondback_pt(tint, grav, fsed))

for fsed in fseds:
    plt.plot(teffs, [t10_diff(t, grav, fsed) for t in teffs])
# %%
