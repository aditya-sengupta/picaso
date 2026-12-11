# %%
import os

import h5py
import numpy as np
from matplotlib import pyplot as plt
import virga.justdoit as vj
# %%
# tint_s = 150
grav = 17
semimajor = np.inf
pressure = None
for tint in np.arange(100, 1601, 50):
    p = f"../data/unified_restart/unified_tint{tint}_grav{grav}_ns_f8.h5"
    if os.path.exists(p):
        with h5py.File(p) as f:
            nstr_upper_init = int(f.attrs["nstr_upper_init"])
            pressure = np.array(f["pressure"])
            plt.semilogy(np.array(f["temperature"]), pressure, label=tint)
            plt.scatter([f.attrs["t10"]], [10])

cloud_species = ["MgSiO3", "Mg2SiO4", "Fe", "Al2O3"]
cloud_colors = ["#CC5555", "#3BA39C", "#CCB84D", "#FF8C00"]
if pressure is not None:
    for gas, color in zip(cloud_species, cloud_colors):
        cond_pressure, cond_temperature = vj.condensation_t(
            gas, mh=1, mmw=2.2, pressure=pressure
        )
        plt.semilogy(
            cond_temperature,
            cond_pressure,
            ls="--",
            color=color,
            label=f"{gas} condensation",
        )

plt.title(f"{grav = }, {tint = }, {semimajor = }")
plt.legend()
plt.xlabel("Temperature (K)")
plt.ylabel("Pressure (bar)")
plt.gca().invert_yaxis()
# %%
