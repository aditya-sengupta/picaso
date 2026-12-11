# %%
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
import virga.justdoit as vj

# Compare all fsed values at fixed gravity and irradiation in each panel.

picaso_path = os.getenv("picaso_refdata")

def t10_difference(tint, grav, a, fsed):
    fsed_str = f"f{fsed}" if fsed != np.inf else "nc"
    with h5py.File(picaso_path + f"../data/unified_restart/unified_tint{tint}_grav{grav}_semimajor{a:.2f}_{fsed_str}.h5") as f:
        irradiated = f.attrs["t10"]

    with h5py.File(picaso_path + f"../data/unified_restart/unified_tint{tint}_grav{grav}_ns_{fsed_str}.h5") as f:
        unirradiated = f.attrs["t10"]

    return irradiated - unirradiated

temps = np.arange(100, 2401, 50)
gravs = [10, 177, 3160]
semimajors = [0.02, 0.04, 0.13, 0.5]
fseds = [1, 2, 3, 4, 8, np.inf]
colors = plt.cm.inferno(np.linspace(0.1, 0.85, len(fseds)))
fig, axs = plt.subplots(
    len(gravs), len(semimajors), figsize=(10, 6),
    sharex=True, sharey=True, layout="constrained",
)
for i, grav in enumerate(gravs):
    for j, a in enumerate(semimajors):
        ax = axs[i, j]
        for fsed, color in zip(fseds, colors):
            ax.plot(
                temps, [t10_difference(t, grav, a, fsed) for t in temps],
                color=color, label=rf"$f_{{\rm sed}} = {fsed}$",
            )
        ax.set_title(f"a = {a} au, g = {grav} m/s²")
        ax.set_xticks([0, 800, 1600, 2400], [0, 800, 1600, 2400])
        ax.set_ylim((-400, 800))
        if i == len(gravs) - 1:
            ax.set_xlabel("Tint (K)")
        if j == 0:
            ax.set_ylabel(r"$T_{10}$(irr) - $T_{10}$(unirr) (K)")
axs[-1, -1].legend(fontsize="small")
# %%
# visual inspection of the above plot shows me that it's at grav = 10, a = 0.04
# 
min_temp = temps[np.argmin([t10_difference(t, 10, 0.04, 1) for t in temps])]
fig, axs = plt.subplots(1, 2, figsize=(8,4))

with h5py.File(picaso_path + f"../data/unified_restart/unified_tint{min_temp}_grav10_semimajor0.04_f1.h5") as f:
    pressure = np.array(f["pressure"])
    axs[0].semilogy(np.array(f["temperature"]), pressure, label="Irradiated")
    axs[1].loglog(np.array(f["cloud_opd"])[:,55], np.array(f["layer_pressure"]))

with h5py.File(picaso_path + f"../data/unified_restart/unified_tint{min_temp}_grav10_ns_f1.h5") as f:
    axs[0].semilogy(np.array(f["temperature"]), np.array(f["pressure"]), label="Unirradiated")
    axs[1].loglog(np.array(f["cloud_opd"])[:,55], np.array(f["layer_pressure"]))

cloud_species = ["MgSiO3", "Mg2SiO4", "Fe", "Al2O3"]
cloud_colors = ["#CC5555", "#3BA39C", "#CCB84D", "#FF8C00"]
for gas, color in zip(cloud_species, cloud_colors):
    cond_pressure, cond_temperature = vj.condensation_t(
        gas, mh=1, mmw=2.2, pressure=pressure
    )
    axs[0].semilogy(
        cond_temperature, cond_pressure, ls="--", color=color,
        label=f"{gas} condensation",
    )

axs[0].legend(fontsize="small")
axs[0].invert_yaxis()
axs[1].invert_yaxis()
# %%
plt.figure()
for t in temps:
    for a in semimajors:
        plt.scatter([t10_difference(t, g, a, 1) for g in gravs], [cloud_base_pressure(t, g, a, 1) for g in gravs])
plt.yscale('log')
plt.gca().invert_yaxis()
# %%
