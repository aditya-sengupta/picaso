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
        cloudy = f.attrs["t10"]

    with h5py.File(picaso_path + f"../data/unified_restart/unified_tint{tint}_grav{grav}_semimajor{a:.2f}_nc.h5") as f:
        cloudless = f.attrs["t10"]

    return cloudy - cloudless

def cloud_base_pressure(tint, grav, a, fsed):
    fsed_str = f"f{fsed}" if fsed != np.inf else "nc"
    with h5py.File(picaso_path + f"../data/unified_restart/unified_tint{tint}_grav{grav}_semimajor{a:.2f}_{fsed_str}.h5") as f:
        opd = np.array(f["fixed_opd"])
        cloud_indices = np.where(np.sum(opd, axis=1) > 0)[0]
        if len(cloud_indices) > 0:
            cloud_base = f["layer_pressure"][cloud_indices[-1]]
            return cloud_base

    return None

# %%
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
        ax.set_ylim((-350, 750))
        if i == len(gravs) - 1:
            ax.set_xlabel("Tint (K)")
        if j == 0:
            ax.set_ylabel("T10 - T10 cloudless (K)")
axs[0, 0].legend(fontsize="small")
# %%
for t in temps:
    for a in semimajors:
        plt.scatter([t10_difference(t, g, a, 2) for g in gravs], [cloud_base_pressure(t, g, a, 2) for g in gravs])
plt.yscale('log')
plt.gca().invert_yaxis()
# %%
