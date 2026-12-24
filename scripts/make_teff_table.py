import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
from load_diamondback import diamondback_pt  # 018b539
from matplotlib import cm
from matplotlib.lines import Line2D  # 018b539

__refdata__ = os.environ["picaso_refdata"]
picaso_path = os.path.dirname(__refdata__)
if not picaso_path.endswith("picaso"):
    picaso_path = os.path.dirname(picaso_path)

bobcat_path = os.path.join(__refdata__, "sonora_grids", "bobcat")

count_available_overall, count_all_overall = 0, 0
for fsed in ["nc", 1, 2, 3, 4, 8]:
    fsed_str = f"f{fsed}" if fsed != "nc" else "nc"
    fig, axs = plt.subplots(2, 3, figsize=(8, 6))
    log_gravs = [3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5]
    gravs = [10, 17, 31, 56, 100, 177, 316, 562, 1000, 1778, 3160]

    semimajors = [0.02, 0.04, 0.13, 0.5, np.inf]
    tints = np.arange(100, 2401, 50)
    cmap = cm.magma(np.linspace(0, 1, len(gravs) + 1))[:-1]

    for (k, semimajor) in enumerate(semimajors):
        all_tints = []
        all_teffs = []
        count_available, count_all = 0, 0
        for j, (loggrav, grav, c) in enumerate(zip(log_gravs, gravs, cmap)):
            tints_this = []
            teffs = []
            for tint in tints:
                semimajor_str = (
                    "ns" if semimajor == np.inf else f"semimajor{semimajor:.2f}"
                )
                fname = f"data/unified_restart/unified_tint{tint}_grav{grav}_{semimajor_str}_{fsed_str}.h5"
                count_all += 1
                count_all_overall += 1
                if os.path.exists(os.path.join(picaso_path, fname)):
                    with h5py.File(os.path.join(picaso_path, fname)) as f:
                        if "pressure" in f:
                            count_available += 1
                            count_available_overall += 1
                            pressure, temperature = (
                                np.array(f["pressure"]),
                                np.array(f["temperature"]),
                            )
                            tints_this.append(tint)
                            teffs.append(f.attrs["effective_temperature"])
                else:
                    print(fname)
                           

            all_tints.append(tints_this)
            all_teffs.append(teffs)

            t = f"a = {semimajor} au" if semimajor < np.inf else "no star"
            curr_ax = axs[k // 3, k % 3]
            curr_ax.plot(tints_this, teffs, color=c, label=f"log g = {loggrav}")
            curr_ax.invert_yaxis()
            axs[1, k % 3].set_xlabel("Tint (K)")
            curr_ax.set_ylabel("Teff (K)")
            curr_ax.set_xlim((np.min(tints) - 10, np.max(tints) + 10))
            curr_ax.set_ylim((0, 2500))
            curr_ax.set_title(f"{t}, {fsed_str}")
            if k % 3 > 0:
                curr_ax.yaxis.set_visible(False)
            if k // 3 == 0:
                curr_ax.xaxis.set_visible(False)

        print(f"{fsed = }, {semimajor = }: {count_available} / {count_all}")
        Teff_table = 0.1 * np.ones((len(gravs), len(teffs)))
        for j, grav in enumerate(gravs):
            if len(all_tints[j]) > 1:
                Teff_table[j, :] = np.interp(tints, all_tints[j], all_teffs[j])

    handles, labels = axs[1, 1].get_legend_handles_labels()  # 018b539
    handles += [Line2D([], [], color="k", ls="--", lw=2)]  # 018b539
    axs[1, 1].legend(handles, labels, fontsize="small", bbox_to_anchor=(1.2, 1.05))  # 018b539
    fig.delaxes(axs[1,2])
    figpath = os.path.join(picaso_path, f"figures/teff/teff_table_{fsed_str}.png")
    plt.savefig(figpath, dpi=600)
    print(figpath)
    plt.close(fig)

print(f"{count_available_overall} / {count_all_overall}")
