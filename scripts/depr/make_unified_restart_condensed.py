# threadripper ~ is full, and its /data directory is messed up for some reason
# i can't rsync the full grid back up to threadripper ~ because of space
# so this script will make a new grid, unified_restart_condensed
# with only the T/P profiles
# and I'll rsync that up to threadripper so I can fill in the rest of the grid
# %%
import h5py
import os
import tqdm

fnames = os.listdir("../data/unified_restart")

for fname in tqdm.tqdm(fnames):
    with h5py.File(f"../data/unified_restart/{fname}") as f:
        pressure, temperature, cvz_locs = np.array(f["pressure"]), np.array(f["temperature"]), np.array(f["cvz_locs"])
        with h5py.File(f"../data/unified_restart_condensed/{fname}", "w") as f_write:
            f_write["pressure"] = pressure
            f_write["temperature"] = temperature
            f_write["cvz_locs"] = cvz_locs
# %%
