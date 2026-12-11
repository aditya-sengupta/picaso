# %%
import numpy as np
import h5py
from virga import justdoit as vj
import os
from astropy import units as u
import pandas as pd
# %%
a = 0.13
grav = 10
tint = 1600
fsed = 1

picaso_path = os.getenv("picaso_refdata")

with h5py.File(picaso_path + f"../data/unified_restart/unified_tint{tint}_grav{grav}_semimajor{a:.2f}_nc.h5") as f:
    pressure_grid, temp_guess = np.array(f["pressure"]), np.array(f["temperature"])

cloud_species = ["MgSiO3", "Mg2SiO4", "Fe", "Al2O3"]
virga_path = os.getenv('virga')
kz = np.ones_like(pressure_grid) * 1e10 # idk
virga_planet = vj.Atmosphere(cloud_species, fsed=fsed, mh=1, mmw=2.2)
virga_planet.gravity(gravity=grav, gravity_unit=u.Unit('m/(s**2)'))
virga_planet.ptk(df = pd.DataFrame({'pressure':pressure_grid, 'temperature': temp_guess, 'kz': kz}), kz_min=1e5, latent_heat=True)
virga_out = vj.compute(virga_planet, as_dict=True, directory=os.path.join(virga_path, "refrind"))

layer_pressure = np.sqrt(pressure_grid[1:] * pressure_grid[:-1])
# %%
# not clear to me that these are far enough apart that it would create the double peak thingy
for i in range(4):
    plt.loglog(virga_out["condensate_mmr"][:,i], layer_pressure)

plt.gca().invert_yaxis()
# %%
