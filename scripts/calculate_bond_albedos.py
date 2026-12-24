# %%
import numpy as np
import h5py
import os
from astropy import units as u, constants as c
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.lines import Line2D
# %%
#T_int - interior heat
#T_eq - just from the star
#T_eff - total energy

#$T_{\text{int}}^4 + T_{\text{eq}}^4 = T_{\text{eff}}^4$
#I'm trying to find $a$ using Teff^4 - Tint^4 and the standard formula

# %%
tstar = 5778 * u.K
rstar = 1 * u.Rsun
luminosity = 4 * np.pi * c.sigma_sb * rstar ** 2 * tstar ** 4

picaso_path = os.getenv("picaso_refdata")

def bond_albedo(semimajor, grav, tint, fsed):
    fsed_str = f"f{fsed}" if fsed != "nc" else "nc"
    filename = f"unified_tint{tint}_grav{grav}_semimajor{semimajor:.2f}_{fsed_str}.h5"
    with h5py.File(os.path.join(picaso_path, "..", "data", "unified_restart", filename)) as f:
        teff = f.attrs["effective_temperature"]
        #upward = f["flux_ir_attop"][:].sum()
        #net = f["flux_balance_flux_net_ir"][0]
        #downward = upward - net
        print(tint, teff)
        if tint < teff:
            teq = (teff ** 4 - tint ** 4) ** (1/4)
        else:
            teq = 0
        print((teq * u.K) ** 4 * (semimajor * u.AU) ** 2)
        print(float((16 * np.pi * c.sigma_sb * (teq * u.K) ** 4 * (semimajor * u.AU) ** 2) / (luminosity)))
        bond_albedo = float(1 - (16 * np.pi * c.sigma_sb * (teq * u.K) ** 4 * (semimajor * u.AU) ** 2) / (luminosity))

    return bond_albedo #np.clip(bond_albedo, 0, 1)

# %%
bond_albedo(0.5, 10, 2200, 2)

# %%

tints = np.arange(100, 2401, 50)
log_gravs = [3, 4.25, 5.5]
gravs = [10, 177, 3160]
colors = colormaps["magma"](np.linspace(0, 1, len(gravs) + 1))[:-1]
# Match t10_tracks_in_paper.py: color identifies gravity, style/opacity irradiation.
# Bond albedo is only defined for the irradiated cases.
irradiation_styles = [
    (0.02, 1.0, "-"),
    (0.04, 0.85, "-."),
    (0.13, 0.7, "--"),
    (0.5, 0.45, ":"),
]
track_linewidth = 2.4
fsed = "2"
fig, ax = plt.subplots(figsize=(8, 6))
for semimajor, alpha, linestyle in irradiation_styles:
    for grav, color in zip(gravs, colors):
        ax.plot(
            tints, [bond_albedo(semimajor, grav, tint, fsed) for tint in tints],
            color=color, alpha=alpha, linestyle=linestyle,
            linewidth=track_linewidth,
            solid_capstyle="round", dash_capstyle="round",
        )
ax.set_title(rf"$f_{{\mathrm{{sed}}}} = {fsed}$")
ax.set_xlabel(r"$T_{\mathrm{int}}$ (K)")
ax.set_ylabel("Bond albedo")
ax.set_ylim((0, 1))

legend_handles = [
    Line2D(
        [], [], color=color, linewidth=track_linewidth,
        label=rf"$\log g = {log_grav:g}$ [cgs]",
    )
    for log_grav, color in zip(log_gravs, colors)
] + [
    Line2D(
        [], [], color="0.15", alpha=alpha, linestyle=linestyle,
        linewidth=track_linewidth, label=rf"$a = {semimajor:g}$ au",
    )
    for semimajor, alpha, linestyle in irradiation_styles
]
ax.legend(handles=legend_handles, loc="lower left")
fig.tight_layout()
# %%
