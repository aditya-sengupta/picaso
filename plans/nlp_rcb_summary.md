# A continuous radiative-convective boundary in PICASO: agreement with the existing solver and run time

PICASO finds radiative-convective equilibrium by solving for flux balance with the radiative-convective boundary (RCB) held fixed, then moving the boundary and solving again (Mukherjee et al. 2023). The search starts deep and grows the convective zone upward, one or two layers at a time, and it cannot shrink a zone that has grown too far. A single cloudless model therefore takes minutes, and the answer can depend on the initial guess for the boundary. It was unclear whether the boundary could be solved for directly, and whether doing so would give the same atmospheres.

It can, once the RCB is treated as a continuous pressure. For cloudless brown dwarfs with one convective zone, the new solver places the RCB within one layer of PICASO's and runs 16–48 times faster. Most of that gain comes from an exact flux Jacobian and a faster flux routine, both of which PICASO's own search can also use. Against PICASO with both changes, the new solver ranges from equally fast to 3.4 times faster. Two limits apply. The cloudless solver assumes a single convective zone and gives wrong structures where PICASO finds a detached one. With self-consistent clouds, an extended version is faster than PICASO on six of eight models, by smaller factors.

## Why a continuous boundary can be searched efficiently

With the RCB fixed at a layer, flux balance above it and the adiabat below it determine a temperature profile. Every choice of layer gives such a profile, so flux balance alone cannot select the RCB. Physical consistency can. If the RCB is too deep, a radiative layer becomes superadiabatic. If it is too shallow, some convective layer already carries more than $\sigma T_{\rm eff}^4$ by radiation, so convection would have to carry heat downward. Only the correct RCB passes both tests.

These profiles are isolated from one another when the RCB must sit on a grid layer, which is why direct optimization over convective indicators failed: the optimizer had no path from one boundary to the next. The new formulation makes the RCB pressure $P_b$ a continuous variable and lets the layer containing it blend flux balance with the adiabat. The profiles then form a smooth curve $T(P_b)$, and the solution is the deepest stable point on it. Because each trial shows whether the boundary is too deep or too shallow, the solver can bisect on $P_b$ from a shallow start. Optimizing $T$ and $P_b$ together with a general nonlinear solver was less reliable, converging from only three of six starting points.

Figure 1 shows the effect on the search. PICASO steps through 16 boundary positions and spends its first 50 s at the deepest one, where the radiative zone is largest. The new solver tries seven.

![RCB pressure against wall time for both solvers](../figures/nlp_rcb_search_1500_100.png)

**Figure 1.** RCB pressure assumed by each solver against wall time, for a cloudless model with $T_{\rm eff}=1500$ K and $g=100$ m s⁻². Both start from an isothermal 1500 K profile. Each marker is a new trial boundary, and the last marker is the solution. Compilation is excluded. This run predates the faster flux routines of Table 1.

## Cloudless models: agreement with PICASO

In the three models where PICASO finds one convective zone, the two solvers agree on the RCB at 1000 and 2000 K, and in all three models their temperatures differ by less than 1% when started from the same stored profile. At 1500 K the new solver puts the RCB one layer higher. The likely reason is PICASO's stopping tolerance: it accepts a flux imbalance of up to 0.5% of $\sigma T_{\rm eff}^4$, and its 1500 K solution is close to that limit, while the new solver balances flux to about $10^{-8}$. This explanation has not been checked layer by layer.

The 400 and 700 K models are different. PICASO finds a detached convective zone in both, which a single boundary cannot represent. At 700 K the new solver forces PICASO's intermediate radiative region onto the adiabat, although radiation there carries up to 78% more than the required flux, and temperatures differ by up to 8%. The new solver's answer is wrong at 700 K, and at 400 K neither solver's answer is fully consistent. An extension with two convective zones exists and is used for the cloudy models below, but these two models have not been rerun with it.

## Cloudless models: where the speedup comes from

**Table 1.** Wall time in seconds for cloudless models, single-threaded, from the same initial temperature profile. RCB layers are numbered downward. "Faster fluxes" replaces PICASO's thermal flux routine with an equivalent one; "exact Jacobian" also replaces its finite-difference Jacobian. The new solver uses the same flux routine, and an exact Jacobian that also includes the temperature dependence of chemistry and opacity.

| $T_{\rm eff}$ (K), $g$ (m s⁻²) | RCB layer, PICASO / new | PICASO | PICASO, faster fluxes | PICASO, faster fluxes and exact Jacobian | New solver |
|---|---|---|---|---|---|
| 1000, 1000 | 77 / 77 | 83.1 | 27.9 | 5.1 | 5.3 |
| 1500, 100 | 63 / 62 | 216.6 | 70.4 | 15.2 | 4.5 |
| 2000, 100 | 55 / 55 | 195.3 | 62.4 | 12.1 | 4.7 |
| 400, 1000 (detached zone) | 65 / 51 | 157.7 | 51.1 | 10.3 | 5.4 |
| 700, 316 (detached zone) | 60 / 62 | 506.7 | 165.4 | 24.0 | 4.7 |

*Times exclude compilation. Before a fix made during this work, PICASO also recompiled its Newton solver on every call, which added 45–60 s to each model.*

Table 1 separates the sources of the speedup. PICASO builds its Jacobian by perturbing each radiative level in turn and recomputing the fluxes, and these evaluations take about 90% of its run time at 2000 K. Differentiating the two-stream solution directly gives the whole Jacobian for the cost of a few evaluations of PICASO's original flux routine. Together with the faster flux routine, this makes PICASO's existing search 14–21 times faster without changing its convective zones.

The remaining difference probably comes from the new solver's search and its reuse of the Jacobian between iterations. There is no advantage at 1000 K, where the RCB is close to PICASO's deep starting guess, and a factor of about three at 1500 and 2000 K, where it is much shallower. The new solver's own run time hardly varies between models, because bisection needs a similar number of trials wherever the RCB lies.

Table 2 shows the same change as a count of operations. The new solver needs about a quarter as many solves at fixed RCB, and almost none of the flux evaluations. It updates chemistry and opacities somewhat more often, because more than half of its updates go into differentiating the opacities for the exact Jacobian.

**Table 2.** Operations needed for the cloudless 2000 K, $g=100$ m s⁻² model.

| | PICASO | New solver |
|---|---|---|
| Solves at fixed RCB | 46 | 11 |
| Flux evaluations for finite-difference Jacobians | 5171 | 0 |
| Exact Jacobians | 0 | 17 |
| Other flux evaluations | 119 | 33 |
| Chemistry and opacity updates | 94 | 119 |

## Self-consistent clouds

Clouds make the flux depend discontinuously on temperature, since a condensate appears abruptly where the profile crosses its condensation curve. PICASO handles this by holding the cloud fixed during each solve and updating it afterwards. The new solver recomputes the cloud at every trial temperature and includes its temperature response in the Jacobian. An exact Jacobian is not enough near such a jump, because the Newton iterations cycle back and forth across it. The solver therefore limits how far the temperature used to compute the opacities and cloud can move at each level per iteration, and tightens that limit where the temperature oscillates. It also allows a second convective zone, whose boundaries are continuous pressures like the RCB.

Table 3 compares the two on the cloudy models of Morley et al. (2024, their Fig. 3), using identical opacities, cloud physics and starting profiles.

**Table 3.** Cloudy models at $g=316$ m s⁻². Both solvers use the same compiled version of the cloud calculation. Flux imbalance is the largest in PICASO's radiative layers, in units of $\sigma T_{\rm eff}^4$, with the cloud recomputed at its final temperatures; the new solver's is below $10^{-8}$ throughout. Excess radiative flux is the largest amount by which radiation alone exceeds $\sigma T_{\rm eff}^4$ in a convective layer, in the same units; a dash means that no layer exceeds it.

| $T_{\rm eff}$ (K), $f_{\rm sed}$ | Wall time (s), PICASO / new | Cloud updates, PICASO / new | Newton iterations, new | Flux imbalance, PICASO | Excess radiative flux, PICASO / new | Largest $\lvert\Delta T\rvert$ (K) |
|---|---|---|---|---|---|---|
| 900, 8 | 36 / 41 | 7 / 102 | 70 | 0.12 | – / – | 46 |
| 900, 4 | 189 / 54 | 35 / 126 | 84 | 0.28 | – / 0.008 | 98 |
| 1300, 8 | 101 / 38 | 23 / 89 | 57 | 0.041 | 0.03 / 0.09 | 30 |
| 1300, 4 | 100 / 106 | 14 / 378 | 280 | 0.21 | 0.17 / 0.009 | 146 |
| 1800, 8 | 56 / 14 | 13 / 37 | 27 | 0.072 | 0.07 / – | 28 |
| 1800, 4 | 73 / 16 | 12 / 40 | 28 | 0.14 | 0.16 / – | 119 |
| 2400, 8 | 41 / 19 | 10 / 41 | 30 | 0.002 | 0.001 / – | 39 |
| 2400, 4 | 166 (not converged) / 142 | 18 / 229 | 202 | 0.016 | 0.01 / – | 152 |

The new solver updates the cloud more often in every model, because it does so at every trial temperature, whereas PICASO follows each update with a full solve at fixed cloud. It is still faster in six of the eight. Its advantage is largest at 1800 K, where it converges in few iterations. It is slightly slower in two models: at 1300 K and $f_{\rm sed}=4$, where it needs ten times as many iterations as at 1800 K, and at 900 K and $f_{\rm sed}=8$, where PICASO settles after only seven cloud updates. PICASO ran here with its original flux routine and finite-difference Jacobian. Since those account for most of its cost without clouds, some of the advantage in Table 3 probably comes from them as well, and the comparison with an accelerated PICASO has not been made.

The solvers differ more in temperature than they do without clouds, and at every $T_{\rm eff}$ the difference is larger for $f_{\rm sed}=4$ than for $f_{\rm sed}=8$. The main cause is probably that PICASO's final profile is not in flux balance with its own cloud: its last cloud was computed for an earlier profile, and recomputing it leaves imbalances above PICASO's 0.5% tolerance in all but one model. The new solver removes this imbalance, but its convective zones are not always consistent. In three models some convective layers still carry excess radiative flux. The excess is under 1% in two of them, but at 1300 K and $f_{\rm sed}=8$ it reaches 9% just below the RCB, more than in PICASO's solution, which has a thin radiative layer near there. That model's zone structure should be treated as unresolved.

The only irradiated comparison, a cloudy planet ($f_{\rm sed}=2$) with an internal temperature of 1000 K at 0.04 AU from a Sun-like star, took 116 s with PICASO and 16 s with the new solver. Both searches began at the final RCB, and the profiles agree to within 13 K.

Reliability across a grid is also not yet established. In a sweep of 80 cloudy models, 25 failed to converge and 16 of the other 55 had convective layers with excess radiative flux. Changes to the start of the search have since made all four of the failed models that were rerun converge, but the sweep has not been repeated.

## What this means for PICASO

For cloudless grids, the exact Jacobian and faster flux routine give most of the benefit and can be adopted without changing how PICASO chooses its convective zones. The continuous RCB adds a further gain for models with shallow boundaries, along with a much tighter flux balance, but it should replace the existing search only once the two-zone version reproduces the detached zones at 400 and 700 K. For cloudy models the stronger argument is accuracy: solving for the cloud and temperature together gives profiles in flux balance with their own clouds, which PICASO's alternating updates generally do not reach.
