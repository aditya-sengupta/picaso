# Full-space NLP solver for radiative-convective equilibrium: progress

Status: 2026-12-11, branch `nlp`. Related files: `nlp_rcb_formulation.md` (the continuous RCB pressure formulation) and `nlp_rcb_solver_plan.md` (the plan). The idea comes from `~/writing/mixing_length_and_rcb.tex`.

Terminology follows PICASO 3.0 (Mukherjee et al. 2023, "M23") and PICASO 4.0 (Mang et al. 2026, "M26").

## Summary

PICASO reaches radiative-convective equilibrium (RCE) in two parts (M23 §2.1.7, §2.2; M26 §2.1.1):
- A Newton-Raphson iterative scheme on the radiative layers (`t_start`).
- A separate search for the radiative-convective boundary (RCB). Starting from an initial guess (`nstr_upper`), the convective zone grows upward one layer at a time wherever the profile is unstable against convection (`find_strat`).

The plan was to replace both parts with one IPOPT solve: a continuous convective indicator c ∈ [0, 1] for each layer, and an objective that pushes the RCB as deep as possible.

**Conclusion 1: the indicator formulation can't find the right RCB, and tuning it won't change that** (§2).
- The correct RCB is the only fixed-RCB solution that satisfies two sign conditions, one on each side of the boundary.
- With exact constraints, the feasible set is a few isolated points (one per RCB layer), so a local solver can't move between them.

**Conclusion 2: making the RCB a continuous pressure fixes this** (§2a).
- Replace the indicators with one variable, the RCB pressure P_b.
- The layer holding the RCB blends flux balance with the adiabat, so the solutions form one smooth path T(P_b) through all the fixed-RCB roots.
- "Maximize P_b subject to stability" then selects PICASO's RCB exactly in both models (27.402 bar at 1000 K, 0.10925 bar at 2000 K).
- Solved in reduced space (a Newton solve for T at each P_b, then a 1-D search over P_b), it found the right RCB every time. Full-space IPOPT over (T, P_b) together found it from 3 of 6 starting points and reported local infeasibility from the other 3.

**Conclusion 3: with chemistry and opacities included, the reduced-space solver matches PICASO's RCB in 2 of 3 single-zone models and is 3–20× faster than `climate()`** (§2b).
- At 1500 K it puts the RCB one layer above PICASO's, which only holds within PICASO's 5e-3 tolerance.
- It can't represent detached convective zones, so in the two cold models (400 K, 700 K) it gives a different and physically inconsistent structure.

What does carry over (§4):
- the flux residual;
- the exact copy of PICASO's adiabat interpolation;
- the fixed-RCB Newton root;
- the exact flux Jacobian, which already speeds up ordinary `climate()` runs 2–2.7×.

Next steps are in §5.

## 1. What the correct RCB is

For any RCB layer n₁, PICASO's scheme has a well-defined fixed-RCB solution:
- Newton-Raphson drives the radiative layers above n₁ to zero flux imbalance.
- The layers below n₁ are forced to follow the local adiabatic lapse rate.

`RCBPressureSystem.solve` at s = ln P[n₁] (§2a) computes this to |r| ~ 1e-11, where r is the flux imbalance per layer in units of σTeff⁴. It lands within 0.02–0.3% of PICASO's converged T(P).

Two conditions must hold at a physical solution:
- **Radiative layers are stable against convection:** ∇ ≤ ∇ad.
- **Convective layers carry non-negative convective flux:** the radiative flux there is at most σTeff⁴, i.e. r ≤ 0. Otherwise convection would have to carry heat downward.

Checking both on the fixed-RCB roots shows that each condition rules out one side of PICASO's RCB:

| RCB layer of the root | largest r in convective layers (need ≤ 0) | largest ∇ − ∇ad in radiative layers (need ≤ 0) |
|---|---|---|
| **1000 K, g = 1000 m/s²** | | |
| 73 | **+0.19** | −0.017 |
| 75 | **+0.084** | −0.016 |
| **77 (PICASO)** | −0.12 | −0.005 |
| 79 | −0.50 | **+0.155** |
| 81 | −0.74 | **+0.393** |
| **2000 K, g = 100 m/s²** | | |
| 51 | **+0.0053** | −0.122 |
| 53 | **+0.0015** | −0.101 |
| **55 (PICASO)** | −0.0013 | −0.013 |
| 57 | −0.0052 | **+0.100** |
| 59 | −0.0099 | **+0.150** |

- **Too deep:** the radiative layers become superadiabatic.
- **Too shallow:** layers are forced onto the adiabat where radiation alone already carries more than σTeff⁴.
- **PICASO's RCB** is the only one of these that satisfies both.

This is the standard statement of RCE: in each layer, either the convective flux is zero and the layer is stable, or the layer is adiabatic and the convective flux is non-negative. Caveat: only shifts of ±2 and ±4 layers were checked, in two models, with no detached convective zone.

## 2. Why the IPOPT formulation fails

**(a) It has no non-negative convective flux condition, so it can't rule out shallow RCBs.**
- The NLP only asks radiative layers to balance flux and convective layers to follow the adiabat. A too-shallow RCB satisfies both, so the shallower family members are feasible.
- The objective (push the RCB deep) is the only thing that disfavors them, and it does so only through its value: 0.144 at the correct RCB versus 0.167 and 0.189 at −2 and −4 layers (1000 K).
- Moving from one RCB to another is a discrete jump in T, with no feasible path between them, so first-order optimality can't compare them.
  - Measured: once the penalty is strong enough to make the correct root locally optimal (λ ≥ 1e4), the −2 and −4 roots become locally optimal too (§3).

**(b) The flux tolerance is larger than the margins that decide the RCB.**
- PICASO's convergence criterion (|r| ≤ 5e-3 in radiative layers) turns into a band in the NLP, inside which every profile counts the same.
- At 2000 K the shallow roots break the convective-flux condition by only 1.5e-3–5e-3, which is inside that band. Within the band, the optimizer can make any nearby RCB look feasible.
- The band also leaves the optically thin upper layers undetermined. They drifted 18% hotter with continuous indicators, and into a 2,600–3,000 K inversion with 0/1 indicators.
- An exact root (r = 0) fixes the drift, but then the RCB choice has nothing to trade against.

**(c) The RCB is a discrete choice, and indicators don't make it continuous.**
- With continuous c, the optimizer lowers the objective by leaving layers just below the RCB partly convective. It also treats slightly superadiabatic layers as radiative, using the slack. At 2000 K this put the RCB at 59–60 instead of 55.
- PICASO's own converged models are feasible but never locally optimal: there is always a small change in T that lets c drop a little.
- With c forced to 0/1, the interior-point method can't move the RCB at all.
- From a too-high initial guess the RCB stays where it starts (70 vs 77). That is the same failure M26 warns about for PICASO's own search: "particularly when the initial guess for the RCB is placed too high."

**(d) Adding the missing condition doesn't rescue IPOPT.**
- Adding it would give r_k + q_k = 0 with convective flux q_k ≥ 0, plus q_k · (∇ad − ∇) = 0.
- That is a complementarity constraint. It violates the constraint qualifications interior-point methods depend on, so IPOPT can only approach it through relaxation or penalty loops.
- Also, once q is a variable the indicators c and the objective are redundant: the conditions pick out the RCB by themselves.
- This point comes from optimization theory; it hasn't been tested here.

## 2a. Continuous RCB pressure

**Formulation** (`RCBPressureSystem`, `RCBPressureNLP` in `picaso/rcb_nlp.py`)
- Unknowns: ln T at each level, and s = ln P_b, the log-pressure of the RCB.
- Each layer i has a radiative fraction fᵢ(s): the fraction of the layer (in ln P) above the RCB. It is 1 above, 0 below, and linear in s inside the layer that holds the RCB.
- Equations, one per level, so the system is square for each s:
  - G₀ = r₀ (the top level is radiative);
  - G_{i+1} = fᵢ r_{i+1} + (1 − fᵢ)(∇ᵢ − ∇ad,ᵢ).
- A fully radiative layer balances flux, a fully convective layer follows the local adiabatic lapse rate, and the RCB layer blends the two.
- At s = ln P[n₁] the solution is exactly the fixed-RCB root for layer n₁. Between levels, T(s) moves continuously, so nothing is mixed-integer.
- The NLP is: maximize s subject to G = 0 and fᵢ(∇ᵢ − ∇ad,ᵢ) ≤ 0 (every layer that is at least partly radiative is stable against convection). There are no indicators and no flux tolerance band.

**Why it picks the right RCB**
- In the RCB layer, the equation gives ∇ − ∇ad = −f r / (1 − f). So that layer is stable exactly when r ≥ 0 there: radiation can carry at least σTeff⁴, and no negative convective flux is needed.
- The non-negative-convective-flux condition from §1 is therefore built in, as the stability of the RCB layer.
- **Too deep:** flux balance and stability can't both hold.
- **Too shallow:** a larger s, i.e. a better objective, is reachable along a connected feasible path.

**Results** (`scripts/free_rcb/rcb_pressure.py`; exact adiabat at the upper level, exact flux Jacobian; both reference models)
- **Derivatives:** the analytic dG/dlnT and dG/ds match finite differences to 5e-9 and 1e-10.
- **Fixed-RCB roots:** at s = ln P[n₁], Newton from PICASO's T reaches |r| ≤ 3e-11 on the radiative rows. The convective layers match PICASO's adiabat rebuild to 2e-15.
- **The path is smooth:** traced through 9 layers around the RCB with 8 points per layer, using a tangent predictor plus Newton. Each point needs at most 3 Newton iterations and reaches |G| ≤ 8e-11, about 0.6 s per point. Where the path crosses grid levels it agrees with the fixed-RCB roots to 4e-10 in T.
- **Stability along the path:**

  | model | RCB in layer | r in the RCB layer | RCB layer stable? | fully radiative layers stable? |
  |---|---|---|---|---|
  | 1000 K | 71–76 | +0.15 down to +0.0015 | yes | yes (max ∇ − ∇ad = −0.016) |
  | | 77 | −0.12 | no, for any f > 0 | yes |
  | | 78 and deeper | < 0 | no | no (+0.07 and rising) |
  | 2000 K | 49–54 | +0.0032 down to +0.0003 | yes | yes (max ∇ − ∇ad = −0.086) |
  | | 55 | −0.0013 | no, for any f > 0 | yes |
  | | 56 and deeper | < 0 | no | no (+0.05 and rising) |

- **Largest stable RCB on the path** (bisection in s):
  - 1000 K: 27.402 bar, level 77 with f = 0.
  - 2000 K: 0.10925 bar, level 55 with f = 0.
  - Both are PICASO's RCB exactly.
  - The optimum sits on a grid level because r in the layer just below the RCB changes sign between consecutive layers.
- At 2000 K the deciding margins are tiny (r = +0.0003 vs −0.0013), well inside PICASO's 5e-3 flux tolerance. They are only resolved because flux balance is exact here.

**IPOPT on the full-space NLP** (variables: ln T and s together; 2N − 1 constraints)

| start | 1000 K | 2000 K |
|---|---|---|
| root with RCB 4 layers too shallow | **27.404 bar** (56 its, 29 s) | local infeasibility (0.222 bar, \|G\| = 2e-2) |
| root with RCB 4 layers too deep (unstable) | **27.404 bar** (71 its, 24 s) | local infeasibility (0.465 bar, \|G\| = 5e-2) |
| PICASO T, s 10 layers too shallow | local infeasibility (32.5 bar, unstable) | **0.10929 bar** (53 its, 28 s) |

- When IPOPT converges, it lands on PICASO's RCB to 1e-4 in pressure, with |G| ≈ 6e-15.
- The other starts end at "converged to a point of local infeasibility". The restoration phase gives up with the profile left unstable, or flux balance not met.
- My guess, not checked: two things make the full space awkward.
  - The stability constraints are identically 0 (zero gradient) in fully convective layers.
  - The feasible set ends at a kink exactly at the optimum: the RCB-layer stability changes sign at a grid level.
- The reduced space avoids both: Newton keeps G = 0 at every s, and the only search is over one variable.
- **So the reduced-space solve is the reliable way to use this formulation:** an outer 1-D search on s, with T(s) from Newton plus the tangent predictor.

## 2b. Reduced-space solver with chemistry and opacities

**Code** (`picaso/rcb_nlp.py`)
- `solve_rcb_pressure(system, lnT0, s0)`: the reduced-space search.
  - Start at the RCB guess's grid level. If the radiative layers are unstable there, walk up a level at a time.
  - At a stable level k, the RCB can enter layer k only if r there is ≥ 0. Otherwise the answer is exactly ln P[k].
  - If a fully radiative layer turns superadiabatic partway through a layer instead, bisect inside that layer.
  - Steps along the path use the tangent predictor and Newton, halving the step if Newton fails.
  - Intermediate levels are solved only to |G| < 1e-4 (`walk_tol`). A level is re-solved to the final tolerance when the quantity deciding it is within 20 × `walk_tol` of zero. The returned point is always solved to the final tolerance, and its decision is re-checked there.
- `CoupledFluxResidual`: r(T) with chemistry and opacities recomputed at T itself (`add_pt`, `premix_atmosphere`, `calculate_atm`), with the same interface as `FluxResidual`. So every Newton iterate, path step and stability test sees chemistry at its own T. There is no separate inner/outer loop.
- `RCBPressureSystem.solve(..., broyden=True)`: the exact frozen-opacity Jacobian is computed once per solve, then corrected after every step by a Broyden rank-1 update. That update approximately recovers the d(opacity)/dT part.
- `solve_rce(bundle, opacityclass, T0, rcb_level0, adiabat)`: puts it together; one call returns the converged T(P) and RCB.

**How it got there**
- A first version kept separate inner (frozen-opacity) and outer (chemistry/opacity refresh) loops.
  - At 1500 K the outer loop diverged: |ΔT/T| grew from 3% to 7% while the RCB flipped between 62 and 63. Under-relaxing by 0.5 fixed it, in 14 outer iterations.
- Replaced, as asked, by the single coupled solve:
  - plain Newton with the frozen-opacity Jacobian: 180 s at 2000 K, ~17 iterations per solve;
  - with Broyden: 98 s;
  - plus the loose tolerance on intermediate levels: 61 s at 2000 K, 29 s at 1500 K and 11 s at 1000 K, with the same RCBs.

**Benchmark against PICASO** (`scripts/free_rcb/benchmark_rce.py`)
- Every method starts from the stored run's own initial guess: its pressure grid, `temp_guess`, and RCB guess 89. PICASO reproduces its stored answers to ≤ 1.3e-5 in T (≤ 2e-9 except at 400 K).
- Checks are on the final T with chemistry recomputed there: flux balance in the radiative layers, and stability of the radiative layers.
- Timings in the "new solver" column are from the single coupled solve above. The other checks for it come from the earlier two-loop version, which gave the same RCB in every model except 1500 K, where it didn't converge.

| Teff (K), g (m/s²) | PICASO | PICASO, exact Jacobian | new solver | RCB: PICASO / new | max \|r\| radiative: PICASO / new |
|---|---|---|---|---|---|
| 1000, 1000 | 86 s | 68 s | 11 s | 77 / 77 | 2.2e-3 / 7.4e-5 |
| 2000, 100 | 191 s | 77 s | 61 s | 55 / 55 | 3.9e-3 / 4.3e-7 |
| 1500, 100 | 210 s | 82 s | 29 s | 63 / 62 | 4.6e-3 / (not rerun) |
| 700, 316 | 492 s | 96 s | (two-loop: 25 s) | 60, detached zone 78–89 / 62 | 1.3e-5 / 5.7e-6 |
| 400, 1000 | 206 s | 75 s | (two-loop: 36 s) | 65–80, detached zone 84–89 / 51 | 4.0e-6 / 3.8e-6 |

- **1000 K and 2000 K:** same RCB. The new solver's T is within 2e-4 and 9e-3 of PICASO's, with flux balance tighter by 30× and 1e4×.
- **1500 K:** RCB at 62 instead of 63, the same answer with or without the outer-loop damping.
  - PICASO's radiative layers are only balanced to 4.6e-3, close to its 5e-3 tolerance. The margins that decide the RCB at 2000 K were ~1e-3, so this is probably the same tolerance effect, but that hasn't been checked layer by layer.
- **700 K:** PICASO has a detached convective zone: convective in layers 60–66, radiative in 66–78, convective again from 78 down. Every layer of it passes both checks (stable radiative layers, r ≤ 1e-3).
  - The new solver forces layers 66–78 onto the adiabat even though radiation there carries up to 78% more than σTeff⁴ (r up to +0.78).
  - Its search only checks r in the first convective layer, so it misses this. Its answer is wrong.
- **400 K:** neither answer is clean.
  - PICASO's stored solution has radiative layers 53–61 that are unstable against convection (∇ − ∇ad up to +0.097). That looks like a third convective zone, which PICASO doesn't allow.
  - The new solver's single zone has r > 0 in rows 82–84, PICASO's radiative window.

**Started, not finished: a Jacobian that includes the chemistry/opacity T-dependence**
- Requested in place of the Broyden approximation. `_jac_full_one_wavelength` and `_thermal_jacobian_full` in `picaso/flux_jacobian.py` differentiate `get_thermal_1d` in forward mode with respect to every level temperature. That covers the Planck source and, through given derivatives d(dtau, w0, cosb)/dT for each layer and each of its two levels, the optical properties.
- Not yet written: the routine that gets those derivatives from the tables. The plan is to evaluate PICASO's own chemistry and k-table lookups with alternate levels perturbed (two colorings, central differences, 4 evaluations). Each layer depends only on its two levels, so that gives every derivative at once.
- **Untested:** no check against finite differences yet, and not connected to `solve_rce`.

## 3. Evidence (indicator formulation; code removed)

All runs use preweighted `sonora_2121grid_feh0.0_co0.46` opacities, chemical equilibrium, 91 levels, no star. The reference models are PICASO's converged runs in `data/unified_restart/*_ns_nc.h5`, with the RCB at 77 (1000 K) and 55 (2000 K).

- **The flux residual matches PICASO.**
  - On PICASO's converged model, the largest radiative-layer |r| is 1.8e-4.
  - Sonora Diamondback cloudless profiles leave a uniform 3–7% offset, because their opacities differ from PICASO's.
- **How PICASO uses the adiabat.**
  - Convective layers follow ∇ad evaluated at the upper level's temperature. They do so to 1e-15.
  - The convection test uses the layer-mean temperature, with a 0.98 ratio threshold (M23; M26 quotes >1).
  - `AdiabatBilinear` at the upper level reproduces this exactly. The smooth spline does not.
- **IPOPT solves** (spline adiabat, 3e-3 superadiabatic slack, 5e-3 flux band):

  | model | RCB initial guess | RCB found |
  |---|---|---|
  | 1000 K (77) | 83 or 89 | 77 |
  | 1000 K (77) | 70 | 70 (stuck) |
  | 2000 K (55) | 62 or 89 | 59–60 |

  With 0/1 indicators enforced, the RCB doesn't move.
- **Optimality checks** (no solves; exact adiabat, no slack). Stationarity residual, where 0 means locally optimal; a point counts as optimal if it is feasible and the residual is below 1e-2:

  | 1000 K root | λ = 0 | 1e3 | 1e4 | 1e5 |
  |---|---|---|---|---|
  | 77 (correct) | 0.58 | 0.012 | **1.2e-3** | **1.6e-4** |
  | 75 | 0.87 | 0.29 | 0.029 | **2.9e-3** |
  | 73 | 0.61 | 0.022 | **1.4e-3** | **4.6e-3** |
  | 79, 81 | infeasible (superadiabatic) | | | |

  - At 2000 K no root is locally optimal at any λ (residual 0.2–0.9).
  - PICASO's raw output and randomly perturbed profiles are never locally optimal.

## 4. What carries over

**Environment.** Conda env `picaso_nlp`: a clone of `picaso4` plus `cyipopt`/`ipopt`. `picaso4` is unchanged.

**Code**
- `picaso/rcb_nlp.py`:
  - `FluxResidual`: r with frozen opacities, in `t_start`'s layout (the top level, then layer midpoints).
  - `AdiabatBilinear`: exactly `did_grad_cp`.
  - `AdiabatSpline`: a smooth bicubic version of the adiabat grid. It is unused now.
  - `radiative_fraction`, `RCBPressureSystem` (G, its exact Jacobian, Newton/Broyden solve, path tangent), `RCBPressureNLP` (full-space IPOPT): the continuous RCB pressure formulation (§2a).
  - `solve_rcb_pressure`, `CoupledFluxResidual`, `solve_rce`: the reduced-space solver with chemistry/opacities at every iterate (§2b).
  - The indicator formulation (`RCNLP`, its objectives, `FluxPenaltyObjective`) and the fixed-layer root solver (`newton_radiative_root`, `convective_from_top`) have been removed. The commits up to `ea4154c` still have them.
- `picaso/flux_jacobian.py`: the exact flux Jacobian A_ij, plus the untested full Jacobian with optical-property terms (§2b).
  - With opacities frozen, the thermal net flux is linear in the Planck function, so all columns share one two-stream pass.
  - It matches a 0.01 K central difference to 4e-11. PICASO's finite-difference Jacobian is off by 0.3–1.5% per column.
  - Cost: 0.18 s on 1 thread or 0.04 s on 10, against 3.4 s for finite differences.
- `picaso/climate.py`: setting `climate.JACOBIAN_METHOD = 'analytic'` makes `t_start` use the exact Jacobian. The default `'fd'` is unchanged.
  - In full cloud-free `climate()` runs, the 1000 K run goes from 173 s to 71 s (65 s on 10 threads), and the 2000 K run from 149 s to 72 s (65 s).
  - Both give the same convective zones and the same T(P) to 1e-5.
  - The rest of `t_start` (line search, rebuilding the convective layers) now dominates the run time.

**Scripts** (`scripts/free_rcb/`)
- Shared setup: `reference_models.py` (load a reference model and its stored initial guess, build a bundle or a `FluxResidual`, the exact adiabat).
- Checks: `check_flux_residual_diamondback.py`, `check_adiabat_spline.py`.
- The indicator-formulation scripts (`nlp_fixed_point.py`, `nlp_rcb_recovery.py`, `kkt_check.py`, `kkt_check_penalty.py`, `check_rcnlp_derivatives.py`) have been removed. The commits up to `ea4154c` still have them.
- Benchmarks: `benchmark_flux_jacobian.py`, `benchmark_climate_jacobian.py`.
- Continuous RCB pressure: `rcb_pressure.py` (path tracing, full-space IPOPT), `benchmark_rce.py` (against `climate()`).

## 5. Way forward

0. **Continuous RCB pressure (§2a), solved in reduced space.**
   - Next:
     - finish and validate the full Jacobian (§2b);
     - rerun `benchmark_rce.py` with the current solver;
     - check the 1500 K RCB layer by layer;
     - try cold starts.
   - **Detached convective zones are the main gap** (700 K, 400 K). They need more boundary pressures: the top and bottom of each detached zone, blended the same way. The search would also need to check r ≤ 0 in every convective layer, not just the first.

The two options below were proposed before §2a and are now fallbacks:

1. **RCE as a complementarity problem.**
   - Unknowns: T at each level and the convective flux q_k ≥ 0 per row.
   - Equations: r_k + q_k = 0, ∇ad − ∇ ≥ 0, and q_k · (∇ad − ∇) = 0.
   - It's square, with no indicators and no objective. Detached convective zones come for free.
   - To solve it, smooth each pair with the Fischer–Burmeister function, φ(q, s) = q + s − √(q² + s² + μ²) with μ → 0, and apply Newton's method with the exact Jacobian.
   - PICASO's 0.98 threshold can be kept by testing 0.98 ∇ad − ∇ ≥ 0 for stability.
2. **Fallback: bisection on the RCB layer.**
   - In both models, both sign tests change monotonically with the RCB layer.
   - At about 7 fixed-RCB roots per opacity update, this is a few seconds per update, and it doesn't depend on the initial guess.
   - It can't find detached zones, but it is a good starting point for option 1.
   - The reduced-space version of option 0 is the continuous form of this option, and it gives the same answer.
3. **Also not started:** updating chemistry and opacities between solves, irradiated planets, and clouds.

## Loose ends

- `nlp_rcb_formulation.md` now describes the continuous RCB pressure formulation; the indicator formulation is summarized only in this file (§2, §3).
- The full `rcb_pressure.py` output is in a temporary scratch folder (`/private/tmp/claude-501/s/923348091453/scratchpad/rcb_pressure.log`). That run predates moving the roots into `RCBPressureSystem`; the rerun of the reduced-space checks matches it.
- `scripts/load_diamondback.py::find_rcb_diamondback` can't read cloudless (`nc`) files.
- `climate.py:2607` sets `OpacityNoEd_clear=holes[0]` where it should be `holes[1]`. This is an existing bug that only affects patchy clouds.
