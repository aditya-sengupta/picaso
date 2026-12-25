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

**Conclusion 3: with chemistry and opacities included, the reduced-space solver matches PICASO's RCB in 2 of 3 single-zone models and is much faster than `climate()`** (§2b). With compilation excluded on both sides it is 16–48× faster than PICASO's defaults, and 1–3.4× faster than PICASO with the exact Jacobian and fused flux kernel (`nlp_rcb_runtime.md`, "Full solves"). The 9–13× in the benchmark table below is from an earlier version and includes PICASO's compilation time.
- It uses an exact Jacobian that includes the chemistry/opacity T-dependence, validated against finite differences, and recomputes chemistry and opacities at every T.
- At 1500 K it puts the RCB one layer above PICASO's, which only holds within PICASO's 5e-3 tolerance.
- With one RCB it can't represent detached convective zones, so in the two cold models (400 K, 700 K) it gives a different and physically inconsistent structure. `solve_rce(two_zones=True)` (`nlp_rcb_clouds.md` §7) can represent them, but hasn't been run on these two models.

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
- PICASO's flux criterion (|r| ≤ 5e-3 in radiative layers; `t_start` can also stop when the temperature step is below 0.5%, whatever the flux) turns into a band in the NLP, inside which every profile counts the same.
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
- `solve_rcb_pressure(system, lnT0, s0)`: the reduced-space search, bracketing the RCB level (see "Shallow start and bracketing" below; it replaced a level-by-level walk).
  - Start at a shallow grid level, `SHALLOW_START = 40` in all the tests. If the radiative layers are unstable there, move up first.
  - A level m is *good* if the path can be followed to it from the deepest good level so far, its radiative layers are stable, and r in layer m is ≥ 0 (the RCB can enter layer m). A failed continuation counts as too deep.
  - Bisect on m between the start and the bottom. With good level lo and bad level lo + 1: if lo + 1 is stable (so r < 0 below it), the answer is exactly ln P[lo + 1]; otherwise a radiative layer turns superadiabatic inside layer lo, and the answer is found by bisection in s inside it.
  - Steps along the path use the tangent predictor and Newton, halving the step if Newton fails (at most 3 halvings for a bracket trial).
  - Trial levels are solved only to |G| < 1e-4 (`WALK_TOL`). A level is re-solved to the final tolerance when the quantity deciding it is within 20 × `WALK_TOL` of zero. The returned point is always solved to the final tolerance, and its decision is re-checked there.
  - Every iterate is clipped to [`Opagrid.tmin`, `T_MAX` = 5199.9 K]. This limit is the new solver's own: PICASO here clips at 10,000 K (`tmax` in `justdoit.climate`).
- `CoupledFluxResidual`: r(T) with chemistry and opacities recomputed at T itself (`add_pt`, `premix_atmosphere`, `calculate_atm`). Its `jacobian` defaults to the full Jacobian below.
- `RCBPressureSystem.solve(..., broyden=True)`: the exact Jacobian is computed at the start of a solve, then corrected after every step by a Broyden rank-1 update. Whenever the line search fails with a Broyden-updated Jacobian, the exact one is recomputed and the step retried; the solve gives up only when the line search fails with an exact Jacobian.
- `solve_rce(bundle, opacityclass, T0, rcb_level0, adiabat)`: puts it together; one call returns the converged T(P) and RCB. Chemistry and opacities are recomputed at every T (`CoupledFluxResidual`), with the full Jacobian and Broyden updates. Its options are `G_tol`, `newton_max_iter`, `verbose`, and, since the cloudy work, `clouds` and `two_zones`. It runs single-threaded, so independent solves can run in parallel, one per core (`scripts/free_rcb/parallel_solves.py`; the `nblocks` thread option was removed); the search constants (`WALK_TOL`, `S_TOL`, `MARGIN_FACTOR`, `MAX_DLNT`, the halving limits) are module constants.

**Exact Jacobian with the chemistry/opacity T-dependence** (`picaso/flux_jacobian.py`)
- `_jac_full_one_wavelength` / `thermal_flux_jacobian_full` differentiate `get_thermal_1d` in forward mode with respect to every level temperature. That covers the Planck source and, through d(dtau, w0, cosb)/dT for each layer and each of its two levels, the optical properties.
- `CoupledFluxResidual.optical_derivatives` gets those derivatives from PICASO's own lookups: the Visscher chemistry table, the premixed k-table interpolation in (1/T, log P), the continuum tables, layer averaging, and column mass.
  - Each layer depends only on its two bounding levels. So all even levels are perturbed together, then all odd levels, and central differences are taken: 4 table evaluations give every derivative.
- Validation (`scripts/free_rcb/check_full_jacobian.py`, PICASO's converged 1000 K and 2000 K models):

| check | 1000 K | 2000 K |
|---|---|---|
| perturbing level k changes only layers k−1, k | yes | yes |
| zero property derivatives vs the frozen-opacity Jacobian | 9e-21 | 3e-20 |
| full Jacobian vs central differences of the coupled residual, per-column error, median / worst | 2e-8 / 6.5e-5 | 2e-8 / 1.1e-4 |
| frozen-opacity Jacobian, same comparison | 7e-2 / 0.39 | 0.25 / 0.86 |
| Newton direction error, full / frozen | 7e-9 / 5% | 8e-7 / 21% |
| cost, full / central differences | 0.4 s / 31 s | 0.4 s / 31 s |

- Costs: the full Jacobian takes 0.38 s on 1 thread (0.25 s on 4), against 0.18 s for the frozen-opacity one. The four table evaluations are 0.12 s of that; a chemistry/opacity rebuild is 0.03 s, a flux evaluation 0.04 s.
- `get_fluxes` is compiled with `cache=False`, so every new process pays 15–18 s of numba compilation on its first call. The benchmark now compiles it before timing anything.

**When to refresh chemistry and opacities** (`LazyCoupledFluxResidual`, `RCBPressureSystem._solve_lazy`; **removed**, see "Any starting profile" below; the code is in commit `2cff6eb`)
- Between refreshes, the residual is a linearized model, r_model(T) = r_frozen(T; T_ref) + J_opa (T − T_ref). Here J_opa = J_full − J_frozen is the opacity part of the Jacobian.
- Refresh at the current T when:
  - the model residual is below η × the size of the opacity term, |G_model| ≤ η |f · J_opa (T − T_ref)|, with η set by the Eisenstat–Walker rule;
  - T has drifted the trust radius from T_ref;
  - the model says converged; or
  - its line search fails.
- At each refresh, compute ρ = actual / predicted decrease of |G|.
  - ρ > 0.75 at the radius doubles the radius; ρ < 0.25 halves it.
  - A worse |G| rejects the step: T goes back to where the step started, and the radius is quartered.
- Every solve ends on a fresh point, so stability decisions always see current chemistry.
- A cheap refresh redoes only the chemistry and opacities (0.03 s) and keeps J_opa. J_opa is recomputed when ρ < 0.25, on a rejection, or when T has moved more than 10% since it was computed. Broyden updates carry on across cheap refreshes.

**How it got there**
- A first version kept separate inner (frozen-opacity) and outer (chemistry/opacity refresh) loops.
  - At 1500 K the outer loop diverged: |ΔT/T| grew from 3% to 7% while the RCB flipped between 62 and 63. Under-relaxing by 0.5 fixed it, in 14 outer iterations.
- Replaced, as asked, by the single coupled solve (chemistry at every T):
  - plain Newton with the frozen-opacity Jacobian: 180 s at 2000 K, ~17 iterations per solve;
  - with Broyden: 98 s;
  - plus the loose tolerance on intermediate levels: 61 s at 2000 K, 29 s at 1500 K and 11 s at 1000 K, with the same RCBs.
- Then the full Jacobian and the refresh heuristic. Every configuration gave the same RCB and T:

| configuration (numba compiled first, 4 threads unless noted) | 1000 K | 2000 K | 1500 K |
|---|---|---|---|
| frozen Jacobian + Broyden, refresh every T, 1 thread | 10.6 s, 61 its | 42.2 s, 214 its | 29.6 s, 192 its |
| full Jacobian, no Broyden, refresh every T, 1 thread | 18.2 s, 30 its | 52.6 s, 85 its | 41.9 s, 69 its |
| full Jacobian + Broyden, refresh every T | 12.0 s; 208 rebuilds | 30.7 s; 515 rebuilds | 30.7 s; 510 rebuilds |
| lazy refresh, J_opa recomputed at every refresh | 14.9 s; 156 rebuilds | 40.2 s; 406 rebuilds | 36.9 s; 346 rebuilds |
| **lazy refresh, J_opa kept (default)** | **11.9 s; 110 rebuilds** | **28.0 s; 210 rebuilds** | **21.9 s; 167 rebuilds** |

- The full Jacobian cuts Newton iterations 2–2.8×, but each one costs twice as much. It only pays off together with Broyden updates.
- Lazy refresh that recomputes J_opa every time is slower: it saves rebuilds, which are cheap, and spends extra full Jacobians, about two per solve.
- Keeping J_opa makes refreshes cheap and cuts rebuilds 2.5–3×. With expensive chemistry (disequilibrium chemistry, clouds), rebuilds would dominate the cost, and this saving would matter much more.

**Benchmark against PICASO** (`scripts/free_rcb/benchmark_rce.py --skip picaso_exact`; run with the since-removed `--nblocks 4`)
- Both methods start from the stored run's own initial guess: its pressure grid, `temp_guess`, and RCB guess 89. Both are compiled before timing.
- This benchmark predates the temperature cap and the bracketing search, so the new solver here started at level 89 and walked. The scripts now start it at level 40 and bracket; current timings are under "Shallow start and bracketing" below.
- PICASO uses its default finite-difference Jacobian, which is single-threaded. The new solver uses its defaults on 4 threads.
- Checks are on the final T with chemistry recomputed there: flux balance in the radiative layers, and stability of the radiative layers.

| Teff (K), g (m/s²) | PICASO | new solver | speedup | RCB layer: PICASO / new | max \|ΔT/T\| vs PICASO | max \|r\| radiative: PICASO / new |
|---|---|---|---|---|---|---|
| 1000, 1000 | 142.1 s | 11.6 s | 12.3× | 77 / 77 | 2.4e-4 | 2.2e-3 / 2.0e-9 |
| 2000, 100 | 246.8 s | 27.6 s | 8.9× | 55 / 55 | 9.0e-3 | 3.9e-3 / 7.9e-9 |
| 1500, 100 | 272.8 s | 21.0 s | 13.0× | 63 / 62 | 2.5e-3 | 4.6e-3 / 3.5e-9 |
| 700, 316 | 565.3 s | 18.2 s | 31.1× | 60, detached zone 78–89 / 62 | 7.8e-2 | 1.3e-5 / 4.6e-9 |
| 400, 1000 | 218.0 s | 15.5 s | 14.0× | 65, detached zone 84–89 / 51 | 6.3e-2 | 4.0e-6 / 3.8e-9 |

- An earlier run of the same benchmark was slowed by other load on the machine: 175.6 s for PICASO and 20.1 s for the new solver at 1000 K. Its speedups were similar, 7.6–24.8×.
- PICASO's own times also vary from session to session: its 1000 K run took 86 s in the first benchmark. Compare speedups within one run, not times across runs.
- **These PICASO times include 45–60 s of numba compilation per solve.** `climate()` created its namedtuple classes inside the function, so `t_start` recompiled on every call. This is now fixed. For timings without compilation, and with the fused kernels, see `nlp_rcb_runtime.md`, "Full solves: old kernels vs fused kernels". There PICASO fd takes 83–507 s with the old kernels and 28–165 s fused, against 4.5–5.4 s for the new solver.
- Figure: `scripts/free_rcb/plot_rce_comparison.py` writes `figures/rce_comparison.png` (temperature structure, RCBs and convective zones of both methods).

**Temperature cap and cold starts** (`scripts/free_rcb/check_cold_start.py`)
- Isothermal starts T0 = 0.5, 1, 1.5 × Teff with the old deep start (RCB guess at level 89), no cap: 7 of 15 converged, every one to the stored-guess answer (to 4e-6). All failures were the first Newton solve at level 89.
- The reason: with the RCB at level 89 the whole atmosphere above must carry the flux radiatively. That root exists but is very hot. Solved without a cap from the stored guess, it reaches 9880 K (700 K model), 11,008 K (1000 K), 9174 K (1500 K) and 6591 K (2000 K); only the 400 K model stays below 5199.9 K (2075 K).
- With the new solver's 5199.9 K cap on every iterate, those roots are out of reach: the level-89 start then fails in 4 of 5 models even from PICASO's own stored guess.

**Shallow start and bracketing** (`scripts/free_rcb/check_shallow_start.py`)
- So start shallow instead. With the RCB high, the radiative zone is small and the convective zone follows the adiabat, so the starting solve is feasible and cool; the search then only deepens.
- Demonstration with the level-by-level walk, starting 10–12 levels above the answer: from 65 the 1000 K model walks down to 77 (r in the next layer falls from +0.150 at 72 to +0.008 at 76, then −0.125 at 77), and 1500 K from 50 and 2000 K from 45 reach 62 and 55. Same T as the deep start to 8e-6; hottest iterate 3286 K.
- Walking one level at a time is slow from far above (up to 37 levels), so the walk was replaced by bisection on the level from level 40 down to the bottom. Every trial is reached by continuation from the deepest good level, so no solve starts from an infeasible point.

| model (answer) | start T | bracket: trials after level 40 | solves | time | old walk: solves | time |
|---|---|---|---|---|---|---|
| 1000 K (77) | stored | 65 good, 77 r<0, 71, 74, 75, 76 good | 9 | 7.2 s | 40 | 20.8 s |
| 1500 K (62) | stored | 65 too deep, 52, 58, 61 good, 63 too deep, 62 r<0 | 9 | 6.6 s | 25 | 16.3 s |
| 1500 K (62) | isothermal | same | 9 | 9.1 s | 25 | 19.2 s |
| 2000 K (55) | stored | 65 too deep, 52 good, 58 too deep, 55 r<0, 53, 54 good | 11 | 7.1 s | 20 | 10.8 s |
| 2000 K (55) | isothermal | same | 11 | 10.4 s | 20 | 12.7 s |
| 700 K (62) | stored | 65 too deep, 52, 58, 61 good, 63 too deep, 62 r<0 | 8 | 4.5 s | 24 | 10.4 s |
| 700 K (62) | isothermal | same | 8 | 7.6 s | 24 | 14.6 s |
| 400 K (51) | stored | 65, 52 too deep, 46, 49, 50 good, 51 r<0 | 12 | 24.6 s (incl. compile) | 17 | 8.9 s |
| 400 K (51) | isothermal | same | 12 | 9.7 s | 17 | 13.7 s |
| 1000 K | isothermal | first solve at level 40 stalls at \|G\| = 3e-3 | – | – | same | – |

- Every bracketed answer matches the deep-start, uncapped run to 8e-6 in T or better; the hottest iterate was 3286 K. The isothermal and stored-guess starts visit the same trial levels.
- "Too deep" here always meant an unstable radiative layer; no trial needed a step halving.
- The remaining failure was the 1000 K isothermal start, diagnosed and fixed below ("Any starting profile").
- Bisection assumes that deepening the RCB goes from allowed to not allowed once between the start and the bottom. That held in all five models; a detached convective zone could break it.
- Animation: `scripts/free_rcb/animate_rce.py` records both solvers from an isothermal start (PICASO's trial temperatures from inside its compiled `t_start`, the new solver's at every residual) and plays them side by side against one wall clock, `figures/rce_animation_1500_100.mp4`.
  - 1500 K, g 100, from isothermal 1500 K: PICASO (RCB guess 89, finite differences) took 199.7 s and ended at RCB level 63; the bracketing solver (start level 40) took 8.0 s and ended in layer 62 at 0.606 bar, as from the stored guess. The two final profiles differ by up to 1.6% in T.
  - PICASO's own iterates go up to 9999.9 K in the deep layers while its convective zone starts at level 89, and it then moves the zone up 2 levels at a time (89 → 87 → … → 63). So the PICASO version here clips at 10,000 K, not 5199.9 K; the 5199.9 K value was not found in any local or upstream branch.
  - The new solver's hottest iterate was 3423 K.
  - Not committed (`*.mp4` is gitignored; the trace is left untracked): `figures/rce_animation_1500_100.mp4` (2.2 MB, 202 s at 10 fps) and its trace `rce_trace_1500_100.npz`; `--render-only` re-renders from the trace.

**Any starting profile** (`scripts/free_rcb/diagnose_isothermal_stall.py`)
- Diagnosis of the 1000 K isothermal stall (first Newton solve at level 40, |G| stuck at 3e-4 to 3e-3):
  - The residual is smooth there (the full Jacobian matches central differences to 5e-6 along the Newton direction), and plain Newton with an exact Jacobian at every step converges from the same start to the same root as the stored guess (27 iterations).
  - The top levels (0–4, ~2e-4 bar) are optically thin (median layer dtau ~1e-8), so flux balance barely constrains their temperatures: the Jacobian's smallest singular value is ~3e-6 against 13 for the largest, at the root too. Far from the root the Newton step asks for huge changes there (57 in ln T at level 0), and capping the whole step at 0.3 leaves almost nothing for the useful components.
  - Broyden then failed in two ways. (1) Plain Broyden recomputed the exact Jacobian only once per solve, so a later line-search failure ended the solve (13 iterations, |G| 3e-4). (2) The lazy refresh zig-zagged in the weakly constrained levels into a nonphysical profile (T = 151, 321, 371, 385, 481, 1416, 462 K at levels 0–6) that no Newton variant recovers from.
  - Not the cause: a stale opacity Jacobian (recomputing it changed nothing), the 5199.9 K cap, the iteration limit, or the line-search norm (‖G‖₂ instead of max|G| stalled too, in every configuration; the option was removed).
- Fix: recompute the exact Jacobian whenever a Broyden-updated one fails the line search (not just once), and drop the lazy refresh. With the 20 ms rebuild from the continuum cache, refreshing chemistry at every T is now faster than the lazy refresh anyway, and it converges from every start tried. Full bracketed solves from level 40 (`solve_rcb_pressure`, 4 threads, compiled first):

| model (RCB layer) | start | every T: time, Jacobians, rebuilds | lazy (removed): time, Jacobians, rebuilds |
|---|---|---|---|
| 400 K (51) | stored | 7.2 s, 18, 146 | 7.5 s, 20, 52 |
| 400 K (51) | isothermal | 11.4 s, 20, 225 | 13.1 s, 31, 103 |
| 700 K (62) | stored | 6.1 s, 15, 127 | 5.2 s, 16, 34 |
| 700 K (62) | isothermal | 9.3 s, 16, 181 | 10.7 s, 25, 76 |
| 1000 K (77) | stored | 7.5 s, 16, 148 | 9.3 s, 20, 65 |
| 1000 K (77) | isothermal | **10.6 s, 17, 201** | **fails** at level 40 (\|G\| 1e-3) |
| 1500 K (62) | stored | 6.0 s, 15, 120 | 8.7 s, 22, 67 |
| 1500 K (62) | isothermal | 10.2 s, 17, 187 | 13.6 s, 28, 94 |
| 2000 K (55) | stored | 6.4 s, 17, 119 | 8.3 s, 20, 59 |
| 2000 K (55) | isothermal | 10.1 s, 19, 187 | 14.0 s, 29, 108 |

- Same RCB layers and hottest iterates (≤ 3286 K) in every successful run; the isothermal starts take ~4 s longer, mostly in the first solve.
- `rcb_nlp.py` was condensed at the same time (1037 → 645 lines; the lazy residual and its solver were removed too): the unused options (`kappa`, `at`, `jacobian`, `broyden`, `refresh`, `keep_opacity_jacobian`, `k_max`, `s_scale`, and the search tolerances as arguments) and `AdiabatSpline` were removed.
- Test scripts after the rewrite. The first column is before the pandas fix, with wall times taken while other jobs ran; `benchmark_climate_jacobian` is the quiet rerun after the fix. All exit 0:

| script | time | result |
|---|---|---|
| `check_full_jacobian.py` | 43 s | full vs central-difference Jacobian, median 2e-8 / worst 1.1e-4 per column, unchanged |
| `check_flux_residual_diamondback.py` | 21 s | unchanged table |
| `check_shallow_start.py` (5 models × stored / isothermal) | 96 s | all 10 converge to the same RCBs; agrees with the earlier deep-start run to 1e-5 |
| `check_cold_start.py` (0.5 / 1 / 1.5 × Teff) | 199 s | 14 of 15 converge to the stored-guess answer (to 8e-6); 2000 K from 3000 K fails at level 40 (accepted) |
| `diagnose_isothermal_stall.py` | 32 s | runs |
| `rcb_pressure.py` | 264 s | path tracing and IPOPT runs as before (largest stable RCB 0.10925 bar at 2000 K) |
| `benchmark_rce.py` (new solver) | 51 s | 5.1–6.8 s per model, same RCBs, radiative flux balance 1e-9 to 3e-13 |
| `profile_solvers.py --skip-picaso` | 28 s | runs |
| `plot_rce_comparison.py` | 52 s | same RCBs |
| `animate_rce.py --render-only` | 80 s | renders |
| `benchmark_climate_jacobian.py` | 615 s (quiet, after the pandas fix) | PICASO `climate()` with the exact Jacobian 2.4× (1000 K) and 2.1× (2000 K) faster than finite differences on 1 thread, 2.7× / 2.3× on 10, same convective zones, T within 1e-5. Needs `picaso_refdata` set in the shell, which it always has. |

- The condensed module gives results bit-identical to the old one (r, both flux Jacobians, the full Jacobian, the adiabat, G and its derivatives). The pandas fix in PICASO (`nlp_rcb_runtime.md`) is bit-identical too, through full `solve_rce` runs.
- Runtime breakdown of the current solver: `nlp_rcb_runtime.md`.

**Where the time goes** (`scripts/free_rcb/profile_solvers.py`, 2000 K, everything numba-compiled)
- How PICASO's compiled `t_start` is seen inside:
  - its source is recompiled with each `get_fluxes` call site pointed at its own compiled wrapper;
  - each wrapper reads the clock in a numba `objmode` block, a few µs against ~36 ms per call;
  - `cProfile` covers the Python parts.
- `cProfile` adds overhead to the new solver's Python-heavy parts, notably the continuum reads below, so its total here is 35.4 s against 27.6 s unprofiled.

| | PICASO (206.8 s) | new solver (35.4 s) |
|---|---|---|
| Jacobian | finite differences: 5171 `get_fluxes` calls, **184.5 s (89%)** | exact kernels: 99 frozen-opacity (8.2 s) + 16 opacity terms (1.5 s) + their table perturbations (3.7 s) = **13.4 s (38%)** |
| flux evaluations | 119 calls (initial + line search), 4.3 s | 327 calls, **13.5 s (38%)** |
| Newton algebra, adiabat rebuild (inside `t_start`) | 15.7 s (7.6%) | < 0.3 s |
| chemistry + opacities | 94 calls, 1.6 s (0.8%) | 210 rebuilds, **11.9 s (34%)**; 5.7 s of it is `get_continuum` |

- **Saved:** almost all of it is the Jacobian, 184.5 s → 13.4 s.
  - PICASO builds it from one flux call per radiative level per Newton iteration (`t_start` loops over `n_top..n_strt` only, so at most 90 and fewer as the RCB rises), over 46 `t_start` calls.
  - The new solver uses the exact kernel, about 2.3 flux-call equivalents, and Broyden updates.
  - The compiled Newton bookkeeping in `t_start` (15.7 s) also disappears.
- **Spent more:** flux evaluations (327 vs 119) and chemistry/opacity rebuilds (210 vs 94). Every path step, bisection and Newton iterate needs a residual, and chemistry follows T.
- **Where it can still be saved:**
  1. **Continuum tables, 5.7 s (16%). Done:** `get_continuum` re-reads the CIA/continuum tables from SQLite on every rebuild: 147k `np.load` calls per run. The tables don't depend on T, so caching them in memory leaves only the interpolation. This would also speed up `optical_derivatives`.
     - `OpacityFactory._continuum_tables` (`picaso/optics.py`) now caches each (molecule, temperature) table in memory and reads only the missing ones; DTAU and W0 are identical to the database reads. A rebuild now costs 18–20 ms, and `get_continuum` fell from 5.7 s to 0.7 s; the profiled total fell from 35.4 s to 30.9 s.
  2. **Flux evaluations, 13.5 s (38%).**
     - The exact Jacobian kernels already compute everything the flux needs, so returning r from the kernel would save one flux call per Jacobian (99 of 327). **Done:** both kernels now return the net fluxes (the frozen-opacity one through a scalar recursion over precomputed per-layer sums, which costs nothing when the flux is not wanted), matching `get_fluxes` to 1e-11 (frozen) and 3e-15 (full). It saved little: only 16 flux calls (327 → 311), because most of them are line-search trials and post-refresh residuals. Unprofiled times after both changes: 17.5 / 18.2 / 11.3 / 22.5 / 25.0 s (400 / 700 / 1000 / 1500 / 2000 K), within noise of before.
     - `get_fluxes` stays single-threaded on purpose: the solver is meant to run many solves in parallel, one per core.
     - Fewer line-search trials.
  3. **Frozen-opacity Jacobians, 8.2 s (23%).** Most come from the start of each Newton solve and from path tangents. They could be Broyden-updated across neighbouring solves on the path, not only within one.
  4. **Chemistry/opacity rebuilds:** fewer through a looser walk tolerance, or by reusing the linearized model across path steps.

- **1000 K and 2000 K:** same RCB. The new solver's T is within 2.4e-4 and 9e-3 of PICASO's, and its radiative layers balance flux to ~1e-8, against PICASO's ~3e-3 (its flux tolerance is 5e-3).
- **1500 K:** RCB at 62 instead of 63, with T within 2.5e-3.
  - PICASO's radiative layers are only balanced to 4.6e-3, close to its tolerance. The new solver's answer passes every check: radiative layers stable with a margin of 0.04, and r < 0 in the first convective layer.
  - This is probably PICASO stopping at its tolerance, but it hasn't been checked layer by layer.
- **700 K:** PICASO has a detached convective zone: convective in layers 60–66, radiative in 66–78, convective again from 78 down. Every layer of it passes both checks (stable radiative layers, r ≤ 1e-3).
  - The new solver forces layers 66–78 onto the adiabat even though radiation there carries up to 78% more than σTeff⁴ (r up to +0.78).
  - Its search only checks r in the first convective layer, so it misses this. Its answer is wrong, so the speedup here compares different answers.
- **400 K:** neither answer is clean.
  - PICASO's stored solution has radiative layers 53–61 that are unstable against convection (∇ − ∇ad up to +0.097). That looks like a third convective zone, which PICASO doesn't allow.
  - The new solver's single zone has r > 0 in rows 82–84, PICASO's radiative window.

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
  - `radiative_fraction`, `RCBPressureSystem` (G, its exact Jacobian, Newton/Broyden solve, path tangent), `RCBPressureNLP` (full-space IPOPT): the continuous RCB pressure formulation (§2a).
  - `solve_rcb_pressure`, `CoupledFluxResidual` (with the full Jacobian), `solve_rce`: the reduced-space solver with chemistry and opacities (§2b).
  - The indicator formulation (`RCNLP`, its objectives, `FluxPenaltyObjective`) and the fixed-layer root solver (`newton_radiative_root`, `convective_from_top`) have been removed. The commits up to `ea4154c` still have them.
- `picaso/flux_jacobian.py`: the exact flux Jacobian A_ij, and the full Jacobian including the optical-property terms (`thermal_flux_jacobian_full`, §2b).
  - With opacities frozen, the thermal net flux is linear in the Planck function, so all columns share one two-stream pass.
  - It matches a 0.01 K central difference to 4e-11. PICASO's finite-difference Jacobian is off by 0.3–1.5% per column.
  - Cost: 0.18 s on 1 thread or 0.04 s on 10, against 3.4 s for finite differences.
- `picaso/climate.py`: setting `climate.JACOBIAN_METHOD = 'analytic'` makes `t_start` use the exact Jacobian. The default `'fd'` is unchanged.
  - In full cloud-free `climate()` runs, the 1000 K run goes from 173 s to 71 s (65 s on 10 threads), and the 2000 K run from 149 s to 72 s (65 s).
  - Both give the same convective zones and the same T(P) to 1e-5.
  - The rest of `t_start` (line search, rebuilding the convective layers) now dominates the run time.

**Scripts** (`scripts/free_rcb/`). Commit `bfb5c6d2` removed `benchmark_rce.py`, `plot_rce_comparison.py`, `animate_rce.py`, `profile_solvers.py`, `profile_get_fluxes.py`, `parallel_solves.py`, `check_cold_start.py`, `check_shallow_start.py`, `diagnose_isothermal_stall.py` and `toy_detached.py`; they are in its parent commit.
- Shared setup: `reference_models.py` (load a reference model and its stored initial guess, build a bundle or a `FluxResidual`, the exact adiabat).
- Checks: `check_flux_residual_diamondback.py`, `check_full_jacobian.py`, `diagnose_isothermal_stall.py`. (`check_adiabat_spline.py` was removed with `AdiabatSpline`.)
- The indicator-formulation scripts (`nlp_fixed_point.py`, `nlp_rcb_recovery.py`, `kkt_check.py`, `kkt_check_penalty.py`, `check_rcnlp_derivatives.py`) have been removed. The commits up to `ea4154c` still have them.
- Benchmarks: `benchmark_flux_jacobian.py`, `benchmark_climate_jacobian.py`.
- Continuous RCB pressure: `rcb_pressure.py` (path tracing, full-space IPOPT), `benchmark_rce.py` (against `climate()`), `plot_rce_comparison.py`, `profile_solvers.py`, `check_cold_start.py` (isothermal starts), `check_shallow_start.py` (shallow start and bracketing), `animate_rce.py` (side-by-side animation).

## 5. Way forward

0. **Continuous RCB pressure (§2a), solved in reduced space.**
   - Next:
     - check the 1500 K RCB layer by layer;
     - (done) the PICASO benchmark with the bracketing search and the temperature cap: `nlp_rcb_runtime.md`, "Full solves";
   - **Detached convective zones are the main gap** (700 K, 400 K). They need more boundary pressures: the top and bottom of each detached zone, blended the same way. The search would also need to check r ≤ 0 in every convective layer, not just the first. `solve_rcb_two_zones` now does this for one radiative window; these two models still have to be rerun with it.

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
3. **Since done:** chemistry and opacities at every T (§2b), clouds (`nlp_rcb_clouds.md`) and irradiated planets (`nlp_rcb_speed_irradiation.md`).

## Loose ends

- `nlp_rcb_formulation.md` now describes the continuous RCB pressure formulation; the indicator formulation is summarized only in this file (§2, §3).
- The full `rcb_pressure.py` output is in a temporary scratch folder (`/private/tmp/claude-501/s/923348091453/scratchpad/rcb_pressure.log`). That run predates moving the roots into `RCBPressureSystem`; the rerun of the reduced-space checks matches it.
- `scripts/load_diamondback.py::find_rcb_diamondback` can't read cloudless (`nc`) files.
- `climate.py:2675` and `climate.py:2808` set `OpacityNoEd_clear` from `holes[0]` where it should be `holes[1]` (line 2718 has it right). This is an existing bug that only affects patchy clouds.
