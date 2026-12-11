# Full-space NLP solver for radiative-convective equilibrium: progress

Status: 2026-12-11, branch `nlp`, nothing committed. Related files: `nlp_rcb_solver_plan.md` (the plan) and `nlp_rcb_formulation.md` (the problem statement). The idea comes from `~/writing/mixing_length_and_rcb.tex`.

Terminology follows PICASO 3.0 (Mukherjee et al. 2023, "M23") and PICASO 4.0 (Mang et al. 2026, "M26").

## Goal

PICASO reaches radiative-convective equilibrium (RCE) with a Newton-Raphson iterative scheme on the radiative layers (`t_start`). The radiative-convective boundary (RCB) is found separately: starting from an initial guess (`nstr_upper`), the convective zone is grown upward one layer at a time wherever the profile is "unstable against convection" (`find_strat`; M23 §2.1.7, M26 §2.1.1).

The aim here is to solve for the whole T(P) profile and the RCB together, as one nonlinear program solved with IPOPT, instead of searching on the RCB.

## What exists

**Environment.** Conda env `picaso_nlp`: a clone of `picaso4` plus `cyipopt`/`ipopt`. `picaso4` is unchanged.

**`picaso/rcb_nlp.py`**
- `FluxResidual`: the net radiative flux minus σTeff⁴, per layer, normalized by σTeff⁴. It uses `t_start`'s layout: the top level, then each layer midpoint.
  - Chemistry and correlated-k opacities are held fixed, as within `t_start`.
  - Its Jacobian is `t_start`'s A_ij: the change in radiative flux in layer i from a perturbed temperature in layer j, computed by finite differences.
- Two adiabatic lapse rate functions. Both read the same precomputed H/He grid (dlnT/dlnP, Y = 0.28).
  - `AdiabatBilinear`: exactly PICASO's `did_grad_cp` interpolation.
  - `AdiabatSpline`: a smooth bicubic interpolation of the same grid.
- `RCNLP`: the optimization problem (see `nlp_rcb_formulation.md`).
- `FluxPenaltyObjective`: an optional penalty that pushes radiative layers toward zero flux imbalance.
- `newton_radiative_root`: PICASO's scheme with the RCB held fixed (Newton-Raphson on the radiative layers; convective layers forced to follow the local adiabatic lapse rate), iterated to an exact root instead of stopping at the tolerance.

- Separate file `picaso/flux_jacobian.py`: `thermal_flux_jacobian`, the exact A_ij (finding 6).

**`scripts/free_rcb/`**
- Checks: `check_flux_residual_diamondback.py`, `check_adiabat_spline.py`, `check_rcnlp_derivatives.py`.
- Solves: `nlp_fixed_point.py`, `nlp_rcb_recovery.py`.
- Optimality tests with no solve: `kkt_check.py`, `kkt_check_penalty.py`.

Reference models are converged cloudless PICASO runs in `data/unified_restart/*_ns_nc.h5`. They use the same setup as `scripts/unified.py`: preweighted `sonora_2121grid_feh0.0_co0.46` opacities, chemical equilibrium, 91 levels.

## Findings

1. **The flux residual matches PICASO.**
   - On PICASO's own converged model, the largest flux residual in the radiative layers is 1.8e-4 of σTeff⁴. That is inside PICASO's tolerance of maximum allowed radiative flux difference from σTeff⁴.
   - Sonora Diamondback cloudless profiles leave a uniform 3–7% offset, because their opacities differ from PICASO's. They are fine as initial guesses, but they are not PICASO solutions.

2. **How PICASO uses the adiabatic lapse rate.**
   - Convective layers are forced to follow the local adiabat evaluated at the *upper* level's temperature. They do so to 1e-15.
   - The convection test (`convec`) uses the layer-mean temperature. Its threshold is a ratio of 0.98 (M23); M26 quotes it as >1.
   - Matching this exactly (`AdiabatBilinear`, evaluated at the upper level) makes PICASO's converged models exactly feasible in the NLP. The spline evaluated at layer means does not.

3. **A tolerance on the flux imbalance doesn't pin down the T(P) profile.**
   - PICASO stops once every radiative layer is within 5e-3 of σTeff⁴. In the NLP, the same tolerance becomes a band in which every profile counts equally.
   - The optically thin upper layers barely affect the net fluxes. Inside the band they drifted: the top got 18% hotter with continuous indicators, and formed a 2,600–3,000 K inversion with 0/1 indicators.
   - Newton-Raphson iterated to a true root does pin them. The root lies within 0.02–0.3% of PICASO's profile at every level, and it takes 2 iterations from PICASO's converged model.

4. **The NLP finds the RCB only from a deep initial guess, and not always exactly.** These runs used the spline adiabat with a 3e-3 superadiabatic slack.

   | model (PICASO RCB) | RCB guess | found |
   |---|---|---|
   | 1000 K, g = 1000 m/s² (77) | 83 or 89 (deep) | 77 every time |
   | 1000 K (77) | 70 (too high) | stuck at 70 |
   | 2000 K, g = 100 m/s² (55) | 62 or 89 (deep) | 59–60 |

   - This matches M26's caution that "convergence can depend on the choice of initial conditions, particularly when the initial guess for the RCB is placed too high."
   - In the 2000 K case the NLP placed the RCB too deep in three ways. It treated slightly superadiabatic layers as radiative, using the slack. It pushed the radiative layers to the edge of the flux tolerance. And it left convective indicators fractional.
   - Forcing the indicators to 0/1 stops the RCB from moving at all.

5. **Locally optimal is not the same as correct.**
   - Checked exactly against PICASO's adiabat, PICASO's converged models are feasible but not locally optimal. The optimizer can always trade a small change in T for slightly "less convective" layers just below the RCB.
   - Adding the penalty λΣ(1 − c)²r² makes the 1000 K solution locally optimal for λ ≥ 1e4. But then shallower RCBs (−2 and −4 layers) are locally optimal too.
   - In the 2000 K model no λ works. That model's RCB is gradual: the first convective layers carry nearly all the flux radiatively.
   - In every case PICASO's RCB is the **deepest RCB whose root keeps the radiative layers stable against convection**. Deeper roots are superadiabatic by 0.10–0.39 in dlnT/dlnP. This is the same criterion PICASO's grow-upward scheme enforces.

6. **An exact Jacobian is about 20× faster** (`picaso/flux_jacobian.py`, checked with `scripts/free_rcb/benchmark_flux_jacobian.py`).
   - With opacities fixed, the net thermal flux is linear in the Planck function. So all 91 columns of A_ij can share one pass through the two-stream solve, instead of 92 `get_fluxes` calls.
   - Accuracy: it matches a 0.01 K central difference to 4e-11. The current finite-difference Jacobian is off by 0.3–0.7% per column (1.5% worst).
   - Speed: 3.3–3.5 s → 0.18 s on 1 thread (19×), or 0.04 s on 10 threads (80×), which is the cost of one flux call.
   - Conditioning doesn't change: the radiative block's condition number is 2.3e5 at 1000 K and 5.5e3 at 2000 K either way.
   - Opt in with `fr.jacobian_method = 'analytic'`; the default is still finite differences. Not covered: reflected light (held fixed anyway) and hard surfaces.
   - **In a full `climate()` run** (cloud-free, chemical equilibrium, Bobcat initial guess; `scripts/free_rcb/benchmark_climate_jacobian.py`), setting `climate.JACOBIAN_METHOD = 'analytic'` speeds up the whole run 2.1–2.5× on 1 thread and 2.3–2.7× on 10. The 1000 K run goes from 173 s to 71 s (65 s on 10 threads); the 2000 K run goes from 149 s to 72 s (65 s). Both methods give the same convective zones and the same final T(P) to 1e-5. With the Jacobian this cheap, most of `t_start`'s time is spent elsewhere (the line search and rebuilding the convective layers), so more threads barely help.

## Open questions

- Can any NLP objective select the deepest stable RCB through local optimality alone? Or should the RCB search stay discrete, as in PICASO, with only the radiative part solved as an NLP?
- How should a gradual RCB (2000 K) be defined, given that PICASO's own RCB there is only determined to within its flux tolerance?
- Not started: updating chemistry and opacities between NLP solves, detached convective zones, irradiated planets, clouds. None of the results above have been rerun with the exact Jacobian.

## Loose ends

- `check_rcnlp_derivatives.py` still uses the spline adiabat.
- Run outputs and cached roots are in a temporary scratch folder (`/private/tmp/claude-501/s/923348091453/scratchpad/`; override with `RECOVERY_DIR` and `ROOT_CACHE`).
- `scripts/load_diamondback.py::find_rcb_diamondback` can't read cloudless (`nc`) files.
