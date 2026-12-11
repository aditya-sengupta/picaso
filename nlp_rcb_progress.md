# Full-space NLP radiative-convective solver: progress so far

Status as of 2026-12-11. Background and the overall plan are in `nlp_rcb_solver_plan.md`, which implements the idea in `~/writing/mixing_length_and_rcb.tex`. The problem statement is in `nlp_rcb_formulation.md`, but that file predates the adiabat changes in §4; see §6.

Nothing has been committed. Everything below is in the working tree on branch `fixedclouds`.

## 1. Environment

- Conda env **`picaso_nlp`** (`/opt/anaconda3/envs/picaso_nlp/bin/python`). It is a clone of `picaso4` with conda-forge `cyipopt` 1.7.0 and `ipopt` 3.14.19 added. `picaso4` itself is unchanged.
  - The `picaso` env has no virga, so `picaso.climate` won't import there. `picaso4` has no cyipopt.
- `picaso_refdata` isn't set in the tool shell. The scripts default it to `~/picaso/reference/`.

## 2. Code

### `picaso/rcb_nlp.py` (new)

| piece | what it is |
|---|---|
| `FluxResidual` | Net flux imbalance r(T) with frozen opacities, in `t_start`'s layout: r₀ is the top-level net flux; rₖ for k ≥ 1 is the net flux at the midpoint of layer k−1. Everything is divided by σTeff⁴. `from_bundle(bundle, opacityclass, T)` freezes chemistry and opacities at T. `jacobian()` is a forward difference with step max(1e-4·T, 3 K), as in `t_start`, costing N `get_fluxes` calls. The visible flux is computed once and held fixed. |
| `AdiabatSpline` | An interpolating bicubic spline through the (log T, log P) ∇ad table, clamped at the edges, with analytic derivatives. |
| `AdiabatBilinear` | Exactly PICASO's `did_grad_cp` lookup, vectorized, with piecewise derivatives. It reproduces the first-cell quirk (no interpolation inside the first cell of either axis) and the edge clamping. |
| `.layer(T, P, at=...)` (both adiabats) | ∇ad per layer at mid pressure √(PⱼPⱼ₊₁). `at='mean'` uses the mean temperature, as `convec`/`find_strat` do. `at='top'` uses the upper level's temperature, as `profile`/`t_start` do when building convective layers. |
| `RCNLP` | The cyipopt problem. It is documented in its class docstring and in `nlp_rcb_formulation.md`. |
| `OBJECTIVES` | `weighted_sq` (Σ wᵢcᵢ² with wᵢ ∝ Δln P; the default), `sq` (the toy-problem objective), `subadiabatic_p2`. |

`RCNLP` details:
- Variables: ln T at the N levels and an indicator c per layer.
- Constraint blocks:
  - `schw`: ∇ − ∇ad ≤ slack.
  - `mono`: indicators can only increase downward.
  - `flux`: |(1 − c)·r| ≤ 5e-3.
  - `adia`: c·(∇ad − ∇) ≤ 1e-3.
  - Optional `smooth`: a bound on Δ²ln T.
  - Optional `binary`: c(1 − c) ≤ ε.
- Options:
  - `slack_scales_with_c`: changes `schw` to ∇ − ∇ad ≤ s·c.
  - `adiabat_at`.
  - Pins: c₀ = 0 (top radiative) and c_last = 1 (bottom convective).
  - `allow_detached`: drops `mono`.
- The `r ≤ 0`-in-convective-layers block was tried and then removed, as you asked.

### Scripts in `scripts/free_rcb/` (new)

| script | purpose |
|---|---|
| `check_flux_residual_diamondback.py` | Evaluates `FluxResidual` on Sonora Diamondback cloud-free profiles. `--picaso-control` converges PICASO's own `climate()` on the same grid and evaluates that. |
| `check_adiabat_spline.py` | Compares `AdiabatSpline` with `did_grad_cp`. |
| `check_rcnlp_derivatives.py` | Checks every `RCNLP` Jacobian block and objective gradient against finite differences. It still uses the spline adiabat. |
| `nlp_fixed_point.py` | Starts IPOPT from a PICASO-converged profile in `data/unified_restart/*_ns_nc.h5`. `--binary EPS` turns on the binary constraint. |
| `nlp_rcb_recovery.py` | Tests whether IPOPT, started away from PICASO's boundary, finds it again. Opacities are frozen at the PICASO solution. Options: `--c-rcb`, `--T-start picaso\|diamondback`, `--binary`. |
| `kkt_check.py` | Checks first-order optimality (KKT conditions) at chosen points without solving. Uses NNLS for the multipliers on active constraints. |

The restart setup matches `scripts/unified.py`: preweighted `sonora_2121grid_feh0.0_co0.46.hdf5` opacities, Visscher chemistry with mh = 1 and C/O relative 1, the brown-dwarf calculation, and each file's own 91-level pressure grid.

## 3. Validation

- **Flux residual matches PICASO.**
  - On PICASO's own converged 1000 K / 1000 m/s² profile, the largest residual in the radiative zone is 1.8e-4. `t_start` stops at 5e-3, so this agrees.
  - Diamondback cloud-free profiles do *not* zero it. They leave a flat 2.6–6.9% offset across the radiative zone (Teff 900–2400 K). Diamondback's own `.out` file reports residuals of about 1e-3 or better, and its NET column uses the same convention. The offset comes from different opacities and chemistry (EGP's 1460-window tables vs PICASO's 2121 preweighted grid). It is not a bug.
  - Consequence: use Diamondback profiles as starting guesses, not as exact solutions.
- **The spline adiabat** passes through every table node exactly. Inside the table it differs from bilinear by 8e-4 rms, with a maximum of 1.3e-2 in the H₂-dissociation corner. It overshoots between nodes by at most 2.2e-3.
- **The bilinear adiabat** matches `did_grad_cp` exactly: the maximum difference is 0.0 over 22,000 points, including nodes, edges and points outside the table. Its derivatives agree with finite differences to 5e-9 away from nodes.
- **`RCNLP` derivatives:**
  - The analytic blocks agree with finite differences to ≤ 1e-9.
  - The flux Jacobian, taken along random directions, agrees with central differences to about 0.35%. That error comes from the forward-difference step.
  - The sparse Jacobian equals the dense one, and nothing is nonzero outside the declared sparsity pattern.
- **KKT checker:** known IPOPT optima pass when constraints within 1e-4 count as active, with stationarity residuals of 6e-5 to 7e-4. They fail at 1e-6, because interior-point solutions sit slightly inside their bounds. The default is 1e-4.

## 4. Experiments and findings

### 4.1 Fixed point: 1000 K / 1000 m/s², PICASO boundary at layer 77

Settings: spline adiabat at layer means, stability slack 3e-3. Each IPOPT iteration costs one flux Jacobian, about 4 s.

| run | boundary | iterations | result |
|---|---|---|---|
| continuous c | stays at 77 | 26 (~100 s) | Indicators settle at the smallest value the flux band allows: 0.957 to 0.994 in convective layers. The deep radiative rows are pushed to the +5e-3 band edge. The top level warms by 18%. Objective 0.1444 → 0.1419. |
| `binary_tol=1e-4` | stays at 77 | 22 | Indicators within 1e-4 of 0 or 1. Levels 0–50 move by more than 1%, forming a hot inversion (~1,400–1,700 K at 1e-4 to 7e-4 bar, 2,630 K at the top level). This is still inside the flux band. |
| binary + r ≤ 0 in convective layers | stays at 77 | stopped at 100 | No effect: that condition isn't binding, since PICASO's convective rows already have r ≤ −0.126. The inversion persists (3,025 K at the top). |

**Explanation, from a background-agent analysis:**
- `t_start` solves a square system, 78 radiative residuals for 78 temperatures. Its Jacobian is invertible, with condition number about 1e6, so r = 0 has a unique local solution.
- The weakest direction lies on levels 0–6. There, a unit change in ln T moves the residual by only about 2e-4, against about 10 at layer 77.
- A ±5e-3 band therefore barely constrains the optically thin top layers. It is the band, not a missing physical condition, that lets them drift.
- With c pinned to 0/1, the objective is flat in T. The suspected (untested) reason the drift goes toward an inversion is that IPOPT's interior-point barriers push the iterates away from the one-sided stability bound.
- PICASO's own top-level temperatures are only weakly determined too: it also stops inside the band.

### 4.2 Recovering the boundary from other starts

`nlp_rcb_recovery.py`. Opacities are frozen at PICASO's solution, so the target is PICASO's boundary. Spline adiabat, slack 3e-3. Up to 200 iterations, about 4–19 minutes per run.

| model (target) | start boundary | T start | indicators | found |
|---|---|---|---|---|
| 1000/1000 (77) | 83 | PICASO, Diamondback | continuous | **77, 77** |
| | 89 (deepest) | PICASO, Diamondback | continuous | **77, 77** |
| | 83 | PICASO, Diamondback | binary | 83, 82 (IPOPT reported infeasible) |
| | 70 | either | either | 70 (stuck; objective 0.22 vs 0.144) |
| 2000/100 (55) | 62 | PICASO | continuous | 60 |
| | 89 | PICASO, Diamondback | continuous | 59, 59 (hit the iteration limit) |

What this shows:
- Starts that are too shallow never recover. Lowering c in those layers would need a coordinated change in T, which IPOPT doesn't find.
- The binary constraint blocks the search: an indicator can't cross from 1 to 0.
- Deep starts with continuous indicators find 77 exactly in the 1000 K model, but overshoot in the 2000 K model. There the optimizer combined three effects:
  - Layers 57–63 sit exactly at the 3e-3 stability slack. By PICASO's adiabat they are superadiabatic.
  - The radiative rows are pushed to the +5e-3 band edge.
  - Indicators are fractional (c ≈ 0.02 in layers 56–59 and 0.57–0.90 in 60–63).
- PICASO's own 2000 K boundary is soft: its transition is gradual (r = −0.0052, −0.008, −0.012 just below layer 55), whereas the 1000 K model jumps sharply (−0.002 to −0.125).

### 4.3 How PICASO actually uses the adiabat

- **`profile`/`t_start`** build convective layers by explicit stepping:
  T_{j+1} = T_j·(P_{j+1}/P_j)^∇ad(T_j, √(P_jP_{j+1})).
  The adiabat is the bilinear `did_grad_cp`, evaluated at the **upper level's** temperature. In all four restarts checked (1000/1000, 2000/100, 1500/316, 2400/1000), convective layers satisfy this to ≤ 7e-15.
- **`find_strat`** tests for convection using `convec`, which evaluates ∇ad at the **layer mean** temperature.
  - The boundary moves up while the layer above it has ∇ ≥ **0.98**·∇ad.
  - A layer further up starts a detached convective zone only if it is at least 2% superadiabatic.
  - In the restarts, the layer above the boundary sits at 0.93–0.98·∇ad by this measure.
- The earlier spline-vs-PICASO mismatch (up to about 5e-3) came from evaluating at layer means instead of the upper level, not from the spline itself. PICASO's own bilinear table evaluated at means misses by up to 5.5e-3.

### 4.4 Optimality checks (no solves)

`kkt_check.py` was run on 1000/1000 and 2000/100. For PICASO's temperatures it uses the best indicators for those temperatures, c*(T): with T fixed every constraint is linear in c, so this is the running maximum of each layer's lower bound.

| setting | PICASO point | wrong-boundary points | random/shifted points |
|---|---|---|---|
| spline at means, slack ∝ c (3e-3·c) | 1000: feasible to 7e-5, stationarity 0.88. 2000: infeasible by 1.8e-3. | 1000 K boundary-70 points: feasible to 3e-5, stationarity 4e-4 to 2e-3. **A spurious local optimum.** 2000 K points at 59–60: now infeasible. | all fail (mostly infeasible) |
| **bilinear at upper level, no slack** (current default in `kkt_check.py`) | Both models **feasible to 1e-15**, but stationarity 0.57 (1000) and 0.91 (2000). | All now infeasible: 1.7e-3 for 1000 K boundary 70; 2.5e-3 to 2.7e-2 for 2000 K boundaries 59–60. | all fail |

## 5. Open issues

1. **PICASO's solutions are not optimal in this formulation, even with the exact adiabat.** In convective layers, c is held up only by the flux band (1 − c)·|r| ≤ 5e-3, which depends on T. The objective can always be lowered by adjusting T to shrink |r| in the first convective rows and then lowering c. Nothing balances that pull on T.
2. **Fractional indicators near a gradual boundary.** At PICASO's 2000 K solution the smallest allowed c in layers 55–57 is 0.03, 0.38 and 0.59. "First c > 0.5" therefore reads 57, not 55.
3. **The flux band rather than a root.** This lets the optically thin top layers drift and lets the optimizer push the band edges (§4.1).
4. **Local optima at boundaries that are too shallow.** These exist in the spline setting. In the exact-adiabat setting they haven't been re-tested with solves; the earlier points simply became infeasible.
5. **Not done yet:**
   - The outer loop that refreshes opacities and chemistry.
   - Detached convective zones.
   - Irradiated cases.
   - The `_climate_setup` refactor and `climate_nlp` entry point from the plan.
   - Faster flux Jacobians (Broyden updates).

Options discussed but deliberately not pursued yet:
- A squared-residual penalty λΣ((1 − c)r)², written up in `nlp_rcb_formulation.md` with its trade-offs.
- Changing how c couples to the flux constraint in convective layers.
- A two-phase approach: the NLP picks the boundary, then a Newton polish. This is only viable if phase 1 provably finds the exact boundary, which §4.2 and §4.4 show it currently doesn't.

## 6. Housekeeping

- `nlp_rcb_formulation.md` describes the spline / layer-mean / constant-slack version. It doesn't yet cover `AdiabatBilinear`, `adiabat_at='top'`, or `slack_scales_with_c`.
- `check_rcnlp_derivatives.py` still exercises the spline adiabat with `slack_scales_with_c=True`.
- The run outputs (`recovery/*.json` and logs) are in the temporary scratchpad `/private/tmp/claude-501/s/923348091453/scratchpad/recovery/` and can be lost on reboot. `kkt_check.py` reads them by default; override with `RECOVERY_DIR`.
- `scripts/load_diamondback.py::find_rcb_diamondback` can't read cloud-free (`nc`) files because it always prefixes `f`. `check_flux_residual_diamondback.py` works around this; the loader itself is unchanged.
