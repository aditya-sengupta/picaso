# Runtime breakdown of the new RCE solver (`rcb_nlp.solve_rce`)

Status: 2026-12-12, branch `nlp`. Solver as it stands now:
- bracketing RCB search from level 40;
- chemistry and opacities recomputed at every T (`CoupledFluxResidual`);
- full Jacobian, including d(opacity)/dT, with Broyden updates, recomputed whenever a Broyden step fails;
- iterates capped at 5199.9 K;
- pandas column inserts removed from PICASO's chemistry/opacity rebuild (see the last section).

The breakdown below was measured before the pandas fix; the section "After the pandas fix" gives the new numbers.

Background is in `nlp_rcb_progress.md` §2b.

Setup:
- Cloudless brown dwarfs in chemical equilibrium, 91 levels.
- The breakdown below ran the Jacobian kernels on 4 threads. The solver is now single-threaded (the `nblocks` option was removed so that solves can run in parallel, one per core). See "Single-threaded, and solves in parallel" for the current numbers.
- numba-compiled before timing.
- Scripts: `scripts/free_rcb/profile_solvers.py`, plus a disjoint breakdown run with cProfile on `solve_rce`.
- cProfile adds 30–40% overhead (6.95 s → 9.49 s at 1000 K), mostly in the Python-heavy chemistry/opacity rebuilds, so the percentages below somewhat overstate the rebuild share.

## Totals

| model | start | wall (unprofiled) | Newton solves / its | Jacobians | residuals | `get_fluxes` calls | chemistry rebuilds |
|---|---|---|---|---|---|---|---|
| 1000 K, g 1000 | stored guess | 6.95 s | 9 / 45 | 16 | 93 | 67 | 148 |
| 1000 K, g 1000 | isothermal 1000 K | 10.25 s | 9 / 60 | 17 | 142 | 115 | 201 |
| 2000 K, g 100 | stored guess | 5.65 s | 11 / 33 | 17 | 62 | 33 | 119 |
| 2000 K, g 100 | isothermal 2000 K | 9.34 s | 11 / 47 | 19 | 122 | 91 | 187 |

The full test run (`check_shallow_start.py`, `check_cold_start.py`, `benchmark_rce.py`) gives the same picture for all five models:
- 5–7 s from PICASO's stored initial guess;
- 7–12 s from isothermal starts at 0.5–1.5 × Teff;
- one isothermal start, 2000 K from 3000 K, does not converge.

For scale: PICASO's `climate()` with its finite-difference Jacobian took 142–565 s on the same models from the stored guess (`nlp_rcb_progress.md`, benchmark, measured in an earlier session).

## Where the time goes

Unit costs were measured without the profiler, with the 1000 K model's atmosphere:
- a chemistry/opacity rebuild (`FluxResidual.from_bundle`): 18 ms;
- a flux evaluation (`get_fluxes`, two-stream, single-threaded): 40 ms;
- the table perturbations for one full Jacobian (`optical_derivatives`, 4 rebuilds): 75 ms;
- the full Jacobian kernel (`thermal_flux_jacobian_full`, 4 threads): 91 ms.

Multiplied by the counts above, these reproduce the measured wall times to within 0.06–0.56 s. That gives a disjoint, unprofiled breakdown:

| part | 1000 K stored | 1000 K isothermal | 2000 K stored | 2000 K isothermal |
|---|---|---|---|---|
| **flux evaluations** (`get_fluxes`) | 2.70 s (39%) | 4.63 s (45%) | 1.33 s (24%) | 3.67 s (39%) |
| **rebuilds at each new T** (`CoupledFluxResidual._at`) | 1.54 s (22%) | 2.43 s (24%) | 0.93 s (17%) | 2.03 s (22%) |
| **Jacobians: full kernel** | 1.46 s (21%) | 1.55 s (15%) | 1.55 s (27%) | 1.73 s (19%) |
| **Jacobians: table perturbations** | 1.20 s (17%) | 1.27 s (12%) | 1.27 s (23%) | 1.43 s (15%) |
| everything else (adiabat, linear solves, search logic, Python) | 0.06 s | 0.36 s | 0.56 s | 0.49 s |
| measured wall | 6.95 s | 10.25 s | 5.65 s | 9.34 s |

A cProfile run of the same solves gives the same four parts, with nothing else above 0.3%, but shifts the shares toward the rebuilds. cProfile slows the Python-heavy rebuild to 33 ms, and the profiled totals are 30–40% higher.

Rough unit costs:
- **One residual at a new temperature profile: about 58 ms**, one rebuild plus one flux evaluation.
- **One Jacobian: about 165 ms**, or roughly 3 residuals. The kernel also returns the fluxes, so the residual at the Jacobian point is free.
- **The linear algebra is negligible:** solving a 91 × 91 system takes microseconds.

So the run time is set by how many residuals and Jacobians the search needs:
- The bracketing search needs 8–12 Newton solves per model.
- Broyden updates keep it to about one or two exact Jacobians per solve.
- **Most residuals are line-search trials and the iterates themselves.** Some residuals cost no flux call: 93 residuals needed only 67 flux calls at 1000 K, because the Jacobian kernels supply some fluxes and the stability checks reuse cached ones.

**Isothermal against stored-guess starts.** An isothermal start costs 3.3–3.7 s more. That is +15 Newton iterations, +49–60 residuals and +53–68 rebuilds, almost all of it in the first solve at level 40. The number of Jacobians barely changes (+1–2), and the bracketing visits the same trial levels.

## Inside one chemistry/opacity rebuild (18 ms; 33 ms under cProfile, whose split is below)

| piece | time |
|---|---|
| `calculate_atm` (opacities) | 23 ms |
|   `atmsetup.get_profile` (layer properties, column densities, weights) | 12 ms, of which pandas `DataFrame.__setitem__` 6 ms, pandas arithmetic 2 ms, Series construction 1.5 ms |
|   `optics.compute_opacity` (optical depths, single-scattering albedo, asymmetry) | 5.5 ms |
|   `get_continuum` (CIA/continuum interpolation; tables cached in memory) | 3.4 ms |
|   `get_pre_mix_ck` (premixed k-table interpolation) | 1.2 ms |
| `premix_atmosphere` → `chem_interp` (equilibrium chemistry table) | 9 ms, of which pandas `DataFrame.__setitem__` 6.7 ms |
| `add_pt`, Opagrid, tidal term | 0.5 ms |

**Pandas overhead dominates.** About 13 ms of the 33 ms (profiled) is column-by-column `DataFrame.__setitem__` in `chem_interp` and `get_profile`. Its 109 pandas option lookups per rebuild run regex matches, which cost 6–7 ms on their own. The numerical work (chemistry interpolation, k-tables, continuum, optical depths) is about 12 ms.

## After the pandas fix

**What changed.** Every regex-backed option lookup came from pandas inserting one column at a time: 102 inserts per rebuild. The fix touches two places in PICASO:
- `justdoit.inputs.chem_interp`: the species abundances go into the profile with one `pd.concat`, not a multi-column `__setitem__`. Existing columns keep their positions and new species are appended, as before.
- `atmsetup.ATMSETUP.get_profile`: molecular weights are collected in a dict and turned into a DataFrame once. Layer mixing ratios are averaged in numpy, with the same `0.5 * (a + b)`.

**Verification.** On the 400 K, 1000 K and 2000 K models, outputs before and after the fix are bit-identical: profile columns and their order, every profile value, r, the optical properties, the mean molecular weight, the full Jacobian, and the converged T and RCB from full `solve_rce` runs.

**Unit costs** (unprofiled):

| | before | after |
|---|---|---|
| rebuild | 18.3 ms | **12.0 ms** |
| table perturbations per Jacobian (4 rebuilds) | 75 ms | 60 ms |
| `get_fluxes` | 40 ms | 38 ms (unchanged; noise) |
| full kernel | 91 ms | 79 ms (unchanged code; noise) |

**Solve times** (`check_shallow_start.py`, all five models, compiled first) are 12–16% faster:

| model | stored guess: before / after | isothermal Teff: before / after |
|---|---|---|
| 400 K | – (first run in process includes compilation) | 10.6 / 9.3 s |
| 700 K | 5.7 / 4.8 s | 8.6 / 7.4 s |
| 1000 K | 6.7 / 5.7 s | 9.7 / 8.3 s |
| 1500 K | 5.3 / 4.5 s | 8.9 / 7.6 s |
| 2000 K | 4.9 / 4.1 s | 8.5 / 7.4 s |

With rebuilds at 12 ms, **flux evaluations are now the largest single cost**: 30–50% of a run.

## Where time can still be saved, in order of payoff

1. **Cut `get_fluxes`' memory traffic.** It stays single-threaded, because solves run in parallel. Under parallel load it is memory-bound (next section), so fewer temporary arrays help both one solve and many.
2. **Fewer residuals.** Most extra residuals are line-search backtracking in the first solve, from a poor start. A better first step would avoid much of it, for example a grey analytic profile used only to seed the solver, or a tangent predictor from a coarser solve. This matters mainly for isothermal starts, which take 3.3–3.7 s longer.
3. **Fewer or cheaper Jacobians: 32–50% of the time.** There are already only 16–19 per run, one or two per Newton solve. The table perturbations (4 rebuilds) got cheaper with the pandas fix. The kernel is exact and threaded. Reusing a Broyden-updated Jacobian across neighbouring solves on the path, instead of starting each solve with an exact one, could save a few more.

How this compares with the profile in `nlp_rcb_progress.md` ("Where the time goes"; 2000 K from the stored guess, 25.0 s unprofiled with the lazy refresh and the old deep start):
- the bracketing search cut the Newton solves from about 40 to 11;
- refreshing at every T (cheap since the continuum cache) removed the lazy model's extra Jacobians and failed phases.

Together these took that run to 5.65 s, and the pandas fix to 4.1 s.

The remaining numerical work in a rebuild, about 12 ms, is:
- `compute_opacity`, 5.5 ms profiled;
- continuum interpolation, 3.4 ms;
- k-table interpolation, 1.2 ms;
- the chemistry-table interpolation itself.

## Single-threaded, and solves in parallel

`solve_rce` no longer has a thread option. Everything runs on one thread, so independent solves can run in parallel, one process each.

**Unit costs on one thread** (1000 K model):

| | 1 thread | (4 threads, before) |
|---|---|---|
| rebuild | 12.2 ms | 12.0 ms |
| `get_fluxes` | 37.6 ms | 37.7 ms |
| table perturbations per Jacobian | 47 ms | 60 ms |
| full Jacobian kernel | **234 ms** | 79 ms |

Only the full kernel was threaded, so single-threaded solves are 1.5–2.5 s slower than with 4 threads (`check_shallow_start.py`):

| model | stored guess | isothermal Teff |
|---|---|---|
| 400 K | – (includes compilation) | 11.8 s |
| 700 K | 7.1 s | 9.7 s |
| 1000 K | 8.2 s | 10.4 s |
| 1500 K | 6.4 s | 9.7 s |
| 2000 K | 6.4 s | 10.0 s |

**Ten solves in parallel** (`scripts/free_rcb/parallel_solves.py`): the five models, each from the stored guess and from isothermal Teff. One single-threaded process per worker, compiled before timing.

The machine is an Apple M4 with 4 performance and 6 efficiency cores and 16 GB of memory.

| workers | makespan | speedup | efficiency | per-solve slowdown | peak memory per worker |
|---|---|---|---|---|---|
| 1 | 85.9 s | 1.00× | 100% | – | 0.83 GB |
| 2 | 54.1 s | 1.59× | 79% | 1.0–1.2× | 0.58 GB |
| 4 | 34.9 s | 2.46× | 62% | 1.2–1.5× | 0.70 GB |
| 6 | 32.8 s | 2.62× | 44% | 1.4–2.0× | 0.48 GB |
| 8 | 31.3 s | 2.75× | 34% | 1.5–2.5× | 0.49 GB |
| 10 | 28.6 s | 3.00× | 30% | 2.5–3.1× | 0.43 GB |

All 40 solves converge to the same RCB layers. Memory is not the limit.

**Why scaling stops near 3×.** The same three kernels were timed in 1–10 processes at once:

| workers | pure arithmetic (no memory) | `get_fluxes` | rebuild |
|---|---|---|---|
| 2 | 1.01× | 1.15× | 1.10× |
| 4 | 1.11× | 1.53× | 1.54× |
| 6 | 1.29× | 1.89× | 2.00× |
| 10 | 1.54× | 2.71× | 3.39× |

Pure arithmetic slows only 1.1× on 4 processes. Beyond 4, the efficiency cores and a lower shared clock slow it to 1.5× on 10. `get_fluxes` and the rebuild already slow 1.5× on 4 processes, so they are limited by shared cache and memory bandwidth, not by cores.

**What to do about it:**
- Cut the memory traffic of `get_fluxes` and the rebuild. That makes one solve faster and helps scaling.
- On this machine, 4 workers give most of the throughput: 2.5× at 62% efficiency. 10 workers give only 3×.
