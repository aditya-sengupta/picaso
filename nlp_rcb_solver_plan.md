# Plan: full-space NLP solver for radiative-convective equilibrium

Terminology follows PICASO 3.0 (Mukherjee et al. 2023) and PICASO 4.0 (Mang et al. 2026). The problem statement is in `nlp_rcb_formulation.md` and results are in `nlp_rcb_progress.md`.

## Goal

PICASO reaches radiative-convective equilibrium (RCE) in two parts:
- A Newton-Raphson iterative scheme on the radiative layers (`t_start`), run until every radiative layer is within a tolerance of maximum allowed radiative flux difference from σTeff⁴.
- A separate search for the radiative-convective boundary (RCB). Starting from a deep initial guess (`nstr_upper`), the convective zone grows upward one layer at a time wherever the profile is unstable against convection (`find_strat`). Convective zones can form or grow, but not shrink.

`~/writing/mixing_length_and_rcb.tex` proposes solving for the T(P) profile and the RCB at once, as one nonlinear program. Each layer gets a continuous convective indicator, and the objective pushes the RCB as deep as possible. This worked with IPOPT on a toy problem (`scripts/free_rcb/ipopt_test.py`). The plan is to use PICASO's real two-stream net radiative fluxes and adiabatic lapse rate grid instead.

## Approach

Work in a new module, `picaso/rcb_nlp.py`, without changing `t_start`, `profile` or `find_strat`.

1. **Flux imbalance.** Use `t_start`'s per-layer net radiative flux minus σTeff⁴, with chemistry and correlated-k opacities held fixed, as `t_start` does. Its Jacobian is `t_start`'s A_ij.
2. **Adiabatic lapse rate** from the same precomputed H/He grid.
3. **The NLP:** originally per-layer convective indicators (`RCNLP`, now removed); now the continuous RCB pressure formulation (`RCBPressureSystem`), solved in reduced space.
4. **Outer loop:** update chemistry and opacities at the new T(P) and re-solve, as `profile` does between `t_start` calls.
5. **Entry point** `inputs.climate_nlp()`, returning the same outputs as `climate()`. This needs a shared `_climate_setup` helper split out of `climate()`.

## Status

| step | status |
|---|---|
| Flux imbalance (`FluxResidual`) | Done. It matches PICASO's convergence check on converged models. |
| Adiabatic lapse rate | Done. Plan changed: the first smooth spline didn't match PICASO, so the default is now `AdiabatBilinear`, an exact copy of `did_grad_cp`, evaluated where PICASO evaluates it. |
| Indicator NLP (`RCNLP`) and optimality checks | Done, then removed: it can't select the RCB (see progress §2). |
| Continuous RCB pressure (`RCBPressureSystem`) | Works: in reduced space it finds PICASO's RCB exactly in both models. Full-space IPOPT is unreliable (3/6 starts). |
| Squared-flux penalty, fixed-RCB Newton root | Done. Locally optimal points aren't unique (see progress). |
| Chemistry/opacity updates | Done, in a single reduced-space solve (`solve_rce`): exact Jacobian including d(opacity)/dT (validated against finite differences), Broyden updates, chemistry refreshed by a trust-region/Eisenstat–Walker heuristic. 9–13× faster than `climate()`; same RCB at 1000 K and 2000 K, one layer shallower at 1500 K; wrong where PICASO has a detached zone. |
| `_climate_setup` / `climate_nlp` | Not started |
| Cold start from an isothermal guess | Not started |
| Faster Jacobian (exact, using linearity in the Planck function) | Done, opt-in, also in `t_start` (`climate.JACOBIAN_METHOD`): the Jacobian is about 20× faster and exact, and full `climate()` runs are 2–2.7× faster. |
| Detached convective zones | Not started; the main gap (700 K and 400 K benchmarks) |
| Irradiated planets, clouds | Not started |

## Environment

Conda env `picaso_nlp`: a clone of `picaso4` plus conda-forge `cyipopt`/`ipopt`. `picaso4` is left unchanged.
