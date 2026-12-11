# The NLP for radiative-convective equilibrium

This is what `picaso/rcb_nlp.py::RCNLP` solves. Terminology follows PICASO 3.0 (Mukherjee et al. 2023) and PICASO 4.0 (Mang et al. 2026). Results are in `nlp_rcb_progress.md`.

## Setup

- **Grid.** Levels k = 0..N−1 (N = 91, from top to bottom) at fixed pressures Pₖ. Layer i lies between levels i and i+1.
- **Variables.**
  - yₖ = ln Tₖ, the T(P) profile at the levels.
  - cᵢ ∈ [0, 1], a *convective indicator* for each layer: 0 means radiative, 1 means convective. The RCB is the first layer with cᵢ > 0.5.
- **Lapse rate:** ∇ᵢ = dlnT/dlnP = (yᵢ₊₁ − yᵢ) / (ln Pᵢ₊₁ − ln Pᵢ).
- **Local adiabatic lapse rate:** ∇ad,ᵢ is interpolated from the precomputed H/He grid.
  - Default: `AdiabatBilinear` evaluated at the upper level (Tᵢ, √(PᵢPᵢ₊₁)). This is how PICASO forces convective layers to follow the adiabat.
  - Alternative: `AdiabatSpline` at the layer mean (smooth, but it doesn't match PICASO exactly).
- **Flux imbalance:** rₖ = (net radiative flux − σTeff⁴) / σTeff⁴.
  - rₖ is evaluated at the top level and at each layer midpoint, in `t_start`'s layout. Row k belongs to layer ℓ(k), with ℓ(0) = 0 and ℓ(k) = k − 1.
  - Chemistry and correlated-k opacities are held fixed at the initial guess, as within `t_start`.
- **Layer weights:** wᵢ = Δln Pᵢ / Σ Δln P.

## Problem

minimize   Σᵢ wᵢ cᵢ²   (+ λ Σₖ (1 − c_ℓ(k))² rₖ²   if `FluxPenaltyObjective(λ)`)

subject to

| constraint | meaning | default |
|---|---|---|
| ∇ᵢ − ∇ad,ᵢ ≤ s | no layer unstable against convection (superadiabatic) | s = 0 with the bilinear adiabat |
| cᵢ₊₁ ≥ cᵢ | convective below, radiative above (no detached convective zone) | on |
| \|(1 − c_ℓ(k)) rₖ\| ≤ ε_F | radiative layers within PICASO's tolerance of flux difference from σTeff⁴ | ε_F = 5e-3 |
| cᵢ (∇ad,ᵢ − ∇ᵢ) ≤ ε_A | convective layers follow the local adiabatic lapse rate | ε_A = 1e-3 |
| c₀ = 0, c_N−2 = 1 | radiative top layer, convective bottom layer | on |
| T_min ≤ Tₖ ≤ 10⁴ K, 0 ≤ cᵢ ≤ 1 | bounds | |

Options:
- `binary_tol=ε`: cᵢ(1 − cᵢ) ≤ ε.
- `slack_scales_with_c`: the stability bound becomes ∇ − ∇ad ≤ s·cᵢ.
- `smoothness`: a bound on Δ²ln T.
- `allow_detached`: drops the ordering constraint.

The first objective term pushes the RCB as deep as possible, mirroring PICASO's recommendation to "start with a deeper guess for the radiative-convective boundary." The penalty term asks for an exact root of the flux imbalance rather than any point inside the tolerance.

## Solver

- IPOPT through cyipopt, with a limited-memory Hessian.
- All constraint derivatives are analytic except ∂r/∂y. That is PICASO's Jacobian A_ij, computed by default by perturbing each level's temperature and recomputing the net radiative fluxes (N flux calls, about 3.5 s). With `jacobian_method = 'analytic'` it is exact and takes about 0.2 s (`picaso/flux_jacobian.py`).

## Reference solution: fixed-RCB root

`newton_radiative_root(fr, adiabat, T0, n₁)` is PICASO's iterative scheme with the RCB held at layer n₁:
- Newton-Raphson on r₀..r_n₁ = 0 for T₀..T_n₁.
- Levels below n₁ are forced to follow the local adiabatic lapse rate, Tⱼ₊₁ = Tⱼ(Pⱼ₊₁/Pⱼ)^∇ad (`convective_from_top`).

It is iterated to |r| ~ 1e-11 instead of stopping at 5e-3. The roots at PICASO's RCB, and at RCBs shifted from it, are the reference points for the optimality checks.
