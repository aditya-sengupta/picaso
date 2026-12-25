# Radiative-convective equilibrium with a continuous RCB pressure

This is the problem solved by `RCBPressureSystem` and `RCBPressureNLP` in `picaso/rcb_nlp.py`, tested by `scripts/free_rcb/rcb_pressure.py`. Terminology follows PICASO 3.0 (Mukherjee et al. 2023) and PICASO 4.0 (Mang et al. 2026). Results are in `nlp_rcb_progress.md` §2a.

## Setup

- **Grid.** Levels k = 0..N−1 (N = 91, from top to bottom) at fixed pressures Pₖ. Layer i lies between levels i and i+1, with Δln Pᵢ = ln Pᵢ₊₁ − ln Pᵢ.
- **Unknowns.**
  - yₖ = ln Tₖ, the T(P) profile at the levels.
  - s = ln P_b, the log-pressure of the radiative-convective boundary (RCB). It is a continuous variable, not a layer index.
- **Lapse rate:** ∇ᵢ = dlnT/dlnP = (yᵢ₊₁ − yᵢ) / Δln Pᵢ.
- **Local adiabatic lapse rate:** ∇ad,ᵢ is interpolated from the precomputed H/He grid exactly as `did_grad_cp` does (`AdiabatBilinear`). It is evaluated at the upper level, (Tᵢ, √(PᵢPᵢ₊₁)), which is how PICASO forces convective layers to follow the local adiabat.
- **Flux imbalance:** rₖ = (net radiative flux − σTeff⁴) / σTeff⁴.
  - r₀ is at the top level, and rᵢ₊₁ at the midpoint of layer i, in `t_start`'s layout.
  - In `rcb_pressure.py`'s tests, chemistry and correlated-k opacities are held fixed at the initial guess, as within `t_start`. `solve_rce` recomputes them at every T (see "Solving").
- **Radiative fraction of each layer:** fᵢ(s) = clip((s − ln Pᵢ) / Δln Pᵢ, 0, 1), the fraction of layer i (in ln P) that lies above the RCB.
  - fᵢ = 1 for layers fully above the RCB and 0 fully below.
  - It is linear in s inside the one layer that holds the RCB.

## Equations

For each s there are N equations in the N unknowns y:

| row | equation | meaning |
|---|---|---|
| 0 | G₀ = r₀ = 0 | the top level is in radiative equilibrium |
| i + 1 (layer i) | Gᵢ₊₁ = fᵢ(s) rᵢ₊₁ + (1 − fᵢ(s)) κ (∇ᵢ − ∇ad,ᵢ) = 0 | radiative layers balance flux; convective layers follow the local adiabat |

κ is a scale factor. The code has dropped it, which is κ = 1. G(y; s) is continuous in s and piecewise smooth, with kinks at grid levels where fᵢ starts or stops changing.

**Relation to PICASO.** At s = ln P[n₁] every layer is fully radiative or fully convective. G = 0 is then exactly the square system `t_start` solves with nstr[1] = n₁:
- flux balance in rows 0..n₁;
- convective layers rebuilt below n₁ as Tⱼ₊₁ = Tⱼ (Pⱼ₊₁/Pⱼ)^∇ad.

The difference is that here it is driven to an exact root. `t_start` stops at |r| ≤ 5e-3, or earlier if the temperature step falls below 0.5%. Between grid levels, the layer holding the RCB blends the two equations, so the solution T(s) moves continuously from one fixed-RCB root to the next.

## Stability and the choice of RCB

Every layer that is at least partly radiative must be stable against convection:

  hᵢ = fᵢ(s) (∇ᵢ − ∇ad,ᵢ) ≤ 0.

Fully convective layers satisfy this trivially, because ∇ᵢ = ∇ad,ᵢ there. In the layer j that holds the RCB (0 < fⱼ < 1), row j + 1 gives

  ∇ⱼ − ∇ad,ⱼ = −fⱼ rⱼ₊₁ / ((1 − fⱼ) κ),

so the RCB layer is stable exactly when rⱼ₊₁ ≥ 0. That is, radiation there can carry at least σTeff⁴, and no negative convective flux is needed. The condition does not depend on κ.

The RCB is the deepest stable one:

  maximize s   subject to   G(y; s) = 0,   hᵢ(y; s) ≤ 0 for all layers i.

The two sides of the RCB are ruled out differently:
- **Too deep:** flux balance and stability can't both hold. Either a fully radiative layer becomes superadiabatic, or the RCB layer has r < 0.
- **Too shallow:** a larger s, i.e. a better objective, is reachable along a connected path of feasible solutions T(s).

There are no convective indicators, no flux tolerance band, and nothing mixed-integer.

## Derivatives

Everything is exact.
- **dG/dy:**
  - Row 0 is the flux Jacobian ∂r₀/∂y.
  - Row i + 1 is fᵢ ∂rᵢ₊₁/∂y + (1 − fᵢ) κ (∂∇ᵢ/∂y − ∂∇ad,ᵢ/∂y).
  - The lapse-rate term is bidiagonal, ±1/Δln Pᵢ on yᵢ₊₁ and yᵢ. The adiabat term acts on yᵢ only, through the bilinear table's cell derivative.
- **dG/ds:** in the RCB layer only, it is (1/Δln Pⱼ)(rⱼ₊₁ − κ(∇ⱼ − ∇ad,ⱼ)). It is zero elsewhere.
- **dh/dy and dh/ds** follow the same pattern.
- **∂r/∂y = (∂r/∂T) T:**
  - ∂r/∂T comes from `picaso/flux_jacobian.py`. With opacities fixed, the thermal net flux is linear in the Planck source, so all columns come from one pass through the two-stream solve. That takes about 0.2 s on 1 thread, against 3.4 s for finite differences.
  - The visible (reflected) flux is held fixed.

## Solving

**Reduced space (recommended; `solve_rcb_pressure`, `solve_rce`).** Treat s as the only search variable.
1. For each s, solve G(y; s) = 0 by Newton's method from the previous solution (`RCBPressureSystem.solve`), with a 0.3 cap on |Δy| per step and a backtracking line search.
2. To step in s, predict with the path tangent, dy/ds = −(∂G/∂y)⁻¹ ∂G/∂s (`RCBPressureSystem.tangent`), then correct with Newton.
3. Search for the largest stable s along the path by bracketing the RCB level:
   - start shallow (level 40), where the radiative zone is small and the starting solve is feasible; from an unstable start, move up until the radiative layers are stable;
   - a level m is good if the path can be followed to it from the deepest good level, its radiative layers are stable, and rₘ₊₁ ≥ 0 (the RCB can enter layer m);
   - bisect on m between the start and the bottom; with good level lo and bad level lo + 1, stop at s = ln P[lo + 1] if that level is stable, otherwise bisect in s inside layer lo, where a fully radiative layer turns superadiabatic.

   Trial levels are solved loosely (|G| < 1e-4). A level is tightened when its deciding quantity is close to zero, and the answer is always solved to the final tolerance. Temperatures are clipped to `T_MAX` = 5199.9 K (PICASO's own limit is 10,000 K). Starting deep (all radiative above the bottom) is avoided: that root can reach 6,600–11,000 K.

**Chemistry and opacities.** `solve_rce` uses `CoupledFluxResidual`, which recomputes chemistry and opacities at every T the solver evaluates. So r, G and the stability tests are self-consistent at every iterate; there is no outer loop.
- The flux Jacobian includes d(opacity)/dT exactly. It combines forward-mode derivatives of the thermal solver with respect to each layer's dtau, w0 and cosb (`thermal_flux_jacobian_full`) with their T-derivatives from the chemistry and opacity tables (`CoupledFluxResidual.optical_derivatives`). It is computed at the start of each Newton solve and then Broyden-updated; whenever the line search fails with an updated Jacobian, the exact one is recomputed.
- A lazy variant that refreshed chemistry only when a heuristic asked was removed: with cached continuum tables a rebuild costs ~20 ms, refreshing at every T was faster, and the lazy variant could stall from an isothermal start.

The optimum generally sits exactly on a grid level, because r just below the RCB changes sign between consecutive layers. The answer is then the same as PICASO's discrete RCB, at no extra cost.

**Full space** (`RCBPressureNLP`). This is IPOPT over x = [y, s]: maximize s subject to G = 0 (N equalities) and h ≤ 0 (N − 1 inequalities), with a limited-memory Hessian.
- It reaches the same RCB when it converges.
- In tests it reported local infeasibility from half of the starting points. Probable causes:
  - the h constraints are identically zero in fully convective layers;
  - the feasible set ends at a kink exactly at the optimum.
- It is kept for comparison, not as the main solver.

## Extensions and gaps

- **Detached convective zones.** Covered since by `solve_rcb_two_zones`, with three boundary pressures (`nlp_rcb_clouds.md` §7). At most two convective zones.
- **PICASO's convection threshold.** PICASO starts convection when ∇ ≥ 0.98 ∇ad (M23). The stability test here uses ∇ ≤ ∇ad. To match PICASO, use hᵢ = fᵢ(∇ᵢ − 0.98 ∇ad,ᵢ), keeping ∇ad in G.
- **Clouds and irradiated planets.** Covered since (`nlp_rcb_clouds.md`, `nlp_rcb_speed_irradiation.md`), including the starlight's T-derivative.
- **Not covered:** hard surfaces, and patchy clouds with the full Jacobian.
