# RCE with self-consistent virga clouds: limited Newton

Status: 2026-12-12, branch `nlp`. Follows `nlp_rcb_progress.md` (the cloudless solver) and `nlp_rcb_runtime.md`.

## Summary

The RCB-pressure solver (`picaso/rcb_nlp.py`, `solve_rce`) now runs with virga clouds recomputed at every temperature profile: `VirgaClouds` together with `CoupledFluxResidual`.

**The Jacobian includes the cloud.** The flux Jacobian contains the cloud's full response to T: condensation, Kzz and the eddysed solution (`picaso/virga_tangent.py`). It is computed in one fused kernel pass (§1).

**Line searches don't work here, so the solver uses limited Newton from circuit simulation (§2–3).** The cloud has jumps:
- a condensate appears or disappears where a condensation curve is crossed;
- `get_kzz` switches Kzz by large factors at its flux-ratio clamps.

Across these jumps, plain Newton enters 2- and 3-cycles, and globalizing on the true residual fails. Instead the solver limits the temperatures fed to the "device" (chemistry, opacity and cloud), level by level. It uses SPICE's corrected residual and Jacobian, and a limit per level that shrinks when that level's moves reverse direction. When the root sits exactly on a jump, the solver stops and reports both sides of it.

**Detached convective zones** use PICASO's own level-by-level zone search (`find_strat`), with every fixed-zone configuration solved by limited Newton: `solve_rce_zones` (§4).

**Benchmark (§5):** three cloudy Morley models, warm-started from Diamondback. Results:

| model | PICASO `climate()` | new (RCB pressure) | zones (PICASO search + limited Newton) |
|---|---|---|---|
| t1100g100f4 | 100 s, residual 0.27 | 61 s, 1e-9 | 41 s, 1e-9 |
| t1200g100f4 | 201 s, residual 0.15 | 58 s, 2e-10 | 30 s, 2e-10 |
| t1300g100f4 | 174 s, residual 0.09, a radiative layer 13% superadiabatic | 75 s, 1e-10 | 22 s, 8e-10 |

- The zone search is 2.4–8× faster than `climate()`.
- It converges the cloudy residual to 1e-9, where PICASO's answers are at 0.09–0.27.
- It finds detached convective zones in t1200 and t1300.

## 1. The cloud Jacobian in one kernel pass

Before this change, the cloud part of the Jacobian took 8 extra calls to the Toon kernels: 1.7 s of the 1.9 s Jacobian.

`flux_jacobian.thermal_flux_jacobian_cloud` does it in one pass.

**Layer derivatives are taken with respect to five primitives per layer:**
- dtau, w0, cosb;
- B at the top and B at the bottom of the layer.

**Contraction with the cloud tangent.** The cloud's response is dense: a layer's cloud depends on T everywhere below it, through the eddysed integration and Kzz. Its tangent is written per layer as E[q, i, j] = Σ_m basis[i, m, q, w] · coef[i, m, j], from `virga_tangent.eddysed_tangent` and `coefficients`. The primitive derivatives are contracted with E inside the tridiagonal and angle sweeps. That way the dense part is touched once per wavenumber and Gauss point.

**Mixing.** The clear-sky derivatives come from one `optical_derivatives` call and are mixed with the cloud as `compute_opacity` mixes them:
- dDTAU = dτ_c;
- dW0 = (w_c dτ + τ_c dw − W dτ)/DTAU;
- dCOSB = dg_c.

**Checks:**
- With coef = 0 it matches `_thermal_jacobian_full` to 3e-12 (Jmid) and ≤ 7e-9 (Jlev).
- With the cloud it matches the old 8-call Jacobian to 5e-12 (t1000) and 7e-11 (t1400).
- Against finite differences it agrees to 4e-7, once clipped w0 entries are masked out of the basis (a clipped w0 = 1 − 1e-6 in layer 63 of t1400 had given an FD error of 5e-4).

**Time:** 0.32 s for the kernel against 0.17 s for the cloudless one. A full Jacobian at a new point now takes 0.7–1.0 s, against 1.9 s before.

## 2. Why the cloud breaks globalized Newton

Two parts of the cloud model are discontinuous in T:
- **Condensation onset.** A condensate exists only where T crosses its condensation curve. Opacity goes from 0 to finite, with no smooth transition.
- **Kzz.** `get_kzz` clamps the convective flux ratio, which switches Kzz, and with it f_sed's mixing, by large factors.

Newton with the exact Jacobian is fine on each smooth piece. When the root is near a jump, the iterates cycle. For example, t1300g100f4 entered a 2-cycle at max|G| 1.48e-3 / 1.36e-3, and other runs had column optical depths of 6.6 → 10.5 → 7.1 → 10.5.

These were tried and dropped:

| scheme | outcome |
|---|---|
| line search on the true residual | the merit is discontinuous; steps across a jump get rejected, and the search stalls |
| cloud linearized about an anchor, with a fixed or adaptive trust radius | anchor lags the iterate (≈ 0.2 in ln T); the adaptive radius shrank to 1e-3 and stalled |
| anchor moved with each line-search trial | merit is discontinuous at α → 0, and the line search fails |
| a cap on the ln T step (0.05–0.1) | works on warm starts; stalls at max\|G\| 0.77 on t1400g3160f1's cold start |
| plain step limiting (clipping the update) | the Jacobian no longer describes the step taken; cycles |

## 3. Limited Newton (`RCBPressureSystem.solve_limited`)

This is the device-limiting scheme from circuit simulation: SPICE's `pnjlim`, following the EECS 219A demo `DCNRonVsrcRes2pDiodesWinitLimitingv2pnjlim.py`.

**Unknowns and device.** The unknowns are x = ln T. The "device" is the flux residual r, with chemistry, opacities and the cloud all evaluated at the temperatures it is given. The device input is v = h(x) = exp(x).

**Each iteration:**
1. Limit the device input relative to the previous one, level by level: v_k = limit(h(x_k), v_{k−1}). In ln T, a move d with |d| > δ becomes sign(d) δ (1 + ln(|d|/δ)).
2. Evaluate r and its full Jacobian J_v = ∂r/∂T at v_k. Here the cloud is exact at v_k, and so is the Jacobian (§1).
3. Use the corrected residual and Jacobian:

       r_corr = r(v_k) + J_v (h(x_k) − v_k),      ∂r_corr/∂x = J_v diag(exp(x_k)).

   The adiabat rows of G are evaluated at x_k itself.
4. Take the full Newton step, with no line search.

**Convergence.** The solve converges only when max|G| < tol and limiting is inactive (v = h(x)), where r_corr = r. All the nonlinearity sits in the device, so this is equivalent to Newton started from the limited point. It is not a damped step whose Jacobian no longer describes the step, which is what made plain step limiting fail.

**Per-level limits, against cycles.** Each level has its own limit δ_i, starting at T_LIMIT = 0.1:
- It shrinks by LIMIT_SHRINK = 0.5 when that level's move reverses direction from its previous move.
- It grows by LIMIT_GROW = 1.5, up to T_LIMIT, when it doesn't.

A level oscillating across a jump therefore has its device input pinned more and more tightly, while the rest of the profile keeps full Newton steps.

**Stopping on a discontinuity.** If max|G| < tol while limiting is still active, and every limited level has δ < LIMIT_FLOOR = 1e-6, the root lies on a jump of r. There, G evaluated at the limited input v is zero, but r(h(x)) is not. The solver then:
- stops and returns x = ln v;
- records `info['discontinuity']` with the exact max|G| on both sides, v and h(x), and how far apart they are in ln T.

`solve_rce` returns these as `discontinuities`. In the RCB search, the stop means the RCB is not at that level, and the search moves on.

On t1300g100f4 this happened at level 55: max|G| was 7.2e-4 at v and 1.3e-3 at h(x), 2.4e-4 apart in ln T, and the search moved on and placed the RCB at layer 54. Before per-level limiting, the same level ran 80 iterations in a 2-cycle.

**Cost:**
- On t1400g3160f1, before per-level limits: 31.6 s, with 45 Jacobians and 41 exact cloud evaluations, against 179 under the line-search scheme.
- With per-level limits, t1100g100f4 went from 90 s to 49 s and t1200g100f4 from 54 s to 46 s, with the same answers.

## 4. Detached convective zones: PICASO's zone search with limited Newton

The continuous RCB pressure has one convective zone below one boundary, so it can't represent a convective zone detached from the deep one (see `nlp_rcb_progress.md`). `solve_rce_zones` goes back to PICASO's level-by-level search, `climate.find_strat`, and keeps cloud-opacity limiting inside every solve.

**Zone layout.** Zones are fixed with `RCBPressureSystem.set_zones(nstr)`, in PICASO's `nstr` layout:
- one zone: layers nstr[1] .. nstr[2] convective;
- two zones: layers nstr[1] .. nstr[3]−1 and nstr[4] .. nstr[5]. `t_start` makes level nstr[3]+1 radiative.

Each layer's radiative fraction is then 0 or 1, and G is otherwise unchanged. The cloud's Kzz receives the same `nstr`.

**Search sequence (as `find_strat` does it):**
1. Grow the zone upward while the layer above it has ∇ ≥ 0.98 ∇_ad. If ∇ > 1.8 ∇_ad, grow two layers at once.
2. Look upward from the zone for the first radiative layer at least 2% superadiabatic, below layer 9. If one exists, open an upper zone there.
3. Then, until nothing changes:
   - grow the upper zone up or down, toward whichever side is more superadiabatic, while either side has ∇ ≥ 0.98 ∇_ad;
   - grow the lower zone upward while the layer above it does;
   - merge the zones when they meet.
4. Solve the final configuration to G_tol. Intermediate configurations are solved only to 1e-4.

**Differences from PICASO:**
- Every configuration is solved by limited Newton with chemistry and clouds at T. PICASO uses `t_start` plus `profile`'s outer cloud loop.
- ∇_ad is re-evaluated at the current T. `find_strat` evaluates `grad_x` once, at entry.

**The upper zone covers the layer that triggered it, as EGP does.** `find_strat` opens the new zone empty (`nstr[3] = i_max`); a comment there notes that EGP uses `i_max + 1`.

On t1300g100f4, the empty zone made the solve go wrong:
- No layer was convective, but `get_kzz` saw two zones and changed Kzz, and with it the cloud.
- That removed layer 56's superadiabaticity, so the zone never grew.
- The search ended with a radiative layer 8% superadiabatic.

With the zone covering layer `i_max` (or the deep zone growing to it when it is adjacent), t1300 ends with every radiative layer stable.

## 5. Benchmark

**Models:** t1100g100f4, t1200g100f4 and t1300g100f4.
- Self-consistent virga clouds, with chemistry recomputed at every T.
- Warm start from the Diamondback T profile, as PICASO's tutorials do.
- Script: `scripts/free_rcb/benchmark_cloudy.py`.

**Settings:**
- Single-threaded (`NUMBA_NUM_THREADS=1`), with three models running at once in each batch.
- Wall times exclude numba compilation, measured with numba's compile events. PICASO's `get_fluxes` is compiled with `cache=False`, which costs about 80 s per fresh process.

**Solvers:**
- PICASO `climate()`.
- The RCB-pressure solver (`solve_rce`, "new"), starting its RCB search at Diamondback's RCB layer. For t1300 it starts at level 40, because levels 56–61 are unstable.
- PICASO's zone search with limited Newton (`solve_rce_zones`, "zones").

**How the residual is measured.** "Residual" is our flux residual max|r| over each solution's own radiative levels, with the cloud recomputed at that solution's T. PICASO stops at its 5e-3 tolerance under its own cloud loop. At the end of that loop, its cloud is from the previous profile.

| model | solver | wall (s) | raw (s) | convective layers | max\|r\| radiative | max (∇−∇_ad)/∇_ad radiative | notes |
|---|---|---|---|---|---|---|---|
| t1100g100f4 | PICASO | 100.5 | 179.2 | 60–89 | 2.7e-1 | −0.102 | 16 outer iterates |
| | new | 60.5 | 60.5 | 57–89 | 1.4e-9 | −0.052 | |
| | zones | 41.3 | 41.3 | 57–89 | 1.2e-9 | −0.052 | 7 configurations; the upper zone opened at 59 merged into the deep zone |
| t1200g100f4 | PICASO | 200.9 | 279.8 | 56–89 | 1.5e-1 | −0.208 | 35 outer iterates |
| | new | 57.8 | 57.8 | 55–89 | 1.8e-10 | −0.025 | |
| | zones | 30.4 | 30.4 | 55–58, 60–89 | 2.4e-10 | −0.022 | 6 configurations |
| t1300g100f4 | PICASO | 174.4 | 253.4 | 55–89 | 8.7e-2 | **+0.130** | 30 outer iterates |
| | new | 74.8 | 74.8 | 54–89 | 1.2e-10 | −0.039 | RCB search from level 40; a discontinuity stop at level 55 |
| | zones | 21.6 | 21.6 | 55–56, 61–89 | 8.2e-10 | −0.037 | 4 configurations |

"raw" includes numba compilation.

**Reading the table:**

- **Residuals.** PICASO's answers aren't flux-balanced under the cloud recomputed at their own T, by 9–27%. Part of this is its stopping tolerance. Most of it is that its last cloud is from the previous profile: with Kzz and condensation that sensitive, one cloud lag moves r by about 0.1.
- **Kzz sensitivity.** Evaluating a two-zone solution with a one-zone Kzz moves its r from 1e-10 to 0.13–0.19. So the residual check has to recompute the cloud with each solution's own `nstr`.
- **t1300 stability.** PICASO's t1300 answer leaves a radiative layer 13% superadiabatic.
- **Non-unique zone structures.** The two new-solver modes disagree on t1200 and t1300, and both give stable radiative zones:
  - The RCB-pressure solver puts all of layers 55–89 (t1200) or 54–89 (t1300) on the adiabat.
  - The zone search leaves a thin radiative layer (t1200: layer 59) or slab (t1300: layers 57–60) between two zones.
  - The cloudy problem allows more than one self-consistent zone structure near the cloud base, and which one a solver finds depends on its search. The RCB-pressure solver additionally requires a nonnegative convective flux below the boundary; the zone search, like `find_strat`, does not check that.
- **Timing.** The zone search is faster than the RCB search here because it starts at Diamondback's boundary and only grows locally. Each configuration's solve is a warm start from the previous one: 16–32 Newton iterations in total.

Animations, shown at 5× real time:
- `figures/cloudy/benchmark/cloudy_benchmark.mp4`: PICASO against "new".
- `figures/cloudy/benchmark/cloudy_zones_benchmark.mp4`: PICASO against "zones".

Each also has a `*_final.png`. The top row shows the T–P profile as each solver goes. The bottom row shows max|T − T_final|/T_final against wall time, each solver measured against its own answer.

## 6. Files

- `picaso/flux_jacobian.py`: `thermal_flux_jacobian_cloud` (§1).
- `picaso/virga_tangent.py`: the cloud tangent (condensation, Kzz, eddysed).
- `picaso/rcb_nlp.py`:
  - `VirgaClouds` and `CoupledFluxResidual`;
  - `solve_limited` (§3);
  - `set_zones`, `solve_zones` and `solve_rce_zones` (§4).
- `scripts/free_rcb/benchmark_cloudy.py`: the benchmark and animations.
- `scripts/free_rcb/cloudy_diamondback.py` and `compare_picaso_cloudy.py`: model setup and comparisons.
- `scripts/free_rcb/fast_virga.py`: a runtime patch that speeds up virga, applied without modifying the checkout.
