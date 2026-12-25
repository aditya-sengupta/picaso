# RCE with self-consistent virga clouds: limited Newton

Status: 2026-12-13, branch `nlp`. Follows `nlp_rcb_progress.md` (the cloudless solver) and `nlp_rcb_runtime.md`.

## Summary

The RCB-pressure solver (`picaso/rcb_nlp.py`, `solve_rce`) now runs with virga clouds recomputed at every temperature profile: `VirgaClouds` together with `CoupledFluxResidual`.

**The Jacobian includes the cloud.** The flux Jacobian contains the cloud's full response to T: condensation, Kzz and the eddysed solution (`picaso/virga_tangent.py`). It is computed in one fused kernel pass (§1).

**Line searches don't work here, so the solver uses limited Newton from circuit simulation (§2–3).** The cloud has jumps:
- a condensate appears or disappears where a condensation curve is crossed;
- `get_kzz` switches Kzz by large factors at its flux-ratio clamps.

Across these jumps, plain Newton enters 2- and 3-cycles, and globalizing on the true residual fails. Instead the solver limits the temperatures fed to the "device" (chemistry, opacity and cloud), level by level. It uses SPICE's corrected residual and Jacobian, and a limit per level that shrinks when that level's moves reverse direction. When the root sits exactly on a jump, the solver stops and reports both sides of it.

**Detached convective zones** use PICASO's own level-by-level zone search (`find_strat`), with every fixed-zone configuration solved by limited Newton: `solve_rce_zones` (§4).

**Two convective zones from the bracketing solver** (`solve_rce(two_zones=True)`, §7) is now the main mode. It aims for a consistent answer (every radiative layer stable, every convective layer with r ≤ 0) but does not guarantee one. If the radiative window it opens is unstable or closes, `solve_rcb_two_zones` returns step 1's single zone even when that has convective layers with r > 0; `solve_rce` still reports `converged`, which refers only to max|G|. Check `max_r_conv` and `max_dnabla_rad`.

**Starts and stops.** Cloudy runs start from our own cloudless solution, not from Diamondback. Limited Newton stops early on real cloud-base cycles, on solves pinned at the T cap, and on solves that stall (§3).

**PICASO across (Teff, g)** (§8): on t900g31f2, t1500g3160f1 and t2000g316f4, the new solver is 1.3–2× faster.
- Its answers are flux-balanced to 1e-9.
- PICASO's are off by 0.09–1.6, with 3–10 convective layers that would need negative convective flux, and t1500 doesn't converge.

**Sweep** (§9): the new solver over Teff 900–2400 K × g 31–3160 m/s² at fsed 2. 55 of 80 models finished. The 25 failures were all in step 1 of the bracket and are fixed, but the sweep hasn't been rerun yet. 13 two-zone answers keep one or two convective layers at r of +0.4% to +4% at the edge of a thin upper zone.

**Morley et al. (2024) Fig. 3** (§10): the 8 cloudy models at log g = 4.5, against Diamondback and against base PICASO with identical physics. Against PICASO, the two solvers agree within about 40 K above 1 bar except at fsed = 4. There, PICASO's own answers are 1.6–18% out of flux balance in radiative layers, and its 2400 K run doesn't converge.

**Speed** (§11): Jacobian reuse, looser trial solves and a faster cloud tangent make the two-zone solve 1.4–2× faster, with identical answers.

**Earlier benchmark (§5):** three cloudy Morley models, warm-started from Diamondback. Results:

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

**Stopping early.** Three cases waste iterations, and each now stops at once:
- **A real cycle across a cloud jump.** Example: the Mg₂SiO₄ base at t1100, where virga's adaptive sublayer count flips inside the base layer. Under per-level limits alone it took ~20 halvings of the limit (23–31 iterations) to reach the discontinuity stop.
  - A level is now frozen when all of these hold: its last three input moves reverse twice; the input comes back where it was (|b + c| ≤ 0.2 |c|); the amplitude is steady and below 0.01 in ln T; and max|G| repeats to 10% (below 3e-2).
  - A frozen level's input is held exactly for the rest of the solve, and the discontinuity stop accepts frozen levels.
    In a first version a frozen input still crept by 0.5 LIMIT_FLOOR per iteration. That floored the corrected residual near 1.3e-7, above the 1e-8 refinement tolerance, and t900g100f2 crashed in path following.
  - The t1100 cycle now stops on the discontinuity in 6 iterations instead of 31.
  - Two details matter:
    - **A freeze must hold.** In the first version, pnjlim's growth thawed it the next iteration, and a solve ran 19 iterations.
    - **The cycle test needs the "input returns" and "max|G| repeats" conditions.** Without them, a converging solve whose max|G| went 3.8e-2 → 7.1e-2 → 1.95e-2 was frozen 0.003 in ln T away from its real root.
- **An infeasible trial pinned at the T cap.** Example: a two-zone `s3` trial at 8.5 bar, where the Newton step is clipped at 5200 K and max|G| sits at 0.131. It used to run all 80 iterations. It now stops once the step has been clipped and max|G| flat for 2 iterations.
- **A solve that stalls.** It stops when max|G| has been flat (to 0.1%) for 4 iterations, or hasn't halved in 12. A cold start's max|G| first rises and can take ~8 iterations to come back below its starting value, so 6 was too few.

On the three t1x00g100f4 models (two-zone search, from the cloudless start), early stopping cut the limited-Newton iterations:

| model | before | after |
|---|---|---|
| t1100 | 145 | 77 |
| t1300 | 490 | 179 |

These are from the first version of the early stop. The fixes above then took t1200's first solve from 19 iterations back to 7.

**Tried and dropped: fetlim.** SPICE's MOSFET limiter keys the step to the distance from a threshold voltage. Here the thresholds were each condensate's condensation curve.
- It didn't help: 88/85/194 iterations, against 77/87/179 for pnjlim with early stop.
- The worst cycles aren't at a crossing of T_cond(P) at a level. The t1100 one is the sublayer count flipping while the level sits 1 K warm of the curve.
- Far from every curve, fetlim leaves steps nearly free. It still needed pnjlim's fixed 0.1 cap to avoid reaching the 5200 K cap on cold starts.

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

## 6. Why our copy of PICASO's zone search fails where PICASO's `climate()` succeeds

A consistent RCE answer must satisfy two conditions:
- every radiative layer has ∇ ≤ ∇ad;
- every convective layer has r ≤ 0, i.e. non-negative convective flux. A convective layer with r > 0 is one where radiation alone carries more than the total flux at the adiabatic gradient.

The benchmark in §5 checked only the first condition. Checking both explains every discrepancy we saw. There are three separate causes.

**1. `find_strat`'s 2% tolerances.** The toy below shows this, and it applies to PICASO as well:
- A layer joins a zone at ∇ ≥ 0.98 ∇ad (SUBAD).
- A new zone opens only above 1.02 ∇ad (SUPER).
- So marginal layers end up convective with r slightly above 0.

On the grey toy, the zone search matches an exhaustive search in 21 of 42 cases with PICASO's tolerances, and in **42 of 42 with SUBAD = 1, SUPER = 0**.

PICASO's own cloudy answers have the same defect: convective layers with r up to +0.21 (8 layers in t1300, warm start). The single-zone RCB-pressure answers are worse, with 7–11 such layers up to +0.32. Those are the windows the two-zone method opens.

**2. The search only grows zones upward.** `find_strat` can grow the deep zone upward, but never move it down. From a start whose RCB is too shallow, it can't recover.

Test: a toy with a cloud deck that follows T (§7). Starting from the cloud-free answer, whose RCB is too shallow once the cloud warms the deep atmosphere, the zone search ends with r up to +4.5:

| zone search | consistent |
|---|---|
| PICASO tolerances, cloudless start | 6 / 48 |
| strict tolerances, cloudless start | 10 / 48 |
| strict tolerances, deep start | 47 / 48 |

PICASO's `climate()` uses the same one-way search, so it has the same start dependence.

**3. PICASO decides on loosely converged, cloud-inconsistent profiles.** I recorded PICASO's trajectory on t1100g100f4 from the cloudless start (nstr at each `profile()` call):
1. It grew the deep zone from 70 to 69.
2. It opened an empty upper zone at 61.
3. It grew that zone **down**, one layer at a time from 61 to 68, until it met the deep zone and merged: one zone from layer 60.

Our copy stalled with a one-layer zone at 62 and radiative layers up to 71% superadiabatic. At PICASO's configuration `[0, 61, 61, 61, 69, 89]`:
- **PICASO's profile:** radiative residual 0.38 with the cloud recomputed. Layers 62–68 are at 0.84–0.94 ∇ad, so `find_strat` kept growing the zone.
- **Converged profile, same zones:** differs by up to 7% in T. Layers 60–66 are at 0.51–0.75 ∇ad, so the same rules never grow the zone.

So PICASO's success there comes from deciding on profiles that are 7% off and not flux-balanced under their own cloud, not from the search itself.

Ruled out: `find_strat`'s stale `grad_x` and its empty zone opening. With both emulated (`solve_zones(stale_adiabat=True, open_empty=True)`), our copy still stalls the same way.

## 7. Two convective zones from the bracketing solver (`solve_rcb_two_zones`)

**Formulation: three continuous boundaries.** The radiative fraction becomes f = rf(s1) + rf(s3) − rf(s2), with s1 ≤ s2 ≤ s3:
- radiative above s1;
- convective from s1 to s2;
- radiative from s2 to s3 (the window);
- convective below s3.

When s2 = s3 this is exactly the single-zone G. dG/ds agrees with finite differences for all three boundaries. `set_window` chooses which boundary the solver's s stands for, so the existing tangent, Newton and limited-Newton machinery continues along any of them.

**Algorithm:**
1. Run `solve_rcb_pressure` as before. This gives s1, with everything below convective.
2. If no convective layer below s1 has r > 0, the answer is one zone.
3. Otherwise make the layer with the largest r radiative (a one-layer window), and require it to be stable.
4. Bisect the window's bottom s3 (deeper) and its top s2 (shallower) in turn until neither changes layer. Each uses the RCB bracket's rule: good means stable, and the next layer has r ≥ 0; then the existing within-layer refinement.

   The two edges are coupled: moving s2 up warms the bottom of the window. So each edge answers only for the radiative layers on its own side of the window's middle (s2: below s1). Each can also move back if its own layers go unstable.
5. Once, with the window in place, move s1 deeper as far as it stays good. Opening the window can let the upper zone's top layers carry the flux radiatively.
6. If the window closes, return step 1's answer. If s2 reaches s1, the answer is one zone at s3.

**The deep check (`_deep_one_zone`, between steps 2 and 3).** Step 1's bisection assumes "good" changes once with depth. A cloud breaks that: a level can be good above the cloud, unstable inside it, and good again below it. So step 1 can settle above the cloud even when a deeper single RCB is consistent, and the sweep then reported two zones everywhere.
- If step 1 leaves a convective layer with r > 0, the check walks down in steps of 8 levels, then bisects for the shallowest level below which no convective layer has r > 0. It reaches each level by continuation from the nearest level already solved. The tangent predictor is capped at 0.2 in ln T per step.
- If the radiative zone above that level is stable, the RCB bracket is re-run from there. If the re-run answer is consistent, it is the answer: one zone, below the cloud.
- Example: t2400g316f4. Step 1 put the RCB at 0.032 bar with convective r up to +0.034. The deep check found a consistent single RCB at 0.17 bar. On t1000g316f2 it found level 77 but rejected it, because a radiative layer there was 7.5% superadiabatic, so the two-zone answer stood.

**Making step 1 robust.** The 80-model sweep (§9) lost 25 models, all in step 1, which starts at level 40 (about 0.04 bar):
- **17: Newton failed at the starting level.** For hot or high-gravity models, an adiabat from 0.04 bar down overshoots. Now, if the starting solve fails, the start moves 4 levels deeper (`START_STEP`) until one converges. The existing "unstable: move up" step still lets the RCB rise afterwards.
- **5: a ZeroDivisionError in `get_kzz`**, at an absurd trial T. An arithmetic error inside a trial solve now counts as a failed solve.
- **3: path following failed in the in-layer bisection** at |G| of 1e-6 to 1e-7. A cloud discontinuity sat between two trial pressures, and the trial couldn't reach G_tol. A trial that fails there now counts as unstable, so the bracket shrinks from that side. The returned point is still solved to G_tol.

Rerun with these fixes, the 4 failures tested (t1600g3160, t1700g1000, t2000g316, t1200g31) all converge, and the toys still pass. Caveats:
- t2000g316 took 1052 s, because of many halvings at the discontinuity.
- Three of the four end on a discontinuity stop. With the cloud recomputed at their final T, radiative |r| is 2e-4 to 1e-3.
- t1200g31 keeps a radiative layer 1.2% superadiabatic.

**Unconverged levels are "unknown", not "too deep"** (2026-12-24, 15:45). A trial that didn't converge used to end the bracket like an unstable one, so the RCB (or a window edge) could be placed against a level that had only failed. Now such a level is a provisional edge:
- Before the RCB is placed against it, it is retried from the level next to it, then with half the step limit (`RETRY_LIMIT`), and then up to `UNKNOWN_SKIP` = 2 levels beyond it are tried. If one of them is good, the bracket reopens to the next deeper edge.
- If the search still ends against an unconverged level and the answer isn't consistent in every layer, `solve_rce` returns `converged` False, with the pressure range in `rcb_unresolved` and in the note. The same holds for the window's edges and its one-layer seed.
- Without failed solves, the search takes the same steps and gives bit-identical answers (78 toy setups, t1500g31f2, t1800g316f4). With failures injected into the toys, the old search returned an inconsistent answer without warning in 130 of 884 cases; the new one recovered the right answer in 863 and flagged the other 21.
- Which runs of the limiter study and the 80-model sweep used which version: `logs/rcb_unknown/VERSIONS.md`.

**Toy tests** (`scripts/free_rcb/toy_detached.py`, removed in commit `bfb5c6d2`; figures `figures/toy_detached/toy_detached.png` and `toy_cloudy.png`):
- **Grey toy:** a grey-diffusion atmosphere with an opacity bump, and an exhaustive reference over every window position with the RCB within ±4 levels. Across 25 bump strengths and 17 bump depths (one zone, two zones, and the window disappearing), the new method matches the reference in **42 of 42** cases. The zone search matches 21.
- **Cloudy toy:** the opacity is a deck just above where T crosses a condensation curve, so it moves with the profile. Across 48 cloud settings, the new method is consistent in **48 of 48**, from either a radiative-equilibrium or a cloud-free start. The zone search's results depend on its start (the table in §6).

**Cloudy models** (virga clouds, limited Newton, bracket started at level 40):

| model | start | zones (layers) | max r, convective | max (∇−∇ad)/∇ad, radiative | wall |
|---|---|---|---|---|---|
| t1100g100f4 | Diamondback f4 | 58–62, 68–89 | −0.020 | −0.020 | 198 s |
| t1100g100f4 | Diamondback nc | 58–62, 68–89 | −0.020 | −0.020 | 204 s |
| t1200g100f4 | Diamondback f4 | 56–59, 66–89 | −0.0015 | −0.044 | 128 s |
| t1200g100f4 | Diamondback nc | 56–59, 66–89 | −0.0015 | −0.044 | 130 s |
| t1300g100f4 | Diamondback f4 | 55, 64–89 | +0.008 | −0.018 | 529 s |
| t1300g100f4 | Diamondback nc | 55, 64–89 | +0.008 | −0.018 | 714 s (before the settling fix) |

**The answer doesn't depend on the start.** Each model reaches identical zones from the cloudy and the cloudless Diamondback profile. The PICASO-style search does not: from the cloudless start it ends with radiative layers 31–71% superadiabatic.

**t1100 and t1200 are fully consistent.** Every radiative layer is stable and every convective layer carries positive convective flux. Neither PICASO nor the single-zone solver achieves that on these models.

**t1300 has a marginal window top.** Layer 57 sits on a cloud jump: across rounds its ∇ − ∇ad comes out −4e-6, +5e-4 and −3e-5. The window top kept flipping between level 56 and a point inside layer 56, until the rounds were made to stop once no boundary changes layer. Its remaining inconsistency (one convective layer at r = +0.008) is the zone-level counterpart of the discontinuity stop in §3. For comparison, PICASO's t1300 answer has r up to +0.21 and a radiative layer 13% superadiabatic.

**Cost.** The two-zone solve takes 2–5× the single-zone solve's time, because every boundary trial is a limited-Newton solve, and near cloud jumps many of those end in discontinuity stops after 30–46 iterations.

## 8. PICASO against the new solver across (Teff, g), from cloudless starts

**Setup.**
- Both solvers start from our own cloudless solution for the same Teff and g (`--start cloudless`, the default).
  - That solution is solved from Diamondback's cloudless profile, which is only its initial guess, in 1–4 s.
  - It is cached as `figures/cloudy/benchmark/t<teff>g<grav>_cloudless.npz`.
- The new solver is the two-zone bracket from level 40.
- All six runs shared the machine at once, so their wall times are comparable.

| model | solver | wall (s) | zones (layers) | max\|r\| radiative | max r, convective | max \|T/T_new − 1\| |
|---|---|---|---|---|---|---|
| t900g31f2 | PICASO | 263 | 50–60, 67–89 | 0.49 | +0.24 (4 layers) | 0.073 |
| | new | 210 | 46–51, 67–89 | 8e-10 | −0.007 | |
| t1500g3160f1 | PICASO | 239, not converged | 71–89 | 1.6 | +0.34 (3 layers) | 0.168 |
| | new | 183 | 73–89 | 3e-10 | −0.026 | |
| t2000g316f4 | PICASO | 114 | 62–89 | 0.086 | +0.10 (10 layers) | 0.080 |
| | new | 58 | 68–89 | 4e-11 | −0.001 | |

- **t900g31f2:** both find two zones. PICASO's upper zone reaches 4 layers too deep: those layers would need negative convective flux.
- **t1500g3160f1:** PICASO's outer loop stalls, with its iteration measure stuck near 970, and stops unconverged.
- **t2000g316f4:** PICASO's RCB is 6 layers too shallow.

The new solver's limited Newton on these runs:

| model | iterations | discontinuity stops | early stops |
|---|---|---|---|
| t900g31f2 | 119 | 2 | 0 |
| t1500g3160f1 | 133 | 1 | 3 |
| t2000g316f4 | 32 | 0 | 0 |

The 3 early stops on t1500 were all "not halving", on continuation steps too large for the profile. The continuation halved each step and recovered.

## 9. Sweep over (Teff, g) with the new solver

**Setup.**
- Teff 900–2400 K in steps of 100 × g = 31, 100, 316, 1000, 3160 m/s² at fsed 2: 80 models.
- Two-zone bracket from level 40, started from our cloudless solutions, 4 at a time, single-threaded.
- Figure: `figures/cloudy/sweep/sweep_f2.png` (`scripts/free_rcb/sweep_cloudy.py`). T(P) and cloud opd per layer, one column per gravity, coloured by Teff.
- This run used the speedups (§11) and the deep check, but not the step-1 fixes in §7.

**Results.** 55 of 80 finished. The table gives wall time and number of zones. "(!)" marks an inconsistent answer: a convective layer with r > 1e-6, or a radiative layer with ∇ > ∇ad.

| Teff \ g | 31 | 100 | 316 | 1000 | 3160 |
|---|---|---|---|---|---|
| 900 | 122 s, 2z | 191 s, 2z (!) | 98 s, 2z | 125 s, 2z | 135 s, 2z |
| 1000 | 190 s, 2z (!) | 128 s, 2z (!) | 120 s, 2z | 179 s, 2z | 283 s, 2z |
| 1100 | 264 s, 2z (!) | 414 s, 2z (!) | 448 s, 2z (!) | 116 s, 2z | 271 s, 2z |
| 1200 | missing | 210 s, 2z (!) | 439 s, 2z (!) | 346 s, 2z (!) | 162 s, 2z |
| 1300 | 221 s, 2z (!) | 221 s, 1z (!) | missing | missing | 540 s, 2z (!) |
| 1400 | 136 s, 1z | 123 s, 1z | 252 s, 2z (!) | 470 s, 2z (!) | missing |
| 1500 | 31 s, 1z | 35 s, 1z | 35 s, 1z | 246 s, 2z (!) | missing |
| 1600 | 37 s, 1z | 28 s, 1z | 32 s, 1z | missing | missing |
| 1700 | 53 s, 1z | 31 s, 1z | 35 s, 1z | missing | missing |
| 1800 | 35 s, 1z | 33 s, 1z | 33 s, 1z | missing | missing |
| 1900 | 32 s, 1z | 40 s, 1z | 43 s, 1z | 53 s, 1z | missing |
| 2000 | missing | 55 s, 1z | missing | missing | missing |
| 2100 | 124 s, 1z | 121 s, 1z | 211 s, 1z | missing | missing |
| 2200 | 39 s, 1z | missing | missing | 820 s, 1z (!) | missing |
| 2300 | 18 s, 1z | missing | missing | missing | 145 s, 1z |
| 2400 | 12 s, 1z | 140 s, 1z | missing | 144 s, 1z | 325 s, 1z |

- **The 25 missing models** all failed in step 1. Those failures are fixed (§7), but the sweep hasn't been rerun.
- **One zone above about 1500 K, two zones below.** The detached zone sits at the cloud base, as in Diamondback (Morley et al. 2024 see detached zones below about 1900 K).
- **16 answers are inconsistent.** None has a radiative-layer problem; all of them come from convective layers with r > 0:
  - **13 two-zone models (900–1500 K):** r of +0.4% to +4.3%, always in the thin upper zone and mostly at its edge. Examples: t1100g100, its only layer, +4.3%; t1000g31, layers 53/54 at +0.7%/+3.9%; t1200g100, layers 44–46, up to +2.6%. The bracket already tried making these layers radiative and rejected it, because they then go superadiabatic. They are consistent neither as radiative nor as convective layers, the zone-level analogue of the discontinuity stop.
  - **t1300g100 and t2200g1000:** one zone from the shallow start (layers 35 and 40) with r up to +1.47 and +0.29. The RCB stayed at the start, the same start problem the §7 fixes address.

**Tried and dropped: a third convective zone.** If the settled two-zone answer still had a convective layer with r > 0, a second one-layer window was opened at the worst such layer and every window re-settled. The answer with more zones was kept only if it was more consistent. The radiative fraction and Kzz generalize directly: f = rf(s1) − rf(s2) + rf(s3) − …, and a 9-entry nstr. It didn't help:
- In the three models tried (t1100g100, t1000g31, t1200g100), the worst layer is at the edge of the upper zone, where a window has no convective layer on one side.
- Falling back to the worst interior layer, t1000g31's window was unstable (+2.3e-3).
- t1200g100's three-zone answer had a zero-width first zone. Effectively it was a different two-zone answer: r +1.5% instead of +2.6%.

So the remaining inconsistency is at zone edges, not inside zones, and the code was removed.

## 10. Morley et al. (2024) Fig. 3: Diamondback and base PICASO against the new solver

Fig. 3 of the Diamondback paper shows P–T profiles at Teff = 900, 1300, 1800 and 2400 K, log g = 4.5 (g = 316 m/s²), for cloud-free, fsed = 8 and fsed = 4 models. Thick segments are convective, with dashed condensation curves. `scripts/free_rcb/morley24_fig3.py` redraws it in three panels: a reference, the new solver, and their difference.
- `figures/cloudy/morley24_fig3.png`: against Diamondback.
- `figures/cloudy/morley24_fig3_picaso.png`: against base PICASO `climate()`, cloudy models only.

All 8 new-solver runs are flux-balanced (radiative |r| ≤ 3e-9). In the saved paired reruns (`nlp_rcb_speed_irradiation.md` §3), 5 of the 8 are also free of convective layers with r > 0. The other three: t1300 fsed 8 (5 layers just below the RCB, r up to +0.088), t1300 fsed 4 (+0.009, 1 layer; also a radiative layer superadiabatic by 1.3e-3) and t900 fsed 4 (+0.008, 3 layers).

| model | wall | zones (layers) |
|---|---|---|
| t900 fsed 4 | 203 s | 61–73, 77–89 |
| t900 fsed 8 | 221 s | 72–77, 79–89 |
| t1300 fsed 4 | 362 s | 54–55, 72–89 |
| t1300 fsed 8 | 186 s | 64–89 |
| t1800 fsed 4 | 58 s | 68–89 |
| t1800 fsed 8 | 70 s | 66–89 |
| t2400 fsed 4 | 668 s | 58–89 (from the deep check) |
| t2400 fsed 8 | 60 s | 57–89 |

**Against Diamondback.**
- At 900 and 1300 K the profiles agree to about ±40 K above 1 bar, and the detached zones appear in the same models. Deeper, ours is 100–150 K warmer.
- At 1800 K ours is cooler, by up to 200 K near 0.1 bar at fsed = 4. Our clouds barely warm the profile above the cloud-free one, while Diamondback's do.
- At 2400 K fsed = 4 ours is 100–250 K warmer above 0.1 bar.

These differences come from the model inputs (virga's cloud and Kzz against Diamondback's), not from the solver, as the PICASO comparison shows.

**Against base PICASO with identical physics.** PICASO ran the same bundle, opacities and virga clouds, from the same cloudless starts (`benchmark_cloudy.py --solver picaso`). The flux imbalance column is PICASO's radiative-level max |r|, with the cloud recomputed at its final T.

| model | max \|ΔT\| | above 1 bar | PICASO's flux imbalance | column opd, PICASO / new |
|---|---|---|---|---|
| t900 fsed 4 | 98 K (6.6 bar) | 39 K | 0.15 | 46.4 / 37.7 |
| t900 fsed 8 | 46 K (64 bar) | 17 K | 0.12 | 18.7 / 17.5 |
| t1300 fsed 4 | 146 K (2 bar) | 61 K | 0.18 | 7.3 / 4.5 |
| t1300 fsed 8 | 30 K | 5 K | 0.041 | 2.8 / 2.7 |
| t1800 fsed 4 | 119 K (0.15 bar) | 119 K | 0.14 | 0.59 / 0.70 |
| t1800 fsed 8 | 28 K | 27 K | 0.072 | 0.26 / 0.39 |
| t2400 fsed 4 | 152 K (3e-4 bar) | 152 K | 0.016, not converged | 0.01 / 0.03 |
| t2400 fsed 8 | 39 K | 39 K | 0.0024 | 0.01 / 0.02 |

- **Agreement:** with the physics the same, the two solvers agree within about 40 K above 1 bar for fsed = 8 and for t900 fsed = 4.
- **The fsed = 4 differences come from PICASO's convergence.** PICASO's answers aren't flux-balanced: their radiative layers are 1.6–18% off once the cloud is recomputed at their own T. PICASO's lagged, averaged cloud converges to a profile that isn't a root.
- **Zones:** PICASO also reports thin upper zones (1–3 layers) at t1300 and t1800 fsed = 8, where the new solver finds one zone.

**Convergence animations** (`benchmark_cloudy.animate`, 10× real time). T(P) through each solver's iterates from the shared cloudless start, and each solver's distance from its own answer against wall time:
- `figures/cloudy/benchmark/morley24_fig3_f4.mp4` and `morley24_fig3_f8.mp4`, each with a `_final.png` still.

## 11. Speed

A profile of the two-zone solve (t1000g316f2, 145 s) showed:
- **Jacobians take 90% of the wall time:** about 115 of them at about 1 s each.
- Inside a Jacobian, the cloud's flux kernel takes about 0.45 s and the cloud tangent (`eddysed_tangent`) 0.25–0.3 s.
- `solve_limited` built a fresh Jacobian every iteration, and every continuation `tangent()` built another.

Three changes:
- **Jacobian reuse (`solve_limited`).**
  - While limiting is inactive and the last step cut max|G| by at least 4× (`REUSE_RATIO = 0.25`), the device Jacobian is reused with a "good" Broyden update from the change in r just evaluated. Otherwise it is evaluated afresh, and always when limiting is active, since the corrected residual needs it.
  - The Jacobian is only built once a step is needed, so a converged solve builds none on its last iteration.
  - `tangent()` reuses the latest limited-Newton Jacobian if it was taken within 1e-3 in ln T (`TANGENT_REUSE`) under the same zones. A tangent only predicts.
  - Convergence is always judged on the exact residual.
- **Looser trial solves.** Bracket trials only decide good or bad, so they now stop at WALK_TOL (`TRIAL_FACTOR = 1`) instead of 0.1 WALK_TOL. A decision within MARGIN_FACTOR · WALK_TOL of zero is still re-solved to G_tol.
- **A faster cloud tangent (`virga_tangent.py`).**
  - The four complex-step fall-speed derivatives are one stacked evaluation, identical to the old loop to 1e-16.
  - The fall-speed radius root calls `brentq` directly.
  - Each cloud tangent went from 0.53 s to 0.39 s.

**Results** (toys unchanged at 42/42 and 48/48):

| model | before | after | zones |
|---|---|---|---|
| t1000g316f2 | 145 s, 113 Jacobians | 81 s, 84 Jacobians (+54 reused) | same |
| t900g100f2 | 193 s | 138 s | same |
| t2000g316f4 | 58 s | 28 s | same |

The t2000g316f4 "before" figure comes from an earlier run on older code, so its 2× overstates these changes slightly. The largest remaining cost is the cloud flux kernel, about 0.45 s per Jacobian.

## 12. Files

- `picaso/flux_jacobian.py`: `thermal_flux_jacobian_cloud` (§1).
- `picaso/virga_tangent.py`: the cloud tangent (condensation, Kzz, eddysed).
- `picaso/rcb_nlp.py`:
  - `VirgaClouds` and `CoupledFluxResidual`;
  - `solve_limited` (§3);
  - `set_zones`, `solve_zones` and `solve_rce_zones` (§4);
  - `set_window`, `solve_rcb_two_zones`, `_deep_one_zone` and `solve_rce(two_zones=True)` (§7).
- `scripts/free_rcb/benchmark_cloudy.py`: the benchmark and animations. Options:
  - `--solver two` for the two-zone bracket;
  - `--quirks` for find_strat's quirks;
  - `--start cloudless` (the default) for our cloudless solution; `nc` and `f` for the Diamondback profiles.
- `scripts/free_rcb/sweep_cloudy.py`: the (Teff, g) sweep's figures (§9).
- `scripts/free_rcb/morley24_fig3.py`: Morley et al. (2024) Fig. 3 against the new solver; `--reference picaso` (default) or `diamondback` (§10).
- `scripts/free_rcb/toy_detached.py` (removed in commit `bfb5c6d2`): the grey and cloud-following toys, their references and figures (§6, §7).
- `scripts/free_rcb/cloudy_diamondback.py` and `compare_picaso_cloudy.py`: model setup and comparisons.
- `scripts/free_rcb/fast_virga.py`: a runtime patch that speeds up virga, applied without modifying the checkout.
