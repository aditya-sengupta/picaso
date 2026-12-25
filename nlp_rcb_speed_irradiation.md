# RCB solver: speed against PICASO, robustness, and irradiated cloudy models

This follows `nlp_rcb_clouds.md`. It covers the work after commit c4b83175: why the new solver was
slower than base PICASO on the Morley et al. (2024) Fig. 3 models and the fix, two bracket fixes,
an animation of the RCB and limiter, the clean-up, and irradiated planets with self-consistent
clouds, including the starlight's T-derivative.

## Summary

- **Why we were slower than PICASO:** the cloud tangent (`eddysed_tangent`) was pure Python, about
  740,000 brentq calls per run, and about 60% of the wall time. The search itself was not the
  problem. Earlier timings were also run on a loaded machine.
- **Compiled cloud:** virga's condensate march and its tangents now run under numba
  (`virga_tangent._march_gas`). It matches the Python reference to 1e-14 and is 10-20x faster.
  `fast_virga.install()` swaps virga's own `eddysed` for the same kernel, so base PICASO gets the
  same speedup and the comparison stays fair.
- **Against base PICASO with the faster virga (paired runs):**
  - faster on 6 of the 8 Fig. 3 models, 2-5x on several;
  - 6-14% slower on t1300g316f4 and t900g316f8;
  - flux-balanced on all 8 (radiative |r| <= 2e-9), but 3 of the 8 keep convective layers with
    r > 0: t1300 f8 (up to +0.088), t1300 f4 (+0.009) and t900 f4 (+0.008); PICASO's radiative flux imbalance is
    0.002-0.28 at its answers.
- **Robustness:**
  - a failed trial solve in the two-zone bracket (ZeroDivisionError in `get_kzz`) now counts as
    a failed step;
  - when continuation to a level fails, step 1 solves there directly from the start profile.
    t2400g316f4 went from 651 s, with a spurious one-layer zone, to 127-142 s with the right
    single zone.
- **Irradiated planets:**
  - Cloudy residuals now include the starlight, computed from PICASO's own cloudy opacities at
    every opacity state.
  - The Jacobian includes the starlight's T-dependence through the gas and the cloud
    (`VisibleJacobian`).
  - With it, a T_int sweep at 0.04 AU (200-1800 K, g 316, fsed 2) converges on every model.
    Without it, three of the five failed.

## 1. Diagnosis: where the time went

On an idle machine (t900g316f8, single-threaded), the new solver took 93.5 s and PICASO 45.1 s,
compilation excluded.

| part (new solver) | time |
|---|---|
| 52 Jacobians | 66 s |
| of which `eddysed_tangent` (155 calls; `_calc_qc_value` 742,828 calls, brentq 716k) | 58.6 s |
| fused cloud flux Jacobian kernel (0.35 s each) | 18 s |
| exact cloud evaluations (103) | 27 s |

PICASO needed 7 `t_start` calls with a frozen cloud and a finite-difference Jacobian.

The iteration counts were not the problem, the cost per Jacobian was. The Fig. 3 timings in
`nlp_rcb_clouds.md` §10 also shared the machine with 4 sweep processes: about 4 s per Jacobian
there, against about 1.2 s alone.

## 2. Compiled virga (`picaso/virga_tangent.py`, `scripts/free_rcb/fast_virga.py`)

- **`_march_gas`** (numba) is virga's adaptive-sublayer march for one condensate, with the tangent
  pass:
  - the fall-speed root uses a scalar port of scipy's brentq;
  - the radius-grid fit for alpha and its derivatives are done in closed form;
  - the vapour pressures for MgSiO3, Mg2SiO4, Fe and Al2O3 are in `PVAP_COEF`;
  - it also returns virga's qt and cloud-base height.
- `eddysed_tangent` dispatches to it (`COMPILED = True`). Other condensates fall back to the
  Python reference.
- **Checks against the Python reference (t900, t1300, t2400):**
  - rg, ndz, opd: 1e-15;
  - dlnrg, dlnndz: 1e-14;
  - time: 0.03 s against 0.53 s with tangents, 0.007-0.03 s against 0.02-0.18 s without.
- **`fast_virga.eddysed`** replaces virga's `eddysed` in this process (the virga checkout is not
  modified).
  - It covers param='const', spheres, og_vfall, no virtual cloud. Anything else falls back to
    virga.
  - Against virga: qc, qt, qc_path and cloud-base height agree to rounding; rg and ndz agree to
    1e-9, which is virga's own fall-speed root tolerance (xtol 2e-12 cm on radii around 1e-3 cm).
  - A whole `bundle.virga` call takes 0.02-0.03 s, down from 0.08-0.6 s.
- **Tried and dropped:** leaving Kzz's convective-flux term out of the cloud tangent, to save one
  clear-sky flux Jacobian per tangent (`RCB_KZZ_FLUX_TANGENT=0`). Convergence got much worse:
  t900g316f8 took 236 iterates and 102 s, against 100 iterates and 38 s. The term stays on.

## 3. Morley+24 Fig. 3 models: new solver against base PICASO, both with the compiled virga

Setup:
- both solvers start from our cloudless solutions;
- the new solver uses the two-zone bracket from level 40;
- each model runs as a pair (PICASO and the new solver at the same time, two processes on the
  machine), single-threaded;
- wall times exclude compilation (PICASO's raw times are about 58 s longer).

The radiative |r| column is our residual at each answer, with the cloud recomputed there.

| model | PICASO | new | PICASO radiative \|r\| | new radiative \|r\| | PICASO zones | new zones |
|---|---|---|---|---|---|---|
| t900 f4 | 188 s | 54 s | 0.28 | 8e-10 | 61-62, 68-89 | 61-73, 77-89 |
| t900 f8 | 36 s | 41 s | 0.12 | 3e-11 | 72-89 | 72-77, 79-89 |
| t1300 f4 | 100 s | 106 s | 0.21 | 4e-10 | (59-58), 70-89 | 54-55, 72-89 |
| t1300 f8 | 101 s | 38 s | 0.041 | 3e-10 | 64-66, 68-89 | 64-89 |
| t1800 f4 | 73 s | 16 s | 0.14 | 5e-12 | 63-89 | 68-89 |
| t1800 f8 | 56 s | 14 s | 0.072 | 2e-9 | 58, 63-89 | 66-89 |
| t2400 f4 | 166 s, not converged | 142 s | 0.016 | 2e-9 | 57-89 | 58-89 |
| t2400 f8 | 41 s | 19 s | 0.0024 | 2e-9 | 57-89 | 57-89 |

t1300g316f4 and t900g316f8 are 6-14% slower than PICASO. Its search is efficient (8 solves in step 1, 6 deep
checks, two window rounds), and the time goes into a genuinely two-zone structure.

## 4. Bracket and step-1 robustness (`picaso/rcb_nlp.py`)

- **`_bracket_boundary.newton_at`** catches ArithmeticError: a trial at an absurd T, where virga's
  Kzz divides by zero, is a failed solve, and the continuation halves its step. Before, t2400g316f4
  crashed.
- **Direct solve from the start profile.** When continuation from the last good level to a trial
  level fails, step 1 now also solves at that level directly from the start profile. The path can
  cross a jump the continuation cannot follow (a cloud base moving through a level), while the
  start profile may already lie on the far side of it.
  - t2400g316f4 from level 40: every trial deeper than level 42 failed near 0.028 bar, step 1
    settled in layer 42, and the deep check spent most of 651 s recovering layer 58 (923
    Jacobians). Now level 52 succeeds directly, the bracket finds layer 58, and the run takes
    127-142 s with one zone (58-89).
  - Unaffected models are unchanged (t900g316f4: same zones, 55 s).
- **Tried and dropped:**
  - Starting the search at the cloudless RCB instead of level 40 is not better overall:
    t2400g316f4 89 s, but t1300g316f4 183 s against 98 s.
  - A stop after N clipped steps without halving max|G|: over 2200 logged solves, N = 6 would
    have saved about 2 iterations per run and also stopped one solve that went on to converge.

## 5. Animation of the RCB and the limiter (`benchmark_cloudy.py --animate-rcb`)

The runs now record, per iterate:
- **new solver:** the three boundaries [s1, s2, s3] (`bounds_hist`), levels limited
  (`limited_hist`) and levels frozen (`frozen_hist`), via `RCBPressureSystem.iter_info`;
- **PICASO:** the zones each `t_start` call holds fixed (`nstr_hist`).

`animate_rcb` has one column per model and four rows:
1. T-P now, with each solver's RCB marked;
2. RCB pressure against wall time (top of convection, and the radiative window as a band);
3. levels the limited Newton is limiting, and frozen;
4. distance from each solver's own answer.

Outputs (gitignored): `figures/cloudy/benchmark/rcb_fig3_f4.mp4` and `rcb_fig3_f8.mp4`, 10x
speed, each with a `_final.png`.

In these, limiting is active through almost all of t2400g316f4's bracket (the hard cloud jump),
and only briefly in the other models.

## 6. Clean-up (commit bfb5c6d2)

Removed: benchmarks that no longer apply to the current solver, namely:
- the grey toy problem;
- the early NLP/IPOPT experiments;
- one-off checks and profiling of the single-RCB solver;
- single-zone cloudy runs from Diamondback starts;
- the cloudless benchmark (`benchmark_rce.py`, `plot_rce_comparison.py`, `animate_rce.py`);
- the pre-fix fsed 2 sweep results;
- obsolete solver variants' npz files in `figures/cloudy/benchmark`.

The planning docs moved to `plans/`. The notes mark the removed files
where they mention them.

## 7. Irradiated planets: starlight in the cloudy residual

Before this, cloudy residuals were thermal-only (`VirgaClouds.attach` refused a star).

- **`VirgaClouds.visible`**: for each opacity state (chemistry and cloud at the iterate's T), it
  attaches the cloud as `bundle.virga` does, runs `compute_opacity` and `get_fluxes` with reflected
  light, and holds the visible fluxes fixed for that state, as `t_start` does.
- **`compare_picaso_cloudy.evaluate`**, the independent consistency check, does the same. Without
  it, the check reported a spurious radiative |r| of 1.4.
- **Driver `scripts/free_rcb/irradiated_cloudy.py`:** `scripts/unified.py`'s irradiated setup
  (phoenix Sun-like star, `rfacv` 0.5, visscher chemistry).
  - `--stage cloudless` solves from PICASO's stored cloudless irradiated run (`--p-bottom`
    regrids it).
  - `--solver two|picaso --fsed F` runs the cloudy model from our cloudless solution.
  - Results go to `figures/cloudy/irradiated/`.
- **Check:** for T_int 1000 K, g 316, 0.04 AU, our cloudless solution matches PICASO's stored run
  to 0.1 K, with the same RCB (layer 77, 10.3 bar).

T_int 1000 K, fsed 2 (before the starlight Jacobian):

| | new solver | PICASO `climate()` |
|---|---|---|
| wall | 51.5 s | 116 s |
| zones | one, layer 77 | one, layer 77 |
| radiative \|r\| at the answer | 6.7e-9 | 6.1e-2 |
| column opd | 12.4 | 13.0 |

The answers differ by at most 12.6 K (at 3.8 bar), and by 7.8 K above 1 bar.

## 8. The starlight's T-derivative (`VisibleJacobian`, `picaso/rcb_nlp.py`)

**Why it was needed.** With the visible fluxes held fixed per opacity state, their T-dependence
was missing from the Jacobian. At T_int 1800 K the cloud is thin but near 1 bar, where starlight
is absorbed. There the Jacobian's upper-atmosphere columns were off by 5-20%, and Newton
oscillated: the top level swung between 52 K and the 5200 K cap.

**How it works.**
- The visible fluxes do not depend on T directly, only through the optical properties.
  `visible_optics` rebuilds every field `get_reflected_1d` reads from:
  - the clear-sky gas quantities: DTAU, 0.99999 TAURAY and raman TAURAY (recovered from the clear
    state's DTAU, W0_no_raman and W0);
  - the cloud's opd, w0 and g0.
  It is an exact copy of `compute_opacity`'s mixing and delta-Eddington scaling. `visible_fluxes`
  is `get_fluxes`' visible loop.
- For each level k, the optics move along their derivative with respect to T_k:
  - gas: `optical_derivatives`' even/odd central differences, which now also record the Raman W0;
  - cloud: the cloud tangent's column k, with clipped cloud values given zero response.
  The visible fluxes are then forward-differenced (step 1e-4 T_k).
- Levels whose perturbed layers get no starlight are skipped.
- It covers the cloudless irradiated Jacobian too. `RCB_VISIBLE_JACOBIAN=0` turns it off.

**Checks (T_int 1800 K, cloudless start):**
- the rebuilt starlight matches PICASO's pipeline to 3e-16;
- the Jacobian's columns match finite differences of the full residual to 1e-6 to 6e-4
  (without the term: 5-20%);
- a non-irradiated regression model (t1800g316f8) is identical to before (dT = 0).

**Cost:** about 1.3 s per Jacobian (91 visible evaluations of 12 ms). The better steps more than
pay for it.

## 9. T_int sweep at 0.04 AU (g 316, fsed 2), new solver only

| T_int | without the starlight Jacobian | with it | Jacobians | RCB layer cloudy (cloud-free) | radiative \|r\| | column opd | max cloud warming |
|---|---|---|---|---|---|---|---|
| 200 K | failed | 43 s | 13 | 86 (89) | 2e-9 | 12,500 | 463 K |
| 600 K | failed | 23 s | 6 | 83 (85) | 1e-10 | 126 | 453 K |
| 1000 K | 51.5 s | 15.7 s | 4 | 77 (77) | 7e-9 | 12.4 | 357 K |
| 1400 K | 52.9 s | 43.3 s | 13 | 69 (68) | 5e-9 | 2.1 | 204 K |
| 1800 K | failed | 202 s | 87 | 70 (69) | 3e-9 | 0.3 | 263 K |

Notes:
- **Grids.** T_int 1000-1800 use PICASO's stored grids, down to 17-65 bar. T_int 600 and 200 are
  regridded down to 100 and 1000 bar, the shallowest that still hold their cloud-free RCB (the
  stored grids reach 3200-5600 bar).
- **What failed before the change.** Without the starlight Jacobian, T_int 600 and 200 failed on
  every grid tried. Starting from the cloud-free profile, the cloud is a deep, very thick deck
  just above the RCB (optical depth 480 and 54,000), and the first solve ran to the 5200 K cap.
- **Physics.** The cloud warms the atmosphere above and inside it by 100-450 K.
  - Low T_int: the warming is deepest, below about 30 bar.
  - T_int 1800: the cloud is thin and high, and the warming is about 250 K above 0.1 bar.
  - T_int 200: the layers between 3 and 30 bar are about 70 K cooler with the cloud.
- **Figure:** `figures/cloudy/irradiated/tint_sweep_g316_a0.04_f2.png` (`plot_irradiated.py`).
  - (a) T-P, cloudy solid, cloud-free dashed, convective thick, condensation curves;
  - (b) the cloud's layer optical depth;
  - (c) T(cloudy) - T(cloud-free).

## 10. Files

**Code**
- `picaso/virga_tangent.py`: `_vfall_s`, `_brentq_vfall`, `_march_gas`, `PVAP_COEF`, `COMPILED`.
- `picaso/rcb_nlp.py`:
  - `KZZ_FLUX_TANGENT`;
  - `VirgaClouds.visible`; `attach` allows a star;
  - `visible_optics`, `visible_fluxes`, `VisibleJacobian`, `VIS_REL_STEP`, `VIS_SKIP`,
    `VISIBLE_JACOBIAN`;
  - `optical_derivatives` also returns the Raman W0's derivative;
  - `RCBPressureSystem.iter_info`;
  - the bracket's ArithmeticError handling and step 1's direct solve from the start profile.

**Scripts (`scripts/free_rcb/`)**
- `fast_virga.py`: compiled `eddysed` drop-in.
- `benchmark_cloudy.py`: `--animate-rcb`, `--speed`, RCB and limiter histories.
- `compare_picaso_cloudy.py`: `evaluate` with starlight.
- `irradiated_cloudy.py`, `plot_irradiated.py`: new.

**Data**
- `figures/cloudy/benchmark/t{900,1300,1800,2400}g316f{4,8}_{two,picaso}_cl.npz`: the paired
  reruns of §3, with RCB and limiter histories.
- `figures/cloudy/irradiated/*.npz`: the cloudless and cloudy irradiated models.

**Open**
- The (Teff, g) cloudy sweep needs rerunning with the current solver.
- T_int 1800 still touches the T cap in a few trial iterates and needs 87 Jacobians.
