# One solver for cloud-free and cloudy atmospheres (2026-12-25)

`solve_rce` now calls `picaso/rce_free_zones.py` for every atmosphere: cloudless or cloudy, with or without a star. The continuous P_RCB search
is kept only for comparison (`method='search'`). Result lines and scripts: `logs/ablation/` (`results.txt` collects every result line; the .log files are not in git).

## Why whole-layer zones work now
- The first formulation (indicators and an objective in IPOPT) had no condition against downward convection, and every RCB layer gave an isolated
  solution, so a gradient-based optimizer could not move between them. The continuous P_RCB joined those solutions into one path.
- Now each layer is either radiative (r = 0, nabla <= nabla_ad) or convective (nabla = nabla_ad, r <= 0). A layer that breaks its condition shows which
  way to switch, so many layers can switch at once, in the same Newton step as T. No path and no objective are needed.
- What a continuous boundary did provide: a solution at every P_RCB. Not tested: whether it would help cloudy models that end with slightly inconsistent zones.

## Changes to the solver
1. Without clouds, r depends on T only; the Kzz loop drops out. With a star, the starlight's flux and Jacobian are added; Kzz uses the thermal flux only, as in PICASO.
2. Zones are no longer frozen when they first look consistent (max|G| < 1e-2, zones to 5e-3). That had left boundaries 1-2 layers too deep.
3. Upward Newton steps are taken in T^4 (ln(1 + 4 dlnT)/4), before the tanh limiter: emission goes as T^4 or steeper, so a level that is too cold gets a step
   that is far too large. Steps are then limited per level: up to 0.1 in ln T unchanged, at most 0.2 (tanh), halved where a level reverses direction.
4. Convective layers are allowed from layer 20 down (was 35).

## Results
- **Cloudless, 80 models, from Diamondback cloudless profiles** (`merged_clear_*.log`): 80 converge, median 5 steps (max 8), mean 0.9 s, 2.2 Jacobians. 78 have the same zones as the
  stored continuous-P_RCB solutions. The other two (t900g100, t900g316) were wrong in the stored set (convection would carry 61% and 46% of the flux downward);
  the shared solver finds a detached zone there.
  The search's stored wall times on the same 80 models from the same starts have median 2.4 s (1.0-24 s), against a median of 0.8 s here; they were taken in another session, with a different load.
- **With a star** (`irr_*.log`; g = 316 m/s2, 0.04 AU): 5 cloudless and 3 cloudy (fsed 2) models converge to the search's zones; T agrees to 4e-9 without clouds, and to 0.02-0.6% with clouds
  (the search used clear-sky Kzz). Jacobian against finite differences: 1e-5 clear, 6e-4 cloudy (worst of five levels).
- **Isothermal starts at Teff, cloudless, 21 models chosen to include the 16 that had failed or ended on wrong zones, plus 5 others** (`clearexp_*.log`; test copy with change 2 in place). Converged:
  tanh limiter alone 8; T^4 damping + tanh 16; one common scale factor for all levels 11; factors smoothed over neighbouring levels 11; affine-invariant line search 15.
  Not a clean test of the T^4 damping: tanh alone and the first two alternatives ran with no convection above layer 35, the T^4 and line-search runs allowed it from layer 5.
  At t1200g1000 the installed solver converges without the damping too (10 steps, 11 with it). One of the 16 (t2400g316) is 7% from the stored T, and t1600g3160 2%.
  From Diamondback starts all 80 converge with T^4 + tanh.
- **Cloudy, 24 sweep models drawn at random (stratified in Teff) and 12 of the 45 near misses** (`cloud1_*.log`, `cloud1_table.txt`), previous / shared / shared without T^4 damping:
  within limits 9 / 9 / 9 of 24 (the same models for previous and shared), converged 8 / 9 / 7; none of the 12 near misses in any version. So the shared solver is no worse with clouds, and not better.
  The 400-model sweep was run with the previous version and was not repeated.
- **Features switched off one at a time, cloudy** (`scripts/free_rcb/ablate.py`, `ablate_cloudy_*.log`; stopped early on request after 6 of 24 models, not all variants on each; nothing cloudless was run):
  only one model (t900g3160f8) is within limits with every feature on, so these are examples, not rates. Steps and time there: all on 10 steps, 7.1 s;
  zones moved one layer at a time after T settles (PICASO's order) 25, 21.8 s; cloud's response left out of the Jacobian 24, 17.6 s; Kzz's response left out of the Jacobian 17, 15.7 s;
  gas opacities' response left out 12, 11.7 s; Jacobian not reused 10, 19.0 s; no limiter 10, 6.5 s. (Four runs at once; times are noisy.)
  Without any limiter 3 of the 6 models crash (cloud model at an absurd T); those three also miss the limits with it.
- **Limiter, earlier evidence with the previous search solver** (`nlp_rcb_limiters.md`): none of five hard fixed-RCB cloudy solves converged without limiting; with it 0-3 of 5
  depending on the form (tanh, the one used now: 1).
- **Search against shared, isothermal start, t1200g1000 cloudless** (`smoke_iso.log`, one model): search 71 Newton steps, 11.1 s; shared 11 steps, 2.1 s; no limiter fails after 100.
  From the Diamondback start, t1000g100 (`smoke_clear.log`): search 4 steps, 0.6 s; shared 7, 0.5 s.
- The five-model cloudless timing table (`nlp_rcb_runtime.md`) was measured with the search, not the shared solver, and was not repeated.
