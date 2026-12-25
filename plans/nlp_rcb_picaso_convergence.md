# Does PICASO's "converged" mean converged?

Status: 2026-12-25. Scripts: `scripts/free_rcb/check_picaso_convergence.py` (stored grid), `check_picaso_convergence_cloudy.py` (self-consistent clouds), `check_picaso_convergence_control.py` (our solutions). Results: `figures/cloudy/picaso_audit/*.csv`, `logs/picaso_audit/`.

**Use PICASO's flag only as "reports convergence". Quote the measured errors next to it.**

## What PICASO tests (`picaso/climate.py`)

- The returned flag is set in `profile`: mean |dT| between opacity updates < 1.5 convt (3 K in the last stage) and a change in cloud optical depth below a tolerance (up to 40% of its peak). Flux balance, stability and the RCB are not part of it.
- `t_start` tests flux (5e-3, at layer midpoints, with opacities held fixed), but `check_convergence` also returns "converged" for a small temperature step, and, when the line search stalls (`check == True`), whether or not its gradient test passes. If it runs out of iterations it only prints a message.
- `find_strat` grows convective zones while nabla exceeds 0.98 nabla_ad next to them; it looks for a second zone once, ignores excesses under 2%, and never shrinks a zone. A zone that has grown too far stays.
- The stored net flux uses the chemistry of the previous update, so it looks balanced even where the final profile is not.

## Tests

Chemistry, opacity (and self-consistent clouds) recomputed at the final T. Fail if: |net flux| > 5e-3 sigma Teff^4 in a radiative layer (PICASO's own tolerance); nabla > 1.02 nabla_ad in a radiative layer (PICASO's own tolerance); net radiative flux exceeds the target by > 5e-3 in a convective layer (convection would carry heat down). At each RCB: the same flux excess in the first convective layer, and the kink nabla/nabla_ad - 1 in the adjacent radiative layer. T itself is continuous by construction (convective layers follow the adiabat to 1e-13), so a wrong RCB shows up in the flux and the gradient.

## Stored grid (`data/unified_restart`: cloudless or fixed clouds; all 15,551 files are flagged converged)

| | n | flux | superadiabatic | downward convection | any |
|---|---|---|---|---|---|
| unirradiated, cloudless | 517 | 16.2% | 17.2% | 9.3% | 34.2% |
| unirradiated, fixed clouds | 2580 | 18.7% | 9.6% | 14.6% | 31.3% |

Percent of models failing; all unirradiated models checked. 985 of 3097 (32%) fail at least one test; 419 of those pass the flux test. Of a random 10% of irradiated models (392), 34% fail relative to the internal flux, 19% relative to the total emitted flux. Worst flux errors 11-17% (1100-1350 K, g = 10-17, and 100 K); PICASO's own saved spectra for those models miss Teff^4 by the same amount. Superadiabatic layers are a median of 8 layers above the RCB: missed detached zones, up to 67% superadiabatic.

Control: our 80 cloudless solutions (900-2400 K) pass the flux and stability tests in all 80 (PICASO in the same range: 18% and 12% fail) but **2 fail the convective one badly: t900g100 (61%) and t900g316 (46%)**; they need a second zone our search did not find. They are the starting points of the cloudy runs at those Teff, g.

## Self-consistent clouds (9 runs reported converged)

Kzz here is computed the way `climate()` does it once `t_start` has converged (see the next section), so this tests PICASO's own equations
(`check_picaso_convergence_cloudy.py --level-flux`). An earlier version of this table used midpoint fluxes for Kzz.

| model | flux | nabla/nabla_ad - 1, max | downward convection |
|---|---|---|---|
| t900g316f4 | 0.50% | < 0 | 3.6% |
| t900g316f8 | 0.58% | < 0 | 8.3% |
| t900g31f2 (*) | 2.0% | < 0 | 2.2% |
| t1300g316f4 (*) | 7.3% | +61% | 13.4% (and a detached zone with no layers) |
| t1300g316f8 (*) | 0.80% | < 0 | 1.0% |
| t1800g316f4 (*) | 4.9% | < 0 | 10.6% |
| t1800g316f8 | 1.0% | < 0 | 1.9% |
| t2000g316f4 | 3.8% | < 0 | 7.1% |
| t2400g316f8 | 0.42% | < 0 | < 0 |

Only t2400g316f8 passes everything. (*) The cloud-Kzz loop at fixed T did not settle (ln Kzz still changing by 1e-2 or more), so these values are approximate.

## Kzz depends on how the temperature solve ended

`get_kzz` takes net fluxes at layer midpoints. `t_start` returns midpoint fluxes when it runs out of iterations (climate.py:1610) but *level*
fluxes when it converges (climate.py:1111, 1603). Kzz is then half a layer off, mostly near the RCB. For t1600g31f8 this creates a one-layer detached
zone: with PICASO's own version the solution has zones 51 and 53-89; with midpoint fluxes PICASO and the free-zone solver both find one zone, 53-89.
`load_tight(fix_kzz=True)` changes this in a temporary copy; `picaso/climate.py` is unchanged.

## A two-zone PICASO reference, and the new solver against it

Candidates: models with a detached zone in Diamondback, started from its profile and zones, reconverged with PICASO (`find_reference.py`).
Limits: flux 1e-3 in radiative layers, 1% superadiabatic, 0.5% downward convection, two non-empty zones.

- PICASO's normal tolerances: none of the self-consistent runs passed. PICASO's flag was 1 for many of them.
- Tolerances / 10 and many forced updates, PICASO's own Kzz: **t1600g31f8** passes by PICASO's equations (flux 5e-5, -1.7%, no downward convection), but its detached
  zone is one layer and comes from the Kzz offset above. Saved in `figures/cloudy/iterations/reference_long/`.
- The same with midpoint-flux Kzz (the new solver's equations), 18 models: only **t1700g100f8** passes with two zones. This is the reference (`iterations/reference_fix/`).
  At PICASO's normal settings the same start gives one zone.

t1700g100f8, timed one after another on a quiet machine, same cloudless start, compilation excluded (`iterations/refcompare/`, `compare_reference.py`):

| | wall | iterations | convective layers | flux | superadiabatic | downward conv. | max T difference from reference |
|---|---|---|---|---|---|---|---|
| reference (PICASO from Diamondback, tolerances / 10, forced updates) | 48.5 s (not on a quiet machine) | 94 updates | 61; 67-89 | 5e-4 | none | 0.05% | - |
| new solver | 7.1 s (within the limits from 5.5 s) | 11 | 61-62; 67-89 | 4e-10 | none | 0.04% | 2.0 K (0.14%) |
| PICASO | 5.1 s | 14 updates | 62; 64-89 | 2.3e-2 | none | 3.3% | 29 K (1.7%) |
| PICASO, tolerances / 10, midpoint Kzz | 12.8 s | 30 updates | 61-62; 64-89 | 9.9e-3 | none | 2.2% | 17 K (0.9%) |

Both PICASO runs report convergence and neither is within the limits at any update. Their deep zone starts at the cloudless RCB (layer 64) and cannot shrink to 67.
PICASO's iterations are opacity updates, each with several inner Newton steps; the new solver's are Newton steps.
Figure: `figures/nlp_rcb_reference_t1700g100f8.pdf`. This is one model: the new solver still fails on others (6 of the first 12 it was tried on, t1600g316f8).

## Sweep over Diamondback's solar grid (400 models, 2026-12-25)

Same cloudless start, PICASO with the fast kernels and its own tolerances; limits: flux 1e-3, superadiabatic 1%, downward convection 0.5%.
`scripts/free_rcb/{sweep_diamondback,summarize_sweep}.py`; results and maps in `figures/cloudy/sweep_diamondback/`.

| | new | PICASO | PICASO, Diamondback start |
|---|---|---|---|
| within limits | 211 | 20 | 31 |
| reports convergence (of these outside limits) | 191 (5) | 213 (194) | 217 (187) |

Same start: new only 192, both 19, PICASO only 1 (t2400g3160f8), neither 188. New passes 21% at fsed 1 to 88% at fsed 8; one zone 68%, two zones 37%.
PICASO misses flux in 372; the new solver leaves a layer > 1% superadiabatic in 120 (PICASO 61).

Median PICASO/new time by Teff (all; new within limits): 900-1200 K 1.6, 2.3; 1300-1500 K 0.96, 1.04; 1600-1900 K 0.55, 0.78; 2000-2400 K 0.45, 0.59.
New faster in 143 of 400. Its 209 unconverged runs (164 at the 40-step cap) take 76% of its time. Not time to equal accuracy: PICASO usually stops outside the limits.
Four workers ran at once: on 12 models rerun alone (`sweep_quiet/`), times were a median 1.8x shorter for both, the ratio 2% lower to 8% higher (median 5% higher),
with the same winner and the same answers in all 12. t900g100 and t900g316 (10 models) start from wrong cloudless solutions.

### Runs that hit the 40-step cap (164 of the 400)

- 88 take large limited steps that never settle, mostly Teff >= 1600 K, fsed 1-3; 78 of these end with level-to-level temperature spikes above 0.1 bar (`spiky_cases.pdf`).
  33 have collapsed limiter steps (mostly <= 1500 K, two zones), 10 sit on a ~1e-5 residual floor (9 within limits), 33 are mixed.
- Not the Jacobian (finite differences agree to about 1%), and not mainly the zone freezing or the per-level limiter: on 10 capped models never freezing passed 0,
  a line search 1; on 8 spiky ones uniform step scaling gave more spikes in most and passed 1, a curvature-damped step removed most spikes but passed the same 1.
- Bad start: t2400g100f1 and t2400g100f2 converge to smooth profiles when followed down from fsed 4 (mostly 5-7 steps per solve); t2100g31f1 converges from its fsed 2 solution.
- Cloud feedback: gain = 1 - (eigenvalue of J_fixed_cloud^-1 J nearest 0). It rises toward 1 as fsed falls: t2300g316f2 0.24, 0.63, 0.69, 0.83 at fsed 6.40, 5.12, 5.05, 4.95;
  t1900g100f1 0.41, 0.45, 0.58, 0.70 at 2.40, 2.20, 2.09, 2.03. A fold extrapolates to 4.91 and 1.97; solves fail at 4.89 and 1.95, short of the targets 2 and 1.
  t1600g1000f1 reaches 0.49 and stops at 1.79; t2200g316f1 and t2100g316f2 also break down (gain not measured). Another branch past the fold has not been ruled out.
- Accepted limitation (user, 2026-12-25): not every cloudy model converges from a cloud-free start. PICASO has the same limitation: from the same starts it
  reports convergence for 213 of 400 (20 within limits), the new solver for 191 (211 within limits). Starting each model from a thinner cloud's solution will not be pursued.
Logs: `logs/stall/`.

## Literature

| code | test |
|---|---|
| Sonora Bobcat, Marley+21 (2107.07434) | flux everywhere within "typically 1e-5" of sigma Teff^4 in the radiative region, then convective adjustment |
| PICASO 3.0, Mukherjee+23 (2208.07836) | flux at midpoints < 5e-3, or max fractional dT < 5e-3; calls total flux = target at all layers "the proof" of convergence |
| Sonora Diamondback, Morley+24 (2402.00758) | no number; averages clouds over iterations; warns some models are not smooth across the grid, "numerical, not physical" |
| PICASO 4.0, Mang+26 (2602.22468) | no number found; smaller T steps; RCB scheme unchanged, result can depend on the first RCB guess; at most one detached zone; stored clouds lag T by one iteration |
| Saumon & Marley 08 (0808.2611) | says a few cloudy models "converged to a poor solution" |
| ATMO 2020, Phillips+20 (2003.13717) | flux balance <= 1e-3 in each level; Drummond+16 (1607.04062) 1e-4 |
| coolTLUSTY, Lacy & Burrows 23 (2303.16295) | 1e-4, 5e-3 in some regions |
| TLUSTY guide, Hubeny & Lanz 17 (1706.01937) | check total flux in the output; > 1% off is not accurate "even if ... formally converged" |
| HELIOS, Malik+17, +19 (1606.05474, 1903.06794) | flux divergence < 1e-7 per layer rather than dT; solution must satisfy stability, local radiative equilibrium and global energy balance; describes a "deceptively" converged case |
| petitCODE, Molliere+15 (1509.07523) | dT < 0.01 K over 60 iterations and emergent flux within 1e-3; failures labelled in the file name |
| Photochem, Wogan+25 (2509.25578) | root solve, repeated until the convective layers no longer change; every layer is tested |
| Exo-REM k26, 2026 (2605.29070) | flags unconverged grid points with three markers (its appendix A.3) and removes them, leaving gaps |
| Robinson & Catling 12 (1209.1833) | RCB from continuity of both temperature and upwelling flux; placing it where the radiative profile becomes unstable does not guarantee flux continuity |

Suggested acceptance test, all with everything recomputed at the final T: flux <= 1e-3 in radiative layers; nabla <= nabla_ad (+ 1%); no downward convection above 1e-3 to 5e-3; first convective layer continuous in flux.
