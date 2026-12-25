# Limiting functions for the cloudy limited Newton

Status: 2026-12-24, branch `nlp`. Follows `nlp_rcb_clouds.md` §3 (limited Newton). The limiter study swapped the limiting function or the Jacobian at run time. Its scripts were in `scripts/free_rcb/` (since removed; commit bef4731e has them), logs in `logs/limiters/`, results in `figures/cloudy/limiters/`.

## Question

With self-consistent clouds, plain Newton fails: the cloud makes the flux residual r(T) change abruptly. The solver evaluates chemistry, opacities and cloud at a limited temperature v = exp(L(x, ln v_old)), x = ln T, and adds the correction r(v) + J_v (e^x − v), as SPICE does. L is SPICE's logarithmic compression of moves larger than δ = 0.1 in ln T. That form comes from the diode, so: does another limiter work better, does a Jacobian that includes the limiter's derivative help, and is there a limiter that follows from the cloud physics?

## Limiters

d is a level's requested move in ln T, u = |d|/δ. Every function leaves |d| ≤ δ alone, except `scale`. In every case the per-level δ still shrinks by half when a level reverses direction, and levels cycling across a jump are frozen.

| name | limited move | note |
|---|---|---|
| pnjlim | δ(1 + ln u) | the current default (δ = 0.1). Only SPICE's logarithmic branch, so it is continuous with a continuous slope; SPICE's own function is not continuous |
| sqrt | δ(2√u − 1) | |
| tanh | δ(1 + tanh(u − 1)) | at most 2δ |
| pade | δ(2 − 1/u) | at most 2δ |
| clip | δ | hard cap |
| scale | whole profile's step scaled by one factor, then capped | |
| cool / heat | pnjlim, with 4δ allowed in the other direction | |
| none | d | plain Newton |
| cond | see "The condensation limiter" | |

`name:0.05` means δ = 0.05.

## Jacobian schemes

- **spice** (the solver's): residual r(v) + J_v(e^x − v), Jacobian J_v diag(e^x), i.e. v is held fixed when differentiating. The limiter's own slope L' cancels to first order; only a second-derivative term is dropped.
- **direct**: residual r(v(x)) with its exact Jacobian J_v diag(v) L'. No correction term.
- **corrected**: the spice residual with its exact Jacobian, J_v diag(e^x) + H diag(v) L', where H = derivative of J_v along e^x − v. It costs one more Jacobian per limited iteration.

Checks: L' against finite differences, better than 1e-8 for all functions. Total Jacobians at a real limited iterate against finite differences along two smooth directions: direct 0.2–0.4% error; corrected 0.1–0.3%, against 2–4% with v held fixed. Along a localized direction every version is off by 2–4%.

On the course's two-diode circuit with pnjlim: spice converges in 7 iterations; corrected gives the same answer in 28; direct has not converged after 101.

## Screen: five hard solves of one model

Five solves at fixed RCB from the search on t2400g316f4 (Teff 2400 K, g 316 m/s², fsed 4), each restarted from the profile the saved solve started from. These were chosen as solves where limiting was active on most iterations in the saved pnjlim:0.1 run. Tolerance max|G| < 1e-4. C = converged; J = stopped on a jump of the cloud with the exact residual still above 1e-4; F = failed (stalled or left the physical range).

| limiter | spice C/J/F | direct C/J/F | corrected C/J/F |
|---|---|---|---|
| cond:0.1 | 3/0/2 | not run | 0/0/5 |
| pnjlim:0.1 (default) | 2/0/3 | 0/0/5 | 0/0/5 |
| pnjlim:0.05 | 2/1/2 | not run | not run |
| sqrt:0.1 | 2/2/1 | 0/0/5 | 0/0/5 |
| tanh:0.1 | 1/1/3 | 0/0/5 | 0/0/5 |
| pade:0.1 | 1/1/3 | 0/0/5 | 3 of 5 run: 0/0/3 |
| clip:0.2, scale:0.1, tanh:0.2 | 1/0/4 each | not run | not run |
| pnjlim:0.2 | 0/1/4 | not run | not run |
| clip:0.1, cool, heat, pnjlim:0.4 | 0/0/5 each | not run | not run |
| none | 0/0/5 | 0/0/5 | 0/0/5 |

cond's three answers agree with other limiters' answers to 3e-4 or better in T. Many failures end in a division by zero in PICASO's Kzz: a level at the 52 K floor above one near 5200 K. That follows from the solve blowing up and is not its cause.

This is one model and five solves, so a difference of one solve between limiters is weak evidence.

## How far the linearization holds

At the saved t2400g316f4 solution (`linearization_range.py`, `linearization_scaling.py`; logs `trust*.log`, `scale_*.log`), one level's ln T is moved and r compared with its linear prediction. Error = max|r − r_lin| / max|linear change|.

| move in ln T | clear layer (level 58) | cloud layer (level 22) |
|---|---|---|
| 1e-5 | < 0.5% | < 0.5% |
| 3e-4 | < 0.5% | 10% |
| 1e-3 | ≤ 1% | 37–40% |
| 3e-3 | 1% | 320–340% |
| 1e-2 | 2–3% | 500% |
| 3e-2 | 6–8% | 470–520% |

- The Jacobian is right (errors vanish for tiny moves), but in the cloud its range is tiny. The error first grows in proportion to the move, i.e. curvature, ~100 times stronger than in the clear layer.
- There are also jumps. For a smooth 10-level-wide bump at level 22, cooling by 1e-4 gives a 1% error and by 3e-4 gives 91%, an abrupt change of r by ~4e-5. The cause of individual jumps was not traced; layers crossing a condensation curve and the cloud code's changing sublayer count are candidates.
- Layers 10–40 lie within about one RT/L of a condensation curve, and there a 1% move is mispredicted by 40–500%. Below level 55 it is 2–3%.

## The condensation limiter

The diode current goes as exp(V/V_t), which is why V_t = kT/q sets SPICE's limit. The saturation vapor pressure goes as exp(−L/RT), so near a condensation curve the matching scale in ln T is RT/L = 1/(d ln p_sat/d ln T): 0.017–0.041 for MgSiO3, Mg2SiO4, Fe and Al2O3. Moves are measured in a stretched coordinate y,

    dy/d(ln T) = 1/δ + K Σ_s exp(−|z_s|)/(RT/L)_s,    z_s = (ln T − ln T_c,s)/(RT/L)_s,

and capped by tanh in y (free up to one unit, at most two). Moves are tight near a curve and unchanged away from it. K = 0 is exactly the tanh limiter, so tanh:0.1 is the control. K = 1 was not tuned. Checked: slope to 5e-9, monotone, never overshoots the request.

## Full solves

Complete RCE solves (two-zone search from our cloudless solution). All converged runs below reach the saved solution's zones, with temperatures within 1e-7, except t1600g3160f2 with cond:0.1 (2.2e-4; that solution sits on a jump).

Newton iterations / Jacobians / solves at fixed RCB. All with the original (spice) Jacobian unless marked corrected. – = not run or cut off (the pnjlim:0.05 runs of t1600g3160f2 and t1800g3160f2 were stopped by hand, not failures). t2400g316f4 with pnjlim:0.05 and sqrt:0.05 also ran; no other model did except t1700g3160f2. The hard solves of the screen come from the t2400g316f4 pnjlim:0.1 run, so that model is not an independent test; the g3160 models are.

| limiter | t2400g316f4 | t900g316f4 | t1800g316f4 | t1700g3160f2 | t1600g3160f2 | t1800g3160f2 |
|---|---|---|---|---|---|---|
| pnjlim:0.1 (last four: from the 80-model sweep, solves not listed) | 202 / 205 / 18 | 84 / 71 / 25 | 28 / 22 | 94 / 88 | 83 / 90 | 60 / 57 |
| pnjlim:0.05 | 75 / 73 / 11 | – | – | 72 / 94 / 12 | – | – |
| sqrt:0.1 | 168 / 172 / 16 | 85 / 71 / 25 | 26 / 21 / 9 | – | – | – |
| sqrt:0.05 | 345 / 344 / 39 | – | – | – | – | – |
| tanh:0.1 | 164 / 166 / 16 | 87 / 73 / 25 | 28 / 22 / 9 | – | – | – |
| pade:0.1 | 189 / 195 / 18 | 99 / 90 / 27 | 29 / 21 / 9 | – | – | – |
| cond:0.1 | 84 / 84 / 11 | 136 / 128 / 28 | 30 / 29 / 9 | 53 / 50 / 10 | 177 / 190 / 13 | 40 / 37 / 9 |
| sqrt:0.1, corrected | not finished at the time cap (182 iterates) | 135 / 183 / 28 | 30 / 28 / 9 | – | – | – |
| tanh:0.1, corrected | not finished at the time cap (177 iterates) | 90 / 99 / 25 | 27 / 24 / 9 | – | – | – |
| pade:0.1, corrected | not finished at the time cap (177 iterates) | 92 / 105 / 27 | 29 / 25 / 9 | – | – | – |

## Caveats

- Wall times are not compared: the runs shared efficiency cores with other jobs. Newton iterations and Jacobians are deterministic.
- The RCB search treats a solve that fails to converge like an RCB that is too deep, so an unreliable limiter costs extra solves and could in principle mislead the search. In all completed full runs it recovered.

## Performance results (added 2026-12-25; from saved runs, nothing rerun)

**All sweeps and limiter runs in this file used Kzz from the clear-sky fluxes. PICASO uses the cloudy atmosphere's.** They compare our own solver versions with each other fairly, but not with PICASO. Which limiter is best has not been retested with PICASO's Kzz.

### Condensation limiter against pnjlim, 80 models (fsed 2, Teff 900-2400 K)

With the same search for both limiters (27 models, g <= 100), cond needs a median 1.33 times the Jacobians and is cheaper in 3. The two sweeps differ in more than the limiter: pnjlim's early models used the older RCB search, and the condensation sweep the newer one (VERSIONS.md). Wall times shared the machine with other jobs. Output of `compare_sweeps.py`:

```
t2400g3160f2   | clean      J 133 nc  2   250s rc -4e-03 [63, 89, 0, 0]    | clean      J 106 nc  0   122s rc -4e-03 [63, 89, 0, 0]    | dT 2.9e-08%
pnjlim {'clean': 52, 'failed': 1, 'jump': 3, 'r>0': 21, 'r>0 >5%': 3} failed solves 262
cond {'clean': 54, 'failed': 4, 'jump': 3, 'r>0': 16, 'r>0 >5%': 2, 'unresolved': 1} failed solves 179
both finished: 75 models, Jacobians 10987 -> 10736, median ratio 1.19, cond cheaper 21, dearer 53; wall 17066 -> 12544 s
no failed solves in either: 29 models, Jacobians 1849 -> 2185, median ratio 1.23, cond cheaper 2, dearer 26; wall 3058 -> 2670 s
pnjlim had failures: 38 models, Jacobians 8586 -> 7432, median ratio 0.99, cond cheaper 19, dearer 19; wall 13072 -> 8557 s
pnjlim none, cond some: 8 models, Jacobians 552 -> 1119, median ratio 2.25, cond cheaper 0, dearer 8; wall 937 -> 1317 s
pnjlim < 60 Jacobians: 26 models, Jacobians 838 -> 1111, median ratio 1.32, cond cheaper 4, dearer 21; wall 1153 -> 1276 s
pnjlim 60-200: 32 models, Jacobians 3799 -> 5350, median ratio 1.20, cond cheaper 7, dearer 25; wall 5920 -> 6319 s
pnjlim >= 200: 17 models, Jacobians 6350 -> 4275, median ratio 0.97, cond cheaper 10, dearer 7; wall 9993 -> 4949 s
same zones 71 of 75 ; T within 0.1%: 72
Teff 900-1300: 22 models, Jacobians 3395 -> 4711, median ratio 1.17, cond cheaper 2, dearer 20; wall 5774 -> 5719 s
Teff 1400-1800: 25 models, Jacobians 1985 -> 3029, median ratio 1.30, cond cheaper 4, dearer 21; wall 2583 -> 3514 s
Teff 1900-2400: 28 models, Jacobians 5607 -> 2996, median ratio 0.92, cond cheaper 15, dearer 12; wall 8709 -> 3310 s
```

By the solver's own consistency test (layers cut by the RCB excluded): pnjlim 62 of 80 consistent (17 inconsistent, 1 failed); condensation 61 (15 inconsistent, 4 failed). So no clear advantage in reliability.

### Cost of the search (condensation sweep, 2,152 solves, 15,339 iterations)

- Iterations follow the number of solves the RCB search makes (correlation 0.89), not iterations per solve (0.11). Two-zone searches take a median 48 solves against 10 for one zone; they are 30 of 80 models and 66% of iterations.
- Failed solves: 8% of solves, 23% of iterations. Solves that never limit average 3.8 iterations, those that do 9.1; the residual typically falls 11-fold per iteration without limiting, 2-fold with it.
- One Jacobian: 57% flux derivatives of the cloudy atmosphere, 30% those of the clear atmosphere (for Kzz only), 9% gas opacity, 4% the rest.

### New RCB search (boundaries placed by interpolation, failing solves stopped earlier, clear-sky derivatives reused)

32 models finished with both the previous and the new search, same limiter. Newton iterations 5316 -> 3788, Jacobians 4967 -> 3542; median ratio per model 0.73 and 0.73; fewer Jacobians in 27 of 32. Wall 6625 -> 4446 s, shared machine, so only indicative. T differs by more than 0.1% in 5 and more than 1% in 2 (largest 1.8%). The rerun was cancelled at 36 of 81; 3 of the 36 failed (t1500g3160f2, t1700g3160f2, t2300g316f2), so these pairs are only models that finished.

### Free convective zones, with PICASO's Kzz (`picaso/rce_free_zones.py`)

T and the zones are solved together in one Newton iteration (a linearized complementarity problem), without a search. It uses plain tanh limiting; adding the condensation term made it fail. Both codes use the same fast flux and Jacobian kernels, start from the same cloudless solution, and exclude compilation. Iterations are Newton steps (new) and opacity updates (PICASO).

| model | PICASO time, its | free zones time, its | PICASO errors: flux / unstable / convective | free zones errors |
|---|---|---|---|---|
| t900g316f4 | 13.7 s, 35 | 7.0 s, 14 | 3.7e-3 / 0 / 5.5e-2 | 3.5e-9 / 0 / 3.9e-3 |
| t900g31f2 | 17.7 s, 44 | 14.5 s, 24 | 2.0e-2 / 0 / 2.1e-2 | 4.0e-9 / 1.8e-3 / 0 |
| t1300g316f4 | 7.6 s, 14 | 16.3 s, 24 | 8.9e-2 / 1.7e-1 / 1.4e-1 | 4.3e-10 / 3.7e-4 / 2.0e-3 |

Errors, with the cloud recomputed at the final T: largest flux imbalance in radiative layers (of sigma Teff^4), largest nabla - nabla_ad there, largest downward convective flux (of sigma Teff^4). PICASO's timings are from a quiet machine; the free-zone ones ran three at a time except t900g316f4, which ran beside one other solve.

It converged on 5 of 12 models (those above, t900g1000f2, and t1000g100f3, whose run was printed but not saved). t1000g100f2 settles with zones off by 0.87%, above the 0.5% limit. t1200g3160f2, t1500g1000f2, t1700g3160f2, t1800g316f2, t2100g1000f2 and t2400g316f2 had not converged after 40 iterations. PICASO itself does not converge on t1200g3160f2 (76 iterations); it was not run on the other failures. The older search converged on these six in at least one sweep, with the clear-sky Kzz.
