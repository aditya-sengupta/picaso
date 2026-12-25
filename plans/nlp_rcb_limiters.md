# Limiting functions for the cloudy limited Newton

Status: 2026-12-24, branch `nlp`. Follows `nlp_rcb_clouds.md` §3 (limited Newton). `picaso/` is unchanged; everything here swaps the limiting function or the Jacobian at run time. Scripts are in `scripts/free_rcb/`, logs in `logs/limiters/`, results in `figures/cloudy/limiters/`.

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
| cond:0.1 | 3/0/2 | not run | 1 of 5 run: 0/0/1 |
| pnjlim:0.1 (default) | 2/0/3 | 0/0/5 | 0/0/5 |
| pnjlim:0.05 | 2/1/2 | not run | not run |
| sqrt:0.1 | 2/2/1 | 0/0/5 | 0/0/5 |
| tanh:0.1 | 1/1/3 | 0/0/5 | 0/0/5 |
| pade:0.1 | 1/1/3 | 0/0/5 | 2 of 5 run: 0/0/2 |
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

Complete RCE solves (two-zone search from our cloudless solution). All converged runs below reach the saved solution's zones, with temperatures within 3e-8.

RESULTS_TABLE

## Caveats

- Wall times are not compared: the runs shared efficiency cores with other jobs. Newton iterations and Jacobians are deterministic.
- The RCB search treats a solve that fails to converge like an RCB that is too deep, so an unreliable limiter costs extra solves and could in principle mislead the search. In all completed full runs it recovered.
