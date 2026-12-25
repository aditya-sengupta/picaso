# RCB search change (rcb_nlp.py)

Installed 2026-12-24 15:45:16. A process uses the version that was in place when it started. The old file is rcb_nlp_before_change.py here.

## Running at that moment, on the OLD version

```
Thu Dec 24 15:04:34 2026     quick_limiters.py --workers 5 --modes direct corrected --variants pnjlim:0.1 sqrt:0.1 tanh:0.1 pade:0.1 clip:0.1 scale:0.1 cool:0.1 heat:0.1 pnjlim:0.05 sqrt:0.05 pnjlim:0.2 pnjlim:0.4 clip:0.2 tanh:0.2 --out figures/cloudy/limiters/quick_consistent.jsonl
Thu Dec 24 15:33:04 2026     benchmark_cloudy.py --model t2200g1000f2 --solver two --start-level 40
Thu Dec 24 15:36:34 2026     benchmark_cloudy.py --model t1100g316f2 --solver two --start-level 40
Thu Dec 24 15:37:37 2026     full_consistent.py --model t2400g316f4 --mode spice --variant tanh:0.1
Thu Dec 24 15:39:07 2026     full_consistent.py --model t1600g3160f2 --mode spice --variant cond:0.1
Thu Dec 24 15:40:37 2026     full_consistent.py --model t2400g316f4 --mode spice --variant pade:0.1
Thu Dec 24 15:44:46 2026     benchmark_cloudy.py --model t1900g316f2 --solver two --start-level 40
Thu Dec 24 15:44:50 2026     benchmark_cloudy.py --model t2100g316f2 --solver two --start-level 40
```

## Sweep models finished before it (OLD version)

t1500g31f2 t1700g3160f2 t1600g3160f2 t1800g3160f2 t1500g3160f2 t2000g3160f2 t1400g3160f2 t2100g3160f2 t2200g3160f2 t1300g1000f2 t1600g1000f2 t1700g1000f2 t1800g1000f2 t2300g1000f2 t2000g1000f2 t1300g316f2 t2200g316f2 t2100g1000f2 t2300g316f2 t2200g100f2 t2400g316f2 t2300g100f2 t2000g316f2 t900g3160f2 t1200g31f2 t2000g31f2 t1000g3160f2 t1200g3160f2 t1100g3160f2 t2400g3160f2 t2300g3160f2 t900g1000f2 t1300g3160f2 t1100g1000f2 t1000g1000f2 t1900g3160f2 t1200g1000f2 t1900g1000f2 t1500g1000f2 t2400g1000f2 t900g316f2 t1400g1000f2 t1000g316f2 t1400g316f2 t1500g316f2 t1600g316f2 t1200g316f2 t1700g316f2 t1800g316f2 
- 15:46: full solves with pnjlim:0.05 (t1700/t1600/t1800 g3160 f2, t900/t1800 g316 f4) started on the OLD version on purpose, to compare with the other limiter runs.
- 15:56: user stopped the pnjlim:0.05 full solves (t1700g3160f2 had finished; t1600g3160f2 and t1800g3160f2 cut off; t900g316f4, t1800g316f4 never started), the all-limiter screen and the queued sqrt/pnjlim full solves. Only the condensation limiter is evaluated from here.
- 16:00: user asked for the sweep and the RCB-search reruns with the condensation limiter (original Jacobian). The pnjlim/sqrt reruns of the six failure cases were stopped unfinished; the condensation runs of the same six are first in logs/cloudy_sweep_cond/ and all use the NEW search.
- Six condensation runs of the failure cases and the sweep started 16:00:50. pnjlim sweep finished 16:00: 79 of 80 (t1900g3160f2 failed, OLD version).

## Second change, installed 2026-12-25 00:51:34
Reversed RCB verdicts continue the search; s1 is placed again when an open window makes the zone above it unstable; system.cold_start marks solves from the start profile (benchmark_cond.py --warm-only uses plain tanh there). Old file: rcb_nlp_before_2026-12-25.py. Every run in logs/cloudy_sweep_cond_warm/ uses the new file; cloudy_sweep_cond/ and cloudy_sweep_f2/ do not.

## 2026-12-25 01:29:04: fewer solves per boundary, earlier stops, clear-sky Jacobian reuse
- `picaso/rcb_nlp.py` replaced (backup: `logs/rcb_unknown/rcb_nlp_before_search.py`). `_guess_level` and `_root_in_layer` place the boundaries; NEAR_ITS/WILD_ITS stop trial solves sooner; an
  unconverged level next to a known answer falls back to that answer; the clear-sky flux Jacobian in Kzz's tangent is reused while T moves < 2% (`KZZ_FLUX_LAG`, `RCB_KZZ_FLUX_LAG`).
- `benchmark_cond_warm` (36 of 81 models) was stopped just before this and used the 2026-12-25 00:51 version. `benchmark_cond_search` and `iterations/matched` use this one.
- The ten test solves (`jacobian_speed/it`) also used a flux kernel with fused multiply-adds, which is not installed.
- 2026-12-25 01:39: `benchmark_cond_search` paused a few minutes for a timed comparison; the recorded wall times of t2400g316f4, t2000g316f2, t2300g316f2 and t1400g3160f2 include the pause.
- 2026-12-25 02:35: **`benchmark_cond_search` cancelled** (36 of 81 done; t1500g3160f2, t1700g3160f2, t2300g316f2 failed). It and every earlier cloudy sweep (`benchmark`, `benchmark_cond`, `benchmark_cond_warm`) used the clear-sky fluxes for the clouds' Kzz. PICASO uses the cloudy atmosphere's, so their temperatures differ from PICASO's by several percent for that reason alone, and residuals quoted for PICASO's answers in those comparisons (e.g. 28% for t900g316f4) are against the wrong Kzz.
- 2026-12-25 02:40: unused code removed (last version with it: commit bef4731e); checked bit for bit on 3 cloudy, 1 cloudless, 1 irradiated and 1 PICASO solve.
- 2026-12-25 02:45: **cloudy models without a star now use `picaso/rce_free_zones.py`** (called by `solve_rce`): PICASO's Kzz, and zones found with T instead of by a search. Results in `benchmark_free/`. `evaluate` and `accuracy.py` use the same Kzz. With a star, clouds still use the old search and the clear-sky Kzz (warning). The old search also no longer gives up early on a first solve or a refinement, and starts deeper if the first level's refinement fails. Prototype: `free_zones/`.
- 2026-12-25 04:20: two-zone PICASO reference t1700g100f8 (`iterations/reference_fix/`) and timed comparison (`iterations/refcompare/`); see plans/nlp_rcb_picaso_convergence.md.
