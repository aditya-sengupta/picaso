# Plan: full-space NLP radiative-convective solver in PICASO

## Context

`~/writing/mixing_length_and_rcb.tex` proposes replacing PICASO's greedy RCB search with one nonlinear program. Today PICASO does this: guess the RCB, run Newton–Raphson in the radiative layers (`t_start`), check for superadiabatic layers, move the RCB up a layer, and repeat (`profile`/`find_strat`). The proposal is to solve for the whole temperature structure at once, along with a continuous "convective indicator" `c_i ∈ [0,1]` for each layer. The objective pushes the RCB as deep as possible. The constraints enforce flux balance in radiative layers, Schwarzschild stability everywhere, and an adiabatic lapse rate in convective layers.

This works with IPOPT on a toy problem (`scripts/free_rcb/cvxpy_to_cyipopt.py`, `ipopt_test.py`). The goal now is to replace the toy flux with PICASO's real two-stream `get_fluxes` and the real adiabat table, so that it reproduces a known PICASO/Bobcat solution: Teff=1000 K, g=1000 m/s², 91 levels, RCB at index 73. It should also be easy to try other objectives, since the doc treats the right objective as an open question.

## Approach

### New module: `picaso/rcb_nlp.py`

It reuses the existing machinery without changing `t_start`/`profile`.

**1. `FluxResidual` class: the radiative part, with frozen opacities**
- Constructor takes the outputs of `climate.calculate_atm(bundle, opacityclass)` (`OpacityWEd, OpacityNoEd, ScatteringPhase, Disco, Atmosphere, holes`) plus `Opagrid`, `F0PI`, `rfaci`, `rfacv`, `tidal`.
- `residual(T)`: calls `climate.replace_temp(Atmosphere, T)` and then `climate.get_fluxes(...)` (`picaso/climate.py:1684`). It builds the same vector `t_start` uses (`climate.py:~1000-1050`): the top-level `flux_net[0]` followed by the layer-midpoint values `rfaci*flux_net_ir_layer + rfacv*flux_net_v_layer + tidal`. The vector is normalized by `|tidal[0]|` (σTeff⁴), giving length N.
- `jacobian(T)`: a dense forward-difference Jacobian, perturbing one column at a time with `del_t = max(1e-4*T, 3.0)` as in `t_start`. That is N+1 `get_fluxes` calls, roughly 91×40 ms ≈ 4 s.
  - Results are cached by a hash of `x`, because IPOPT asks for the constraints and the Jacobian at the same point.
  - The reflected/visible part is computed once and held fixed while perturbing, as in `t_start` (only the IR is recomputed).
  - Later speedup, behind a flag: Broyden rank-1 updates between full finite-difference refreshes.

**2. Adiabat: a smooth `grad_ad(T, P)`**
- `did_grad_cp` (`climate.py:494`) is piecewise bilinear, so its derivatives jump at table nodes, which is bad for IPOPT.
- Instead, build a `scipy.interpolate.RectBivariateSpline` (cubic) on `AdiabatBundle.t_table / p_table / grad`. Evaluate it at layer means, the same way `convec` (`climate.py:567`) uses `tbar` (average T) and `pbar` (geometric-mean P). Its analytic partial derivatives give the Jacobian.
- Check it against `did_grad_cp` at the table nodes.
- The code must not assume anything about this specific table, as the doc requires. It only needs some (t_table, p_table, grad).

**3. `RCNLP` class: the cyipopt problem (port of `ipopt_test.py`)**
- Variables: `x = [ln T (N levels), c (N-1 layers)]`. Using ln T fixes the scaling and makes the lapse rate linear: `∇_i = Δln T / Δln P`.
- Bounds: `ln Opagrid.tmin ≤ ln T ≤ ln Opagrid.tmax` and `0 ≤ c ≤ 1`. Optional pins: `c_top = 0` (there is always a radiative top) and `c_bottom = 1` (there is always a convective base).
- Constraints, one block each, with a `jacobianstructure` so the sparse blocks stay sparse:
  1. Schwarzschild: `∇_i − ∇ad_i ≤ 0`.
  2. Monotone indicators: `c_{i+1} − c_i ≥ 0`. This is behind a flag (`allow_detached=False`) so detached zones can be allowed later.
  3. Radiative balance: `−tol ≤ (1 − c_i)·F_i(T) ≤ tol`, with `tol ≈ tolf = 5e-3`, matching `t_start`. The bound is linear in the residual rather than squared as in the toy, which keeps the problem better conditioned. The mapping from F (N rows: top level plus midpoints) to the indicators (N−1 layers) must be checked: the top-level row is tied to `c_0`.
  4. Convective layers are adiabatic: `c_i·(∇ad_i − ∇_i) ≤ δ`, with a small δ.
  5. Optional smoothness bound `|Δ²ln T| ≤ s`, off by default.
- Objective: a pluggable callable plus its gradient.
  - Default: `Σ w_i c_i²` with `w_i = Δln P_i / Σ Δln P`. This is the toy objective, made independent of the grid spacing as the doc asks.
  - Alternatives in the same registry: the unweighted toy version, and the p-norm subadiabaticity `−Σ w_i (∇ad_i − ∇_i)^p`.
- IPOPT options: `hessian_approximation='limited-memory'` (no Hessian of the flux is available), `mu_strategy='adaptive'`, and a warm start.

**4. Outer loop: refresh chemistry and opacities**
- Opacities and chemistry depend on T, but `t_start` holds them fixed during the inner solve. The NLP will work the same way:
  - Solve the NLP with frozen opacities.
  - Call `calculate_atm(bundle, opacityclass)` at the new T. For chemical equilibrium this means `bundle.add_pt` and `premix_atmosphere` as in `profile`.
  - Re-solve from a warm start, stopping when `max|ΔT|/T` drops below a threshold (`convt`-like).
- Self-consistent virga clouds and disequilibrium chemistry are out of scope for v1. The outer loop is the hook where they would be added later.

**5. Entry point**
- Put the setup inside `inputs.climate()` (`picaso/justdoit.py:5089-5300`) into a helper, `_climate_setup(opacityclass, ...)`, which returns Opagrid, AdiabatBundle, tidal, CloudParameters, F0PI, rfaci, rfacv, pressure and TEMP1.
  - `climate()` then calls this helper. This is the only change to existing code, and it does not change behaviour.
- Add `inputs.climate_nlp(opacityclass, objective='weighted_sq', allow_detached=False, ipopt_options=None, warm_start=None)`. It calls `_climate_setup` and then `rcb_nlp.solve(...)`.
  - It returns a dict with the same keys as `climate()`: `temperature`, `pressure`, `dtdp`, fluxes, and the `cvg` flag. It also adds `convective_indicators`, `rcb_index` (first layer with `c > 0.5`) and IPOPT stats.
  - Because the keys match, scripts such as `scripts/inspect_tp.py` can plot either output.
- An equivalent `nstr` is derived from `c`, so the result can be passed to the existing `climate()` as a refinement or check.

### Scripts: `scripts/free_rcb/`
- `nlp_bobcat_1000.py` sets up the same case as `scripts/utildev/bobcat_getfluxes.py` and `solution_family.py`. It runs `climate_nlp` and compares the result with `climate()` and the Bobcat profile.
- `nlp_objective_sweep.py` runs each objective in the registry and reports the RCB, the worst flux residual and the run time. It also overlays the PICASO solution family from `inspect_solution_family.py`, to show whether the NLP picks RCB 73 or something like 46.

## Order of work
1. `FluxResidual` and `grad_ad` spline, with unit checks (see Verification). Nothing about the optimizer yet.
2. `RCNLP` with frozen opacities, warm-started from PICASO's converged T and a matching step in c. It should stay at the solution. Then start it cold, from an isothermal 500 K profile with a sigmoid c centred at index 83.
3. Outer opacity/chemistry loop, then `_climate_setup` refactor and `climate_nlp`.
4. Objective sweep and Broyden Jacobian speedup.
5. Later: irradiated cases (`rfacv > 0`), `allow_detached=True`, and hooking clouds into the outer loop.

## Critical files
- New: `picaso/rcb_nlp.py`, `scripts/free_rcb/nlp_bobcat_1000.py`, `scripts/free_rcb/nlp_objective_sweep.py`, `nlp_rcb_solver_plan.md`
- Modified: `picaso/justdoit.py` (`_climate_setup` helper and `climate_nlp`)
- Reused unchanged: `climate.get_fluxes`, `calculate_atm`, `replace_temp`, `did_grad_cp`/`convec` (reference only), and the `t_start` residual layout. `scripts/free_rcb/ipopt_test.py` is the template for the cyipopt class.
- Dependency: `cyipopt`, which the toy scripts already use. Add it as an optional import in `rcb_nlp.py` with a clear error if it is missing.
- Environment: conda env `picaso_nlp`, a clone of `picaso4` plus conda-forge `cyipopt`/`ipopt`. `picaso4` is left unchanged.

## Verification
1. **Residual check:** plug in PICASO's converged T for Teff=1000 K, g=1000. In the radiative layers (above index 73), `FluxResidual.residual` should be at or below 5e-3. Its finite-difference Jacobian columns should match `t_start`'s `A` matrix for the same `del_t`.
2. **Adiabat check:** the spline `grad_ad` should be within about 1e-3 of `did_grad_cp` at random (T, P) points in the table range.
3. **Fixed point:** warm-started at the PICASO solution, IPOPT should finish with `status 0`, T should change by less than 1%, and the RCB should stay at 73.
4. **Cold start:** starting from an isothermal 500 K guess, the RCB should land within ±2 layers of 73. The T(P) profile should be within a few percent of PICASO and Bobcat, every layer should satisfy Schwarzschild, and c should be close to 0 or 1. Record wall time next to `climate()`.
5. **Regression:** `climate()` gives identical output before and after the `_climate_setup` refactor, using the same script and comparing `temperature` arrays with `np.array_equal`.
