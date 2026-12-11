# RCNLP: current formulation (frozen opacities)

What `picaso/rcb_nlp.py::RCNLP` solves, with the settings used in `scripts/free_rcb/nlp_fixed_point.py`
(`--binary 1e-4`).

## Grid and variables

- Levels $k = 0,\dots,N-1$ ($N = 91$, top to bottom) at fixed pressures $P_k$.
- Layers $i = 0,\dots,N-2$, where layer $i$ lies between levels $i$ and $i+1$.
- Variables ($2N-1 = 181$):
  - $y_k = \ln T_k$, the log level temperatures;
  - $c_i \in [0,1]$, the convective indicator of layer $i$ (0 radiative, 1 convective).

## Derived quantities

$$\nabla_i = \frac{y_{i+1}-y_i}{\ln P_{i+1}-\ln P_i},\qquad
\nabla_{\mathrm{ad},i} = G\!\left(\bar T_i, \bar P_i\right),\quad
\bar T_i = \tfrac12(T_i+T_{i+1}),\ \ \bar P_i = \sqrt{P_i P_{i+1}}$$

$G$ is the bicubic spline through the $(\log T, \log P)$ adiabat table (`AdiabatSpline`). It is clamped to the table edges.

The flux residual (`FluxResidual`) uses $t_\mathrm{start}$'s layout, normalized by $\sigma T_\mathrm{eff}^4$:

$$r_0 = \frac{F^{\mathrm{net}}_{\mathrm{level}\,0}(T)}{\sigma T_\mathrm{eff}^4},\qquad
r_k = \frac{F^{\mathrm{net}}_{\mathrm{mid}\,(k-1)}(T)}{\sigma T_\mathrm{eff}^4}\ \ (k\ge1),\qquad
F^{\mathrm{net}} = r_{\mathrm{faci}}F_\mathrm{IR}(T) + r_{\mathrm{facv}}F_\mathrm{vis} - \sigma T_\mathrm{eff}^4$$

The opacities and chemistry are computed once, at the starting profile, and then held fixed. $F_\mathrm{vis}$ is also fixed at its starting value, as in $t_\mathrm{start}$. The Jacobian $\partial r/\partial y$ is the forward difference used by $t_\mathrm{start}$: a step of $\max(10^{-4}T_k, 3\,\mathrm K)$ per level, which costs $N$ `get_fluxes` calls.

Each residual row is assigned a layer by $\ell(0) = 0$ and $\ell(k) = k-1$. Layer weights are $w_i = \Delta\ln P_i / \sum_j \Delta\ln P_j$.

## Problem

$$\min_{y,\,c}\ \ \sum_{i=0}^{N-2} w_i\, c_i^2$$

subject to

| block | rows | constraint | value used |
|---|---|---|---|
| (S) Schwarzschild | $N-1$ | $\nabla_i - \nabla_{\mathrm{ad},i} \le s_S$ | $s_S = 3\times10^{-3}$ |
| (M) monotone indicators | $N-2$ | $c_{i+1} - c_i \ge 0$ | |
| (F) radiative balance | $N$ | $-\varepsilon_F \le (1-c_{\ell(k)})\,r_k \le \varepsilon_F$ | $\varepsilon_F = 5\times10^{-3}$ |
| (A) convective = adiabatic | $N-1$ | $c_i\,(\nabla_{\mathrm{ad},i} - \nabla_i) \le \varepsilon_A$ | $\varepsilon_A = 10^{-3}$ |
| (B) binary indicators | $N-1$ | $c_i\,(1-c_i) \le \varepsilon_B$ | $\varepsilon_B = 10^{-4}$ |
| (Sm) smoothness, optional | $N-2$ | $\lvert y_{k+2} - 2y_{k+1} + y_k\rvert \le s$ | off |

and bounds

$$\ln T_\mathrm{min} \le y_k \le \ln(10^4\,\mathrm K),\qquad 0 \le c_i \le 1,\qquad c_0 = 0,\qquad c_{N-2} = 1.$$

Solver: IPOPT through cyipopt, with a limited-memory (L-BFGS) Hessian. All constraint Jacobians are analytic except $\partial r/\partial y$.

## Under review: squared-residual penalty

Add a penalty on the radiative rows' residuals to the objective:

$$\min_{y,\,c}\ \ \sum_i w_i c_i^2 \;+\; \lambda \sum_{k=0}^{N-1} (1-c_{\ell(k)})^2\, r_k(T)^2$$

Points to weigh:

1. **Without it the objective is flat in $y$.** With (B) active the indicators are pinned at 0 or 1, so nothing in the objective depends on temperature. $T$ is then fixed only by (F)'s band, which barely constrains the optically thin upper layers: the residual changes by about $2\times10^{-4}$ per unit of $\ln T$ at level 0, versus about $10$ at level 77.
2. **$\lambda$ trades boundary depth against flux balance.** Moving the boundary up one layer lowers the first term by $w_i \approx 0.01$. At PICASO's solution the penalty sum $\sum r_k^2$ is about $10^{-4}$. If $\lambda$ is too large, the optimizer can move the boundary up to improve the balance. That is the RCB-46-versus-73 effect from the write-up. If the first term should strictly dominate, $\lambda\cdot\Delta(\sum r^2)$ has to stay below about $0.01$ for any one-layer move.
3. **Curvature.** The penalty's Hessian is close to $2\lambda J^\top J$, with condition number about $10^{12}$, the square of the Jacobian's $10^6$. L-BFGS will converge slowly along the top-of-atmosphere direction. We already compute $J$, so the Gauss–Newton Hessian could be passed to IPOPT exactly; for the constraints, the limited-memory approximation would stay.
4. **Alternative: two phases.** Use the NLP only to choose the indicators. Then round $c$ and solve $r_k = 0$ on the radiative rows with the boundary held fixed, which is a square Newton system like $t_\mathrm{start}$'s. This keeps the deep-boundary objective lexicographic, at the cost of no longer being a single solve.
