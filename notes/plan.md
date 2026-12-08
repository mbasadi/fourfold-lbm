# Plan

| Step | Work | Status |
| --- | --- | --- |
| 1 | Exact rest condition, fifth-order expansion, Lambda-only property | Closed form derived and checked; written in manuscript Secs. II-III |
| 2 | From the exact equations to the drop shape a4(Lambda) | In progress: exact steady equations with flow (Prop. 1), flat-interface theorem (Prop. 2), slab scans done; shape theory open |
| 3 | (Lambda, R) map with TRT: 13 Lambda values x R = 13, 20, 26, 40, four radii each | Done on AWS (c7a.8xlarge, ~55 min, 216 runs; data/map1/) |
| 4 | Force-stencil (FORCE_STENCIL=6,8) and Guo-variant controls at Lambda = 1/10 | Not started |
| 5 | Second force model (free energy or another pseudopotential) and one 3D check of the zero | Not started |

## Notes on step 1

- Pair variables p, m for (i, ibar); eliminating p gives
  `[1 - 2(c-1)(Lambda - 1/4)] m = (s/w-)(1 + (c-1)/w+) - (w rho/w-) sinh D`, c = cosh D.
- With 1/w- = q + 1/2, the q-independent part of `sum e m + F/2` cancels identically; the
  rest is (q + 1/2) times the closed form. So the condition is exact and Lambda-only.
- Prior art: Ginzburg, Verhaeghe & d'Humieres (2008) show TRT steady states are parametrized
  by Lambda in general. Our contribution is the closed form for the forced rest state and its
  anisotropic expansion, not the Lambda-only property itself.
- Series: `2T/(1-4LT^2) = D + (L - 1/12) D^3 + (L^2 - L/4 + 1/120) D^5 + ...`,
  `1/(1-4LT^2) = 1 + L D^2 + L(L - 1/6) D^4 + ...`.

## Next for step 2

- Zeroth order: the flat interface. Lean result: at tau = 1 an axis-normal interface is at rest
  iff `P_n = rho_n/3 + (G/12) psi_n (psi_{n+1} + psi_{n-1})` is constant. Generalize to any
  Lambda using the closed form (in 1D the condition is a scalar recurrence).
- First order in curvature: project the M5 term on cos 4 theta; obtain N4 and decide between
  displacement (N4 ~ 1/R^2) and tension (N4 ~ 1/R).

## Step 2 progress (2026-11-24)

**Correction.** The first version of the rest condition used momentum only. A steady state
also needs mass consistency (the populations must sum back to rho). Without it the staggered
(Nyquist) modes are free, which is why a first flat-interface solver returned nonsense.

**Proposition 1 (exact steady equations, with flow).** With q = tau- - 1/2, J = j/q,
S_i = (even Guo part)/q, E_i = quadratic equilibrium, T_i = tanh(e_i.grad/2):

    r_i = [3 e_i.(F + J) - 2 T_i (rho + E_i/w_i) - 2 Lambda T_i S_i/w_i] / (1 - 4 Lambda T_i^2)
    momentum: sum_i w_i e_i r_i = J        mass: sum_i w_i T_i r_i = 0

Exact (`theory/steady_symbolic.py`); holds to 2e-15 on a converged 2D drop
(`theory/steady_check.py`). Only E_i (order u^2) breaks the Lambda-only dependence; dropping it
leaves a residual of 1e-4 of the force. So the shape is a function of Lambda and the flow scales
as 1/nu at fixed Lambda.

**Proposition 2 (flat interfaces).** Axis-normal: static iff rho_{n+1} - rho_n = (3/2)(F_n + F_{n+1}),
for every Lambda (extends the Lean tau = 1 result). Diagonal: no static state for any Lambda or
force law (momentum and mass would need 2 T_1 = T_2). Slabs confirm (`data/slab_bgk.txt`,
`data/slab_trt.txt`): axis slabs reach |u| ~ 1e-13 with Lambda-independent plateaus; diagonal
slabs keep a normal flow ~1e-2 (scaling as 1/nu at fixed Lambda) and a Lambda-dependent vapor
plateau.

| Lambda | 0.04 | 0.09 | 0.10 | 0.1225 | 0.25 | 0.5625 | 2.25 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| diagonal slab rho_v | 0.04853 | 0.05371 | 0.05401 | 0.05471 | 0.05701 | 0.05984 | 0.06453 |
| drop mean a4 R | -0.0327 | -0.0072 | -0.0032 | 0.0055 | 0.0405 | 0.0864 | 0.1572 |

(axis slab rho_v: 0.05557-0.05692 band, independent of Lambda.) From Lambda = 0.09 to 2.25 the
drop amplitude rises about 15 per unit of diagonal rho_v; at Lambda = 0.04 the ratio is 5. So the
diagonal interface tracks the drop deformation but is not the whole story.

**Reading.** All the relaxation dependence of the drop shape enters through non-axis orientations,
which cannot be static and carry a steady flow. The drop's fourfold circulation is this flow.

## Next for step 2

1. Flat interfaces at other rational orientations, e.g. normal (2,1): same 1D reduction, steady
   states with flow. Gives the orientation dependence of the interface state for each Lambda.
2. A 1D steady solver for Prop. 1 (unknowns rho_n, J_n), to get flat interfaces at any Lambda
   without running the LBM (and below the LBM stability limit).
3. Connect to the drop: an orientation-dependent interface offset delta(theta) (displacement
   mechanism, a4 R constant) versus an orientation-dependent load (a4 growing with R). The rise of
   a4 R at R = 80 in the parent repo's scan may be the second.

## Step 2 progress, continued (2026-11-24, evening)

**The Lambda = 1/10 zero holds only near R = 13.** Mean a4 R (data/rscale.txt):

| Lambda (BGK tau) | R ~ 13 | R ~ 26 |
| --- | --- | --- |
| 0.0625 (0.75) | -0.020 (box 64), -0.017 (box 128) | -0.070 |
| 0.10 (0.816) | -0.003 | -0.039 |
| 0.25 (1.0) | 0.041 | ~0.04 (flat to R = 40 in the parent repo) |
| 2.25 (2.0) | 0.157 | 0.219 |

So a4 R ~ A(Lambda) + B(Lambda) R^2: a displacement part and a load part. Two-radius estimates:
B = -1.0e-4 (0.0625), -5e-5 (0.1), ~0 (0.25), +1.2e-4 (2.25); A ~ 0 (0.0625), 0.006 (0.1),
0.04 (0.25), 0.14 (2.25). Box size matters little.

**Flat-interface bands** (`theory/flat1d.py`, `theory/bands.py`, `data/bands.json`). The 1D
solver reproduces an LBM diagonal slab to 4e-12 in density and 3e-14 in velocity
(test). Axis band of vapor densities 0.0556-0.0570 for every Lambda; diagonal and (2,1) bands are
narrow and move with Lambda (table in manuscript Sec. IV). All orientations compatible for
0.16 <~ Lambda <~ 0.25; diagonal and (2,1) cross at Lambda ~ 0.163 (near 1/6). B changes sign
across this window, as the mismatch predicts. Full-mismatch load overestimates B by 2-5x.

**Revised picture.** Large drops: deformation dominated by the load, minimal for Lambda in
~[0.16, 0.25] (BGK tau ~ 0.9-1.0). Small drops: the displacement part, with the fifth-order
theory, matters too. No single Lambda removes both.

## Next

1. Step 3 on AWS: (Lambda, R) map to establish A + B R^2 and locate the zeros of A and B.
2. Quantitative load: from the bands and the drop's vapor density to N4, then B.
3. More orientations ((3,1), (3,2)) and the question of whether the crossing is exactly 1/6.
4. Speed up flat1d (analytic Jacobian) before many orientations.

## Step 3 result (2026-11-24, map1 on AWS)

216 runs (13 Lambda x 4 R x 4 radii + 2 tau+ checks), c7a.8xlarge, ~55 min, instance
self-terminated. 17 runs excluded (a4 R moved > 2e-3 over the last quarter; drops drifting).
`scripts/map_fit.py data/map1/map.jsonl` -> `data/map1/fit.json`.

**Correction to the R^2 picture.** a4 R is linear in R (rms 1e-3; R^2 law rms 5e-3):
a4 = B(Lambda) + A(Lambda)/R. B: size-independent shape anisotropy (tension-like); A: fixed
displacement. B monotonic, zero at Lambda ~ 0.24. A ~ +0.03 for Lambda <= 1/4, 0.1 at 2.25.
Zero of mean a4 R: Lambda ~ 0.108 (R 13), 0.146 (20), 0.164 (26), 0.182 (40) -> 0.24.
So the Lambda = 1/10 zero at R = 13 is a cancellation of A and B R.

**B and flat interfaces.** B correlates with rho_v(diagonal band) - (top of axis band, 0.05698):
r = 0.99, ratio 0.6-0.9; both change sign at Lambda ~ 0.24-0.25. (2,1): r = 0.97.
Mechanism (why a tension-like response) open.

Lambda-only check at R 26: tau+ 1 vs 2 differ by 0.002 (Lambda 0.1) and 0.009 (Lambda 2.25,
u ~ 0.09): the O(u^2) term.

## Next

1. Mechanism: why the coexistence mismatch gives a size-independent anisotropy. Try a
   curvature expansion of Prop. 1 about the flat steady states (axis and diagonal).
2. What sets A (~0.03, nearly Lambda-independent below 1/4)? Compare with the fifth-order
   term and with the force-stencil remainder (FORCE_STENCIL=6, 8 runs).
3. Robustness of B(Lambda): other G (interface width), force stencils, one 3D check.

## Mechanism of B: first tests (2026-11-24, night)

**Virial tension does not explain B.** `theory/tension.py`: the lattice virial of a steady flat
state (kinetic part c_s^2 M I + sum[rho u u + (tau+ - 1/2)(uF + Fu)] from Prop. 1, plus the
Shan-Chen bond stress). sigma_axis ~ 0.065 (Laplace value 0.059). Anisotropy
eps = (sigma_axis - sigma_diag)/(sum) ~ +0.025 at G = -5.5, nearly Lambda-independent, decreasing
for wider interfaces (0.011 at G = -5.0, 0.005 at G = -4.6). B is ten times smaller and changes sign
with Lambda. So the drop shape does not follow the virial tension of flat interfaces.

**Prediction recorded before map2** (`theory/predict_B.py`, `data/predict_B.json`). Zero of B where
the diagonal steady state crosses the top of the axis band:

| variant | axis band rho_v | predicted Lambda* |
| --- | --- | --- |
| map1 (G -5.5, D2Q9 stencil) | 0.05557-0.05693 | 0.245 (measured 0.24) |
| G -5.0 | 0.11935-0.11950 | 0.165 |
| G -5.8 | 0.02910-0.03237 | 0.385 |
| force stencil 6 | 0.06119-0.06201 | 0.147 |
| force stencil 8 | 0.07212-0.07234 | 0.131 |

## map2 result (2026-11-24, late)

288 runs (4 variants x 6 Lambda x R 13/20/26 x 4 radii), c7a.8xlarge ~35 min, 0 errors.
`scripts/map2_fit.py data/map2/map.jsonl data/map2/fit.json`.

| variant | predicted Lambda* | measured | A (Lambda <= 1/4) |
| --- | --- | --- | --- |
| G -5.0 | 0.165 | 0.162 | ~0.028-0.030 |
| G -5.8 | 0.385 | 0.52 (coarse) | 0.034-0.047 |
| stencil 6 | 0.147 | 0.141 | 0.001-0.010 |
| stencil 8 | 0.131 | 0.140 | 0.000-0.006 |

B vs band mismatch: corr 0.97-1.00 per variant; slope 1.76 (G -5.0), 0.42 (G -5.8), 0.81-0.82
(stencils), 0.75 (map1). The zero is predicted; the magnitude needs a G-dependent constant.
A is mostly a force-stencil effect. map3 (G -5.8, Lambda 0.4-0.75) running to pin its zero.

## map3 (G -5.8, Lambda 0.4-0.75; 60 runs, ~15 min)

Measured Lambda* = 0.430 (predicted from (1,1): 0.385; from (2,1): 0.421). With the u^2 term
(tau+ = 1) the (1,1) predictions move by <= 0.02 (G -5.8: 0.364), so the flow speed is not the
cause. (2,1) crossings: map1 0.272 (measured 0.24), G -5.0 0.175 (0.162), G -5.8 0.421 (0.430).
Measured zeros lie near the (1,1)-(2,1) range; a weighting over all non-axis orientations is the
open step. `data/map3/`, `data/map2/fit_with_map3.json`, `data/predict_B.json` (Lambda_star_taup1).

## 3D check (started 2026-11-24, ~21:30)

`solver/sc3d.c` (D3Q19, TRT, Guo, D3Q19 force stencil): with Lz = 1 it reproduces sc2d to 1e-13.
`analysis/an3d.py`: c4 (cubic harmonic, positive = bulge along axes), level from the equimolar volume.
`theory/flat1d.py` now handles D3Q19 normals; (1,0,0) and (1,1,0) reproduce the 2D axis and diagonal
values exactly (projection). Benchmark ~3.4e6 node updates/s/core (2 cores here).

**Prediction recorded before the 3D runs.** Crossing of the top of the axis band (0.05693):
(1,1,0) 0.245, (2,1,0) 0.272, (1,1,1) 0.328. Expect the 3D zero of B between ~0.25 and 0.33,
above the 2D value 0.24, if the flat-interface picture holds and (1,1,1) matters.

Run: 6 Lambda (0.1, 0.2, 0.25, 0.3, 0.35, 0.5) x R 13 (64^3), 20 (96^3) x 4 radii = 48 runs,
~220 core-hours, one spot c7a.16xlarge, 16 jobs x 4 threads.

## 3D result (map3d, 2026-11-25)

48 runs (6 Lambda x R 13, 20 x 4 radii), spot c7a.16xlarge us-east-1c, ~4.25 h (~$4), 0 errors,
all converged (|c4R change over last quarter| < 1e-8). `scripts/map3d_fit.py data/map3d/map.jsonl`.

| Lambda | mean c4R (R 13) | (R 20) | A | B |
| --- | --- | --- | --- | --- |
| 0.10 | +0.0017 | -0.0049 | 0.014 | -9.4e-4 |
| 0.20 | +0.0111 | +0.0085 | 0.016 | -3.8e-4 |
| 0.25 | +0.0146 | +0.0134 | 0.017 | -1.7e-4 |
| 0.30 | +0.0176 | +0.0176 | 0.017 | +0.9e-5 |
| 0.35 | +0.0201 | +0.0213 | 0.018 | +1.6e-4 |
| 0.50 | +0.0262 | +0.0298 | 0.020 | +5.2e-4 |

Zero of B: Lambda* = 0.30 (bootstrap 68% 0.28-0.32, 95% 0.26-0.35). Prediction recorded before the
run: between 0.25 and 0.33 ((1,1,0) 0.245, (2,1,0) 0.272, (1,1,1) 0.328). Confirmed, and above the
2D value 0.24 as predicted. Only two radii: an R ~ 26 (128^3) set would tighten B (~$15-20 spot).

## Paper draft (2026-11-25)

`manuscript/main.tex` rewritten as a full PRE paper (7 pages): introduction, model, exact steady
equations (Prop. 1), flat interfaces (Prop. 2, bands), drop deformation (a4 = B + A/R), prediction of
Lambda* from flat interfaces (five 2D models + D3Q19 spheres, Table I), discussion (recipe, gradient
expansion, virial tension, open questions), conclusions, four appendices. Figures from
`scripts/paper_figures.py` (data only); derived numbers in `data/paper_numbers.json`
(Lambda* with 68% bootstrap intervals over initial radii, mean over radii per R).

Open before submission: affiliation/acknowledgments/data availability; R ~ 26 spheres; decide whether
to keep the fifth-order expansion in an appendix; mechanism of B.

## Mechanism of B: derivation attempt, part 1 (2026-11-25)

Diagnostics of steady drops (`theory/drop_diagnostics.py`, `theory/stress_balance.py`,
`data/diagnostics.json`), G = -5.5, D2Q9, TRT tau+ = 1:

1. **A steady fourfold evaporation-condensation cycle.** Mass crosses the interface with a cos 4theta
   pattern and recirculates through both phases. At Lambda = 1 it condenses along the axes and
   evaporates along the diagonals; at Lambda = 0.0625 the reverse. Direction consistent with the
   flat-interface mismatch.
2. **Scalings (exact properties of the Lambda-only steady state, confirmed):** the flux through the
   interface is nearly independent of R (Lambda = 1: -3.4e-3 at R 13, -3.0e-3 at R 26) and scales as
   1/nu at fixed Lambda (ratio 3.03 for tau+ 1 vs 2; shape unchanged). Stresses of the circulation
   then decay as 1/R, which is why its contribution to a4 is size-independent.
3. **Decomposition.** Over Lambda 0.0625-0.35, B = B_s + c m_v4 with B_s ~ -0.8e-3, c ~ -2.0 (per unit
   vapor-side flux at tau+ = 1), residual <= 0.2e-3. The flux vanishes at Lambda ~ 0.19, near where
   the (1,1) and (2,1) states cross (~1/6), i.e. the cycle is driven by differences between non-axis
   orientations. B vanishes at 0.245, where the circulation part cancels the static part B_s.
4. **What does not close.** A sharp-interface normal-stress balance with bulk Stokes fields and an
   isotropic tension misses by up to x3 (Lambda = 1): the interface layer carries anisotropic stresses
   of its own. B_s and c are not derived.

Path to closure: matched asymptotics with the inner (interface-layer) problem solved by the 1D
steady solver with imposed through-flux and curvature, giving the effective jump conditions
(anisotropic tension/offset and a kinetic coefficient) at each orientation.

## Mechanism of B, part 2: toward closure (2026-11-25)

Scripts: `theory/stokes_mode.py`, `theory/interface_stress.py`, `theory/size_extrap.py`,
`theory/surface_current.py`; data in `data/closure/`. Drops: D2Q9, G -5.5, TRT tau+ = 1, box/R = 4.9,
R ~ 13 (L 64), 26 (L 128, 8 Lambda), 39 (L 192, Lambda 0.125, 0.25, 1).

1. **Outer problem, exact.** Mode-4 two-phase Stokes flow outside the interface layer, written in terms
   of the interface data extrapolated to R (normal mass fluxes m_l, m_v; tangential velocities t_l, t_v):
   R J4 = -2 nu [4 (m_l + m_v) + (rho_l t_l + rho_v t_v)],
   R K4 = -2 nu [(m_l + m_v) + 4 (rho_l t_l + rho_v t_v)]
   (J4 normal-stress jump, cos 4theta; K4 shear-stress jump, sin 4theta). With no slip and equal fluxes
   this gives a4 = -nu m / sigma, independent of R and of the densities.
2. **Layer jump conditions, exact to O(1/R).** Integrating the polar momentum equations across the layer,
   with line stress T = sigma + T4 cos 4theta and excess shear P = P4 sin 4theta:
   R J4 = 15 sigma a4 + T4 - 4 P4,   R K4 = 4 T4 - 2 P4.
   Eliminating: 15 sigma a4 = 7 T4 + 14 nu (rho_l t_l + rho_v t_v) - 4 nu (m_l + m_v) (pure Stokes bulk).
3. **The no-slip picture is wrong.** At R 26 the vapor slides along the interface at 0.01-0.06 (sin 4theta
   amplitude) while the liquid moves at ~0.002, and m_l != m_v (about 0.6 m_v): the layer carries a
   tangential mass current and a slip. No single line tension fits the normal and shear balances together.
4. **Surface current from flat interfaces.** A flat non-symmetric interface (periodic slab, flat1d) carries an
   intrinsic tangential mass current Q(theta) = Q1 sin 4theta + ... (zero on axes and diagonals). On a drop it
   forces m_l - m_v = 4 Q1 / R. Measured R (m_l - m_v)/4 is size-independent at Lambda 0.25 (3.0, 3.0,
   3.1e-3 at R 13, 26, 39) against Q1 = 3.9e-3; across 8 Lambda at R 26 a fit gives slope 1.02 (theory 1)
   but with an offset -1.3e-3, and Lambda 0.125 disagrees in sign. Partial confirmation only.
5. **Correction to part 1.** With joint Stokes fits (u_r and u_theta) at three radii, the flux and the slip
   are mostly O(1/R), not R-independent (Lambda 1: m_v -4.0e-3 at R 26, -3.0e-3 at R 39; O(1) part
   ~ -0.2 to -0.7e-3). The earlier R 13 vs R 26 comparison used a cruder extrapolation and an L 64 box in
   which the vapor fit reaches the box edge. The circulation therefore feeds both A and B; the linear
   fit B = B_s + c m of part 1 is empirical, not a mechanism.
6. **Size-extrapolated decomposition (q = q0 + q1/R).** B = a4_bulk + a4_layer, with
   a4_layer = (4 P4 - T4)/(15 sigma):
   Lambda 0.25: a4_bulk 3.4e-3, a4_layer -3.0 to -3.4e-3, B 0.0-0.5e-3;
   Lambda 1:    a4_bulk 6.0-6.9e-3, a4_layer -3.4 to -3.5e-3, B 2.6-3.4e-3;
   Lambda 0.125: B -1.8 to -2.0e-3, split unstable (R 13 box effects).
   The layer part is nearly the same at Lambda 0.25 and 1; the Lambda dependence of B sits in the O(1)
   part of the circulation, which at these Lambda is driven mostly by the slip, not the normal flux.
7. **Not closed.** What is missing is the inner problem with through-flux and free tangential motion on an
   open domain: it would give the O(1) flux and slip (kinetic relations) and the layer stresses T4, P4 at
   each orientation. A first open-boundary strip (`theory/strip1d.py`) failed: its reservoir and outflow
   select one through-flux state whatever is prescribed. Next: a steady Newton solver for the open 1D
   problem with characteristic (Riemann-invariant) boundary conditions, or a 2D strip LBM with proper
   pressure boundaries; plus larger boxes (box/R >= 8) to remove the R 13 contamination.

## Mechanism of B, part 3: closure of the Lambda dependence (2026-11-25, afternoon)

Scripts: `theory/fan1d.py` (kinetic relation), `theory/closure_predict.py` (prediction),
`scripts/closure_compare.py` (comparison); data and figure in `data/closure/`.

1. **Jump conditions with a non-symmetric layer stress.** Integrating the polar momentum equations
   without assuming Sigma_rt = Sigma_tr: with T = e(Sigma_tt), P = e(Sigma_rt), Q = e(Sigma_tr),
   R J4 = 15 sigma a4 + T4 - 4 Q4,  R K4 = 4 T4 - P4 - Q4. With the outer solution of part 2,
   a4 = -nu (m_l + m_v)/(2 sigma) + (15 Q4 - P4)/(60 sigma); the tension anisotropy T4 and the slip
   drop out. Check: an equilibrium interface (Herring, Q = -dsigma/dtheta, P = 0, no flow) gives the
   Wulff result a4 = T4/sigma. For a flat steady interface P = 0 exactly (tangential momentum).
   So B = -nu m4/sigma + B_s, m4 the O(1) cos 4theta flux amplitude, B_s a static layer term.
2. **Kinetic relation from the exact steady equations (`fan1d.py`).** Periodic slab, two interfaces of
   one orientation, imposed mean normal flux J (reduced), zero-net-force "fans" in the bulk supply the
   pressure difference; Newton on Prop. 1 with the fan amplitude as unknown and one pinning condition.
   Linear response rho_l = rho*(theta) + J/K(theta); converged in box size (n_phys >= 64) and plateau
   depth. K is nearly orientation-independent and K Lambda ~ -0.27 (G -5.5): nu m = Lambda J/3 is
   Lambda-only as it must be. The axis has a band of static states (no flux inside the band); the
   diagonal has a narrow band of its own (flux solve fails there; K taken from neighbours).
3. **Prediction.** At O(1) all orientations share the bulk liquid state rho_l0, so
   J(theta) = K(theta) (rho_l0 - rho*(theta)) (axis: zero inside its band, else K from the nearest
   vicinal orientation times the distance to the band edge), rho_l0 from zero net flux, orientations
   (1,0), (6,1), (4,1), (3,1), (2,1), (3,2), (4,3), (1,1) fitted with cos 4theta, cos 8theta.
   B_flux = -(Lambda/3) J4 / sigma. No fitted parameter; sigma from the Laplace law of each model.
4. **Result.** Against the drop maps (five 2D models, 35 (model, Lambda) points), B_meas = s B_flux + B_s
   with slope s = 0.86-1.01 for every model, and a Lambda-independent offset B_s:
   G -5.0: -0.14e-3, stencil 8: -0.29e-3, stencil 6: -0.36e-3, G -5.5: -0.86e-3, G -5.8: -1.41e-3.
   The predicted O(1) fluxes match the size-extrapolated drop fluxes within the extrapolation scatter
   (G -5.5: Lambda 0.125 +4.4e-4 vs +3.9..5.8e-4; 0.25 -2.1e-4 vs -2.5..-2.9e-4; at Lambda 1 the
   prediction is 2x larger, where the axis is far outside its band and the axis K is an assumption).
5. **What remains: B_s.** It grows with the width of the axis band (2e-4 -> 5e-3 in rho_l) and is
   about zero for the widest interface (G -5.0). Candidates: the static layer term (15 Q4 - P4)/(60 sigma)
   (non-symmetric part of the lattice stress at non-symmetric orientations), or a bias of the map fits
   (box/R ~ 5). Big-box drops (box/R = 8, R 20, 30, 40, 8 Lambda; cloud, `cloud/bootstrap_bigbox.sh`)
   decide the second.
6. **3D.** `theory/stokes_mode3d.py` (degree-4 Stokes flow outside a spherical layer): unlike 2D, the
   tension anisotropy T4 and the vapor slip do not cancel,
   a = -(10 T4 + 255 nu m_l + 258 nu m_v + 90 nu rho_v t_v)/(540 sigma),
   so the 3D closure needs T4 and the slip from 3D flat states as well; not done.
7. **Cloud runs in progress (launched 16:36 UTC).** 3D spheres R ~ 26 (spot c7a.16xlarge,
   i-0738e60ccb92df523, s3 .../map3d26/, ~9 h); big-box 2D drops (on-demand c7a.8xlarge,
   i-02cfd84384d6e0d12, s3 .../bigbox/out/, ~3 h). Both self-terminate. Analysis:
   `scripts/bigbox_analyze.py DIR`, then merge map3d26 with map3d and refit.

## Mechanism of B, part 4: closure confirmed on big drops; the offset was an extrapolation artifact (2026-11-25, 14:00)

1. **Big-box drops** (box/R = 8; R 20, 30, 40; 8 Lambda; `data/closure/bigbox_summary.json`,
   `bigbox_vs_closure.json`). Steady to machine precision (half-time = final). Box size matters little
   (linear-fit B within ~0.3e-3 of the box/R ~ 5 maps).
2. **The identity B = -nu m4 / sigma holds.** The residual a4 + nu m(R)/sigma at each radius decays like
   A'/R + C/R^2 with no constant (R*res tends to a constant): with a quadratic law in 1/R its limit is
   -0.01 .. -0.16e-3 for Lambda 0.125-0.35. No static layer term: as argued, the LBM momentum flux and
   the pairwise central Shan-Chen force give a symmetric stress, so Q = P = 0 for flat steady layers.
3. **Refined flux prediction** (`theory/closure2.py`): 14 orientations, J(theta) interpolated and
   projected exactly; the axis treated as offset-averaged (vicinal interfaces sample all lattice
   offsets) with its kinetic coefficient from a least-squares solve (`kinetic_K_lsq`; hybr stalls on
   banded orientations). K is the same at every axis offset to 1 % and continues the vicinal trend.
4. **Comparison with a4 = B + A/R + C/R^2 on the big drops (G -5.5):**
   Lambda   B (quad)   B predicted   m0 (quad)   m0 predicted
   0.0625   -3.82e-3   -3.65e-3      +1.45e-3    +1.29e-3
   0.125    -1.81e-3   -1.61e-3      +6.4e-4     +5.7e-4
   0.1667   -0.79e-3   -0.64e-3      +2.6e-4     +2.3e-4
   0.2      -0.09e-3   +0.01e-3      -1.0e-6     -2.3e-6
   0.25     +0.80e-3   +0.81e-3      -3.2e-4     -2.9e-4
   0.35     +2.15e-3   +2.04e-3      -8.2e-4     -7.2e-4
   0.5625   +3.51e-3   +3.72e-3      -1.31e-3    -1.32e-3
   (Lambda 1: extrapolation unstable.) With the linear law instead, every B is shifted by about
   -0.7e-3: the "offset B_s" of part 3 is the curvature of a4(1/R) that a linear fit over small radii
   absorbs. Consequence: the zero of B for large drops is about 0.20 (predicted 0.200), not 0.254.
   The paper's Table I (linear fits, R 13-40) and the band-crossing heuristic need revisiting.
5. **To confirm:** R 60 and 80 (box/R = 6) at Lambda 0.125, 0.1667, 0.25, 0.35 (`cloud/bootstrap_bigbox2.sh`),
   waiting for spot capacity (quota increase case opened; the 3D R 26 run holds the quota until ~01:30 UTC).
6. **3D** (`theory/closure3d.py`, D3Q19 flat states, 15 orientations, cubic invariants): predicted c4 from
   the flux alone, -8.5, -1.05, +1.6, +3.9, +5.8, +10.3 (e-4) at Lambda 0.1-0.5, against the linear-fit
   sphere values -9.4, -3.8, -1.7, +0.1, +1.6, +5.2: measured = 0.77 x predicted - 3.0e-4, the same
   structure as the 2D linear fits; predicted zero 0.215. 3D outer flow: slip enters with coefficient
   (1/6) nu rho_v s/sigma (~15 %), neglected; T4 with 20/1080. Awaiting R 26 to test the extrapolation.
7. **Caveat found after part 4 (same afternoon).** The big-box runs use one initial radius per R, so
   they carry the lattice-position oscillation of a4 (period one lattice unit in R) that the maps remove
   by averaging four initial radii. At matched R the big-box and map a4R differ by up to 0.005, the
   size of that oscillation. A quadratic fit through three such points amplifies it to ~1e-3 in B, so
   the agreement of the quadratic B with the prediction is suggestive, not decisive. The offset-averaged
   maps (box/R ~ 5, R 13-40) give nearly the same B with linear and quadratic laws. So the offset is
   either a box/finite-size effect or a real static term; still open. Decisive run prepared:
   `cloud/bigbox2_jobs.sh` (box/R = 8, R 20, 30, 40, 60, four initial radii each, Lambda 0.125, 0.1667,
   0.25, 0.35; ~4 h on a c7a.16xlarge spot), to launch when spot capacity is free (3D R 26 run ends
   ~01:30 UTC; quota increase to 192 vCPU requested, case 179563082400076).

## Cloud status (2026-11-25, 22:30 local)
- The 3D R 26 spot instance stopped reporting at 18:48 UTC, 2 h into a 9 h run, and is gone (spot
  interruption, most likely); no sphere finished, so no data. Relaunch after bigbox2 with
  `--threads 16 --procs 4` (each sphere ~1.5 h, results saved as each finishes).
- Spot quota increase to 192 vCPU: case closed without a change (quota still 64).
- bigbox2 (offset-averaged 2D drops, R 20-60, box 8R, Lambda 0.125-0.35) launched 03:17 UTC on spot
  c7a.16xlarge i-013992e798d124c37, results to s3 .../bigbox2/out/, ~4 h, self-terminates (limit 9 h).

## Mechanism of B, part 5: offset-averaged big drops settle the offset (2026-11-26)
`scripts/bigbox2_analyze.py`, `data/closure/bigbox2_summary.json`. G -5.5, box 8R, R 20, 30, 40, 60,
four initial radii each (64 runs).
- a4 is linear in 1/R to within 7e-5 up to R 60 (quadratic fits move B by +0.15..+0.3e-3 only), and the
  large box moves B by +0.15..+0.25e-3 relative to the box-5R maps. So the offset is NOT an extrapolation or
  box artifact:
  Lambda  B lin    B quad   B predicted (flux)   m0 measured (lin/quad)   m0 predicted
  0.125   -1.97e-3 -1.64e-3 -1.61e-3             +6.3/+5.9e-4             +5.7e-4
  0.1667  -1.14e-3 -1.00e-3 -0.64e-3             +3.2/+3.4e-4             +2.3e-4
  0.25    +0.23e-3 +0.53e-3 +0.81e-3             -1.7/-2.1e-4             -2.9e-4
  0.35    +1.28e-3 +1.60e-3 +2.04e-3             -5.3/-6.2e-4             -7.2e-4
- The offset (-0.3 .. -0.8e-3) has two parts of similar size:
  (i) the identity B = -nu m4/sigma holds to within its residual a4 + nu m/sigma -> -0.2e-3 (linear) or
      -0.05 .. -0.15e-3 (quadratic): a small static contribution, or higher-order layer terms;
  (ii) the flat-interface flux prediction is shifted by about -1e-4 in m (in physical units, nearly the same
      at every Lambda), i.e. +0.3e-3 in B.
- So the closure accounts for the Lambda dependence and ~80 % of the magnitude; the remaining constant has
  a small static part and a flux deficit whose origin (a flux not captured by flat kinetics, e.g. from the
  curvature of the layer at O(1)) is still open.

## Part 6 (2026-11-26): manuscript rewritten; flux deficit and displacement A, first analysis
Manuscript: new title/abstract/intro, mechanism section with Table II (large drops), discussion and
conclusions rewritten (commit 8dfa99c).

**Flux deficit** (`theory/flux_profile.py`, `data/closure/flux_profile_0.25.json`). Angular profile of the
radial mass flux 3 lattice units inside and outside the interface, offset-averaged, extrapolated
pointwise in 1/R from R 40 and 60, Lambda 1/4: the size-independent flux follows the predicted profile
J(theta) from 3 to 33 degrees; cos 4theta amplitude -2.5e-4 (liquid side), -2.3e-4 (vapor side) against
-2.9e-4 predicted. The shortfall sits at the banded orientations: at the axis (-1.2e-4 vs -2.6e-4) and
near the diagonal (+1.7..1.9e-4 vs +2.9..3.0e-4). The Stokes-fit extrapolation used before gives -1.7e-4,
so the "deficit" is 0.4-1.2e-4 depending on the extrapolation. Interpretation: near orientations with a
band of static states, terraces can stay pinned at offsets that reduce the mismatch; the angular window
of a terrace shrinks as R^-1/2, so this is a slowly decaying finite-size effect that a 1/R fit retains.
Adding an R^-1/2 term to the fits moves B by +-0.5e-3 around the prediction (4 radii cannot separate the
terms). Decisive test: R ~ 120-240 at one Lambda (box 6R, ~10 h on 64 cores).

**Displacement A** (big drops). Writing m = m4 + m1/R and a4 + nu m/sigma = delta + A_res/R:
   Lambda  A       A_flux=-nu m1/sigma  A_res
   0.125   0.0296  0.0452               -0.0156
   0.1667  0.0325  0.0554               -0.0228
   0.25    0.0311  0.0653               -0.0343
   0.35    0.0373  0.0822               -0.0449
Both parts depend on Lambda but cancel to a nearly Lambda-independent A ~ 0.03: the 1/R part of the
circulation and the 1/R layer stresses compensate, leaving a static displacement set by the stencil.
Candidate theory: an orientation-dependent Tolman length (distance between the equimolar surface and the
surface of tension), A = delta_T4; needs the O(1/R) inner problem (curved layer), not done.

### Part 6, continued: flux deficit resolved; A tied to the static tension anisotropy
**Flux** (`scripts/flux_profile_summary.py` -> `data/closure/flux_profile_summary.json`). The mass flux through
the circle 3 lu inside the interface (mean conserved to 4e-5; the vapor-side circle only to 1-2.5e-4),
extrapolated pointwise from R 40/60, at all four Lambda: m4 = 1.058 m4_pred + 0.06e-4. No deficit. Zeros of
the flux: 0.211 measured, 0.203 predicted. The outer Stokes fit gives 5-25 % less (0.908 pred + 1.1e-4),
which made the earlier "deficit". Zero of B: 0.221 (quad) - 0.236 (lin): the remaining shift is the layer
term delta (-2.6..+0.1e-4). The earlier "localized at band orientations" reading does not survive other
Lambda: local residuals near the axis change sign with Lambda (+1.4, +4.5, +2.3, -3.2e-4), consistent with
offset selection inside the axis band.

**A, contour definition** (`theory/contour_offset.py`): the iso-contour at the measurement level (1.191 from
flat slabs, 1.188 in the drops) is displaced from the equimolar surface by a nearly orientation-independent
distance; cos4 part -0.004. Not the source of A.

**A, stencil mixing** (solver env FORCE_MIX = a: (1-a) D2Q9 + a stencil6; `data/mix/map.jsonl`; Lambda 1/4,
R 13/20/26 x 4 radii, 2 local cores, ~2 h):
   a     6th-moment aniso  A       B
   -0.5  1.5               0.160   -7.6e-4
    0    1                 0.043   -1.5e-4   (map1, same radii; big drops give 0.031)
    0.5  0.5               0.026   +5.6e-4
    1    0                 0.010   +1.39e-3  (map2 stencil6)
Linear in the anisotropy between stencil6 and D2Q9 (0.033 per unit + 0.01); superlinear beyond.

**A vs virial tension anisotropy** (`theory/tension_stencil.py`, `data/closure/A_vs_tension.json`), eps =
(sigma_axis - sigma_diag)/sum at Lambda 1/4: G-5.0 0.012 (A 0.028), G-5.5 0.023 (0.043), G-5.8 0.035
(0.047), stencil6 0.007 (0.010), stencil8 0.003 (0.006), mix0.5 0.014 (0.026), mix-0.5 0.037 (0.160).
A ~ (1.4-2.4) eps lattice units in six of seven models; both static and nearly Lambda-independent.
Interpretation: the tension anisotropy cancels from the O(1) balance (B) but not at O(1/R): a residue
~ eps x (layer width) per unit curvature. Exception: the over-anisotropic stencil (mix -0.5). A
quantitative test needs the curved inner problem.

## Part 7 (2026-11-26): exact layer balance; the displacement A explained (layer part)
**Exact identity** (`theory/layer_exact.py`, sympy-checked). Weighting E_r by r and E_theta by r, r^2, integrating
along rays with the bulk fields extended to a fixed circle R: R[S_rr] = T~ - d_t Q~, R[S_rt] = -d_t T~ - Q~,
R^2[S_rt] = -d_t(R T~ + M~) (symmetric) => Q~ = d_t M~/R, no thin-layer approximation. With the outer Stokes jumps:
    a4 = -nu (m_l + m_v)/(2 sigma) - Z4/(sigma R),   Z = sigma z_s (surface of tension rel. to equimolar surface).
T4 and slip cancel EXACTLY at every order in the layer width (correction to part 6 interpretation: the tension
anisotropy does not survive at 1/R). B = -nu m4/sigma exactly (delta = 0); A = -nu m1/sigma - Z4/sigma.
The earlier thin-layer K equation (4T4 - P4 - Q4) dropped a -P term; harmless at O(1) since P = 0 on flat steady layers.
**Lattice stress**: populations e_i f*_i and bonds (G/2) W psi psi e e spread along links: symmetric, div-free exactly.
`theory/layer_moment.py` reconstructs populations of flat steady states (pair relations, Fourier), checks mass/momentum
(1e-15) and P_nn constant (1e-15), averages over one lattice period, subtracts bulk incl. rho u_t^2 of the slab's vapor
Couette flow (without it the moment drifts with slab size), z_e from exact cell edges. Converged to 1e-6 (n 48-96).
G -5.5: z_s - z_e = -1.19 (axis) .. -1.33 (diagonal) lu; (z_s)_4 = 0.061-0.066; static -Z4/sigma = -0.033..-0.041.
**Through-flux** (`theory/flux_moment.py`): dM/dJ ~ -0.2..-0.3; with J(theta) of the closure:
   Lambda  -Z4/sigma pred   R*res(R60)  fit (delta=0)
   0.125   -0.025           -0.025      -0.029
   0.1667  -0.032           -0.036      -0.039
   0.25    -0.044           -0.048      -0.052
   0.35    -0.052           -0.058      -0.061      (sigma 0.059; 0.0635 virial gives 7 % less)
Agreement 10-20 %, Lambda dependence reproduced (`data/closure/A_layer_test.json`). The old "A_res" (-0.016..-0.045)
came from linear fits that let delta absorb part of the 1/R term.
**Stencils** (static, Lambda 1/4): (z_s)_4 = 0.016 (st8), 0.028 (st6), 0.046 (G-5.0), 0.066 (G-5.5), 0.078 (G-5.8);
same order as A. Open: m1 (flux at O(1/R)) needs the curved inner problem.

## 3D R ~ 26 spheres (2026-11-26)
Spot c7a.16xlarge reclaimed by AWS at 17:37 UTC ("instance-terminated-no-capacity") after 2 of 4 rounds:
Lambda 0.2 and 0.25 done (4 radii each), 0.3 and 0.35 not run. `data/map3d26/map.jsonl`.
mean c4R (R 13/20/26): 0.2: +0.01113/+0.00849/+0.00628; 0.25: +0.01461/+0.01343/+0.01237.
B (R13-20 -> R13-26): -3.79e-4 -> -3.76e-4; -1.69e-4 -> -1.74e-4; max residual of the 3-point line 2.4e-5.
3D deformation linear in 1/R up to R 26; two-radius B good to ~5e-6; Lambda* = 0.30 unchanged.
Paper: spheres paragraph, Table I note, measurement appendix updated.

## Part 8 (2026-11-28): step 1 of the 1/R flux -- outer feedback is small; the curvature response dominates
`theory/feedback.py` -> `data/closure/feedback.json`. Order-1/R kinetic relation: driving
D = [dp_v - eps (dp_l - dp_v)]/c_l^2 (flat limit D = d rho_l; zero at local coexistence), flux J = K (D - rho* - Gamma kappa).
(1) Outer feedback: measured fourfold bulk pressures at r = R (harmonic fits, 4 radii x 4 offsets):
    R p_v4 = 1.1-1.7e-3 (same sign at all Lambda, i.e. mostly static, not driven by m4), R p_l4 = 4-12e-3.
    m1 from the feedback = -0.005, -0.0047, -0.004, -0.003 (eps thermo; Shan-Chen alike) vs measured
    m1 = -0.016, -0.0196, -0.0231, -0.029: 15-30 %, and the opposite trend in Lambda. With the curvature
    form of the eps term or eps = 0.27 the feedback changes but stays small and does not follow m1.
(2) Isotropic curvature response measured on the drops: d rho_v/d(1/R) = 0.068 -> dp_v = 0.27 sigma/R
    (thermodynamic Gibbs-Thomson 0.025, Shan-Chen 4e-4); liquid gives 1.27 = 1 + 0.27 (Laplace consistent).
    So the curved lattice interface shifts its coexistence by Gamma_0 = (0.27 - eps) sigma / c_l^2 ~ 0.09 per unit
    curvature: a non-thermodynamic property of the curved layer.
(3) qK = -0.513, -0.518, -0.526, -0.535 (Lambda-independent): a static Gamma_4 would give a Lambda-independent m1.
    Needed (after removing the feedback): Gamma_4 = (m1 - m1_fb)/(-qK)... = -0.021, -0.029, -0.037, -0.050,
    i.e. a curvature response that is anisotropic (Gamma_4/Gamma_0 ~ -0.2..-0.55) and depends on Lambda.
Consequence: A = -(nu/sigma) m1 - Z4/sigma with m1 ~ -qK Gamma_4 + small feedback; near-Lambda-independence
of A <=> the Lambda-dependence of Gamma_4 (curved layer) cancels that of Z4 (through-flux shift of the surface of
tension). Both are inner-layer properties; Gamma(theta; Lambda) is step 2 (curved inner problem).

## Part 9 (2026-11-28): step 2 -- first-order curved inner problem
**Continuous-orientation flat states** (`theory/cflat.py`): exact steady equations with real-valued link shifts on a
spectral grid. Validated against exact lattice states: rho* to 1e-6, K to 0.15 % ((10,1)...(5,4), Lambda 1/4).
Pitfalls fixed: plateau must be read >= 10 lu from the interface (tail reaches ~8 lu); exactly rational angles
reduce the continuous problem to decoupled cosets (offset family) -> use irrational angles.
**Curved inner problem** (`theory/curved.py`): along each link line phi = phi0 + j c + j^2 kappa (t.e)^2/2,
theta = theta0 + j kappa (t.e); each operator f(D) -> f g + kappa[-(t.e)^2/2 f'' (ik) g - i (t.e) f' d_theta g];
force stencil expanded the same way. Linear problem in a windowed slab with extra force/mass amplitudes;
zero-flux constraint gives Gamma(theta) = d rho_l / d kappa. Checks:
 - brute-force residual of a genuinely curved lattice field (R = 200, 800; Lambda 1/4, where the operators
   reach one neighbour) equals kappa*C to ~1 % (R 200) and ~0.3 % (R 800): the expansion is exact
   (`theory/bf_check.py`); brute-force Shan-Chen force agrees with dF likewise;
 - converged in slab length and window (0.6 %).
**Results** (`theory/curved_scan.py`, `scripts/curved_summary.py`, `data/closure/curved_*.json`):
 - isotropic response: drop liquid shift rho_l1 = 0.489-0.495 (Lambda 1/4), 0.478-0.495 (0.35) vs measured
   0.471, 0.469 -> the non-thermodynamic curvature response (vapour +0.22..0.30 sigma/R vs thermodynamic 0.025)
   is reproduced to ~4 %;
 - fourfold: Gamma4 is small (+-0.01), m1 predicted +0.000 .. +0.004 (incl. step-1 feedback) vs measured
   -0.023, -0.029: NOT reproduced.
 - local Laplace jump of the inner problem = sigma_b(theta) + dQ_b/dtheta, where Q_b is the integrated bond
   shear of non-symmetric flat interfaces (~ -0.0009 sin 4theta, derivative +-0.0028): verified numerically.
   So for a smoothly curved lattice interface the local pressure jump is not the virial tension; my earlier
   assumption that the kinetic shear cancels this at O(1/R) was wrong (the exact expansion shows it does not).
   Drops: mean Laplace 0.059 vs virial mean 0.0636 (7 %) also unexplained.
**Missing physics, candidates for m1** (largest first):
 (a) the O(1) outer tangential (Marangoni-type) flow of the drop: tangential velocities ~1e-2 (vs normal 3e-4),
     driven by the tension gradient and set by the outer Stokes solution; in the slab this flow is replaced by
     fans/Couette, so its action on the layer at O(1/R) (curvature x tangential transport, shear across the
     layer) is absent from the inner problem;
 (b) band regions (axis/diagonal terraces), not representable by the continuous family (43 deg point fails);
 (c) definition of m1 (outer Stokes-fit flux) vs the inner extrapolation.

## Part 10 (2026-11-28): order-one tangential flow in the inner problem -- ruled out as the source of m1
`theory/outer_tangential.py` -> `data/closure/outer_tangential.json` (sin 4theta amplitudes at r = R, R -> inf):
   Lambda  u_t,l    u_t,v    R tau_l   R tau_v
   0.125   -0.0012  -0.0162  -0.0034   +0.0010
   0.1667  -0.0016  -0.0180  -0.0046   +0.0012
   0.25    -0.0020  -0.0196  -0.0061   +0.0015
   0.35    -0.0024  -0.0189  -0.0074   +0.0015
O(1) slip ~ -0.016: the intrinsic zero-shear slip of flat interfaces (slab slip -> drop value as the slab grows).
Inner problem (`theory/curved.py`, new options: imposed liquid-side shear, family with tangential velocity U(theta)):
 - shear at O(1/R): dGamma/dtau ~ 0.08 -> < 5e-4 in Gamma; vapour shear predicted from the Marangoni balance
   matches the drop at 13 deg (+0.00122 vs +0.00116);
 - translation U = +-0.01: dGamma 4e-4;
 - dU/dtheta = 0.04: Gamma -0.174, EOS Laplace -0.029 = the liquid viscous normal stress 2 mu_l U' (0.030):
   the zero-flux state follows the vapour pressure, not the liquid's viscous pressure (confirms the step-1
   driving D ~ dp_v). The drop's vapour pressure anisotropy R p_v4 = 0.0011-0.0017 is the vapour viscous
   normal stress of the slip flow (2 mu_v 0.072 = 0.0013).
With the vapour-pressure form, m1 = q [K (p_v1 - pi(theta))]_4 / c_l^2, pi = zero-flux vapour pressure of the
curved inner problem (anisotropy ~ +0.003): m1 ~ +0.006 at Lambda 1/4 vs -0.023 measured. Not reproduced.
Remaining: the terraced band regions (axis, diagonal), which the smooth family cannot represent and which the
cos 4theta projection weights most; the unexplained 7 % isotropic Laplace gap (0.059 drops vs 0.0636 virial)
points the same way. Decisive diagnostic: on the drops, the local kinetic relation J1(theta) vs
K (p_v1(theta) - pi(theta)) / c_l^2 angle by angle (R 40/60), to see whether the mismatch is confined to the bands.

## Part 11 (2026-11-28): angle-resolved diagnostic on the drops (`theory/drop_local.py`, `data/closure/drop_local.json`,
`data/closure/stokes_sides.json`)
Per angle (folded, 4 offsets), outer flux and vapour pressure extrapolated linearly from rings 5-12 lu to r = R; 1/R
parts from R 40/60 (R 30/40 as a check).
1. The 1/R flux is a smooth cos 4theta profile over ALL angles (Lambda 1/4: -0.065 at the axis, 0 near 21 deg,
   +0.048 at the diagonal): not localized at the bands -> terraces are not the explanation.
2. Vapour-side 1/R flux (rings): +0.005, +0.005, +0.006 (Lambda 1/8, 1/4, 0.35), stable between R pairs, equal to the
   kinetic prediction of the curved inner problem (+0.003..+0.006). The liquid side carries -0.07..-0.12.
3. Stokes fits split differently: m1_l = -0.017, -0.016, -0.016 (Lambda-independent), m1_v = -0.015, -0.031, -0.042;
   averages -0.016..-0.029 vs ring averages -0.033..-0.059. The split and the average depend on how the bulk fields are
   continued through the 5-15 lu next to the interface (slip flow ~1e-2, surface current). m1 is not a local
   interface property; the split of A into flux and layer parts depends on that convention; A itself is invariant.
4. In the inner problem's own convention (linear extrapolation from 10-18 lu, zero-average-flux Gamma, Z with the same
   bulk extension): flux part ~0, layer part -0.044 -> A ~ -0.04 vs +0.031 measured. The gap (+0.07 in A) is the
   near-interface structure of the O(1) tangential (slip) flow, which the periodic slab replaces by a Couette flow.
Next: an inner problem whose O(1) state carries the drop's tangential flow (zero-shear slip state, bulk velocities
uniform on each side), matched to the outer Stokes solution, predicting A directly rather than m1.

## Part 12 (2026-11-28): inner problem with the drop's tangential state
`theory/cflat.py` CFanSlab2: second (tangential) fan pair chosen so the tangential stress vanishes in the half slab
holding interface 1 -> uniform velocities on each side (intrinsic slip, no Couette); `theory/curved.py` member2 /
family2: members carry the drop's liquid velocity U_l(theta) = u_t,l sin 4theta and the drop's 1/R liquid shear;
`theory/curved_scan2.py` -> `data/closure/curved2_*.json`; `scripts/curved2_summary.py`.
Check at 13 deg: liquid u_t = -0.0016 (= drop), vapour -0.0206, uniform; surface-current split of the 1/R flux
(dJ_l - dJ_v = 0.037 per kappa, reduced) of the order of the drop's m_l - m_v.
The liquid density Gamma now carries the liquid viscous normal stress of the U_l(theta) flow, to which the
interface does not respond (part 10), so the liquid-density form is invalid; vapour-pressure form
m1 = q [K (p_v1 - pi)]_4 / c_l^2 (p_v1 from the drops, pi = zero-flux vapour pressure of this inner problem):
   Lambda  m1 pred  Stokes m1   (slab inner problem gave ~ +0.003..+0.006)
   0.125   -0.0088  -0.0160
   0.1667  -0.0058  -0.0196
   0.25    -0.0113  -0.0231
   0.35    -0.0132  -0.0291
Right sign, 30-55 % of the magnitude, roughly the right trend (1/6 off-trend). With the old layer moment
(slab convention) A = +0.000, -0.016, -0.012, -0.015 vs +0.030..+0.037: not yet predicted.
Open: (1) layer moment Z in the same (zero-shear, drop-tangential) convention -- needs the population-based
stress for continuous-orientation states; (2) the remaining half of m1; (3) the vapour-pressure form of the
1/R kinetic relation is supported by the U' test (part 10) but not derived.

## Part 13 (2026-11-28): checks of the drop-tangential inner problem; consistent layer moment
1a Convergence (`theory/check_conv2.py`): Gamma, pi, Laplace, dJ change < 0.1 % with L 128->160, window 22->28,
   dtheta 2e-3->5e-3 (Lambda 1/6 at 17 deg, 1/4 at 13 deg). The Lambda = 1/6 outlier was a missing input (no
   drop vapour-pressure profile for 1/6 in drop_local.json); fixed: m1 = -0.0088, -0.0102, -0.0113, -0.0132
   vs Stokes -0.0160, -0.0196, -0.0231, -0.0291 (ratio 0.55, 0.52, 0.49, 0.45).
1b Pressure weighting (`theory/check_weight.py`): bulk mass sources reaching the interface (viscous normal stress on
   one side only, tau = 0.00067): liquid side -> zero-flux vapour EOS pressure -0.15 tau_l; vapour side -> -0.84 tau_v
   (sources stopping 3 lu short give different numbers). Not a universal law: the vapour-pressure form is a consistent
   matching only with the drop's near-interface flows inside the inner problem (family2 has them); residual
   uncertainty in m1 from the vapour viscous stress (~0.0013) about +-0.004.
2 Layer moment of continuous-orientation states (`theory/cmoment.py`: populations with real shifts, link-spread
   stress by box convolution): sigma and M agree with the lattice-orientation values to 0.1 % ((2,1): M -0.08099 vs
   -0.08089). `theory/cmoment_scan.py` -> `data/closure/cmoment_*.json`: drop-like states (zero shear, U_l, J):
   A_layer = -0.025, -0.033, -0.044, -0.053 (earlier -0.025, -0.032, -0.044, -0.052): the layer part is robust.
   A = -nu m1/sigma - Z4/sigma in one convention: -0.000, -0.004, -0.012, -0.015 vs measured +0.030, +0.033,
   +0.031, +0.037. The whole gap is the missing ~half of m1: needed m1 = -0.019, -0.023, -0.027, -0.032 (predicted
   -0.009 .. -0.013), the missing part -0.010 .. -0.019 growing with Lambda.

## Part 14 (2026-11-28): step 1 checks of the inner problem against the drops
(a) Target A (bigbox2 a4R, offset spread 0.005-0.01): linear R20-60 0.027/0.032/0.029/0.035, R30-60 0.023/0.030/0.026/0.030,
    quadratic in 1/R 0.007/0.026/0.014/0.009, R20-40 0.035/0.036/0.037/0.041 -> A ~ 0.01-0.04; gap to the prediction
    (0.00 .. -0.015) 0.015-0.05: real at every Lambda, size uncertain by ~2.
(b) Momentum consistency: drop pressure jump at r = R (rings, x R): mean 0.061, cos4 +0.0033/+0.0041/+0.0055/+0.0060;
    inner (local curvature (1 + 15 B cos4theta)/R): 0.0634-0.0638, cos4 +0.0015/+0.0034/+0.0063/+0.0085. Agree to ~0.002.
(c) Two-sided matching: m1 from the liquid-side pressure -0.0086/-0.0090/-0.0094/-0.0091, from the vapour side
    -0.0088/-0.0102/-0.0113/-0.0132: the "half of m1" is robust to the pressure weighting.
(d) O(1) slip (`theory/slip_check.py`, `data/closure/slip_check_*.json`): inner (zero-shear flat states) vs drop
    (sin 4theta, R -> inf; the drop's vapour u_t is linear in 1/R from R 20 to 60, so the extrapolation is firm):
    Lambda 1/4: inner -0.0095/-0.0195/-0.0214/-0.0170/-0.0091 at 5/13/21/29/37 deg (mode-4 ~ -0.0216) vs drop
    -0.0176 sin 4theta; Lambda 0.35: inner mode-4 ~ -0.0235 vs -0.0165. Excess up to 2x near the axis (5 deg), agreement
    at 29-37 deg. Only O(1) mismatch found; it sits on the axis side, where the drop's interface is terraced and an
    axis interface has no intrinsic slip by symmetry -> points to the band regions (step 2).

## Part 15 (2026-11-28): step 2 -- angle-by-angle comparison (`scripts/angle_compare.py`, `data/closure/angle_compare.json`)
Drops (rings, 4 offsets, R 40/60): O(1) tangential velocities per angle (odd fold), side fluxes per angle;
inner: slip at every scanned angle (`theory/slip_check.py`), side-flux predictions q[K(p_v1 - pi)/c_l^2 + dJ_side].
 - O(1) slip, angle-resolved: inner = 85-100 % of the drop at all angles (agreement at 2-5 deg and 29-41 deg, inner
   ~15 % smaller at 9-25 deg). The step-1 "axis-side excess" was an artifact of comparing with a pure sin 4theta fit.
 - 1/R flux: predicted and measured disagree at 12-33 deg as much as near the bands (average and vapour side).
 - drop side split is method-dependent (rings vs Stokes even differ in the sign of m_l - m_v): only A is a target.
=> The missing half of m1 is not confined to the band regions; terraces disfavoured; the missing piece is generic.
With the target A itself uncertain (0.01-0.04, part 14), the gap may be 0.007-0.05: the decisive next measurement is
A (and m1) from larger drops (R 120-240) at Lambda 1/4 and 0.35; and the stencil-6 large drops (step 3) to test
whether the missing piece scales with the lattice anisotropy. Both need AWS.

## Part 16 (2026-11-28): theory side -- what the missing half of m1 tracks, and three tests
Missing m1 (needed - predicted) = -0.010/-0.013/-0.016/-0.019 tracks the drop's O(1) liquid tangential velocity
(ratio 8.3/8.1/8.0/7.9) and the drop's 1/R vapour slip, u_t,v 1/R part = -0.34/-0.50/-0.74/-0.98 (~2.8 Lambda).
T1 (`theory/scan_U.py`, `data/closure/curved2U_0.25_*.json`): inner m1 vs U_l scale 0/1/2 = -0.0107/-0.0113/-0.0119:
   dm1/dU4 ~ 0.3, not 8 -> the inner problem does not contain a U_l -> flux mechanism; correlation not reproduced.
T2 (O(1/R) tangential state, `curved.py` now reports ut1_l0, ut1_v0): inner O(kappa) slip at 21 deg -0.34 (Lambda 1/4),
   -0.12 (0.35) vs drop 1/R slip -0.74, -0.97: too small and opposite trend. Clearest O(1/R) mismatch of the inner state.
T3 vapour inertia (`theory/inertia_check.py`, Lambda 1/4, annuli 5-15 lu): liquid inertia negligible (1e-8 vs 1e-5);
   vapour fourfold inertia ~6e-8, R-independent, vs viscous/pressure forces 1.6e-6 (R 20), 1e-7..5e-7 (R 40-60):
   10-45 % at large R (Re_v = U_v R / nu ~ 0.12 R). The Stokes description of the vapour (used for t_v, m_v fits and
   in the A identity) is approximate at R >= 40; effect on a4 likely a few % of B, but vapour-side extrapolations
   (t_v, its 1/R part, m_v) can be biased in a way that grows with R.
Leads: (i) the O(1/R) slip -- either the drop's layer slips more than the inner layer at O(1/R), or the drop's
vapour data are biased by inertia; test by solving the outer vapour flow with inertia (Oseen, mode coupling with the
O(1) slip flow) and re-extracting t_v; (ii) whether the O(1/R) slip feeds the flux (inner with an imposed vapour
velocity jump).

## Part 17 (2026-11-29): the large 1/R vapour slip is a Stokes-fit artifact; liquid-side discrepancy remains
`theory/slip_rings.py`: tangential velocities on rings 3-8 and 5-12 lu from the interface, sin 4theta amplitude,
linear extrapolation to r = R (no Stokes model), R 20-60, 4 offsets:
   Lambda 1/4: slip = -0.024 - 0.14/R (3-8), -0.027 + 0.11/R (5-12); Stokes fits -0.018 - 0.74/R
   Lambda 0.35: slip = -0.021 - 0.26/R (3-8), -0.029 + 0.03/R (5-12); Stokes fits -0.017 - 0.97/R
The vapour slip is ~ -0.025..-0.029 at every R; the large 1/R part (and the low O(1) value) come from fitting a
non-Stokes vapour (inertia, part 16) with Stokes shapes. Inner O(1) slip (-0.022..-0.024) = 85-100 % of the rings.
Consequences: Stokes-based vapour quantities (t_v, m_v, hence the Stokes "average m1" target -0.016..-0.029) are
unreliable; the liquid side (inertia negligible) is reliable: measured m1_l = -0.017, -0.016, -0.016 (Lambda 1/8,
1/4, 0.35). Inner prediction of the liquid side (average + surface split): -0.008/-0.003/-0.002 (vapour form),
-0.007/-0.001/+0.002 (liquid form): a real discrepancy of 0.009-0.018, growing with Lambda.
Also: the A identity A = -nu m1/sigma - Z4/sigma used the two-phase Stokes outer relations; with a non-Stokes vapour
it should be rewritten with the liquid's Stokes stresses and the vapour's actual stresses:
   a4 = [4R(S_rr,v - S_rr,l) - R(S_rt,v - S_rt,l)]_4/(60 sigma) - Z4/(sigma R)  (fixed-circle layer conditions).
Next: rederive A with liquid-only Stokes + direct vapour stresses, re-test it on the drops, and recompute the
prediction from the inner problem's liquid-side data and vapour stresses.

## Part 18 (2026-11-29): part 17 corrected -- vapour Stokes fits are reliable; tangential sector ruled out
1. Liquid-only identity (`theory/liquid_identity.py`, sympy): Stokes liquid + fixed-circle layer conditions give
   a4 = (4 N_v - S_v)/(60 sigma) - nu m_l/(2 sigma) - Z4/(sigma R), N_v = R Sigma_rr,v (cos4), S_v = R Sigma_rt,v (sin4);
   T4 cancels again.
2. `theory/vapour_direct.py`: full vapour momentum flux (EOS p, viscous, -rho u u) on rings. Outside 6 lu it agrees with
   the Stokes-fit stresses to ~3e-5 (R 20 and 60, Lambda 1/4); Stokes fits reproduce u_r and u_t from 4 to 30 lu to
   0.5 %. Inside ~5 lu the interface tail dominates (EOS pressure off by 20 % at 5 lu even in the liquid), so ring
   extrapolations to r = R are window-dependent (identity values scatter by ~1e-3 in a4) -- not usable.
   The Stokes-both identity reproduces a4 at every R (0.00156/0.00117/0.00104/0.00086 vs 0.00180/0.00120/0.00100/0.00078).
3. So part 17 was wrong: the large 1/R vapour slip is NOT a fit artifact; the linear ring extrapolations of part 17 were
   biased by the curvature of the outer field (scale R/4; e.g. R du_t/dr in the vapour = 0.131 + 4.2/R, Lambda 1/4).
4. Inner problem with outer matching on both sides (`curved.py`: options ut_l_target, shear_slope_v):
   Lambda 1/4, theta 21 deg, liquid u_t1 matched to the drop (-0.004): vapour slip u_t1,v = -0.29 (inner shear 0.092),
   -0.44 (imposed drop shear 0.131), -0.70 (0.20 = R 60 value), -1.22 (0.34 = R 20 value) -> drop: -0.74 (1/R fit).
   The vapour 1/R slip is a slip length (~3.4-3.6 lu) times the vapour shear. Gamma, dJ_l, dJ_v change by < 1e-4
   under all of these (translation mode: Gamma 0.5089 -> 0.5078).
5. Quadratic 1/R fits of the side fluxes: average m1 = -0.013, -0.021, -0.023 (Lambda 1/8, 1/4, 0.35) vs linear
   -0.016, -0.023, -0.029; liquid side stable (-0.013..-0.018). Gap to the inner prediction (-0.009..-0.013) remains.
Conclusion: tangential sector (slip, shear, translation, vapour inertia) ruled out as the source of the missing m1.
Remaining candidates are in the normal sector: the curvature response Gamma (rho_l shift at the interface) and the
kinetic/pressure weighting (which bulk pressure drives J at O(1/R): liquid -0.15 tau_l vs vapour -0.84 tau_v).

## Part 19 (2026-11-29): normal sector -- outer liquid pressure was missing; Lambda-dependence of A now predicted
`theory/gamma_check.py`: mode-4 pressure of each bulk fitted with its harmonic form (r^4 liquid, fit err ~1 %;
r^-4 vapour, 4-12 %), extrapolated to r = R (no ring extrapolation); R P4_l -> 0.0035, 0.0053, 0.0079, 0.0099
(Lambda 1/8, 1/6, 1/4, 0.35), i.e. a liquid-density drive R P4_l/c_l^2 = 0.022, 0.033, 0.049, 0.062 at O(1/R),
from the outer liquid Stokes flow. The inner problem's liquid far field is uniform (rho_l1 constant), so this drive
was absent; the old "vapour form" used ring-extrapolated p_v1 (biased, part 18).
Liquid form m1 = q[K(rho_l1 + R P4_l cos4t/c_l^2 - Gamma)]_4: -0.0053, -0.0083, -0.0133, -0.0187
(R 60 pressure: -0.0078, -0.0106, -0.0154, -0.0212). Drops (Stokes average): -0.0160, -0.0196, -0.0231, -0.0290.
Difference: -0.0107, -0.0113, -0.0098, -0.0103 -> Lambda-independent offset -0.0105 +- 0.0006 (R 60: -0.0082 +- 0.0006).
Side split (surface current) agrees: m_v - m_l inner -0.0024, -0.0080, -0.0166, -0.0226 vs drops +0.0016, -0.0048, -0.0150, -0.0252.
Inner normal-flux slope matches the outer liquid d(rho u_r)/dr (0.0189 vs 0.0189 at R 60, Lambda 1/4).
Equivalently: drop-inferred Gamma_4 = drive - m1/(qK) = -0.010, -0.005, +0.005, +0.008 vs inner +0.011, +0.017, +0.024,
+0.026: same Lambda trend, offset ~0.02 (qK = -0.515..-0.539 is Lambda-independent).
A = -nu m1/sigma - Z4/sigma: flux part +0.015, +0.024, +0.038, +0.053; layer part -0.025, -0.033, -0.044, -0.053;
predicted A = -0.010, -0.010, -0.006, +0.000 (spread 0.010) vs measured 0.030, 0.033, 0.031, 0.037 (spread 0.007).
=> A's near-Lambda-independence is explained (flux and layer parts cancel); a constant offset ~0.04 in A remains,
i.e. a static (flux-independent) missing term. Shape curvature (15 a4) goes the wrong way. Angle-resolved version not
possible robustly: the Stokes/harmonic fits are mode-4 only and ring extrapolations are biased.
Vapour form with harmonic p_v (-0.009..-0.012) differs from the liquid form by the inner/drop mismatch in the mode-4
normal-stress jump (c_l^2 Gamma4 - pi4 = 0.0060 inner vs R(P4_l - P4_v) = 0.0069 drop, Lambda 1/4).

## Part 20 (2026-11-29): liquid-pressure feedback; the "static offset" of part 19 was a fitting artefact
1. Stokes liquid: R P4_l(R) = -10 mu_l (U + V) (U = m_l/rho_l, V = u_t,l at r = R); checked against the harmonic
   pressure fits to 1-3 % at all R and Lambda (O(1) V alone gives R P4_l -> 0.0046, 0.0059, 0.0076, 0.0090).
2. The drive therefore contains the flux: feedback coefficient alpha = q[K cos4]_4 (-10 nu/c_l^2) = 5.37, 5.42, 5.51,
   5.59 lu (Lambda 1/8..0.35); m amplified by 1/(1 - alpha/R): 1.38 at R 20, 1.10 at R 60. Linear 1/R fits over
   R 20-60 mix orders.
3. Per-R comparison with B fixed to the closure m0 (scripts/fixedB_compare.py, measured drive R P4_l(R)): a4 R
   reproduced to <= 0.012 (Lambda 1/4: <= 0.005); the same linear fit applied to the prediction gives A = 0.018, 0.018,
   0.021, 0.030 vs 0.027, 0.032, 0.029, 0.035 measured. The -0.0105 "offset" of part 19 compared an asymptotic
   prediction with a 20-60 fit (and absorbed m0 differences of 0.7-2e-4 between drops and closure).
4. Self-consistent prediction (scripts/feedback_predict.py; inputs: inner m0, K, Gamma, dJ_l, Z4 and the O(1) liquid
   velocity; variant with V = V0 + V1/R from the drops): a4 R errors -0.014 (Lambda 1/8, roughly constant), -0.014..-0.004,
   -0.007..+0.005, 0..+0.016 (Lambda 0.35, B-like). Asymptotic A = -0.0085, -0.0076, -0.0042, +0.0036.
5. Drops with B fixed to closure: a4R - B R = 0.022/0.016/0.013/0.009 (1/8), 0.022/0.015/0.011/0.000 (1/6),
   0.019/0.010/0.006/-0.005 (1/4), 0.021/0.012/0.002/-0.008 (0.35) at R 20/30/40/60: falling toward ~0.
   Prediction for big drops (R 120-240): a4R - BR within ~0.006 of zero (-0.006..-0.007, -0.006, -0.002..-0.003,
   +0.005..+0.006). This is the test for the deferred AWS big-drop runs.
Manuscript open question (ii) updated accordingly (the "static offset" sentence removed).

## Part 21 (2026-11-29): manuscript brought up to date (15 pp.)
Sec. VII: new subsections "The flux at order 1/R" (curved inner problem, eq. curvop; drop's order-one state; isotropic
non-thermodynamic response; local Laplace sigma_b + dQ_b; tangential sector ruled out; outer liquid pressure eq. pliq;
kinetic relation eq. m1; feedback eq. m1fb; Table III) and "Convergence in 1/R" (eq. mR; three finite-R comparisons;
A ~ 0.03 effective, A_inf -0.008..+0.004; big-drop prediction; fitted B lowered by 3.5-3.9e-4 -> zero 0.20 -> 0.22).
Appendix D: liquid pressure and liquid-only identity. New Appendix F: curved inner problem (continuous orientations,
zero-shear family, first-order expansion, matching, checks, pressure weighting, layer moment). Abstract, intro,
Sec. IV, Table II caption, discussion, open question (ii), conclusions updated.

## Part 22 (2026-11-29): items 1 and 4 of the plan (no AWS)
**Item 1, structured re-fit** (`scripts/structured_fit.py`, `data/closure/structured_fit.json`). With alpha computed,
z = m - alpha m_l/R - alpha rho_l V(R)/R = m4 + m1_Gamma/R (two free parameters, like the plain linear fit; residuals
similar, 0.8-1.6e-5 vs 0.6-2.4e-5, so the data alone cannot discriminate). Fitted parameters vs independent predictions:
   Lambda  m4 fit (closure)        m1_Gamma fit (inner)    | plain linear m4
   1/8     4.85e-4 (5.60e-4)       +0.0055 (+0.0058)       | 6.31e-4
   1/6     1.87e-4 (2.12e-4)       +0.0073 (+0.0089)       | 3.23e-4
   1/4    -2.96e-4 (-3.07e-4)      +0.0118 (+0.0126)       | -1.75e-4
   0.35   -6.59e-4 (-7.42e-4)      +0.0133 (+0.0143)       | -5.36e-4
m4 within 0.1-0.8e-4 of the closure (plain linear fit 0.7-2.1e-4 off); zero of m4 0.199 (closure 0.201; linear fit 0.218).
B structured -13.7/-5.3/+8.4/+18.6e-4 vs closure -15.8/-6.0/+8.7/+20.9e-4. A_inf from the structured fit (drop V0):
-0.006, -0.003, -0.002, +0.005.
**Item 4, order-one liquid velocity** (`theory/o1_outer.py`, `data/closure/o1_outer.json`, slip_check_0.1667 added).
Outer Stokes in both phases with only flat-state inputs: u_r = m4/rho (closure), u_t,v - u_t,l = s4 (zero-shear slip),
R[S_rt] = 4 T4 (T4 = cos4 amplitude of the tension of drop-like flowing states, cmoment sigma):
   Lambda  T4 (drop-implied)    V_l pred (drop)       V_v pred (drop)      R S_l, R S_v pred (drop)
   1/8     0.00097 (0.00110)    -0.00101 (-0.00122)   -0.0167 (-0.0162)    -0.0028 (-0.0034), +0.0011 (+0.0010)
   1/6     0.00132 (0.00144)    -0.00132 (-0.00156)   -0.0195 (-0.0180)    -0.0039 (-0.0046), +0.0014 (+0.0012)
   1/4     0.00181 (0.00190)    -0.00177 (-0.00202)   -0.0229 (-0.0196)    -0.0054 (-0.0061), +0.0018 (+0.0015)
   0.35    0.00221 (0.00222)    -0.00215 (-0.00240)   -0.0251 (-0.0189)    -0.0067 (-0.0074), +0.0022 (+0.0015)
The order-one tangential flow is a Marangoni flow of the flowing-state tension anisotropy (static T4 gives the wrong
Lambda trend). Liquid velocity predicted to 83-90 %. Fully closed A_inf (`scripts/closed_A.py`): -0.016, -0.016, -0.013,
-0.005 (with drop V0: -0.008, -0.008, -0.004, +0.004); sensitivity dA/dV0 = alpha rho_l nu/sigma ~ 35.

## Part 23 (2026-11-29): item 2, bubbles (local runs, no AWS)
Theory (`theory/bubble_identity.py`): a4 = -nu m/sigma - Z4/(sigma R) holds for any interior/exterior pair (tangential
velocities cancel); exterior Stokes pressure R p4 = 6 mu (U - V) (interior -10 mu (U + V)); exterior R S_rr = -2 mu (4U + V).
Lattice inversion maps the flat state of normal n to -n with u -> -u: for bubbles m4_b = -m4_d (B flips), slip flips,
Z flips (layer term +0.025..+0.053). Inner problem: exact inversion check passes (`/tmp/bubinner.py`: identical outputs),
but the bubble's family must carry its own liquid velocity; Gamma_4 then changes sign: -0.048 (Lambda 1/4, V_b -0.0021)
vs +0.024 for the drop family (`theory/curved_scan_bubble.py`, `data/closure/curved_bubble_*.json`). The divergence of
the liquid tangential flow enters Gamma through the viscous normal stress (~ -9 per unit U4 in the Gamma part of m1);
for drops it nearly cancels against the outer-pressure drive (net dm1/dV ~ +3), for bubbles likewise (~ +2).
Runs (`solver/sc2d` with swapped densities; boxes 160/210; R0 20/30, two initial radii 0.5 apart; Lambda 1/4, 1/8;
converged by 1e5 steps; `scripts/bubble_summary.py`, `data/closure/bubble_summary.json`):
   Lambda  R     a4R      R m      slip     R p4,l (6mu(U-V))   a4R + nu R m/sigma (pred layer)
   1/4     17.6  +0.0172  +0.0109  +0.017   +0.0055 (1 %)       +0.048 (+0.044)
   1/4     28.6  +0.0207  +0.0089  +0.020   +0.0060             +0.046
   1/8     17.4  +0.0425  -0.0012  +0.013   +0.0038             +0.039 (+0.025)
   1/8     28.4  +0.0707  -0.0147  +0.017   +0.0030             +0.029
Confirmed: identity with the sign-flipped layer term (Lambda 1/4 to 5-9 %, 1/8 converging), exterior pressure law,
slip reversal (drops -0.018). a4R slope between the radii: bubbles +2.6e-3 (1/8), +3e-4 (1/4) vs drops -2.2e-3, ~0: the
size-independent part flips at Lambda 1/8; at 1/4 both are near zero. Not confirmed: the 1/R flux. Predicted R m (pressure
form, bubble family): -0.0024/+0.0029 (1/4) and -0.016/-0.026 (1/8) vs measured +0.011/+0.009 and -0.001/-0.015.
Two radii this small (alpha_b/R ~ 0.2) cannot separate m4 from m1 (two-point m4 slopes -1.8e-4 and -1.2e-3 vs +-3..6e-4).
Open: the near-interface liquid flow enters Gamma strongly and the exterior case is not reproduced; needs larger bubbles
(R 40-60) or the inner problem with the bubble's outer gradients imposed (normal-flux slope, shear).

## Part 24 (2026-11-29): items 1 and 4 added to the manuscript
Sec. VII F: order-one liquid velocity as a Marangoni flow of flowing-state tension (V0 83-90 %), A_inf^closed column in
Table III; Sec. VII G: fourth comparison (fit with the predicted structure: m4 on the closure to 0.1-0.8e-4, m1_Gamma
82-95 %, zero 0.199 vs 0.201); A_inf ranges; Appendix D: order-one tangential flow conditions; discussion (zero of B
explained by slow convergence), open questions (i)-(ii) rewritten; conclusions. Bubbles kept in the notes only.

## Part 25 (2026-11-29): bubble set on AWS
Launched 19:35 UTC: spot c7a.16xlarge us-east-1b (~$0.86/h), i-0d553e0e553ca2b42, `cloud/bootstrap_bubbles.sh` +
`cloud/bubbles_jobs.sh` (same set as bigbox2: Lambda 0.125/0.1667/0.25/0.35, R 20/30/40/60, box 8R, four initial radii,
densities swapped). Results to s3://torus-lbm-778812951108-use1/fourfold-lbm/bubbles/out/, DONE marker; resumable
(pulls finished outputs first); self-terminates, hard limit 9 h. Expected ~4 h, ~$4.

## Part 26 (2026-11-30): AWS bubble set analysed (`scripts/bubbles_aws_analyze.py`, `data/closure/bubbles_aws.json`)
All 64 runs finished (instance self-terminated; DONE marker missing but all 64 outputs complete, sizes checked; ~4 h, ~$4).
   Lambda  B bubble (fit)   B drop fit (closure)     A bubble  A drop   layer at R 60 (pred)   R p4,l vs 6mu(U-V)
   1/8     +16.8e-4         -19.7e-4 (-15.8e-4)      +0.018    +0.030   +0.0240 (+0.0252)      0.5 %
   1/6     +8.4e-4          -11.4e-4 (-6.0e-4)       +0.024    +0.033   +0.0329 (+0.0330)
   1/4     -1.4e-4          +2.3e-4 (+8.7e-4)        +0.023    +0.031   +0.0445 (+0.0440)
   0.35    -11.8e-4         +12.8e-4 (+20.9e-4)      +0.030    +0.037   +0.0554 (+0.0526)
=> B flips sign at every Lambda (|B_b| = 85-92 % of |B_d| where large); zero of B_b 0.238 (drops 0.221-0.236).
=> Surface-of-tension term reversed and quantitatively right (to 0-5 % at R 60; converges with R).
=> Slip reverses (+0.016..+0.022 vs drops -0.016..-0.020). Exterior liquid pressure law exact.
Flux: structured fit (alpha_b = 0.6 alpha = 3.2-3.4): m4 -6.8/-4.2/-1.0/+2.2e-4 vs -m4_closure -5.6/-2.1/+3.1/+7.4e-4;
Gamma part -0.0034/-0.0057/-0.0064/-0.0082. Inner with the bubble's liquid velocity predicted -0.019 (1/8), -0.025 (1/4);
drops' Gamma part +0.0055..+0.0133 (inner +0.0058..+0.0143). Taking the Gamma part as linear in the family's liquid
velocity U: drops and bubbles give slope ~ -4.2 per unit U (Lambda 1/4), the inner problem -9.2: the inner problem
overestimates the response of Gamma to the near-interface liquid tangential flow by ~2x (masked for drops, where it
is evaluated at the drop's own U). Open: why; suspect the divergence of the family's tangential flow (dU/dtheta) term.

## Part 27 (2026-11-30): tracking the 1/R error
1. The "factor 2 in the U-sensitivity" (part 26) was a fitting artefact: average fluxes + incomplete structure.
   `scripts/gamma_eff.py`, `scripts/side_compare.py`: with m4 fixed by the closure (bubbles -m4, exact by inversion;
   dJhat/dU of flat states ~ -0.003, negligible) and the measured liquid-pressure drive at each R, each side's 1/R
   flux vs the inner prediction (Gamma part + side term, each geometry with its own family): drops within
   -0.006..+0.007, bubbles -0.013..+0.010; bubble liquid side has large 1/R^2 terms (slopes 0.24-0.59), vapour side flat.
   Residual (measured - inner, sides averaged): odd part (drop - bubble)/2 = -0.0068, -0.0037, +0.0038, +0.0067
   = -(12 +- 3) m4; even part +0.001, +0.001, -0.004, -0.003.
2. Cause: the inner first-order fields are not linear in the bulk when the order-one family carries the through-flux.
   Lambda 0.35, theta 2 deg, extrapolation window 6-12 / 10-18 / 14-22 lu: Gamma 0.531 / 0.483 / 0.437, dJ_l +0.024 /
   -0.017 / -0.056; with Jn0 = 0: Gamma 0.537 / 0.530 / 0.532 (window-independent). The flux-carrying zero-shear
   family (CFanSlab2) zeroes only the vapour shear; the O(1) momentum-flux jump j_n * slip at the interface then puts
   a shear/curvature into the liquid bulk, its theta-derivative gives z-dependent first-order sources, and the
   extrapolated Gamma / side fluxes depend on the window -- an error proportional to the flux, i.e. to m4.
3. Fix: `cflat.CFanSlab3` (Curved.fam3): a third tangential force at interface 1 absorbs j_n * slip so both bulks are
   shear-free. Same case: Gamma 0.522 / 0.515 (10-18 / 14-22), dJ_l +0.022 / +0.011 (5x less window dependence);
   flux part of Gamma -0.008..-0.016 instead of -0.047. (Grid-scale (Nyquist) oscillation of J_t near the interface
   noted; it averages out in the fits.) Rerunning the drop and bubble scans with fam3 (FAM3=1 -> curved2f3_*,
   curved_bubblef3_*), then side_compare with TAG=f3.
4. Result of the fam3 rescans (drops all four Lambda; bubbles 1/8, 0.35): the window artefact sits in the mean and
   cos 8 theta parts of Gamma(theta) and dJ(theta) (fam2 Gamma(theta) has a spurious bump at 13-17 deg; fam3 is smooth
   and monotonic), but the cos 4 theta projections that enter m1 change by < 0.0005 (drop Gamma part +0.0058 ->
   +0.0062 at 1/8, +0.0143 -> +0.0148 at 0.35; bubble -0.0193 -> -0.0190, -0.0337 -> -0.0336). So it is a real defect
   of the family, now fixed, but NOT the source of the 1/R residual.
5. What remains: residual = -(12 +- 3) m4 in each geometry's own outward m4, i.e. a reduction of the reduced flux
   along the liquid -> vapour normal by ~12/R for drops and bubbles alike. A first-order inner effect is odd in kappa,
   so the term must couple the curvature to a quantity that also flips between drop and bubble in the code frame --
   the order-one liquid tangential velocity is the only one (U_code -0.002 drop, +0.0023 bubble). Candidates to test:
   (a) inner response to U at fixed flux (scan U with the flux family, fam3); (b) mismatch of the inner vapour
   normal-flux slope (0.0064 vs outer 0.0048-0.0081 at Lambda 1/4; contains -kappa J0 spreading); (c) the
   kinetic-relation form (pressure vs normal stress weights -0.15/-0.84 of part 13).
6. Can R <= 60 data separate the candidates? Fitting each side-resolved residual series with a + b/R (1/R term) or
   with a + eps m4 R (an O(1) closure error of relative size eps) fits the drops equally well (max residuals 0.0003-0.0008
   vs 0.0000-0.0007); with a + eps m4 R the drop intercepts move onto the inner predictions (vapour side
   0.0061/0.0046/0.0055/0.0035 vs 0.0046/0.0049/0.0043/0.0030), but eps differs between the liquid and vapour sides
   (-0.08..+0.06 vs -0.16..-0.04), so it is not a pure O(1) error either. Bubbles fit only a + b/R. The structured fit
   of part 22 put the drops' m4 at 0.87-0.96 of the closure. Conclusion: with R = 20-60 the 12 m4 residual cannot be
   assigned between a 1/R term the inner problem misses, a ~10 % error in the O(1) closure flux, and 1/R^2 terms
   (alpha/R = 0.09-0.27 for drops; larger for bubbles). Decisive test: drops (and bubbles) at R ~ 120 for Lambda 1/8
   and 0.35, where m4 is largest.

## Part 28 (2026-11-30): settling the 1/R question by theory, not bigger simulations
**Parity theorem.** The first-order inner problem is linear in kappa (exact expansion of the steady lattice equations)
and invariant under lattice inversion (checked: inverted family at theta+pi gives identical output). A bubble is the
inner problem with kappa -> -kappa and the inverted family plus the bubble's own tangential velocity; the outer
drives and that velocity difference are computed/measured. Hence any error of the first-order theory is ODD between
drop and bubble in the reduced flux along the liquid->vapour normal. The measured residual is EVEN (drop and bubble
both ~ -12 |kappa| Jhat) -> it is not a first-order (1/R) error of the inner theory. [U-dependence errors would scale
like U, which does not change sign with Lambda, unlike the residual.]
**Terrace (non-analytic) term.** On a lattice the local orientation of a circle changes by d/R per step (d = row
spacing: 1 axis, 1/sqrt2 diagonal), so the continuous-orientation (flat vicinal state) description requires
theta^2 R/d >> 1 and fails within |theta - theta_sym| < ~ sqrt(d/R) of the axis and the diagonal. This gives a
correction to the fourfold flux of order R^(-1/2), even in kappa (depends on |kappa| only), proportional to the
continuous-family flux next to the symmetry directions:
   m4(R) - m4 = gamma S R^(-1/2),  S = q (8/pi) [ -Jhat(0+) + d_diag^(1/2) Jhat(pi/4-) ]   (zero flux in the region)
gamma = O(1); a fully static central facet (axis band) gives gamma ~ <sqrt(2f)> = 0.94 (f = offset fraction).
Test on existing data (`scripts/terrace_check.py`): residual(R) = c sqrt(R) + b/R per series; c/S = gamma:
   Lambda 1/8: 0.29 +- 0.08; 1/6: 0.39 +- 0.19; 1/4: 0.32 +- 0.38; 0.35: 0.22 +- 0.13; all 16: 0.30 +- 0.24;
   sign of c follows S in 15/16 series (S changes sign between 1/6 and 1/4 and varies x3 in size; gamma does not).
Consequences: (i) the 1/R inner theory is not contradicted; (ii) B (R -> inf) is unaffected, the closure stands;
(iii) a4 R contains -(nu/sigma) gamma S sqrt(R): fits over R 20-60 of B and A are contaminated by it (and by the
feedback); (iv) R <= 60 data cannot separate 1/R from R^-1/2 and R^-2 by fitting -- the structure has to come from
theory, as here. Open: gamma from step physics (crossover when sqrt(d/R) < d/l, l the step interaction length > 27 lu).

## Part 29 (2026-11-30): manuscript updated (16 pp.)
New Sec. VII H "Drops and bubbles: two symmetry arguments": inversion theorem (eq. inversion), bubble Table IV, parity
argument, lattice-terrace R^-1/2 term (eq. terrace, gamma = 0.3, 15/16 signs), consequences. Convergence subsection
points to it; Appendix D gets the exterior Stokes formulas; open question (i) is now gamma (flat-state computation at
small rational angles); (ii) trimmed; abstract and conclusions updated.

## Part 30 (2026-11-30): lattice offsets settled by theory; the R^-1/2 "terrace" term withdrawn
**Flat states at small rational angles.** Only (1,0) and (1,1) have bands: rho* range 2.05e-3 (axis, Lambda-independent)
and 5e-5 (diagonal); (N,1) N=2..10, (3,2), (5,4) < 1e-7 (orient_G-5.5.jsonl). Vicinal steps sample all offsets.
**Axis band** (`theory/axis_band.py` -> axis_band.json): static axis states at every equimolar offset s; g(s) = rho*(s) - <rho*>
is a sinusoid: |g1| 5.3e-4, |g2| 2.4e-6, |g4| 1.8e-7; max near s = 0.55, min near s = 0.05.
**First-order offset theory.** Rows near an axis: s(y) = s0 - y^2/2R. The window-integrated flux is the k = 0 response,
which is the uniform (static axis at offset s) one: -K_ax sum_y g(s(y)), independent of the short-wavelength response.
Fresnel sum: dm = -(8 q K_ax/(pi sqrt R)) sum_m Re[g_m e^{2 pi i m s0 - i pi/4}]/sqrt m, averaged over the 4 axes;
q K_ax = -0.508 at every Lambda (amplitude 6.9e-4 R^-1/2). Bubbles: s0 -> -s0, -i pi/4 -> +i pi/4, sign flip (outward).
**Drops migrate**: 26/64 bigbox2 drops sit at plaquette centres (c = +-1/2), the rest at nodes; a few bubbles in transit
(`scripts/centres.py`). s0 = frac(R_eq + a4R +- c).
**Test** (`scripts/per_offset.py`, `per_offset_bubbles.py`, `terrace_linear.py`, `terrace_linear_bubbles.py`): per-offset
deviations from the 4-offset mean: drops slope 0.994, corr 0.967 (rms 0.82 -> 0.21e-4); bubbles slope 0.85-0.88, corr
0.95-0.98; a4R spread (via a4 = -nu m/sigma) slope 0.94, corr 0.993, rms 0.0075 -> 0.0010. Figure figs/offsets.pdf.
**Theorem (offset averages).** First order vanishes on averaging over s0. Second order: bilinear terms averaged over s0
depend on s(y)-s(y') = -(y-y')(y+y')/2R exactly = vicinal state at the midpoint orientation -> contained in the continuous
family. => no R^-1/2 term in offset-averaged quantities (to second order in g). The S ~ Jhat(0) window model and the
fitted gamma ~ 0.3 (part 29) are withdrawn.
**Residuals after removing the incomplete-average contamination** (<= 0.7e-4 in the mean flux at R 20): drop liquid side
constant in R: -0.0025 (1/4), +0.0013 (0.35), -0.003..-0.005 (1/8, 1/6); vapour side drifts (flux conserved to 1-2.5e-4);
bubbles: large O(R^-2) term b = 0.25, 0.34, 0.45, 0.59 (a + b/R fits, rms 2e-4). Parity of the bubble 1/R coefficient
not resolvable at R <= 60. Paper: Sec. VII H rewritten (lattice offsets, Eq. offset, Fig. 7, offset averages, remaining
residual); abstract, conclusions, open question (i) updated.

## Part 31 (2026-11-30): open issues without new runs
**Bubble R^-2 term is physical** (`scripts/bubble_windows.py`, profiles cached by `scripts/save_profiles.py`): exterior
window 5-14 ... 12-28 moves b by <= 30 %; excluding moving bubbles changes nothing.
**Laplace gap resolved** (`scripts/laplace_large.py`): R dp -> 0.0633-0.0638 for drops (from below, c = -0.041..-0.050)
and bubbles (from above, c = +0.047..+0.051) = virial 0.0636 (Tolman-type +-c/R). The Laplace values of all five models
(0.0334/0.059/0.076/0.065/0.078) are 0.925-0.929 x the virial mean of axis and diagonal (tension_stencil.py, Lambda 1/4):
small-drop values. With sigma_inf: closure slopes 0.86-0.97 (were 0.79-0.90) (`scripts/closure_figure.py`); B_flux,
B_cl, Z4/sigma, nu m1/sigma, A x 0.928 (`scripts/sigma_update.py`).
**O(1) tangential flow** (`theory/finiteR_tangential.py`, `scripts/slip_law_drops.py`): drops' slip, V_l and stress jump
have large 1/R and 1/R^2 parts; quadratic extrapolations agree with flat-state predictions: V_l 1-6 %, slip 3-9 %
(s4-anchored a/R + b/R^2 fits to 1-4e-4), R[S_rt] 1-4 % of 4 T4. The "10-17 % low V0" was linear-extrapolation bias.
A_inf with quadratic drop V0 -0.013..-0.006 vs closed -0.015..-0.005 (sigma_inf).
Bubble O(1) liquid velocity (Marangoni, liquid outside; m4, slip reversed, T4 same): -1.53/-2.11/-2.94/-3.60e-3 vs bubble
quadratic extrapolations -1.48/-2.10/-2.84/-3.50e-3.
**V-sensitivity of the first-order flux** (`scripts/v0_consistency.py`; scans curved2U_{0.125,0.35}_0.0 on 6 angles,
curved_bubbleV{a,b}_0.25 at V_b = -0.0026): d(Rm)/dV = -8.4..-9.8 drops, +8.6..+9.7 bubbles. With V0 (flat) instead of the
drops' linear V: drop liquid residual Lambda 1/4 -> 0 (<= 1e-4 at all R); 1/8 -> -0.0015..-0.0034; 0.35 -> +0.0037.
Bubbles (1/4) with V(R): vapour residual <= 6e-4 (R^-2 term gone), liquid b 0.45 -> 0.24. => the O(1/R) tangential flow
enters at R^-2 with a large coefficient; consistent account = second-order inner problem with that flow (open (i)).
Paper: Sec VII D sigma_inf + slopes, Table II/III/IV rescaled, VII E layer numbers with sigma(R), VII F V0 paragraph,
VII G A values, VII H remaining residual rewritten, open questions now (i) second-order inner problem, (ii) 3D.

## Part 32 (2026-11-30): second-order inner problem (Lambda 1/4, drops) -- built, partly converged, not yet usable
**Second-order source** (`theory/curved2nd.py`): along a link line phi = phi0 + jc + kappa j^2p^2/2 - kappa^2 (j^2p^2/2)(phi0+jc),
theta = theta0 + kappa jp - kappa^2 jp(phi0+jc); O(kappa^2) part of g: -(j^2p^2/2)[phi g_phi] - jp[phi g_theta] + (j^4p^4/8)g_phiphi
+ (j^3p^3/2)g_phitheta + (j^2p^2/2)g_thetatheta; j^m -> (-i d/dx)^m f. Same for the force stencil (j = 1). C2[P0] = op2 + op1 on F1
+ flat op on F2. Check against the residual of a lattice field bent onto a circle (centre placed so the node lies on the ray;
Richardson R 200/400; Lambda 1/4): agreement ~1 % at 9.07 and 27.3 deg. Pitfalls: the members' own (rotated) stencil force
must be used; phi must be tapered (interface 2 sits at phi = +-L/2, else Gibbs).
**Full problem** (`theory/inner2.py`): members at theta0 + k h (k = -2..2), first-order solves at theta0, theta0 +- h with the drop's
first-order state imposed (flux J1(theta) = K(rho_l1 + D0 cos4theta - Gamma(V0)), liquid V1, liquid and vapour shears of the O(1)
Marangoni flow), then L P2 = -(C2 + C1'P1 + 1/2 N''[P1,P1]) with zero second-order flux. Lessons:
 - member targets (liquid plateau, liquid u_t) must be met to round-off (Newton, `member2_exact`); one linear step leaves 1e-6,
   amplified by 1/h^2 (Gamma2 changed 2x with h before, < 0.2 % after);
 - first-order vapour shear must be imposed (otherwise the vapour tangential field is ill-conditioned in theta);
 - equimolar pin at second order replaced by a local pin (no translation mode near the interface);
 - second-order bulk fields are polynomials up to cubic in phi (outer Taylor terms: e.g. normal flux ~ 0.09 phi^2 per kappa^2 from
   the theta-variation of the first-order tangential flow), much larger than the intercepts. Slab 128 / window 22 / linear or
   quadratic extrapolation gives fit-range-dependent results (Gamma2 -0.08 ... -0.41 at 9 deg). Slab 192, window 34 (taper 8),
   cubic fit 8-26 lu: liquid-density intercept stable to 1 % over fit ranges (9 deg: -0.94); side-flux intercepts still +-0.1-0.3.
**Results** (slab 192, V1 = 0): Gamma2 = -31.4 (2.07 deg), -0.53 (3.5), +0.62 (5.0), -0.57 (6.5), -0.94 (9.07), -1.13 (12.5),
-1.10 (17.07), +1.11 (25.07), +0.04 (33.07), +0.12 (41.07). Not smooth in theta and very large near the axis: the kappa expansion is non-uniform there (parameter kappa/theta^2,
the terrace window), and the second theta-derivatives of the continuous family vary on a 1-4 deg scale. A cos 4theta projection
from 7 angles is not meaningful yet. V1 sensitivity (slab 128): dGamma2/dV1 ~ -17 cos4theta-like.
**Not settled.** Needed: denser angles with a smoothness check of the family's second derivatives (different h, slab), and a
matched treatment of the near-axis region (lattice-offset theory carried to second order in kappa), or large drops (R 80-120)
to measure the R^-2 term directly. Data: data/closure/inner2_0.25.jsonl (slab 192 runs), inner2_0.25_tests.jsonl, _lin.jsonl.

## Part 33 (2026-11-30): manuscript audit (18 pp.)
Added: abstract sentence on the Laplace/virial tension; Sec VII D local axis departures attributed to lattice offsets
(VII H); conclusions: A_inf -0.015..-0.005, Tolman-type Laplace convergence and 86-97 % of the anisotropy with sigma_inf,
the remaining R^-2 term traced to the 1/R tangential flow; Appendix F: third tangential force (CFanSlab3) and its
effect, and a "Second order" paragraph (expansion formulas, bent-field check, numerical requirements, Gamma2 results).

## Part 34 (2026-11-30/12-01): theory path -- spheres closed; second-order diagnosis
**Spheres (open question ii closed)** (`theory/cflat3d.py`, `theory/closure3d_full.py`, `data/closure/closure3d_full_*.json`,
`closure3d_full_summary.json`): continuous-orientation D3Q19 flat states (fields in the normal coordinate, real link shifts);
in-plane normal reproduces the 2D tension (0.06362 vs 0.06359). Shear-free flowing states (normal fan, tangential bulk pair
and interface-localized force in both tangential directions) with the closure flux (closure3d fit) and the sphere's
liquid velocity t_l = (20 T4 + 27 nu m - 180 nu rho_v s)/(180 nu (rho_l+rho_v)) (stokes_mode3d; |t_l| <= 1.5e-4, one
iteration). Tension (link-spread stress, P_tt = mean of the tangential components) fitted with cubic invariants; slip
with their surface gradients; projected on unit-RMS k4. 3D static tension varies 4 % over orientations (0.0625-0.0651),
vs 0.2 % in 2D. Exact weights: c4 = -[(1026 rl + 1053 rv) nu m + (20 rl + 40 rv) T4 + 180 nu rl rv s]/(1080 (rl+rv) sigma).
Results (Lambda 0.1/0.2/0.25/0.3/0.35/0.5): T4 0.66/3.8/4.8/5.7/6.4/7.9e-4, s 0.0010-0.0024, sigma0 0.0634;
c4 = -8.35/-2.49/-0.35/+1.46/+3.03/+6.69e-4 (flux -7.90/-0.98/+1.52/+3.62/+5.42/+9.61, T4 -0.20..-2.36, slip -0.25..-0.56)
vs sphere B (R 13/20) -9.45/-3.79/-1.69/+0.09/+1.62/+5.18: measured = 0.974 pred - 1.34e-4 (rms 1.3e-6); was 0.777, -2.9e-4.
Predicted zero 0.26. 18 orientations: c4 changes 2e-6; toroidal slip fields change s < 6 %.
**Second order, diagnosis** (`theory/c2scan.py`): C2[P0] norm smooth in theta from 20 to 30 deg (no feature at (2,1));
near the axis the family's d2rho/dtheta2 ~ 1.2e-3 theta^-3 (232 at 1 deg, 23.5 at 2.07, 3.2 at 5), amplitude ~ 2|g1| (axis
band) -> cut at theta ~ R^-1/2 contributes ~4e-4 to R m (negligible). At 23 and 25 deg (slab 192) the second-order bulk
profiles are not polynomial (liquid tangential flux ~300 per kappa^2 with no tangential conditions at second order);
extrapolated Gamma2 depends on the fit range (25 deg: 0.4 ... 6.9). Conclusion: the second-order layer needs second-order
tangential conditions from the second-order outer flow -> solve inner and outer together (basis responses to unit outer
shear/velocity amplitudes, coupled with the Stokes problem). Not done.
**Second-order tangential conditions test** (TANG2 in inner2.py: second-order slopes = 1/R coefficients of the drops'
R du_t/dr, liquid -0.077, vapour +4.22 at Lambda 1/4): Gamma2 9.07 deg -0.946 (was -0.943), 23 deg -0.692 (-0.683),
25.07 deg +1.095 (+1.110); slope rows not satisfiable (lstsq resid ~1e-3; liquid tangential flux still ~300/kappa^2);
fit-range dependence at 25 deg unchanged (r2 intercept 0.3 ... 6.9). So the non-polynomial bulk response is not caused
by missing tangential conditions; cause still open. Paper Appendix F sentence corrected accordingly.

## Part 35 (2026-12-01): second-order flux with the 1/R flow -- consistent away from the axis, common part open
**Setup** (slab 192, window 34, taper 8, cubic fit 8-26 lu, KCUT 8, FLUXC; `theory/inner2.py`, `scripts/inner2_summary.py`
-> `data/closure/inner2_summary_0.25.json`). V1 = 0 scan, 12 angles 2.07-41.07 deg: Gamma2 smooth 5-41 deg
(-0.84 5, -0.89 9, -1.12 12.5, -1.09 17, -0.80 21, -0.53 25, -0.21 29, +0.03 33, +0.14 37, +0.17 41); +8.3 at 2.07, -0.02 at 3.5.
**O(1/R) outer flow** (finiteR_tangential.solve at R=1, u_r = m1/rho with m1 = -0.0105, slip1 = -0.424 from P1,
R[Sigma]_1 = t1 = 0.081 from the tangential excess of S2): V1_l -0.0137, V1_v -0.438, R S_l1 -0.045, R S_v1 +0.036.
Sensitivities: t1 -> 0.0915 (drops) gives V1_l -0.0171; slip -0.449 (drops) -0.0131; both -0.0165. Drops' measured interface
velocity, R(V - V0) = -0.0085/-0.0128/-0.0151/-0.0165 at R 20/30/40/60 -> V1 ~ -0.021 (V2 ~ +0.24).
**V1 response** (runs at V1 = -0.0138, 9/17/25/33/41 deg): dGamma2/dV1 = -16.3/-6.6/+3.3/+11.7 = (-20.2/-17.7/-19.2/-17.5) cos4theta;
db/dV1 = -9.47 (liquid), -8.93 (vapour) with 41 deg added (-8.55/-8.11 without) = first-order d(Rm)/dV (-9.77/-8.61, v0_consistency): the 1/R flow enters at
second order exactly as V0 at first order (check of the second-order machinery). Matched side fluxes barely respond.
**Prediction** (regular range from 4 deg, flat continuation to the axis): b_l = -0.301 - 8.55 V1, b_v = -0.359 - 8.11 V1;
V1 = -0.0138: -0.171 / -0.235 (5 response angles); data (residual vs V0 prediction, measured pressure drive removed) +0.002 / -0.043.
Side difference 0.064 vs 0.045 (agrees); common part off by ~0.17-0.2. The outer pressure mode at O(1/R^2) (D1) is not
part of the comparison: side_compare removes the measured pressure drive at each R.
**Near-axis dependence**: lower cut 2.9/4.6/5.7/9.2 deg -> b_l -0.09/-0.30/-0.11/+0.17, b_v -0.41/-0.36/-0.57/-0.72 (V1 = 0).
Expansion parameter kappa/theta^2 -> non-uniform for theta < R^-1/2 = 7-13 deg at R 20-60, i.e. as wide as the range that
sets the projection. The earlier 4e-4 estimate (family's d2rho/dtheta2) underestimates it: Gamma2 itself rises ~theta^-4.5.
**Conclusion**: R^-2 flux at R 20-60 is not a regular second-order quantity. Needs the near-axis region matched to the
lattice-offset (terrace) description at second order, or R >~ 150. Paper: App. F "Second order" and the open question rewritten.

## Part 36 (2026-12-01): second-order flux -- physics of the V sensitivity, near-axis question, decomposition
**V sensitivity is the liquid viscous normal stress.** Tangential flow V sin4theta on the circle: normal strain
-4 kappa V cos4theta; the zero-flux vapour pressure barely responds (-0.15 tau, App. F), so the liquid density at zero
flux absorbs tau_l: dGamma/dV = -8 rho_l nu cos4theta / c_l^2 = -18.7 cos4theta (computed -17.3..-20.2 cos4theta at
second order); d(Rm)/dV = q[K 8 rho_l nu cos4theta]_4 / c_l^2 = -9.9 (first-order slopes -9.8/-8.6; second-order
-9.5/-8.9 with 41 deg). Paper Sec. VII F sentence.
**Near axis** (`scripts/inner2_composite.py` -> inner2_composite_0.25.json): cutting the regular range at the drop's top
terrace theta_m = (2/3) sqrt(2/R) (7-12 deg at R 60-20) predicts vapour residuals -0.033/-0.016/-0.010/-0.005 at
R 20/30/40/60 vs drops +0.002..+0.0035 -> excluded. The side difference (b_l - b_v = 0.064 vs 0.045) needs the regular
expansion down to ~4 deg. Offset-averaged steps sample orientations uniformly (sum over steps -> integral), so the
non-uniformity is only where Gamma2 rises steeply (< 4 deg: the continuous family's soft offset mode).
**Common part** -q[K Gamma2]_4 (V1 = 0): -0.25 (cut 2.9 deg), -0.33 (4-9 deg); data with V(R) removed (resid_VR fits)
b_l -0.037, b_v -0.077 -> common -0.057. Pieces (C2 -0.06, C1'P1 -0.26, NL -0.01 at 4 deg).
**Decomposition by first-order drive** (inner2.py VARIANT=J1/SV/SL, `scripts/inner2_decomp.py` -> inner2_decomp_0.25.json;
contribution = Gamma2(all) - Gamma2(without), fit a + b cos4 + c cos8 on 3-5 angles): liquid shear of the O(1) flow
(slope S4/(rho nu) + V0 = -0.0162 sin4theta) -0.471; vapour shear (0.171 sin4theta) -0.139; first-order through-flux
J1 -0.091 (local in dJ1/dtheta, not J1); remainder (C2 + curvature-driven P1 + O(1) members) +0.37. Mismatch 0.27 =
~25 % of the sum of magnitudes. With the drops' own O(1) shears/velocities (RS_l -0.0061, RS_v 0.0015, V_v -0.0196):
SL x1.13, SV x0.79 -> change < 0.05. Side terms: J1 +0.04, SV +0.38, SL +1.22 (large, opposing).
**Isotropic check**: mean laplace2 (second-order pressure jump per kappa^2) -0.055..-0.068 vs drops' Laplace c -0.041
(bubbles -0.047..-0.051 with the sign of their geometry).
Paper: App. F second-order paragraph and open question rewritten (near axis ruled out by the drops; common part a
sum of large opposing parts, open); conclusions sentence updated.
Next candidates: (a) check the SL piece analytically (liquid-shear Taylor terms of the O(1) outer flow vs the inner's
cubic extrapolation), since it is the largest; (b) bubbles at second order (large R^-2 signal, b_l 0.45).

## Part 37 (2026-12-01/02): Taylor checks of the second-order construction; bubbles at second order
**Stokes mode-4 Taylor terms** (interior, interface velocity V, normal velocity a = m/rho): R du_t/dr = 9V + 6a,
R^2 d2u_t/dr2 = 48V + 42a, R S_rt = mu (8V + 2a) (reproduces o1_outer RS_l exactly), R dp/dr = -40 mu (V + a) = 4 c^2 D0.
- inner shear input was R S/mu + V (missing +4a from (1/r) du_r/dtheta in S_rt): liquid -0.0162 vs -0.0168 (3 %), vapour
  0.171 vs 0.150 (13 %). Fixed: inner2.py MSHEAR=1 (S -> S + 4 nu m on both sides; bubbles S_code -> S_code + 4 nu m4).
- second-order tangential velocity: quadratic coefficient -0.024 (9 deg) / -0.039 (17 deg) vs Stokes 1/2(48V+42a) sin4theta
  = -0.027 / -0.042: reproduced to ~10 %.
- second-order liquid density gradient (linear fit 14-26 lu) vs local Navier-Stokes mu(-4V - 4s + u_r0'')/c^2: equal at
  9 and 33 deg, off by up to 0.03 at 17-25 and 41 deg (cubic 8-26 fits worse). Bulk modes of the uniform phase decay in
  < 2 lu (bulk_modes.py at 17/41 deg), so the 8-14 lu non-polynomial part is the integral of the source's own tails.
**Second-order tangential translation**: no tangential condition at second order -> P2 carried u_t2 ~ 60 per kappa^2
(liquid), ~40 (vapour) with slope -33. Flat-state lattice coupling d rho_l/dU = -3.2e-3 (17.07 deg, fixed mass).
UT2=0 (liquid u_t2 = 0) moves Gamma2 by +0.11 (9 deg), +0.14 (17 deg), uniformly across extrapolations; TANG2 with the
1/R outer shears (liquid -0.152, vapour +2.68 sin4theta) adds +0.027 at 9 deg (slopes met). cos4 projections barely change
(drop common -0.33 -> -0.335).
**Extrapolation degree** (`scripts/inner2_extrap.py` on SAVEd profiles; inner2_extrap_0.25.json drop,
inner2_extrap_bubble_0.25.json bubble, both stored with the drop sign): drop common -0.335 (cubic 8-26) / -0.25..-0.27
(quadratic or linear 12-26); bubble (physical) +0.27 / +0.23 (quadratic) / +0.18 (linear).
**Bubbles** (inner2.py KIND=bubble, `bubble_inputs`): code frame theta + pi, kappa_code = -1/R; U_code = -V_b (-0.002944
liquid, exterior Stokes), shear slopes -R du_t/dr (liquid -0.0209, vapour -0.197 with MSHEAR), J1_code = outward 1/R
flux K(rho_l1c + D_c cos4 - Gamma_b,code), D_c = -D_b = -0.0432 (exterior p4: 6 nu(m_b - rho V_b)), Gamma_b moved from
V_b -0.0021 to -0.00294 with dGamma/dU = -18.7 cos4theta (checked against curved_bubbleVa: 1 %). Physical outward R^-2
flux = -J2_code -> b_bubble = -(drop formula in code quantities) after removing the measured drive.
**Results** (10 angles 5-41 deg, MSHEAR=1, UT2=0, V1 = 0; `scripts/inner2_summary2.py` -> inner2_summary2_0.25.json):
 drop:   b_l -0.313, b_v -0.356 (common -0.335; C2 -0.035, C1'P1 -0.273, NL -0.027); data (V(R) removed) -0.037/-0.077
 bubble: b_l +0.357, b_v +0.191 (common +0.274; C2 +0.038, C1'P1 +0.261, NL -0.025); data +0.240/+0.028
 side differences: drop 0.043 vs 0.040; bubble 0.166 vs 0.212.
 code-frame common B (drop = b, bubble = -b): drop -0.335 vs -0.057, bubble -0.274 vs -0.134: same-sign errors -0.28/-0.14
 -> error mainly in code-frame-even data (liquid shear s_l -0.017/-0.021, J1, curvature/C2), not in the sign-changing ones
 (U -0.0018/+0.0029, vapour shear +0.150/-0.197, D +0.045/-0.043).
Paper: App. F new paragraph "Checks against the outer flow, and bubbles"; open question updated.
Next: decompose the code-frame-even part (SL, J1 variants for drop and bubble at 3 angles) and derive the liquid-shear
term from the layer's excess anisotropic viscous stress, kappa^2 * 16 int (mu u_t1)_ex dphi cos4theta (order-1 estimate).

## Part 38 (2026-12-02): deformation term; the second-order intercepts are not converged in the 192-lu slab
**Own deformation** (`scripts/deformation_r2.py`, `scripts/r2_deformation_corrected.py`): the first-order curvature
response follows the local curvature (1 + 15 a4 cos4theta)/R, missing from the circle-based first-order prediction.
U = -q[K Gamma1 15cos4]_4 + q[dJ 15cos4]_4 = 3.86 (liquid), 3.92 (vapour), same for bubbles. Measured a4 (drops bigbox2:
1.80/1.20/1.00/0.78e-3 at R 20/30/40/60; bubbles 1.02/0.72/0.49/0.23e-3 at R 18/29/39/59). Residuals (1/R flow removed)
minus U a4: drops liquid b -0.157 (a free) / -0.253 (a = 0), vapour -0.199 / -0.162; bubbles liquid +0.161 / +0.288,
vapour -0.051 / -0.064. Common: drops -0.178 / -0.208 (was -0.057), bubbles +0.055 / +0.112 (was +0.134 / +0.185).
With A_fit: drop +0.12, bubble +0.09 in b.
**Variant split abandoned**: SL off at 9 deg gives a first-order vapour velocity offset of -1.24 per kappa (stress balance
broken, the bump forces absorb it); runs stopped (dvSL_9.07 / bvSL_9.07 only).
**Extraction convergence**: bulk tails of the source reach ~20 lu (S2 minus its far quadratic: 0.05 at 8 lu, 1e-3 at
14-16, 1e-4 at 20). Long slab (LSLAB=288, WIN=60, bubble 25.07 deg, /tmp/prof/bw_25.07.npz): r2 cubic intercept
-0.44 [8,26], -0.17 [12,32], -0.07 [16,32], -0.05 [20,40], -0.04 [24,56], -0.05 [30,56] -> -0.04 +- 0.01; Jn2 needs
quartic: l +3.3..+3.9, v -2.5..-2.7 -> through-flux Jbar ~ +0.6 per kappa^2 (the solve set the 8-26/FLUXC version to 0).
Matched constants with a quadratic bulk source (theory/bulk_match.py, uniform-phase operator Taylor series) drift at long
range (source not quadratic there), so far polynomial fits are the reference. In the 192 slab the far window [14..18, 33]
changes the common part by 0.3 (scripts/inner2_farfit.py): predictions not converged. Drop long slab at 17.07 deg
diverged (Gamma2 -1.5e4, C1'P1 blow-up, resid 7e-5): needs a conditioning fix.
Needed: long-slab scan (10 angles x drop/bubble, ~1.5 h each on this machine) with far fits (density cubic, flux quartic).
Paper: App. F paragraphs "The drop's own deformation" and "Convergence of the second-order intercepts"; earlier
agreement/disagreement claims built on the 8-26 extraction withdrawn; open question and conclusions updated.
Spreadsheet (artifact PSA16ku3nJP9rTwQWxVW9u) updated.

## Part 39 (2026-12-02): is the long-slab scan enough? No -- verification
- Drop 17.07 long slab (288, WIN 60): DTH=6e-3 removes the divergence (dx1/dx2 runs). Two solves with zero-flux
  constraint windows 16-48 and 20-56 (FLUXW, EXT2 far): Gamma2 -0.953 / -0.739 but the invariant X_side = Jc_side - K Gamma
  is identical to 1e-3 (X_l 2.070/2.071, X_v -3.991/-3.990 with the same extraction) -> constraint choice irrelevant.
- Extraction of X still drifts with the fit window: X_l 2.07 [16,48], 2.35 [20,56], 2.17 [24,60]; X_v -3.99, -3.74, -3.53.
- Residuals after polynomial fits are smooth (k < 1), not KCUT ringing (k ~ 8 amplitudes 2-3e-5).
- First-order vapour ut1 = a + b phi + c exp(-phi/l), l = 73 lu (rms 1.7e-5 vs cubic 9.4e-5): Oseen advection by the O(1)
  evaporation velocity (nu/u_n ~ 86 lu estimated at 17 deg; 33 lu at axis/diagonal). Vapour Reynolds number u_n R/nu ~ 1.
- First-order liquid Jn1 has a quadratic coefficient -1.3e-4 (Stokes Taylor: linear only); ut1, r1 polynomial. Candidate
  source: free forcing columns of the periodic-slab bordered solve (normal force ~ phi, bulk bumps); not yet checked.
- Data side: deformation-corrected common R^-2 coefficient, over fits a+b/R, b/R, b/R+c/R^2, a+b/R+c/R^2: drops -0.18..-0.25,
  bubbles +0.055..+0.195. Sides: drop liquid -0.16..-0.39, bubble liquid +0.16..+0.47 -> sides need larger drops.
Needed before a scan: (1) check/remove the bordering-force artifacts in the bulk (first-order flux quadratic); (2) vapour
extraction with the known advective exponential (l = nu rho_v / (q |J0(theta)|)) or an Oseen outer for the vapour; (3)
convergence test at 2 angles x 2 windows; then (4) scan 10 angles x drop/bubble, (5) near-axis points 2-7 deg (5 deg
dominates the projection: Jbar 2-3 there vs <0.6 elsewhere); (6) optional: drops/bubbles at R 80-120 to pin per-side data.

## Part 40 (2026-12-02): steps 1-2 -- source of the artificial bulk structure; vapour advection; convergence
**Step 1 (artificial bulk structure)**: not the bordering columns (normal/tangential fans and mass bumps sit at
+-L/4 from the interface, width 3). It is the order-one members: CFanSlab2 leaves a liquid shear j_n slip / mu_l
(-7.4e-6 per lu at 17 deg; j_n = 1.3e-4, slip -0.0196 -> -6.8e-6) whose theta-derivative is a phi-linear first-order
mass source (C1 mass row liquid: 1.33e-4 per lu, /tmp/diag/c1src.py) = the quadratic of Jn1 (-1.33e-4). The defect was
found and fixed at first order (Part 2x, CFanSlab3 = fam3: a third tangential force at interface 1); the second-order
code had not used it. inner2.py FAM3=1. With it the first-order liquid flux is linear (quadratic 3e-11).
**Step 2 (vapour)**: vapour fields follow exp(u_n phi / nu), u_n = q J0n / rho_v: l = nu/|u_n| = 35 (5 deg), 38, 73
(17), 209 (25), 45, 31 (41 deg); fitted l = 73 at 17 deg. inner2.py OSEEN=1 uses {1, phi, phi^2, E, phi E} for the
vapour extrapolation weights; extraction script `scripts/inner2_converged.py` (liquid: cubic density, matched flux with a
cubic source; vapour: matched flux with the Oseen basis).
**Convergence (L 288, WIN 60, DTH 6e-3, FAM3, OSEEN)**:
- 17.07 deg, two solves (zero-flux windows 16-48, 20-56): X_l = 2.005 / 2.019 / 2.022 over windows [16,48] [20,56]
  [16,56], X_v = -4.298 / -4.322 / -4.293, identical in both solves; Gamma -1.007 +- 0.001 (degree 2-5 stable).
- 5 deg: source tails decay slower (S - fit: -0.05 at 16 lu, -0.02 at 20, -0.006 at 24, ~0 from 30); Gamma -0.444..
  -0.451; Jc_l with a quadratic source and windows starting 24-32 lu: -1.574 / -1.561 / -1.570; Jc_v (Oseen) 1.93,
  1.86, 1.88 (starts 20-28) -> +-0.1.
- 41 deg (growing vapour exponential, l = 31): Gamma -0.512..-0.517; Jc_v (Oseen) +1.969/+1.981/+1.965 (starts 16-24),
  +1.909 (28); Jc_l (cubic source) -1.348..-1.268 as the start moves 16 -> 28; X_l -1.86..-1.92, X_v +1.40..+1.42.
Protocol: start each window beyond the source tails (|S - fit| < 1e-3: ~16-20 lu mid angles, ~28 lu near the axis).
Step 3 status: convergence test passed at 5, 17, 41 deg (+-0.01-0.04 liquid, +-0.02 vapour except +-0.1 at 5 deg).
Run time at L 288 here: 1.3-3 h per angle with two in parallel; the scan (10 angles x drop/bubble) needs ~25 h locally.

## Part 41 (2026-12-03): second-order scan on AWS
Launched 13:21 UTC: spot c7a.16xlarge us-east-1b, i-08046948b55592a12, user data = cloud/bootstrap_inner2.sh, jobs =
cloud/inner2_jobs.sh (27 jobs: drop 2,3,4,6,7,9.07,12.5,21,25.07,29,33.07,37 deg; bubble 2-7, 9.07, 12.5, 17.07, 21,
25.07, 29, 33.07, 37, 41.07; drop 5, 17.07, 41.07 done locally: /tmp/prof/dz_5.0, dy1_17.07, dz_41.07). Converged set-up
(LSLAB 288, WIN 60, DTH 6e-3, FAM3, OSEEN, MSHEAR, UT2=0, EXT2 3,16,48). Outputs s3://torus-lbm-778812951108-use1/
fourfold-lbm/inner2/out/<kind>_<deg>.{npz,json,log}; log.txt every 5 min; DONE marker; self-terminates, hard limit 9 h.

## Part 42 (2026-12-03): drop scan result; bubble relaunch
Drop jobs (12 angles) finished on i-08046948b55592a12. The bubble jobs on that instance had failed (analysis/an.py missing
from the tarball; fixed and re-uploaded). Relaunch: c7a.16xlarge had no capacity and the spot count was still held by the
old request (cancelled sir-ighr2qbj); running on spot c6a.8xlarge us-east-1f, i-0f3764c2ba693f6a8 (15 bubble jobs,
started 14:57 UTC). Profiles copied to data/closure/inner2_scan/ (drop 5, 17.07, 41.07 from the local runs).
**Window choice.** The adaptive start rule (|S - far cubic| < 1e-3) fell through to 30-32 lu at most angles: the window
[32,56] is too short and the intercepts move by up to 1-2 with +4 lu. Scanning the start a = 12..32 at fixed end 56:
from 5 to 41 deg there is a plateau a = 16-24 (Gamma to 0.01, X_l, X_v to ~0.1); a = 28-32 is noise. Final rule: a = 16,
20, 24 (spread quoted).
**Near the axis** the extraction does not converge: 4 deg drifts (X_l -2.7 -> -1.3 as a goes 12 -> 28), 3 deg
(Gamma -4.7..-5.6, X_v 4 -> 58) and 2 deg (Gamma -5..-16) diverge with the window. The vicinal step spacing 1/theta
is 14-29 lu there, comparable to the window, so the flat state is not translation-invariant on the fit scale. On the
drops (R 20-60) the arc |theta| < 5 deg is 2-5 lu, below the interface width, so the flat-state expansion does not apply
there either. Treatment: X held at its value at theta_min = 4, 5, 6 deg.
**Drop result** (b_side = q[X]_4, zero mean flux), central theta_min 5, a 20:
- common -0.226, range over theta_min 4-6 and a 16-24: -0.26..-0.13 (theta_min 4: -0.13..-0.17; 5: -0.22..-0.23;
  6: -0.24..-0.26). Data: -0.178 (a free) / -0.208 (a = 0); band -0.18..-0.25. **Agreement** within the near-axis spread.
- sides: b_l +0.04..+0.13 (data -0.16/-0.25), b_v -0.33..-0.56 (data -0.20/-0.16). The split does not match: theory
  b_l - b_v = +0.57 vs data ~0. The split is the second-order four-fold interface velocity ([Jc_l - Jc_v]_4); the common
  part does not depend on it.
**Bubble scan (Part 42 cont.)** Spot capacity was poor (7 interruptions in us-east-1/us-west-2; c7a.16xlarge none,
MaxSpotInstanceCount held by a cancelled request for minutes; us-east-2 has no spot quota). What worked: one job per
small instance (c7a/m7a.xlarge), spread over zones and regions, relaunching whatever was reclaimed; plus local runs.
Shard C's script used a bare `wait`, which also waits for the sync loop: its instance (i-0431e0682523fee43, m7a.4xlarge
us-east-1b) finished its jobs at ~18:40 and idles to its 9 h shutdown (~02:25 UTC) -- left for the user to confirm
termination; script fixed (cloud/bootstrap_inner2_shardC.sh: wait $PIDS).
**Numerical fragility (bubbles, ~12-20 deg).** With the bubble inputs the member / second-order solves are
ill-conditioned between about 12 and 20 deg: AWS (python 3.11, 2 BLAS threads) blew up at 12.5 and 21 (Gamma1 -36, -31)
and gave wrong values at 14 (Gamma1 0.82, resid2 1.5e-8, Gamma2 +101) and 19 (resid2 7.6e-10, Gamma2 +9.3); the same
12.5 deg solve run locally (python 3.13, 1 thread) is regular; DTH 1e-2 rescues 21 deg but not 12.5 (member Newton
matrix singular locally; second order diverges on AWS). Acceptance: Gamma1 0.46-0.55 (all good runs), resid2 <~3e-10,
Gamma2 continuous. Cross-checks: 17.07 AWS vs local Gamma2 -0.679/-0.658, X_l 3.2-3.4/3.2, X_v -4.8..-5.0/-4.7..-4.9;
33.07 AWS vs local +0.725/+0.666, X equal to 0.1. Rejected profiles: data/closure/inner2_scan/failed/ (README).
Bubble angles used: 5, 6, 7, 9.07, 11, 12.5 (local), 15.5 (local), 17.07 (local), 21 (DTH 1e-2), 23, 25.07, 29,
33.07 (local), 37, 41.07 (local). Gamma2: -0.39 -0.53 -0.63 -0.75 -0.88 -0.88 -0.79 -0.66 -0.21 +0.05 +0.29 +0.71
+0.67 -0.05 -1.11.
**RESULT (scripts/inner2_scan_final.py -> data/closure/inner2_scan_final_0.25.json)**, theta_min 5, a 20; range over
theta_min 4-6, a 16-24:
| | theory common | data common (a free / a=0; band over fits) | theory b_l, b_v | data b_l, b_v |
| drops | -0.226 [-0.260,-0.130] | -0.178 / -0.208 (-0.18..-0.25) | +0.06, -0.51 | -0.16/-0.25, -0.20/-0.16 |
| bubbles | +0.122 [+0.112,+0.158] | +0.055 / +0.112 (+0.055..+0.195) | -0.04, +0.28 | +0.16/+0.29, -0.05/-0.06 |
-> The common R^-2 part is closed for drops and bubbles (sign, size and drop/bubble asymmetry), no free parameter.
-> The side split is not: data - theory in (b_l - b_v) = -0.53/-0.67 (drops), +0.53/+0.67 (bubbles): equal and
opposite. A term odd under drop<->bubble inversion that only moves flux between the sides: the signature of a
reference-surface mismatch (side fluxes of the data vs the theory's equimolar surface: a shift delta times the radial
derivative of the 1/R mode-4 outer flux, r^(+-3), r^(+-5), flips with inversion). Hypothesis, to check next.

## Part 43 (2026-12-03): the side split closed by mass conservation
All cloud resources shut down (AWS: nothing left in any region; RunPod: none). Per-run JSON summaries saved in
data/closure/inner2_scan/aws_json/.
**Reference-surface hypothesis (Part 42) fails by ~50x:** the planar (inner pin) vs areal (drop R_eq) equimolar
surfaces differ by M/(drho R) (first moment), a few lu^2 / R; times R d(rho u_r)/dr = -rho(a + 4V) (continuity) the
split moves by ~0.01, not 0.6. The 1/R-flow correction is also too small (slopes -9.8/-8.6 per side: 0.005 drops,
0.025 bubbles).
**Exact identity:** d(r J_r)/dr = -d(J_theta)/dtheta -> R (J_l - J_v)(R) = dQ/dtheta, Q = int (J_theta - bulk
continuation) dr (excess tangential mass flux of the layer), all orders. Q = Q0 + Q1/R: first-order split Q0'
(checked: q[dA0/dtheta]_4 = 0.0166 = the inner first-order split for drops), second-order split Q1'.
**The solve satisfies it per angle** (Jc_l - Jc_v vs dA1/dtheta, A1 = int(t.J1 - bulk fit) with liquid cubic /
vapour Oseen basis: drops 4.04/4.18 at 12.5, 5.63/5.29 at 21, 3.50/3.48 at 25; bubbles 6.71/6.71 at 15.5, 8.27/8.09 at
21). The discrepancy was the wedge |theta| < theta_min: Q odd under the lattice mirrors -> Q(0) = Q(pi/4) = 0, so the
wedge integral of the split is Q1(theta_min) (drops A1(5) = -0.87), while holding X at its 5 deg value put only
~-0.24 there. Mass conservation fixes the wedge's contribution (cos4theta weight within 3% at 5 deg).
**Result** (scripts/inner2_split_massbalance.py -> data/closure/inner2_split_massbalance_0.25.json; theta_min 4-6,
windows 16-24, vapour basis Oseen/cubic):
| | split l-v | b_l | b_v |
| drops | -0.13 [-0.20,-0.12] (held: +0.57) | -0.29 [-0.36,-0.19] vs data -0.16/-0.25 | -0.16 [-0.20,-0.03] vs -0.20/-0.16 |
| bubbles | +0.44 [+0.43,+0.59] (held: -0.32) | +0.34 [+0.33,+0.45] vs +0.16/+0.29 | -0.10 [-0.19,-0.06] vs -0.05/-0.06 |
Within the data's 0.1-0.15 per side. The common part is unchanged (no conservation law for it; its wedge stays
the main uncertainty, -0.26..-0.13 for drops).
**1/R flux re-tested:** data R(m-m4)-pred1 (deformation corrected) minus b_theory/R: drops liquid
+0.0034/+0.0009/-0.0002/-0.0010, vapour -0.0007/+0.0003/+0.0004/+0.0006; bubbles liquid -0.005/-0.0011/+0.0005/
+0.0016, vapour +0.0019/+0.0012/+0.0008/+0.0002 (R 20..60); common means +0.0004 (drops), 0.0000 (bubbles): the
first-order flux at Lambda 1/4 holds to 0.001 in Rm (was 0.003).
**Still open:** the common part in the near-axis wedge; the second-order layer at Lambda = 1/8, 1/6, 0.35 (asymptotic
displacement range is across models; only Lambda 1/4 tightened); the liquid- vs vapour-pressure forms of the
kinetic relation (need second-order pressures).
Paper: App. F new paragraph "Split between the sides" (identity as an equation), open question, Sec. VII F sentence,
conclusions updated.
**Paper cleanup (Part 43 cont.):** App. F paragraph on the V1 response rewritten: removed the stale short-slab
comparison ("the common part does not agree: -0.33 vs -0.06", Gamma2 +8.3 at 2 deg, R^-2 coefficients -0.17/-0.24,
terrace-cut argument); kept the V1 sensitivities; Gamma2 quoted from the long slab; the second-order pressure jump's
angle mean from the converged runs is -0.065 (drops and bubbles alike) vs measured Tolman terms -0.041/-0.047 --
left open (40% larger).
Not explained / not proved (list for the user): slopes 0.86-0.97 and model-dependent intercepts of B (slow 1/R
convergence shown only for G=-5.5); bubbles' |B| 85-92% of drops'; spheres' zero 0.30 vs 0.26; band criterion is a
heuristic; Tolman coefficient; liquid vs vapour forms (0.0060 vs 0.0069); common R^-2 part in the near-axis wedge;
empirical: Stokes fits despite vapour inertia, no tangential effect on the kinetic relation, K across offsets;
bubble 12-20 deg solve fragility.

## Part 44 (2026-12-05): revision after the Grok 4.7 review (steps 1-3 of 4)
Review: `review/grok4point7extrahigh.tex` (on the author's Mac only). Step 4 (Appendix F as a method, trim conclusions) not done yet.
New checks:
- Prop 2(b) for every non-axis rational normal, D2Q9 and D3Q19 (`theory/prop2_general.py`). In Fourier along n, eliminating F
  leaves rho (S - |P varsigma|^2) = 0 (projection in the h-weighted link space); rho_hat(k) != 0 only where at most one k N_alpha
  is not in 2 pi Z (and all cos(k N_alpha/2) != 0) -> rho periodic in n, cannot join two phases. Checked for 12 normals x 5 Lambda.
- Quadrature of the 14-orientation closure (`scripts/closure2_quadrature.py`): linear vs PCHIP vs clamped spline vs half sets:
  spread <= 0.3e-4 in B for Lambda <= 0.35 (~1%), up to 0.8e-4 at Lambda = 1. Continuous family (feedback_predict B_closure) vs
  rational (bigbox2 B_flux_pred): <= 0.6e-4 in B. Bubble table now uses B_flux (14.9, 5.9, -7.5, -18.9) like the large-drop table.
- Vapour inertia on the large drops (`theory/inertia_scan.py` -> inertia_scan.json): fourfold inertia/viscous, annulus 6-15 lu:
  1-6 % for R <= 40, Lambda <= 1/4; 12 % (1/4) and 17-23 % (0.35) at R = 60; Re_v = |u_r4| R/nu = 0.3-7. Full momentum flux minus
  Stokes-fit stress, extrapolated to R: d a4 = -0.1 .. -1.3e-4, no clear trend in R (same size as the identity residual delta).
- Run exclusions: 25 of 588 2D runs (2 at Lambda = 1, R 26, stencil6 + 1 at G-5.8), 0 of 56 3D runs.
- 2D virial tension: axis/diagonal differ by ~5 % (eps = T4/sigma = 0.023); the sphere appendix's "0.2 %" was wrong.
Manuscript: abstract rewritten (scale factor, 2D scope, effective A, spheres separate); Prop 2(b) general with proof; new Sec.
III C (gradient expansion, fifth order); A vs A_inf separated (A_inf uncertainty 0.01-0.02, sign open: kinetic forms differ by
0.008 in m1 = 0.02 in A); Stokes caveat + inertia numbers beside the jump conditions; jumps renamed N_4, S_4; Lambda* table uses the
large-drop zero for G-5.5 + systematic note; Tolman/Lulli cited; spurious-current paragraph; TRT+Guo scope sentence; bubble ratios
(0.85, 0.74, 0.61, 0.92) with sums; fig. closure caption radii; data statement points to the repository (currently PRIVATE:
must be made public/archived before submission). App F: Q -> \mathcal Q (same object as the intrinsic current).

## Part 45 (2026-12-05): revision step 4 -- Appendix F as a method, second order out of the narrative
- App. F rewritten in five parts: order-one states (zero-shear family, why the third tangential force), first order
  (operators, matching, checks), second order set-up (operators, inputs, bulk extraction with Oseen vapour basis and
  mass-balance side fluxes, near-axis cutoff, conditioning/acceptance with the discarded 14/19 deg and 21 deg at
  dtheta = 1e-2), accuracy, results (Gamma_2, V_1 and its sensitivity, deformation correction, common part, mass-
  conservation split Eq. split, pressure-jump vs Laplace 1/R term open), bubbles/layer moment/projection.
  Removed the history (short-slab values, "now resolved", "superseded", "had missed").
- Main text: new subsection VII I "The remaining residual" (residuals, V sensitivity, what second order settles: split
  and the 1/R flow sensitivity; what it does not: common part near axes). Discussion "Open questions" cut to three
  items. Conclusions 805 -> 513 words, closed statements only, one sentence on the R^-2 status.

## Part 46 (2026-12-05): second-round review (review/grok4point7extrahighv2.tex)
- Prop 2(b) restated: no flat rest state joining two bulk densities unless the normal is along an axis. Periodic rest
  densities exist for some normals ((3,1): k = 2pi/3, 4pi/3, period 3; (2,1): none, k = pi killed by cos A_y = 0).
  Proof now spells out the sin(A+B) = sin(A-B) = 0 case and the cos A != 0 condition; the heteroclinic step uses the
  increments rho_{n+1} - rho_n (summable, continuous transform, vanishes off a finite set -> zero). Nyquist for the axis
  shown from the recurrence (-2 rho_hat = 0). Abstract, intro, conclusions: "flat interface joining the two phases".
- Shape law is now Proposition 3 with hypotheses (symmetric stress, mode-4 Stokes bulks, linear deformation) and a
  four-line proof: 4RN - RS = -30 nu M (Stokes, eq:jumps) = 60 (sigma a4 + Z4/R) (layer). Verified with
  theory/stokes_mode.py.
- Sphere weights derived in App. D: degree-4 Stokes jumps (39/4, 48/5, 15, 12; 3/4, 3/5, 9, 9), layer 18 sigma c + 2T4 +
  20 Q4 and -(T4 + Q4), slip closes the system -> 1026/1053/20/40/180 over 1080, plus (1100, 1120) Q4; Wulff check
  Q4 = -T4 -> c = T4/sigma. Reproduced by theory/stokes_mode3d.py.
- Abstract now gives A_inf = -0.015..-0.005 with uncertainty 0.01-0.02, sign open.
- Not yet done (from review/recommendationforadditionalproofs.tex): link-spread stress lemma, Gauss-sum derivation of
  the R^-1/2 offset prefactor and the offset-average lemma, the last substitution of Prop 1 on the page.

## Part 47 (2026-12-05): third-round review (review/grok4point7extrahighv3.tex)
- The review's counterexample is right: rho_n = n, F = N/3 is an exact rest state for every normal and Lambda
  (hydrostatic F = c_s^2 grad rho, exact on linear rho). The clauses "diagonal: only uniform" and "otherwise periodic"
  were false (k = 0 carries polynomials, and double zeros give n e^{ikn}); the increment argument needed summable steps.
- New Prop 2(b): a flat rest density with finite limits at both ends is uniform unless the normal is along an axis.
  Proof: Fourier step shows the Schur complement is not identically zero for non-axis normals -> over C(z) the rho-column
  is outside the span of the F-columns -> a Laurent polynomial q != 0 with q(E) rho = 0 for every rest density (after
  clearing E^s + 1 and 1 - 4 Lambda T^2). Any solution sum p_j(n) lambda_j^n with two finite limits is constant
  (dominant-modulus argument + mean square of almost-periodic sums). No root bookkeeping, no summability hypothesis.
- Diagonal remark corrected: (2T1 - T2) r1 = 0 gives T1^3 r1 = 0, not r1 = 0; rho_n = n stated as the simplest
  non-uniform rest state. Sphere reduction now carries T4/54 (20/1080 = 1/54).

## Part 48 (2026-12-05): fourth-round review (review/grok4point7extrahighv4.tex)
- Eliminant now justified by S - |P varsigma|^2 not identically zero (cleared factors not identically zero), not by the
  isolated zeros of the cleared factors.
- Limit step written out: quotient = leading trigonometric sum + o(1); Cesaro mean square sum |c_j|^2 > 0 rules out
  r > 1, r < 1, and r = 1 with d >= 1; pure unimodular oscillations: zero mean -> limit 0 -> mean square 0.
- Axis parenthetical corrected: the density is free and part (a) fixes the force from it.
- Diagonal formula: r_sigma^0 = (3 sigma F - 2 T_sigma rho)/(1 - 4 Lambda T_sigma^2) (link (1,1) has e.F = 2F).

## Part 49 (2026-12-06): fifth-round review (review/grok4point7extrahighv5.tex)
- ERROR FIXED: delta column of the large-drop table used sigma = 0.059 (scripts/bigbox2_analyze.py) while B_flux used
  0.0636. With 0.0636: delta lin (-3.2, -3.0, -2.2, -1.2), quad (-1.1, -1.2, -0.3, -0.2) x1e-4. Quadratic closes within
  the vapour Stokes error (-0.1..-1.3, same sign); linear does not. Script fixed; summary updated by
  scripts/bigbox2_sigma.py (no rerun needed: fits are linear). Table now shows B lin/quad.
- Large drops: B = 0.970 B_flux - 5.36e-4; offset = delta + (Stokes flux excess) nu/sigma; ~3.5e-4 is the 1/R bias.
  Small-drop slopes 0.86-0.97 labelled as such; offset grows as interface narrows; separated from 1/R only for G-5.5.
- Conclusions: sphere fit with offset and zero 0.30 vs 0.26; bubbles as sign reversal (61-92 %); practical lead.
- Abstract rebuilt (four core statements + effective A, bubbles, R^-1/2, spheres); A_inf removed from abstract.
- Band criterion: upper edge stated; G-5.5 diagonal inside band from ~1/6 to 0.245; flux zero 0.203 is the definition.
- Residual subsection cut to three facts; details moved to App. F "Residuals of the first-order flux".
- Notation: flat normal is \mathbf n (was \bm\nu); proof uses chi and \mathcal E; m4 = (m_l + m_v)/2.
- 3D per-side stresses added (39/4, 15; -3/4, 9 inside; -48/5, 12; 3/5, -9 outside) from theory/stokes_mode3d.py.
- Guo-source sentence by the spurious-current paragraph; excluded runs: 7 at Lambda = 1; R 40:10, 26:7, 20:6, 13:2.

## Part 50 (2026-12-06): sixth-round review (review/grok4point7extrahighv6.tex)
- Large-drop relation now quoted with the quadratic extrapolation where the identity holds: B = 0.98 B_flux - 2.7e-4
  (B - B_flux = -1.5, -4.1, -2.3, -3.0e-4 = delta + quadratic Stokes-flux excess 0.16..1.12e-4 x nu/sigma). Linear
  0.97 B_flux - 5.4e-4 kept as the effective coefficient on R = 20-60. Removed "3.5e-4 of it is slow convergence"
  (that number is the linear fit of the *predicted* a4(R)); the measured lin - quad gap is 1.4-3.3e-4.
  Same split in the conclusions and the closure-figure caption.

## Part 51 - Overview figure (Fig. 1)

- New `scripts/mechanism_figure.py` -> `manuscript/figs/mechanism.pdf`, placed in the introduction.
  (a) Measured interface of a D3Q19 drop (R = 13, Lambda = 1/2, tau+ = 1, G = -5.5, box 64, 40000 steps; the
  same run as data/map3d r0 = 13.3, c4R = 0.0268), deviation x31. Residual after K4 (rms 1.5e-3 of 2.6e-3) is
  exactly cubic-symmetric (48-image average: antisymmetric part 1e-15), so it is higher cubic harmonics.
  (b) D2Q9 drop, R = 20, same model (box 96, 80000 steps, a4R = 0.099): mass-flux streamlines; ring = sign of the
  cos4 normal flux at R+3 (m < 0: condensation on the axes, evaporation on the diagonals, consistent with
  a4 = -nu m/sigma > 0); liquid flows axis -> diagonal (jt sin4 > 0 inside, < 0 outside).
  (c) Four-step chain with references in the caption (Sec. IV, Sec. VII, Prop. 3, Secs. VII C-G).
- Reduced fields committed as data/mechanism/fields.npz (155 kB); raw fields not committed.
- Added label sec:fluxflat. Paper now 23 pages.

## Part 52 - Three explanatory figures

- `scripts/layer_figure.py` -> figs/layer.pdf (Fig. 9, Sec. VII B): schematic of the matching behind Prop. 3 -
  straightened period axis-to-axis with Stokes flows, m cos4, t sin4, circle r = R, displaced equimolar surface
  (drawn for m > 0, a4 < 0; liquid moves toward the axes, vapor away, as mass balance requires); free-body piece of
  the layer (faces: N4, S4; ends: T, Q, M); the two evaluations of 4RN4 - RS4.
- `scripts/large_drop_figures.py` -> figs/flux_radius.pdf (Fig. 8, Sec. VII A/D): m vs 1/R with lin/quad fits and
  m4_pred stars; angular profile of the size-independent flux (liquid circle, R = 40, 60 pointwise) vs J(theta).
  -> figs/large_drops.pdf (Fig. 10, after Table II): a4 vs 1/R with fits and B_flux stars; a4 + nu m/sigma vs 1/R
  (intercept delta, Stokes-error band) with the predicted layer part -Z4/(sigma R) dotted.
- Plotting the profile showed the text's "departures up to 4e-4 within a few degrees of the axis" was wrong for
  Lambda = 0.35 (8.9e-4 at 1 deg). Now: within 7 deg, up to 3e-4 for Lambda <= 1/4 and 9e-4 at 0.35.
- Paper 24 pages.

## Part 53 - Three more figures (lattice sketches, convergence)

- `scripts/lattice_sketches.py`: figs/flat_links.pdf (Fig. 2, Sec. IV): D2Q9 links and lattice lines for N = (1,0),
  (1,1), (2,1) with shifts s_i = e_i.N; figs/curved_step.pdf (Fig. 12, Sec. VII "flux at order 1/R"): a diagonal step
  of j = 2 links from P at distance phi outside r = R = 4; flat levels phi, phi + jc; curvature term
  (1/2) j^2 kappa (t.e)^2; normal turn j kappa (t.e). At R = 4 the first-order values (2.95, 28.6 deg) exceed the
  exact ones (2.75, 17.2 deg); caption says drawn much more curved than the drops.
- `scripts/convergence_figure.py` -> figs/convergence.pdf (Fig. 13, Sec. VII G), data/closure/convergence_figure.json:
  a4R - B_cl R vs 1/R per Lambda: drops; inner problem with measured liquid pressure (fixedB_compare x 0.928);
  Eq. (mR) with drops' V(R) (quadratic in 1/R beyond R = 60, band to linear); stars A_closed x 0.928.
  Limits of the quadratic curves -0.0128/-0.0124/-0.0133/-0.0057 = Table III "A_inf with drops' V0".
  Errors at R = 20-60: self-consistent <= 0.0145, measured pressure <= 0.0102 (text: 0.016, 0.015).
- Correction: the R = 120-240 prediction in the text (-0.007..+0.006) used the linear V extrapolation only; with the
  quadratic one (the one behind A_inf) it is -0.011..+0.001. Text now -0.011..+0.006 depending on the extrapolation.
- Paper 26 pages.

## Part 54 - Appendix figures

- `theory/kinetic_slab_profile.py` -> data/closure/kinetic_slab_21.npz: one through-flux slab, normal (2,1),
  Lambda = 1/4, 96 lu, J = 2e-4 (err 8e-16; rho_l1 - rho_l2 = -3.76e-4, K = -1.063, rho* = 2.24833).
- `scripts/appendix_figures.py`: figs/kinetic_slab.pdf (Fig. 15, App. E): density with the two interfaces, flux
  direction and fan shapes; rho - rho_static with the 8-12 lu reading windows and 2J/K.
  figs/inner_problem.pdf (Fig. 16, App. F): qK(theta) and Gamma(theta) for four Lambda (curved2_*.json);
  Gamma_2(theta) at Lambda = 1/4, drops and bubbles, fit starts 16/20/24 lu (inner2_scan_final_0.25.json), wedge
  < 5 deg shaded (2-3 deg diverge, 4 deg drifts).
- Paper 26 pages.

## Part 55 - Graphical abstract (not in the paper)

- `scripts/graphical_abstract.py` -> manuscript/figs/graphical_abstract.{png,pdf} (2400x990 px), data
  data/mechanism/abstract.npz. Measured steady drops, same magnification and color scale within each pair:
  3D D3Q19 R = 13: Lambda = 1/2 (c4R 0.0268) -> Lambda = 0.3, the measured zero of B on spheres (c4R 0.0177; new run
  converged by 5000 steps, equals map3d r0 = 13.3). The 3D solver has no higher-order force stencil, so only Lambda.
  2D D2Q9 R = 20: BGK tau = 1, D2Q9 force (a4R 0.0452) -> TRT Lambda = 1/6, eighth-order stencil (a4R 0.0077); both
  equal the committed map runs (0.0452, 0.0077).

## Part 56 - Readability revision (user: items 1-3, 5-7 of my list; no symbol table)

- Split old Sec. VII (10 subsections, ~6100 words) into VII "Mechanism and magnitude" (cycle, outer flow and
  shape law, flux from flat interfaces, comparison with drops; ~2600 words) and new VIII "Beyond the leading order"
  (displacement, flux at 1/R, convergence, drops and bubbles, residual; ~3300). New labels: sec:cycle,
  sec:comparison, sec:flux1R, sec:beyond, eq:kinetic, eq:closure, app:V0. All sec:mechanism refs re-pointed.
- Abstract 326 -> 256 tokens (~230 words): problem, two parts, Prop. 2, cycle, -nu m4/sigma, flux from flat
  interfaces (1e-4), Lambda* computable, bubbles/spheres one line. A_inf, R^-1/2, 0.86-0.97 moved out.
- Practical-summary box (float, page 2): A from stencil (0.03 -> 0-0.01), Lambda* model-dependent (0.14-0.43, ~0.3
  spheres), how to estimate it from two flat interfaces, both remedies give a4R < 0.01 (4-6x below BGK tau=1).
- Opening sentences for III, IV, V, VII, VIII; closing summaries for V, VII D, VIII. Sentences split throughout.
- Moved to appendices: run-exclusion details (App. G), vapor-inertia numbers (App. D), quadrature and tension
  choice incl. Tolman/Lulli remark (App. E), order-one V0 extrapolation details (new App. F subsection).
- Conclusions trimmed (linear-fit relation, 3D fit numbers, alpha moved out; kept quadratic relation, A_inf range,
  bubble 61-92%). Numeric check: no new numbers; only dropped middle values now in tables/figures.
- Paper 27 pages.

## Part 57 - Physical Review E conventions

- Removed the practical-summary box (not used in PRE); its content now sits in the Discussion paragraph
  "Practical consequences" (stencil reduces A 0.03 -> 0-0.01; Lambda* at any viscosity; both remedies 4-6x;
  how to estimate Lambda* from the axis band and the diagonal state; BGK tau=1 remark).
- Contact line in APS form (\email[Contact author: ]); removed \homepage ORCID line (ORCID is entered at submission).
- Data availability statement in APS wording ("The data that support the findings of this article are openly
  available ..."); order ack -> data availability -> appendixes -> references, as APS style requires.
- Table I notes converted from manual superscripts to REVTeX table footnotes; general note moved into the caption.
- Still to do before submission: archive the repository with a DOI and cite it (APS asks for a persistent
  identifier in the data availability reference); repository is currently private.

## Part 58 - Citable data and AI Use Disclosure (APS policy)

- Repository confirmed public (GitHub API: visibility public). No LICENSE file yet.
- Data availability statement now cites the repository as Ref. AsadiData2026 (refs.bib @misc, version of
  8 Dec 2026); added CITATION.cff. A DOI still needs Zenodo (user enables the GitHub integration, then makes a
  release); then add doi to AsadiData2026 and CITATION.cff.
- AI disclosure moved out of the Acknowledgments (now removed: it held only the AI sentence) into an unnumbered
  "AI Use Disclosure" section after the Data availability statement (no conflicts-of-interest statement exists),
  stating tool and version (Claude Opus 5.5; Grok 4.7 for reviews), what it did (derivations, code, simulations
  and analysis, drafting/revising claims), that figures are script-drawn data plots and schematics (no AI imagery),
  and how the author directed and verified. APS also requires research use in the methods: one sentence at the
  end of Sec. II points to the disclosure.

## Part 59 - License and release v1.0

- LICENSE (MIT) for code; LICENSE-DATA (CC BY 4.0) for data/ and manuscript/figs/; manuscript text, review/,
  notes/ excluded (all rights reserved, pending journal copyright). README License section; CITATION.cff version 1.0
  with both licenses; data availability statement names the licenses; reference note "Version 1.0".
- GitHub release v1.0 created through the API. The Zenodo webhook could not be checked from here (hooks API not
  permitted through the proxy); if the Zenodo integration was not on before the release, a new release is needed
  for a DOI.

## Part 60 - Zenodo fix

- Zenodo marked release v1.0 "Failed". cffconvert shows CITATION.cff -> Zenodo metadata with license id as a list
  [MIT, CC-BY-4.0]; a Zenodo record takes one license. Added .zenodo.json (takes precedence over CITATION.cff):
  title, upload_type software, HTML description with the dual-license note, creator with ORCID and affiliation,
  license "mit", keywords, version 1.0.1. CITATION.cff license now single MIT (data license stated in LICENSE-DATA,
  README, the paper). Reference note "Version 1.0.1". User to publish release v1.0.1.

## Part 61 - DOI and arXiv package

- Zenodo v1.0.1 published: DOI 10.5281/zenodo.24982016 (v1.0 failed on the license list). Reference
  AsadiData2026 now Zenodo with DOI, version 1.0.1, source URL; CITATION.cff doi; README DOI badge and citation line.
- scripts/make_arxiv.sh builds fourfold-lbm-arxiv.tar.gz (main.tex, main.bbl, 16 figure PDFs, 0.6 MB) and checks
  that it compiles on its own; output text identical to the repository PDF. Tarball git-ignored.

## Part 62 - Author name

- Author is Mohammad Bagher Asadi (user). Updated main.tex \author, refs.bib (Asadi, Mohammad Bagher -> "M. B. Asadi"),
  CITATION.cff, .zenodo.json, LICENSE, LICENSE-DATA; rebuilt PDF and the arXiv package. The Zenodo v1.0.1 record
  still says "Asadi, Mohammad": the user can edit its metadata on Zenodo (no new version needed).
