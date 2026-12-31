# Drop deformation by spurious evaporation and condensation in pseudopotential lattice Boltzmann models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25817988.svg)](https://doi.org/10.5281/zenodo.25817988)

Code, data, and manuscript for: M. B. Asadi, *Drop deformation by spurious evaporation and condensation in
pseudopotential lattice Boltzmann models*.

Why are drops in pseudopotential (Shan-Chen) lattice Boltzmann simulations slightly square, and how does the deformation
depend on the relaxation times? The model is the two-relaxation-time (TRT) collision with Guo forcing and the classical
equilibrium.

## Main results

1. **Exact steady equations** in closed form for any force law (`theory/steady_symbolic.py`, `theory/steady_check.py`). Up to
   terms of second order in the velocity, the shape depends on the relaxation times only through
   `Lambda = (tau+ - 1/2)(tau- - 1/2)`.
2. **No drop at rest** (`theory/rest_general.py`, `lean/`). On D2Q9 and D3Q19 every density field at rest is a sum of functions of
   one coordinate each. Only axis-normal flat interfaces can be static.
3. **Size-independent anisotropy** (`data/map1/`). Besides a finite-size part, the fourfold amplitude has a part `B` that does not decrease
   with the drop size. It depends on the collision, through `Lambda`, and on the force law.
4. **Mechanism of B** (`theory/closure2.py`). A drop carries a steady fourfold mass flux `m4` through its interface, and
   `B = -nu m4/sigma` in two dimensions. `m4` follows from flat interfaces without a free parameter.
5. **Test on large drops** (`scripts/symmetric_drops.py`): R = 20-140 at three interaction strengths, extrapolated in `1/R` and to slow
   flow. Bubbles give the same flux with the opposite sign.
6. **What sets the zero of B** (`theory/zero_formula.py`). To leading order in the gradients `Lambda*` follows from the equation of state and the stencil. For a given stencil isotropic
   to sixth order it tends to 1/10 when the interface widens because the attraction weakens, but not when the stencil widens the interface.
7. **Finite-size part at any radius** (`theory/round_drop.py`). An expansion in the anisotropy of the lattice, with the curvature exact, gives the
   finite-size part without a fitted parameter: 106 averages of large drops to 1.4e-5 in `a4`, and 100 drops run after the prediction
   (`scripts/blind_drops.py`). It comes mainly from the anisotropy of the force stencil. The same expansion for spheres (`theory/sphere_drop.py`)
   shows that the zero 0.30 fitted on small spheres is a finite-size effect; for large spheres the theory puts it at 0.21. 24 spheres of radius 40 and 60, run after
   the prediction (`scripts/sphere_test.py`), agree with it to 1.8e-5 in `c4`.

**Predictions stored before the runs.** Commit 839f099 holds the predictions for the 100 drops of the finite-size test, commit 100441b those for the 24 spheres of radius 40 and 60,
commit 5b9f130 those for the 40 drops with the interaction function exp(-1/rho), and commit 86cea00 those for the eightfold part of 16 drops. The last one is not a blind test, because the result
for similar drops was already known. The runs follow in later commits. For the other tests (drops without the second-order moment, other stencils, drops at rest) the
predictions were also computed first, but were committed together with the drops, so the history does not document the order. The commits were exported from the working
repository on 30 December 2026, with their original author dates and without files that do not belong to this paper; the first commit condenses the work up to 23 December 2026.

**Known problem in old data.** The 12 runs with `"mix": -0.5` in `data/mix/map.jsonl` used a truncated force stencil, because `solver/sc2d.c` left out
negative weights at the time. They are kept as a record and are not used in the paper; `data/closure/blind_drops.json` has the correct drops.

## Layout

| Path | Content |
| --- | --- |
| `solver/sc2d.c` | 2D Shan-Chen D2Q9 solver, BGK or TRT (`TRT_LAMBDA=<value>` sets `tau-`) |
| `solver/sc2d_sym.c` | The same scheme on one quadrant, drop held on a lattice node (build with `-ffast-math`) |
| `solver/sc2d_free.c` | The same scheme on the full box, started from a held steady state, drop free to move |
| `solver/sc3d.c` | 3D (D3Q19) solver |
| `solver/sc3d_sym.c` | The same scheme on 1/48 of the box, for drops with the symmetry of the cube |
| `analysis/` | Shape measurement |
| `theory/` | Symbolic and numerical derivations, flat-interface solvers, curved inner problem |
| `scripts/` | Run lists, analysis, figures, and tables |
| `cloud/` | Job lists of the free large drops and bubbles |
| `lean/` | Lean 4 proofs of the lattice facts, the flat-interface rest condition, and the algebra of the finite-size theory (`FiniteSize.lean`, checked with Lean 4.34.1) |
| `data/` | Stored measurements from which the figures and tables are built |
| `manuscript/` | The paper (`main.tex`) and its Supplemental Material (`supplement.tex`), REVTeX |
| `tests/` | `make test` |

## Which script makes what

| Item in the paper | Script |
| --- | --- |
| Table of the large drops | `scripts/symmetric_jobs.py` (runs), `scripts/symmetric_drops.py` (fits), `scripts/table_models.py` (rows) |
| Effect of the lattice-offset correction on the large drops | `scripts/offset_correction.py` |
| Predicted flux and its uncertainty | `theory/closure2.py`, `scripts/closure2_quadrature.py`; second construction `theory/closure_cont.py`; tension `theory/virial_tension.py` |
| B from the calculated finite-size part, powers of 1/R, zeros with errors | `scripts/extraction.py`; limit of the finite-size theory at large radii: `scripts/limit_check.py` |
| Drops at G = -5.8 and tau+ = 1 against slow flow | `scripts/fast_table.py` |
| Density contour of the spheres read at the lattice nodes | `scripts/sphere_nodes.py` |
| Lambda of a round drop against its radius | `scripts/round_lambda.py` |
| Interaction function exp(-1/rho): prediction and drops | `theory/other_psi.py`, `scripts/second_psi.py` (runs: `scripts/symmetric_jobs.py`, psi_*, `EXPINV=1`) |
| Shape law for all harmonics, eightfold part of the shape | `scripts/harmonics.py` (runs: `scripts/symmetric_jobs.py`, eight_*) |
| B against the width of the interface; tension averaged over the orientations | `scripts/width_flux.py`, `scripts/tension_mean.py` |
| Free large drops and bubbles | `scripts/bigbox2_corrected.py`, `scripts/bubble_summary.py`, `scripts/free_held.py` |
| Terms of order 1/R (Supplemental Material) | `theory/curved_closed.py`, `theory/contour_offset.py`, `scripts/closed_summary.py`, `scripts/feedback_test.py`, `scripts/order_one_flow.py` |
| Resistance of the interface, source without its second-order moment | `theory/first_order_source.py`, `scripts/source_figure.py` (runs: `scripts/symmetric_jobs.py`, `FIRST=1`) |
| Zero from the equation of state, width of the interface | `theory/zero_formula.py`, `scripts/zero_figure.py` |
| Eighth-order stencil and lattice weights at low viscosity | `scripts/low_viscosity.py` (runs: `scripts/symmetric_jobs.py`, low8_*, `STENCIL` as below, and lat_*) |
| The same drops without imposed symmetry (free to move) | `scripts/free_jobs.py`, `scripts/free_drops.py` (solver `solver/sc2d_free.c`) |
| Drops with other force stencils | `theory/zero_formula.py flux`, `scripts/stencil_drops.py` (runs: `scripts/symmetric_jobs.py`, `STENCIL="W1 W2 W4 W5 W8"`; published peak currents: `EXPINV=1`) |
| Finite-size part at any radius: expansion in the lattice anisotropy | `theory/round_drop.py`, `scripts/round_drop_figure.py` |
| Closed formulas for wide interfaces, and a practical fit to the theory | `theory/closed_form.py` |
| Drops at rest in the schemes of Lee and Fischer (2006) and Guo (2021) | `solver/rest2d.c`, `theory/rest_drops.py`, `scripts/rest_jobs.py` |
| Comparison with two published tests | `solver/flat_relax.c`, `scripts/literature_checks.py`; known steady conditions: `theory/known_conditions.py` |
| Spheres | `theory/closure3d_full.py`, `scripts/closure3d_summary.py`; finite-size part: `theory/sphere_drop.py`, effect of the box: `theory/sphere_box.py`, tested in two dimensions with `theory/drop_box.py`, `scripts/sphere_drop_figure.py`; larger spheres: `scripts/sphere_predict.py` (predictions), `scripts/sphere_jobs.py` (runs, `solver/sc3d_sym.c`), `scripts/sphere_test.py` (comparison and table) |
| Figures | `scripts/*_figure.py`, `scripts/*_figures.py`, `scripts/lattice_sketches.py` |

`scripts/superseded/` and `data/closure/superseded/` hold earlier or exploratory calculations that the paper does not use, among them a
curved inner problem at second order. Their data were computed before a half-grid-cell error in the position of the equimolar surface
was corrected in `theory/curved.py`. They are kept for the record, are not maintained, and may not run from their present location.

## Reproduce

The figures and tables are built from the stored measurements in `data/`. The full fields of the large drops are not
included because of their size; `scripts/symmetric_jobs.py` (solver `sc2d_sym`) and `cloud/*_jobs.sh` (solver `sc2d`) list the runs
that produce them. Scripts that read raw fields take their directory as an argument or from the environment variable
`FOURFOLD_WORK` (default `work/`).

    pip install -r requirements.txt
    make solver/sc2d
    make test
    make manuscript

## License

Code is released under the MIT License (`LICENSE`). Data and figures (`data/`, `manuscript/figs/`) are released
under CC BY 4.0 (`LICENSE-DATA`). The manuscript text is not covered by either license. To cite the code or data, use DOI
[10.5281/zenodo.25817988](https://doi.org/10.5281/zenodo.25817988) (version 1.1) or see `CITATION.cff`.
