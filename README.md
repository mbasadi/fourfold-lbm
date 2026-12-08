# Fourfold deformation of drops in forced lattice Boltzmann models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24982016.svg)](https://doi.org/10.5281/zenodo.24982016)

A theory paper, split off from `torus-isoperimetric-lbm`. Question: why are drops in
pseudopotential lattice Boltzmann simulations not round, and how does the deformation depend
on the relaxation time?

## Main results so far

1. **Exact steady equations in closed form** (manuscript Sec. II, `theory/steady_symbolic.py`,
   `theory/steady_check.py`). For D2Q9 TRT or BGK with Guo forcing, with
   `r_i = [3 e_i.(F + J) - 2 T_i (rho + E_i/w_i) - 2 Lambda T_i S_i/w_i] / (1 - 4 Lambda T_i^2)`,
   `T_i = tanh(e_i.grad/2)`, `J = rho u/(tau- - 1/2)`, the fields are steady iff
   `sum_i w_i e_i r_i = J` (momentum) and `sum_i w_i T_i r_i = 0` (mass). Holds to 2e-15 on a
   converged drop. Up to the O(u^2) term `E_i`, the shape depends only on
   `Lambda = (tau+ - 1/2)(tau- - 1/2)` and the flow scales as `1/nu`.
2. **Flat interfaces** (Prop. 2): axis-normal interfaces are static for every Lambda, with a
   Lambda-independent profile; diagonal interfaces can never be static and carry a steady flow
   whose state depends on Lambda. Confirmed by slab runs.
3. **Fifth-order anisotropy** (manuscript Sec. III). Expanding gives
   `F = cs^2 grad rho - M3/12 + (Lambda/36) grad lap^2 rho - ((Lambda - 1/10)/12) M5 + O(grad^7)`.
   The first relaxation-dependent anisotropic term vanishes at `Lambda = 1/10`
   (BGK `tau = 0.816`), not at the third-order value 1/12.
4. **Simulations agree** (`data/`). The BGK tau scan at R ~ 13 changes sign at
   `Lambda = 0.103 +- 0.002`. TRT runs at fixed `Lambda` give the same mean `a4 R` to `2e-4` for
   `tau+` from 0.7 to 3.0.
5. **Two contributions** (manuscript Sec. IV, `data/map1/`). A (Lambda, R) map of 216 runs gives
   `a4 = B(Lambda) + A(Lambda)/R`: a size-independent shape anisotropy B (zero at Lambda ~ 0.24)
   and a fixed displacement A (~0.03). The Lambda = 1/10 zero at R = 13 is a cancellation of the
   two. B follows the mismatch between the diagonal flat-interface band (1D solver,
   `theory/flat1d.py`) and the top of the Lambda-independent axis band (correlation 0.99).

## Open (see `notes/plan.md`)

- Mechanism of the size-independent anisotropy B (correlation with the flat-interface mismatch is
  established and predictive, not derived).

**Predictions tested so far** (zero of B, from flat interfaces, recorded before the drop runs):
2D, five models: within 0.01 for four (G -5.0, both higher-order stencils, G -5.5); G -5.8 0.43
measured vs 0.385 (1,1) / 0.421 (2,1). 3D spheres: predicted 0.25-0.33, measured 0.30 (0.28-0.32).
A is mostly a force-stencil effect (0.03 with the D2Q9 stencil, 0-0.01 with stencils 6, 8).
- The small remainder `a4 R = -0.003` at `Lambda = 1/10`.
- Dense TRT scans, force-stencil controls, one 3D check.

## Layout

| Path | Content |
| --- | --- |
| `solver/sc2d.c` | 2D Shan-Chen D2Q9 solver, BGK or TRT (`TRT_LAMBDA=<value>` sets `tau-`) |
| `analysis/` | Shape measurement (`an.py`) and its geometry helpers (`isotropy.py`, from the parent repo) |
| `scripts/slabscan.py` | Axis and diagonal slabs versus relaxation |
| `solver/sc3d.c`, `analysis/an3d.py`, `scripts/map3d_fit.py` | 3D (D3Q19) spheres and their fit |
| `scripts/map_runs.py`, `map_fit.py`, `cloud/bootstrap.sh` | (Lambda, R) map on EC2 and its fit |
| `scripts/scan.py` | Scan of `tau` (or `tau+` with `TRT_LAMBDA`) over several radii; fits mean and registration oscillation |
| `theory/` | Symbolic and numerical derivations |
| `lean/` | Lean 4 proofs of the lattice facts and the flat-interface rest condition (from the parent repo) |
| `data/` | BGK tau scan and TRT runs |
| `manuscript/` | Draft for Phys. Rev. E (revtex) |
| `notes/` | Plan and working notes |
| `tests/` | `make test` |

## Reproduce

    make solver/sc2d
    make test
    python3 theory/exact_rest.py
    python3 scripts/scan.py 64 1.0 13.30,13.55,13.80,14.05 30000 TRT_LAMBDA=0.1
    make manuscript

## Conventions

- All compute so far is CPU; ask before any GPU job over 2 GPU-hours.
- The manuscript is an academic paper: no run logs, dates or costs in the text.

## License

Code is released under the MIT License (`LICENSE`). Data and figures (`data/`, `manuscript/figs/`) are released
under CC BY 4.0 (`LICENSE-DATA`). The manuscript text and the `review/` and `notes/` directories are not covered by
either license. To cite the code or data, use DOI [10.5281/zenodo.24982016](https://doi.org/10.5281/zenodo.24982016) (version 1.0.1) or see `CITATION.cff`.
