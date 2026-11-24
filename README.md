# Fourfold deformation of drops in forced lattice Boltzmann models

A theory paper, split off from `torus-isoperimetric-lbm`. Question: why are drops in
pseudopotential lattice Boltzmann simulations not round, and how does the deformation depend
on the relaxation time?

## Main results so far

1. **Exact rest condition in closed form** (`theory/exact_rest.py`, manuscript Sec. II). For
   D2Q9 TRT or BGK with Guo forcing, a density field `rho` and force `F` admit a steady state with
   zero velocity iff

       sum_i w_i e_i [3 e_i.F - 2 T_i rho] / (1 - 4 Lambda T_i^2) = 0,   T_i = tanh(e_i.grad / 2),

   with `Lambda = (tau+ - 1/2)(tau- - 1/2)`. It matches the full nine-population system to
   machine precision. Corollary: the rest state depends on the collision only through `Lambda`.
2. **Fifth-order anisotropy** (manuscript Sec. III). Expanding gives
   `F = cs^2 grad rho - M3/12 + (Lambda/36) grad lap^2 rho - ((Lambda - 1/10)/12) M5 + O(grad^7)`.
   The first relaxation-dependent anisotropic term vanishes at `Lambda = 1/10`
   (BGK `tau = 0.816`), not at the third-order value 1/12.
3. **Simulations agree** (`data/`). The BGK tau scan changes sign at `Lambda = 0.103 +- 0.002`.
   TRT runs at fixed `Lambda` give the same mean `a4 R` to `2e-4` for `tau+` from 0.7 to 3.0.

## Open (see `notes/plan.md`)

- Curved-interface solvability integral: from Eq. (F5) to the drop shape `a4(Lambda, R)`.
- The small remainder `a4 R = -0.003` at `Lambda = 1/10`.
- Dense TRT scans, force-stencil controls, one 3D check.

## Layout

| Path | Content |
| --- | --- |
| `solver/sc2d.c` | 2D Shan-Chen D2Q9 solver, BGK or TRT (`TRT_LAMBDA=<value>` sets `tau-`) |
| `analysis/` | Shape measurement (`an.py`) and its geometry helpers (`isotropy.py`, from the parent repo) |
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
