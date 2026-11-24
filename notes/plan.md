# Plan

| Step | Work | Status |
| --- | --- | --- |
| 1 | Exact rest condition, fifth-order expansion, Lambda-only property | Closed form derived and checked; written in manuscript Secs. II-III |
| 2 | Solvability integral for the fourfold normal load N4(Lambda) about the flat-interface orbit | Not started |
| 3 | Dense Lambda scan with TRT at two tau+; radii over one registration period; R = 10-40 | Not started (~1 CPU-hour) |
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
