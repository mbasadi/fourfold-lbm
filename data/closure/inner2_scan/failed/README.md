Rejected second-order profiles (bubbles). Acceptance: first-order Gamma1 in 0.46-0.55 (all good drops and bubbles),
second-order residual <= 3e-10, Gamma2 continuous with the neighbouring angles.
- bubble_12.5_aws, bubble_21.0_aws (AWS, DTH 6e-3): first order blew up (Gamma1 -36, -31). The same 12.5 deg solve run
  locally (python 3.13, 1 thread) is regular (Gamma1 0.465, resid2 1e-10) and is used; 21 deg is used with DTH 1e-2.
- bubble_14.0_h6e-3: Gamma1 0.818, resid2 1.5e-8, Gamma2 +101.
- bubble_19.0_h6e-3: resid2 7.6e-10, Gamma2 +9.3 (neighbours -0.9..+0.05).
- bubble_12.5_h1e-2 (not kept): second order diverged (1e229).
The member/second-order solves are ill-conditioned for the bubble inputs between ~12 and ~20 deg: the outcome depends
on floating-point details (BLAS build, threads).
Cross-checks (not used): bubble_17.07_aws (Gamma2 -0.679 vs local -0.658; X_l 3.17-3.41 vs 3.17, X_v -4.8..-5.0 vs
-4.7..-4.9) and bubble_33.07_aws (Gamma2 +0.725, resid2 4.9e-10, vs local +0.666, 1.2e-10; X_l 0.14-0.23 vs 0.20-0.27,
X_v 0.22-0.24 vs 0.18-0.22). The local profiles are used.
