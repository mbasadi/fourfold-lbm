Per-run summaries of the second-order solves (one JSON line each: Gamma1, Gamma2, resid2, side fluxes, settings).
- drop_*.json, bubble_*.json: AWS runs (s3 .../inner2/out), the bad AWS bubble_12.5/21.0 included.
- C_bubble_*: AWS shard C (alternative angles / DTH 1e-2).
- local_b*: runs on the session machine (b12_6e-3 = 12.5 deg, b15 = 15.5, b17 = 17.07, b33.07, b41.07).
Which profiles are used, and why the others were rejected: ../failed/README.md and notes/plan.md Part 42.
