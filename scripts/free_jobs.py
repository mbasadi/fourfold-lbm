"""Free drops at low viscosity (G = -5.5): one shell line per run. Each line first finds the steady state of the drop held on a node (solver/sc2d_sym.c,
accelerated, writes the populations) and then starts the full box without any symmetry from it (solver/sc2d_free.c), with noise of the density of 1e-5.
Eighth-order stencil with Lambda = 1/8 at tau+ = 0.6; lattice weights with Lambda = 1/4 at tau+ = 0.6 and 0.7; R = 20 and 40, four initial radii.
Two drops (eighth order, R = 40, k = 0 and 2) settle very slowly and were run longer, from noise of 1e-3.
  make solver/sc2d_sym solver/sc2d_free; mkdir -p held pops free; python3 scripts/free_jobs.py | xargs -P 2 -I{} sh -c '{}'
  python3 scripts/free_drops.py held free"""
EIGHT = " ".join(repr(x) for x in (4 / 21, 4 / 45, 1 / 60, 2 / 315, 1 / 5040))
CASES = (("8", 0.125, 0.6, "2.2712 0.0731"), ("w", 0.25, 0.6, "2.2469301651685667 0.055759661281720184"), ("w", 0.25, 0.7, "2.2469301651685667 0.055759661281720184"))
for R, steps in ((20, 300000), (40, 200000)):
    for st, lam, tau, rho in CASES:
        for k in range(4):
            n = f"{st}_L{lam}_t{tau}_R{R}_k{k}"
            slow = (st, R) == ("8", 40) and k in (0, 2)
            run = f"1e-3 {10 + k} 900000 1e-9" if slow else f"1e-5 {k + 1} {steps} 4e-11"
            env = f'STENCIL="{EIGHT}" ' if st == "8" else ""
            print(f"{env}RRE={40 * R} POPS=pops/{n}.bin solver/sc2d_sym {8 * R} {R + 0.3 + 0.25 * k:.2f} 0 400000 4e-11 held/{n}.bin {tau} {lam} -5.5 {rho} > held/{n}.log && "
                  f"{env}solver/sc2d_free {8 * R} pops/{n}.bin {run} free/{n}.bin {tau} {lam} -5.5 > free/{n}.log")
# the drop that settles most slowly (R = 40, k = 2), started at the center of a cell ("c2")
n = "8_L0.125_t0.6_R40_c2"
print(f"STENCIL=\"{EIGHT}\" RRE=1600 POPS=pops/{n}.bin solver/sc2d_sym 320 40.80 1 400000 4e-11 held/{n}.bin 0.6 0.125 -5.5 2.2712 0.0731 > held/{n}.log && "
      f"STENCIL=\"{EIGHT}\" solver/sc2d_free 320 pops/{n}.bin 1e-3 5 200000 1e-10 free/{n}.bin 0.6 0.125 -5.5 > free/{n}.log")
