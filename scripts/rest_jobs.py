"""Jobs of solver/rest2d.c for drops at rest (theory/rest_drops.py). Prints one line per run: scheme L R centre max_steps tol out tau_plus Lambda D rl rv beta.
We ran them with RRE=1000. Files: rest_*: Lee and Fischer, tau_plus = 1; s1_*, s2_*: Guo's well-balanced scheme and Lee and Fischer at other relaxation times;
c<scheme>_*: one fluid (that of Guo 2021) in the standard scheme (0), Guo's (1), and Lee and Fischer's (2)."""
F, BGK = "1.0 0.1 0.01", "0.853553390593274"
for R in (20, 30, 40, 60, 90):
    for D in ("2.67", "3", "4"):
        for k in range(8 if R < 90 else 4):
            if D != "2.67" or R <= 40:
                print(2, 4 * R, f"{R + 0.3 + 0.25 * (k % 4) + 0.125 * (k > 3):.3f}", 0, 600000, "1e-12", f"out/rest_D{D}_R{R}_k{k}.bin", "1.0 0.25", D, F)
for k in range(8):
    R = f"{30.3 + 0.25 * (k % 4) + 0.125 * (k > 3):.3f}"
    for s, tp, La in ((1, "1.0", "0.25"), (1, BGK, "0.125"), (2, "0.7", "0"), (2, "2.0", "0")):
        print(s, 120, R, 0, 200000, "1e-12", f"out/s{s}_D3_t{tp[:4]}_R30_k{k}.bin", tp, La, 3, F)
for s, La, tp in ((0, "0.25", "1.0"), (0, "0.125", BGK), (1, "0.25", "1.0"), (2, "0.25", "1.0")):
    for D in (4, 3):
        print(s, 240, "30.3", 0, 200000, "1e-12", f"out/c{s}_D{D}_L{La}_R30.bin", tp, La, D, "1.0 0.2 0.01")
