"""Every run made with solver/sc2d_sym.c, one command line per line (arguments of sc2d_sym):
  L R centre max_steps tol out tau_plus Lambda G rho_l rho_v
Large drops (box 8R, R + 0.3 + k/4) at tau+ = 1 and, with the prefix T2_, at tau+ = 2 (T4_: tau+ = 4); repeat of the small-drop maps
(prefix map_); larger boxes at G = -5.0 (box_) and a scan of tau+ (visc_), analyzed by scripts/box_viscosity_checks.py. Usage:
  (export RRE=<about 2 L to 5 L> accelerates the convergence, see solver/sc2d_sym.c; the runs at R = 140, T4_ with R <= 60 and off_ used it)
  make solver/sc2d_sym; mkdir -p out; python3 scripts/symmetric_jobs.py | xargs -P 2 -L 1 solver/sc2d_sym
  python3 scripts/symmetric_drops.py out; python3 scripts/symmetric_map.py out"""
RHO = {"-5.5": (2.2469301651685667, 0.055759661281720184), "-5.0": (1.888335, 0.119346), "-5.8": (2.449582, 0.031463)}
LARGE = {(1.0, "-5.8"): ("0.35", "0.25", "0.1667", "0.5"), (1.0, "-5.5"): ("0.125", "0.1667", "0.25", "0.35"), (1.0, "-5.0"): ("0.125", "0.1667", "0.25"),
         (2.0, "-5.8"): ("0.1667", "0.25", "0.35", "0.5"), (2.0, "-5.5"): ("0.125", "0.1667", "0.25", "0.35"), (2.0, "-5.0"): ("0.125", "0.1667", "0.25")}
MAPS = {"-5.5": ([0.02, 0.04, 0.0625, 1 / 12, 0.1, 0.125, 1 / 6, 0.2, 0.25, 0.35, 0.5625, 1.0, 2.25], (13, 20, 26, 40)),
        "-5.0": ([0.0625, 1 / 6, 0.25, 0.35, 1.0], (13, 20, 26)),
        "-5.8": ([0.0625, 1 / 6, 0.25, 0.35, 0.5, 0.5625, 1.0], (13, 20, 26))}
BOX = {13: 64, 20: 96, 26: 128, 40: 192}
for (tp, G), lams in LARGE.items():
    for R in (20, 30, 40, 60):
        for lam in lams:
            for k in range(4):
                print(8 * R, f"{R + 0.3 + 0.25 * k:.2f}", 0, 700000, "4e-11", f"out/{'T2_' if tp == 2 else ''}G{G}_L{lam}_R{R}_k{k}.bin", tp, lam, G, *RHO[G])
for tp in (2.0, 1.0):  # R = 90 in boxes of side 6R (two offsets suffice at tau+ = 1), and R = 40, 60 in boxes 6R as a check
    for G in ("-5.0", "-5.8", "-5.5"):
        for lam in LARGE[tp, G]:
            for k in range(4) if tp == 2 else (0, 2):
                print(540, f"{90 + 0.3 + 0.25 * k:.2f}", 0, 700000, "8e-11", f"out/{'T2_' if tp == 2 else ''}G{G}_L{lam}_R90_k{k}.bin", tp, lam, G, *RHO[G])
for lam in LARGE[2.0, "-5.8"]:  # tau+ = 4: at tau+ = 1 the vapor flow at G = -5.8 is too fast (see symmetric_drops.py)
    for R in (20, 30, 40, 60, 90):
        for k in range(4):
            print(8 * R if R < 90 else 540, f"{R + 0.3 + 0.25 * k:.2f}", 0, 700000, "4e-11" if R < 90 else "8e-11", f"out/T4_G-5.8_L{lam}_R{R}_k{k}.bin", 4.0, lam, "-5.8", *RHO["-5.8"])
for tp in (2.0, 4.0):  # R = 140 in boxes of side 6R, four offsets (G = -5.0: two; tau+ = 4 at G = -5.5 and -5.0: one)
    for G in ("-5.8", "-5.5", "-5.0"):
        for lam in LARGE[2.0, G]:
            for k in range(4) if G == "-5.8" or (tp, G) == (2.0, "-5.5") else (0, 2) if tp == 2 else (0,):
                print(840, f"{140 + 0.3 + 0.25 * k:.2f}", 0, 700000, "1e-10", f"out/T{tp:.0f}_G{G}_L{lam}_R140_k{k}.bin", tp, lam, G, *RHO[G])
for R in (20, 30, 40):  # initial radii shifted by 1/8, to measure the sampling error of an average over four offsets
    for G in RHO:
        for lam in LARGE[2.0, G]:
            for k in range(4):
                print(8 * R, f"{R + 0.425 + 0.25 * k:.3f}", 0, 700000, "4e-11", f"out/off_G{G}_L{lam}_R{R}_k{k}.bin", 2.0, lam, G, *RHO[G])
for G, R, lams in (("-5.8", 60, LARGE[2.0, "-5.8"]), ("-5.8", 90, LARGE[2.0, "-5.8"]), ("-5.5", 90, ("0.125", "0.25"))):  # the same at larger radii
    for lam in lams:
        for k in range(4):
            print(8 * R if R < 90 else 540, f"{R + 0.425 + 0.25 * k:.3f}", 0, 700000, "4e-11" if R < 90 else "8e-11", f"out/off_G{G}_L{lam}_R{R}_k{k}.bin", 2.0, lam, G, *RHO[G])
for G, lam in (("-5.0", "0.25"), ("-5.8", "0.25"), ("-5.5", "0.25")):
    for R in (40, 60):
        for k in (0, 2):
            print(6 * R, f"{R + 0.3 + 0.25 * k:.2f}", 0, 700000, "6e-11", f"out/box6_G{G}_L{lam}_R{R}_k{k}.bin", 1.0, lam, G, *RHO[G])
for G, lam in (("-5.5", "0.25"), ("-5.8", "0.25"), ("-5.0", "0.25"), ("-5.5", "0.125")):  # R = 90 in boxes 8R as a check
    for k in (0, 2):
        print(720, f"{90 + 0.3 + 0.25 * k:.2f}", 0, 700000, "8e-11", f"out/box8_G{G}_L{lam}_R90_k{k}.bin", 2.0, lam, G, *RHO[G])
for R in (20, 30, 40, 60, 90):  # force source without its second-order moment (theory/first_order_source.py): run these with FIRST=1
    for lam in ("0.125", "0.25", "0.35"):
        for k in (0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5):
            print(8 * R if R < 90 else 540, f"{R + 0.3 + 0.25 * k:.3f}", 0, 400000, "4e-11" if R < 90 else "8e-11", f"out/first4_G-5.5_L{lam}_R{R}_k{k}.bin", 4.0, lam, "-5.5", *RHO["-5.5"])
RHO6 = {"6": (2.2568, 0.0625), "6p": (2.2568, 0.0625), "8": (2.2712, 0.0731), "8p": (2.2712, 0.0731)}
for R in (20, 30, 40, 60, 90):  # wider force stencils (theory/zero_formula.py flux, scripts/stencil_drops.py): run these with STENCIL set to the five weights
    for lam in ("0.25", "0.125"):
        for st, rho in RHO6.items():
            for k in range(4 if R == 90 else 8):  # k = 4-7: shifted by an eighth
                print(8 * R if R < 90 else 540, f"{R + 0.3 + 0.25 * (k % 4) + 0.125 * (k > 3):.3f}", 0, 400000, "4e-11" if R < 90 else "8e-11", f"out/stencil{st}_G-5.5_L{lam}_R{R}_k{k}.bin", 4.0, lam, "-5.5", *rho)
BLIND = {"m-0.5": ("-5.5", ("0.25",), (2.265, 0.0545)), "m2": ("-5.5", ("0.125", "0.25"), (2.29, 0.0688)), "m0": ("-5.25", ("0.08", "0.6"), (2.073, 0.084))}
for R in (14, 20, 30, 40, 60):  # test of the predictions in data/closure/round_drop.json (scripts/blind_drops.py): m<alpha>, STENCIL = (1 - alpha) (1/3, 1/12, 0, 0, 0) + alpha (4/15, 1/10, 1/120, 0, 0)
    for m, (G, lams, rho) in BLIND.items():
        for lam in lams:
            for k in range(4):
                print(8 * R, f"{R + 0.3 + 0.25 * k:.2f}", 0, 400000, "4e-11", f"out/blind_{m}_G{G}_L{lam}_R{R}_k{k}.bin", 4.0, lam, G, *rho)
for G, (lams, Rs) in MAPS.items():
    for lam in lams:
        for R in Rs:
            for k in range(4):
                print(BOX[R], f"{R + 0.3 + 0.25 * k:.2f}", 0, 400000, "4e-11", f"out/map_G{G}_L{lam:.4f}_R{R}_k{k}.bin", 1.0, lam, G, *RHO[G])
for R in (20, 30, 40):
    for k in range(4):
        print(16 * R, f"{R + 0.3 + 0.25 * k:.2f}", 0, 700000, "1e-10", f"out/box_G-5.0_L0.25_R{R}_k{k}.bin", 1.0, 0.25, "-5.0", *RHO["-5.0"])
for tp in (2.0, 1.0, 0.7, 0.6):
    print(160, "20.30", 0, 200000, "4e-11", f"out/visc_G-5.5_L0.2_t{tp}.bin", tp, 0.2, "-5.5", *RHO["-5.5"])
for G, R, tps in (("-5.5", 20, (4.0, 0.7, 0.6)), ("-5.5", 40, (4.0, 0.7, 0.6)), ("-5.0", 40, (4.0, 0.6))):  # lattice weights at low viscosity (scripts/low_viscosity.py)
    for tp in tps:
        for k in range(4):
            print(8 * R, f"{R + 0.3 + 0.25 * k:.2f}", 0, 400000, "4e-11", f"out/lat_G{G}_L0.25_R{R}_t{tp}_k{k}.bin", tp, "0.25", G, *RHO[G])
for R in (20, 30, 40, 60):  # eightfold part at a value of Lambda close to the zero of the fourfold part (predictions: scripts/harmonics.py)
    for k in range(4):
        print(8 * R, f"{R + 0.3 + 0.25 * k:.2f}", 0, 700000, "4e-11", f"out/eight_G-5.5_L0.2_R{R}_k{k}.bin", 2.0, "0.2", "-5.5", *RHO["-5.5"])
for R in (20, 30, 40, 60, 90):  # psi = exp(-1/rho), run with EXPINV=1 (predictions: theory/other_psi.py; comparison: scripts/second_psi.py)
    for lam in ("0.125", "0.25"):
        for k in range(4):
            print(8 * R if R < 90 else 540, f"{R + 0.3 + 0.25 * k:.2f}", 0, 700000, "4e-11" if R < 90 else "8e-11", f"out/psi_G-9.6_L{lam}_R{R}_k{k}.bin", 4.0, lam, "-9.6", 2.572, 0.398)
for tp in (1.0, 0.7, 0.6):  # eighth-order stencil at low viscosity: run with STENCIL as for stencil8_ and without RRE (comparison: scripts/low_viscosity.py)
    for R in (20, 40):
        for k in range(4):
            print(8 * R, f"{R + 0.3 + 0.25 * k:.2f}", 0, 400000, "4e-11", f"out/low8_G-5.5_L0.125_R{R}_t{tp}_k{k}.bin", tp, "0.125", "-5.5", *RHO6["8"])
