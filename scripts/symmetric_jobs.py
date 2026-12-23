"""Every run made with solver/sc2d_sym.c, one command line per line (arguments of sc2d_sym):
  L R centre max_steps tol out tau_plus Lambda G rho_l rho_v
Large drops (box 8R, R + 0.3 + k/4) at tau+ = 1 and, with the prefix T2_, at tau+ = 2; repeat of the small-drop maps
(prefix map_); larger boxes at G = -5.0 (box_) and a scan of tau+ (visc_), analyzed by scripts/box_viscosity_checks.py. Usage:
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
