"""Large spheres that test data/closure/sphere_predictions.json (24 runs, one line each: arguments of solver/sc3d_sym). G = -5.5, tau+ = 2 (slow flow), boxes of side 5R,
four initial radii a quarter unit apart, as for the smaller spheres. Environment: WIDTH=1.4265434 RRE=1000 CHECK=1000 SAVE=5000."""
for R, L in ((40, 200), (60, 300)):
    for k in range(4):
        for lam in (0.2, 0.3, 0.1):
            print(f"{L} {R + 0.3 + 0.25 * k:.2f} 400000 1e-10 out/L{lam}_R{R}_k{k}.bin 2.0 {lam} -5.5 2.2469301651685667 0.055759661281720184")
