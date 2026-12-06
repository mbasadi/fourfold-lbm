"""Re-express the stored large-drop summary with the asymptotic tension sigma = 0.0636 (the one the prediction uses).
The fits are linear in the data, so the intercept of a4 + nu m/sigma equals B + nu m0/sigma for each fit order.
Updates data/closure/bigbox2_summary.json in place (res_lin, res_quad, B_flux_pred) and records the tension."""
import json
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "data/closure/bigbox2_summary.json"
NU, SIG = 1 / 6, 0.0636
rows = json.load(open(P))
for r in rows:
    r["res_lin"] = r["B_lin"] + NU * r["m0_lin"] / SIG
    r["res_quad"] = r["B_quad"] + NU * r["m0_quad"] / SIG
    r["B_flux_pred"] = -NU * r["m0_pred"] / SIG
    r["sigma"] = SIG
    print(f"Lambda {r['Lambda']:.4f}: delta lin {r['res_lin']*1e4:+.2f} quad {r['res_quad']*1e4:+.2f}  B_flux {r['B_flux_pred']*1e4:+.2f}  (1e-4)")
json.dump(rows, open(P, "w"), indent=1)
