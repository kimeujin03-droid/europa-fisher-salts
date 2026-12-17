"""z* with structural mismatch, revised (12/11 review round 4).  H0 is nested in H1, so H1-true synthetic cells include f = 0.
Variants (tau = 1 cells of outputs/mismatch/cells.csv, 20 pixels x f x 2 representative conditions):
  pool_f>0   : as zstar_tau.py (f in {0.1, 0.3}, both conditions pooled)              [previous text]
  pool_all   : f in {0, 0.1, 0.3}, both conditions pooled
  max_cond   : per condition (f in {0, 0.1, 0.3}); the larger of the two conditions' z* (conservative)
Verdicts recomputed with the paper rule (D_p = S_p - S_ice lower bound, verdict_lab) and unchanged intervals.
Note: zstar_tau.py compared against the older S_p > 0 rule (column verdict), not verdict_lab.
    python scripts/zstar_tau2.py"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
C = pd.read_csv(ROOT / "outputs/mismatch/cells.csv"); V = pd.read_csv(ROOT / "outputs/verdict/verdicts.csv")
rng = np.random.default_rng(1)
def zstar(v, n): return float(np.quantile([np.median(rng.choice(v, n)) for _ in range(4000)], 0.95))
def verdict(r, z0s, z1s):
    ok0, ok1 = r.z0_med <= z0s, r.z1_med <= z1s
    if ok1 and r.lo95_vs_lab > 0: return "추가 염 지지"
    if ok0 and r.hi95 < 0: return "기준 모형 우세"
    if not ok0 and not ok1: return "모형 부적합"
    return "판정 유보"
c1 = C[C.tau == 1]; c0 = C[C.tau == 0]
sets = {"tau0_f>0": (c0[c0.f == 0], c0[c0.f > 0]), "tau0_all": (c0[c0.f == 0], c0),
        "pool_f>0": (c1[c1.f == 0], c1[c1.f > 0]), "pool_all": (c1[c1.f == 0], c1)}
rows = []
for r in V.itertuples():
    d = dict(product=r.product, hemi=r.hemi, n=r.n, lo95=r.lo95_vs_lab, hi95=r.hi95, z0=r.z0_med, z1=r.z1_med, verdict=r.verdict_lab)
    for k, (a, b) in sets.items():
        z0s, z1s = zstar(a.z0.values, r.n), zstar(b.z1.values, r.n); d[f"z0*_{k}"], d[f"z1*_{k}"] = z0s, z1s; d[f"v_{k}"] = verdict(r, z0s, z1s)
    zz = [(zstar(c1[(c1["product"] == p) & (c1.f == 0)].z0.values, r.n), zstar(c1[c1["product"] == p].z1.values, r.n)) for p in ("15e015ti", "11e001ci")]
    z0s, z1s = max(z[0] for z in zz), max(z[1] for z in zz); d["z0*_max_cond"], d["z1*_max_cond"] = z0s, z1s; d["v_max_cond"] = verdict(r, z0s, z1s)
    rows.append(d)
R = pd.DataFrame(rows); R.to_csv(ROOT / "outputs/zstar_tau/verdicts_tau1_v2.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 250)
print(R[["product", "n", "z0", "z1", "lo95", "hi95"] + [c for c in R.columns if c.startswith("z1*") or c.startswith("z0*")]].round(3).to_string(index=False))
for k in list(sets) + ["max_cond"]:
    ch = R[R.verdict != R[f"v_{k}"]]; print(k, "changed:", ch[["product", "verdict", f"v_{k}"]].values.tolist())
print(C[C.tau == 1].groupby(["product", "f"]).z1.median().round(3))
