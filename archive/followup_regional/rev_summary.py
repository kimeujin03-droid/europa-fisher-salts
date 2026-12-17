"""Summary table of the review sensitivity runs against the reference (intimate) values at the same pixels.
    python scripts/rev_summary.py"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; O = ROOT / "outputs"
px = pd.read_csv(O / "e12/pixels.csv").set_index("i"); va = pd.read_csv(O / "valid/synthetic.csv"); va = va[va.kind == "h0"].set_index("i")
rng = np.random.default_rng(0); rows = []
for cfg in ("base", "areal", "kdn", "kup"):
    if cfg == "base":
        ref = pd.read_csv(O / "rev_areal/obs.csv"); ob = ref[["i", "product"]].assign(G=px.loc[ref.i, "G"].values)
        mm = pd.read_csv(O / "rev_areal/m0.csv")[["i", "product"]]; mm = mm.assign(G=va.loc[mm.i, "G"].values)
    else:
        f = O / f"rev_{cfg}"
        if not (f / "m0.csv").exists(): continue
        ob, mm = pd.read_csv(f / "obs.csv"), pd.read_csv(f / "m0.csv")
    r = {"cfg": cfg}
    bs = []
    for _ in range(4000):
        d = {}
        for p in ("15e015ti", "11e001ci"):
            g = ob[ob["product"] == p].G.values; m = mm[mm["product"] == p].G.values
            d[p] = rng.choice(g, g.size).mean() - rng.choice(m, m.size).mean()
        bs.append(d["15e015ti"] - d["11e001ci"])
    for p, h in (("15e015ti", "L"), ("11e001ci", "T")):
        r[f"G_{h}"] = ob[ob["product"] == p].G.mean(); r[f"m0_{h}"] = mm[mm["product"] == p].G.mean(); r[f"S_{h}"] = r[f"G_{h}"] - r[f"m0_{h}"]
    r["dS"] = r["S_L"] - r["S_T"]; r["dS_lo"], r["dS_hi"] = np.percentile(bs, [2.5, 97.5]); r["dG"] = r["G_L"] - r["G_T"]; r["dm0"] = r["m0_L"] - r["m0_T"]
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(O / "rev_summary.csv", index=False, float_format="%.4f"); print(T.round(3).to_string(index=False))
for f in ("rev_areal/e3_summary.csv", "rev_labsalt/lab.csv"):
    if (O / f).exists(): print(f); print(pd.read_csv(O / f).round(3).to_string(index=False))
