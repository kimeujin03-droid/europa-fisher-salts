"""D_p with the observation's own pure-ice control (12/11, review round 3): the verdict.py interval for S_obs - S_ice,
with S_ice from Hayes & Li pure ice scored under the observation's own condition C_p (run_obsice.py; lab replicates and
the 20 H0 baseline spectra both resampled).
    python scripts/dp_own.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts"))
from verdict import corr_range, block_boot  # noqa: E402
px = pd.concat([pd.read_csv(ROOT / f"outputs/{e}/pixels.csv") for e in ("e12", "e12_rest7", "e12_ext")])
sy = pd.concat([pd.read_csv(ROOT / f"outputs/{v}/synthetic.csv") for v in ("valid", "valid_rest7", "valid_ext")])
cells = pd.concat([pd.read_csv(ROOT / f"outputs/{o}/cells.csv") for o in ("rev_obsice", "rev_obsice_low4")])
rng = np.random.default_rng(1); rows = []
for p, c in cells.groupby("product"):
    d = px[px["product"] == p]; x, y, G = d["sample"].values.astype(float), d["line"].values.astype(float), d["G"].values
    h0 = sy[(sy.kind == "h0") & (sy["product"] == p)]["G"].values; m0 = h0.mean(); B = 2 * corr_range(x, y, G); nb = 4000
    bG, _ = block_boot(x, y, G, B, nb=nb); m0b = np.array([rng.choice(h0, h0.size).mean() for _ in range(nb)])
    lab = c[(c.kind == "lab") & (c.X == "H2O_endmember")].G.values; base = c[c.kind == "base"].G.values
    sib = np.array([rng.choice(lab, lab.size).mean() - rng.choice(base, base.size).mean() for _ in range(nb)])
    D = (bG - m0b) - sib; S_ice = lab.mean() - base.mean()
    rows.append(dict(product=p, S_obs=G.mean() - m0, S_ice_own=S_ice, D=G.mean() - m0 - S_ice, D_lo95=np.percentile(D, 2.5), D_hi95=np.percentile(D, 97.5)))
R = pd.DataFrame(rows); print(R.round(3).to_string(index=False)); R.to_csv(ROOT / "outputs/rev_obsice_low4/D_own.csv", index=False, float_format="%.4f")
