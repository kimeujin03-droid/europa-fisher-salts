"""Observation covariates of S_obs (12/10): Spearman correlations, partial Spearman (channels | hemisphere and
hemisphere | channels), and an orbit-cluster bootstrap (observations of the same orbit resampled together).
    python scripts/rev_conditions.py"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
ROOT = Path(__file__).resolve().parents[2]
d = pd.read_csv(ROOT / "outputs/verdict/conditions.csv")
d["tube"] = d["product"].str.endswith("ti").astype(int); d["trail"] = (d.hemi == "T").astype(int); d["orbit"] = d["product"].str[:3]
COV = {"nband": "channels", "trail": "trailing", "tube": "tube format", "pha": "phase", "inc": "incidence", "lst": "local time", "f_PPR": "f_PPR", "npix": "pixels"}


def pcor(y, x, z):
    """partial Spearman of y and x given columns z (ranks, linear residuals)."""
    R = lambda v: rankdata(v)  # noqa: E731
    Z = np.column_stack([np.ones(len(y))] + [R(c) for c in z]); ry, rx = R(y), R(x)
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]; ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    return float(np.corrcoef(ey, ex)[0, 1])


def perm_p(y, x, z, n=20000, seed=0):
    r0 = pcor(y, x, z); rng = np.random.default_rng(seed)
    # permute x within hemisphere strata only when the control is the hemisphere (keeps the confound fixed)
    return r0, float(np.mean([abs(pcor(y, rng.permutation(x), z)) >= abs(r0) for _ in range(n)]))


rows = []
for k, nm in COV.items():
    r, p = spearmanr(d.S_obs, d[k]); rows.append(dict(cov=nm, rho=r, p=p))
T = pd.DataFrame(rows)
print(T.round(3).to_string(index=False))
y = d.S_obs.values
res = {}
res["ch|hemi"] = perm_p(y, d.nband.values, [d.trail.values])
res["hemi|ch"] = perm_p(y, d.trail.values, [d.nband.values])
res["ch|hemi,lst"] = perm_p(y, d.nband.values, [d.trail.values, d.lst.values])
res["lst|ch"] = perm_p(y, d.lst.values, [d.nband.values])
res["hemi|ch,lst"] = perm_p(y, d.trail.values, [d.nband.values, d.lst.values])
orbs = d.orbit.unique(); rng = np.random.default_rng(1); B = {k: [] for k in ("ch|hemi", "hemi|ch")}
for _ in range(4000):
    pick = rng.choice(orbs, len(orbs)); s = pd.concat([d[d.orbit == o] for o in pick])
    if s.trail.nunique() < 2 or s.nband.nunique() < 3: continue
    B["ch|hemi"].append(pcor(s.S_obs.values, s.nband.values, [s.trail.values])); B["hemi|ch"].append(pcor(s.S_obs.values, s.trail.values, [s.nband.values]))
out = []
for k, (r, p) in res.items():
    ci = np.nanpercentile(B[k], [2.5, 97.5]) if k in B else (np.nan, np.nan)
    out.append(dict(test=k, r=r, p_perm=p, ci_lo=ci[0], ci_hi=ci[1]))
O = pd.DataFrame(out); print(O.round(3).to_string(index=False))
print("rho(channels, trailing)", round(spearmanr(d.nband, d.trail)[0], 2), "rho(lst, trailing)", round(spearmanr(d.lst, d.trail)[0], 2),
      "orbits", len(orbs))
T.to_csv(ROOT / "outputs/verdict/rev_spearman.csv", index=False, float_format="%.4f"); O.to_csv(ROOT / "outputs/verdict/rev_partial.csv", index=False, float_format="%.4f")
