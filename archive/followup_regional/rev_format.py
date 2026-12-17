"""Product format (tube 'ti' vs image 'ci') as a covariate (12/11, review round 3): noise second-difference statistics
by format (outputs/fisher_all/noise_cov.csv), m0 and S_obs by format, partial Spearman of S_obs with channels given
format (and hemisphere) and of format given channels, orbit-cluster bootstrap intervals; effective information by format.
    python scripts/rev_format.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts"))
from rev_conditions import pcor, perm_p  # noqa: E402  (module runs its own table on import)
d = pd.read_csv(ROOT / "outputs/verdict/conditions.csv")
d["tube"] = d["product"].str.endswith("ti").astype(int); d["trail"] = (d.hemi == "T").astype(int); d["orbit"] = d["product"].str[:3]
nc = pd.read_csv(ROOT / "outputs/fisher_all/noise_cov.csv"); d = d.merge(nc, on="product")
fp = pd.read_csv(ROOT / "outputs/fisher_prior/obs_prior.csv"); fp = fp[fp.tprior == "gauss"].pivot_table(index="product", columns="info", values="remain", aggfunc="median")
d = d.merge(fp.rename(columns={"lik": "remain_lik", "lik+prior": "remain_prior"}), left_on="product", right_index=True)
print("\n== by format (median)"); cols = ["nband", "npix", "m0", "S_obs", "mean_adj_corr", "scat_over_sigma", "n_triples", "remain_lik", "remain_prior", "z0_med"]
print(d.groupby("tube")[cols].median().round(3).to_string()); print(d[d.tube == 1][["product", "hemi"] + cols].round(3).to_string(index=False))
rows = []
for k in ("m0", "S_obs", "mean_adj_corr", "scat_over_sigma", "remain_prior"):
    u = mannwhitneyu(d[d.tube == 1][k], d[d.tube == 0][k]); rows.append(dict(test=f"{k} tube vs image (Mann-Whitney)", r=np.nan, p=u.pvalue))
y = d.S_obs.values
for nm, x, z in (("ch|tube", d.nband, [d.tube]), ("tube|ch", d.tube, [d.nband]), ("ch|tube,hemi", d.nband, [d.tube, d.trail]),
                 ("adjcorr|ch", d.mean_adj_corr, [d.nband]), ("ch|adjcorr", d.nband, [d.mean_adj_corr])):
    r, p = perm_p(y, x.values, [c.values for c in z]); rows.append(dict(test=f"S_obs ~ {nm}", r=r, p=p))
r, p = spearmanr(d.nband, d.tube); rows.append(dict(test="channels ~ tube", r=r, p=p))
orbs = d.orbit.unique(); rng = np.random.default_rng(1); B = []
for _ in range(4000):
    s = pd.concat([d[d.orbit == o] for o in rng.choice(orbs, len(orbs))])
    if s.tube.nunique() < 2 or s.nband.nunique() < 3: continue
    B.append(pcor(s.S_obs.values, s.nband.values, [s.tube.values]))
lo, hi = np.nanpercentile(B, [2.5, 97.5]); rows.append(dict(test="S_obs ~ ch|tube orbit-bootstrap 95%", r=lo, p=hi))
O = pd.DataFrame(rows); print(O.round(4).to_string(index=False))
out = ROOT / "outputs/rev_format"; out.mkdir(exist_ok=True); O.to_csv(out / "tests.csv", index=False, float_format="%.4f")
d[["product", "hemi", "tube"] + cols].to_csv(out / "obs.csv", index=False, float_format="%.4f")
