"""z* recalibrated on synthetic data with structural mismatch (tau = 1, outputs/mismatch/cells.csv; 12/11 review round 3).
z0* from H0-true cells (f = 0, tau = 1), z1* from H1-true cells (f = 0.1, 0.3, tau = 1) of the two representative
observations; the same quantile rule as verdict.py (95 % quantile of medians of n-pixel synthetic observations).
Verdicts are recomputed with the unchanged S_obs intervals (outputs/verdict/verdicts.csv).
    python scripts/zstar_tau.py"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
C = pd.read_csv(ROOT / "outputs/mismatch/cells.csv"); V = pd.read_csv(ROOT / "outputs/verdict/verdicts.csv")
rng = np.random.default_rng(1)
def zstar(v, n): return float(np.quantile([np.median(rng.choice(v, n)) for _ in range(2000)], 0.95))
z0p = C[(C.f == 0) & (C.tau == 1)].z0.values; z1p = C[(C.f > 0) & (C.tau == 1)].z1.values
z0p0 = C[(C.f == 0) & (C.tau == 0)].z0.values; z1p0 = C[(C.f > 0) & (C.tau == 0)].z1.values
rows = []
for r in V.itertuples():
    z0s, z1s = zstar(z0p, r.n), zstar(z1p, r.n); ok0, ok1 = r.z0_med <= z0s, r.z1_med <= z1s
    if ok1 and r.lo95 > 0: v = "추가 염 지지"
    elif ok0 and r.hi95 < 0: v = "기준 모형 우세"
    elif not ok0 and not ok1: v = "모형 부적합"
    else: v = "판정 유보"
    rows.append(dict(product=r.product, hemi=r.hemi, n=r.n, S_obs=r.S_obs, lo95=r.lo95, hi95=r.hi95, z0_med=r.z0_med, z1_med=r.z1_med,
                     z0_star=r.z0_star, z1_star=r.z1_star, z0_star_tau0=zstar(z0p0, r.n), z1_star_tau0=zstar(z1p0, r.n), z0_star_tau1=z0s, z1_star_tau1=z1s,
                     verdict=r.verdict, verdict_tau1=v))
R = pd.DataFrame(rows); out = ROOT / "outputs/zstar_tau"; out.mkdir(exist_ok=True); R.to_csv(out / "verdicts_tau1.csv", index=False, float_format="%.4f")
print(R.round(3).to_string(index=False)); print(pd.crosstab(R.verdict, R.verdict_tau1))
