"""z_{H,Omega} for the covariance models of run_cov_models.py, from the residuals of run_zomega.py; z* recalibrated per
model as in verdict.py (95 % quantile of medians of n = 150 synthetic pixels; z0* from f = 0, z1* from f > 0; tau = 0 and tau = 1).
    python scripts/zomega_eval.py"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from run_fisher import noise_cov  # noqa: E402
from run_cov_models import nugget_corr, corr, ALPHAS  # noqa: E402
D = dict(np.load(DATA + "/obs.npz", allow_pickle=True)); rng = np.random.default_rng(1)


def zstar(v, n=150): return float(np.quantile([np.median(rng.choice(v, n)) for _ in range(2000)], 0.95))


def omegas(p, cp):
    wl, sg = cp["wl"], cp["sigma"]; ix = np.flatnonzero(np.asarray(D["product"]) == p)
    S2, _ = noise_cov(D, ix, wl, sg); M = {"M0/M1": np.diag(sg ** 2), "M2": np.outer(sg, sg) * corr(S2)}
    for v in (("exp1-8",) if p == "15e015ti" else ("exp1-4", "exp1-8", "gau2-8")):
        wv, ss, RN = nugget_corr(p, v); idx = np.array([int(np.argmin(abs(wv - x))) for x in wl]); ss = ss[idx]; RNi = RN[np.ix_(idx, idx)].copy()
        RNi = 0.5 * (RNi + RNi.T); np.fill_diagonal(RNi, 1.0); rest = np.clip(sg ** 2 - ss ** 2, 0.005 ** 2, None)
        for al in ALPHAS: M[f"M3_{v}_a{al}"] = al ** 2 * np.outer(ss, ss) * RNi + np.diag(rest)
    return M


def zval(r, blk, Om):
    tot, n = 0.0, 0
    for k in np.unique(blk[blk >= 0]):
        b = (blk == k) & np.isfinite(r); rb = r[b]; tot += rb @ np.linalg.solve(Om[np.ix_(b, b)], rb); n += b.sum()
    return np.sqrt(tot / n)


rows = []
for p in ("15e015ti", "11e001ci"):
    Z = pickle.load(open(ROOT / f"outputs/zomega/resid_{p}.pkl", "rb")); cp = Z["cp"]; M = omegas(p, cp)
    for r in Z["rows"]:
        r0, r1, blk = (np.asarray(r[k], float) for k in ("r0", "r1", "blk"))
        for nm, Om in M.items():
            rows.append(dict(product=p, model=nm, kind=r["kind"], X=r.get("X", ""), f=r.get("f", np.nan), tau=r.get("tau", np.nan), G=r["G"],
                             z0=zval(r0, blk.astype(int), Om), z1=zval(r1, blk.astype(int), Om)))
R = pd.DataFrame(rows); R.to_csv(ROOT / "outputs/zomega/z_all.csv", index=False, float_format="%.4g")
out = []
for (p, nm), g in R.groupby(["product", "model"]):
    c = g[g.kind == "cell"]; lab = g[g.kind == "lab"]
    rec = dict(product=p, model=nm)
    for tau in (0, 1):
        rec[f"z0*_tau{tau}"] = zstar(c[(c.f == 0) & (c.tau == tau)].z0.values); rec[f"z1*_tau{tau}"] = zstar(c[(c.f > 0) & (c.tau == tau)].z1.values)
    for X, h in lab.groupby("X"):
        rec[f"z0|{X}"] = float(h.z0.median()); rec[f"z1|{X}"] = float(h.z1.median())
    out.append(rec)
O = pd.DataFrame(out); O.to_csv(ROOT / "outputs/zomega/summary.csv", index=False, float_format="%.4g")
mix = ["epsFine_iceFine", "epsSmall_iceFine", "epsSmall_iceSmall", "epsMedium_iceFine", "epsMedium_iceMedium", "epsLarge_iceLarge"]
ice = ["HL_ice", "ice_fine_lt63", "ice_small_63_250", "ice_medium_250_500", "ice_large_gt500"]
for _, r in O.iterrows():
    pm = sum(r[f"z1|{x}"] <= r["z1*_tau0"] for x in mix); pi = sum(r[f"z0|{x}"] <= r["z0*_tau0"] for x in ice)
    print(f"{r['product']} {r['model']:16s} z0* {r['z0*_tau0']:.2f}/{r['z0*_tau1']:.2f} z1* {r['z1*_tau0']:.2f}/{r['z1*_tau1']:.2f} | mixtures pass z1: {pm}/6  (z1 {min(r[f'z1|{x}'] for x in mix):.2f}-{max(r[f'z1|{x}'] for x in mix):.2f}) | ices pass z0: {pi}/5 (z0 {min(r[f'z0|{x}'] for x in ice):.2f}-{max(r[f'z0|{x}'] for x in ice):.2f})")
