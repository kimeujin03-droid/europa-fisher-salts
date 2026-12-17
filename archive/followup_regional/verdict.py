"""E2 observation verdicts: S_obs = mean G - m0 with a spatial block bootstrap 95% interval, absolute held-out fit
(median z_H against z*_H from synthetic observations where the model is true), decision table (tab:verdict).
    python scripts/verdict.py --e12 outputs/e12 --valid outputs/valid --out outputs/verdict"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]


def corr_range(x, y, v, maxh=None):
    """Distance where the empirical semivariogram first reaches 95 % of the sample variance (pixels)."""
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :]); g = 0.5 * (v[:, None] - v[None, :]) ** 2
    iu = np.triu_indices(len(v), 1); d, g = d[iu], g[iu]; s2 = v.var()
    edges = np.unique(np.quantile(d, np.linspace(0, 1, 21)))
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d >= lo) & (d < hi)
        if m.sum() > 10 and g[m].mean() >= 0.95 * s2: return max(0.5 * (lo + hi), 1.0)
    return float(edges[-1])


def block_boot(x, y, v, B, nb=2000, seed=0):
    t = (np.floor(x / B).astype(int) * 100003 + np.floor(y / B).astype(int)); ids = np.unique(t)
    groups = [v[t == k] for k in ids]; rng = np.random.default_rng(seed); out = np.empty(nb)
    for b in range(nb):
        pick = rng.integers(len(groups), size=len(groups)); out[b] = np.concatenate([groups[k] for k in pick]).mean()
    return out, len(ids)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--e12", nargs="+", required=True); ap.add_argument("--valid", nargs="+", required=True); ap.add_argument("--lab", default="outputs/e3"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    px = pd.concat([pd.read_csv(ROOT / e / "pixels.csv") for e in a.e12]); sy = pd.concat([pd.read_csv(ROOT / v / "synthetic.csv") for v in a.valid])
    c3 = pd.read_csv(ROOT / a.lab / "cells.csv"); m00 = pd.read_csv(ROOT / a.lab / "summary.csv", index_col=0).loc["m0_C0", "mean"]
    lab_ice = (c3[(c3.kind == "lab") & (c3.X == "H2O_endmember")]["G"] - m00).values  # lab pure-ice support at C0
    m0_obs = sy[sy.kind == "h0"].groupby("product")["G"].mean(); m0_all = sy[sy.kind == "h0"]["G"].mean()
    rng = np.random.default_rng(1)

    def zstar(v, n):  # 95 % quantile of medians of synthetic observations of n pixels
        return float(np.quantile([np.median(rng.choice(v, n)) for _ in range(2000)], 0.95))
    rows = []
    for p, d in px.groupby("product"):
        x, y, G = d["sample"].values.astype(float), d["line"].values.astype(float), d["G"].values
        m0 = float(m0_obs.get(p, m0_all)); L = corr_range(x, y, G); B = 2 * L
        h0 = sy[(sy.kind == "h0") & (sy["product"] == p)]["G"].values; nb = 2000
        bG, nblk = block_boot(x, y, G, B, nb=nb)
        m0b = np.array([rng.choice(h0, h0.size).mean() for _ in range(nb)]) if h0.size else np.full(nb, m0)  # m0 uncertainty
        bs = bG - m0b; lo, hi = np.percentile(bs, [2.5, 97.5])
        labb = np.array([rng.choice(lab_ice, lab_ice.size).mean() for _ in range(nb)]); lo_l = float(np.percentile(bs - labb, 2.5))
        n = len(d); z0s = zstar(sy[sy.kind == "h0"]["z0"].values, n); z1s = zstar(sy[sy.kind.str.startswith("inj")]["z1"].values, n)
        z0, z1 = float(np.median(d["z0"])), float(np.median(d["z1"])); ok0, ok1 = z0 <= z0s, z1 <= z1s
        if ok1 and lo > 0: v = "추가 염 지지"
        elif ok0 and hi < 0: v = "기준 모형 우세"
        elif not ok0 and not ok1: v = "모형 부적합"
        else: v = "판정 유보"
        vl = "추가 염 지지" if (v == "추가 염 지지" and lo_l > 0) else ("판정 유보" if v == "추가 염 지지" else v)
        rows.append(dict(product=p, n=n, m0=m0, m0_n=int(h0.size), m0_se=float(m0b.std()), Gbar=float(G.mean()), S_lab=float(lab_ice.mean()), lo95_vs_lab=lo_l, verdict_lab=vl, S_obs=float((G - m0).mean()), lo95=lo, hi95=hi, L_pix=L, B_pix=B, n_blocks=nblk,
                         z0_med=z0, z0_star=z0s, z1_med=z1, z1_star=z1s, verdict=v,
                         f_salt_E1=float(d["E1_f_salt"].median()), T_E1=float(d["E1_T"].median()), f_PPR=float(d["ppr"].mean()) if "ppr" in d else np.nan,
                         lonW=float(np.nanmedian(d["lon"])), lat=float(np.nanmedian(d["lat"]))))
    V = pd.DataFrame(rows); V["hemi"] = np.where((V.lonW >= 0) & (V.lonW < 180), "L", "T")
    V.sort_values(["hemi", "lonW"]).to_csv(out / "verdicts.csv", index=False, float_format="%.4f")
    print(V.sort_values(["hemi", "lonW"]).round(3).to_string())
