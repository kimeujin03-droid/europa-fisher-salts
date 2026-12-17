"""Summaries for run_struct.py against the same spectra fitted without beta (outputs/zomega, M0 fits).
Per product and model: m0 (mean G of f = 0 cells), T(f, tau) = mean paired G(f, tau) - G(0, tau), mismatch shift
G(0, 1) - G(0, 0), held-out z (diagonal sigma) and z* (95 % quantile of medians of 150 draws), lab S = mean G - m0(tau=0),
S - S_ice (HL ice and the grain-matched Berdis ice), absolute-fit pass counts.
    python scripts/struct_eval.py"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
MIX = {"epsFine_iceFine": "ice_fine_lt63", "epsSmall_iceFine": "ice_fine_lt63", "epsSmall_iceSmall": "ice_small_63_250",
       "epsMedium_iceFine": "ice_fine_lt63", "epsMedium_iceMedium": "ice_medium_250_500", "epsLarge_iceLarge": "ice_large_gt500"}
ICE = ["HL_ice", "ice_fine_lt63", "ice_small_63_250", "ice_medium_250_500", "ice_large_gt500"]
rng = np.random.default_rng(1)
def zstar(v, n=150): return float(np.quantile([np.median(rng.choice(v, n)) for _ in range(2000)], 0.95))


def table(rows, sg):
    R = []
    for r in rows:
        ok = np.isfinite(r["r0"]) & np.isfinite(r["r1"])
        R.append(dict(kind=r["kind"], X=r.get("X", ""), rep=r.get("rep", -1), k=r.get("k", -1), f=r.get("f", np.nan), tau=r.get("tau", np.nan), G=r["G"],
                      f_hat=r["f_hat"], z0=float(np.sqrt(np.mean((np.asarray(r["r0"])[ok] / sg[ok]) ** 2))),
                      z1=float(np.sqrt(np.mean((np.asarray(r["r1"])[ok] / sg[ok]) ** 2)))))
    return pd.DataFrame(R)


out, labo = [], []
for p in ("15e015ti", "11e001ci"):
    srcs = {"M0": ROOT / f"outputs/zomega/resid_{p}.pkl", "beta_ALL": ROOT / f"outputs/struct/fit_ALL/rows_{p}.pkl", "beta_HL": ROOT / f"outputs/struct/fit_HL/rows_{p}.pkl"}
    for nm, fn in srcs.items():
        if not fn.exists(): continue
        Z = pickle.load(open(fn, "rb")); T = table(Z["rows"], Z["cp"]["sigma"]); c = T[T.kind == "cell"]; lb = T[T.kind == "lab"]
        if nm == "M0": lb = lb[lb.rep < 4]
        rec = dict(product=p, model=nm)
        if len(c):
            W = c.pivot_table(index="k", columns=["f", "tau"], values="G")
            rec["m0"] = float(W[(0.0, 0)].mean()); rec["m0_tau1"] = float(W[(0.0, 1)].mean()); rec["shift"] = float((W[(0.0, 1)] - W[(0.0, 0)]).mean())
            for f in (0.1, 0.3):
                for tau in (0, 1):
                    dd = W[(f, tau)] - W[(0.0, tau)]; rec[f"T{f}_t{tau}"] = float(dd.mean()); rec[f"rec{f}_t{tau}"] = float((dd > 0).mean())
            for tau in (0, 1):
                rec[f"z0*_t{tau}"] = zstar(c[(c.f == 0) & (c.tau == tau)].z0.values); rec[f"z1*_t{tau}"] = zstar(c[(c.f > 0) & (c.tau == tau)].z1.values)
            rec["fhat0_t1"] = float(c[(c.f == 0) & (c.tau == 1)].f_hat.median())
        out.append(rec); m0 = rec.get("m0", np.nan)
        if not np.isfinite(m0):
            m0 = [o for o in out if o["product"] == p and o["model"] == "beta_ALL"]; m0 = m0[0]["m0"] if m0 else np.nan
        g = lb.groupby("X").agg(G=("G", "mean"), z0=("z0", "median"), z1=("z1", "median"), f_hat=("f_hat", "median"))
        g["S"] = g.G - m0
        for X in g.index: labo.append(dict(product=p, model=nm, X=X, S=g.S[X], S_minus_HLice=g.S[X] - g.S["HL_ice"],
                                           S_minus_ownice=g.S[X] - g.S[MIX[X]] if X in MIX else np.nan, z0=g.z0[X], z1=g.z1[X], f_hat=g.f_hat[X]))
O = pd.DataFrame(out); L = pd.DataFrame(labo)
O.to_csv(ROOT / "outputs/struct/summary.csv", index=False, float_format="%.4g"); L.to_csv(ROOT / "outputs/struct/lab.csv", index=False, float_format="%.4g")
pd.set_option("display.width", 250); print(O.round(3).T.to_string()); print(L.round(3).to_string())
