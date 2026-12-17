"""E1 (regional MAP, H1 with the hemisphere composition prior) and E2 (held-out-band gain H1 vs H0 with the
common decision prior, flat Dirichlet) on a pixel sample of each observation.
    python scripts/run_e12.py --obs DATA/obs.npz --tprior DATA/tprior.npz --out outputs/e12 [--per 150]"""
import argparse, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from envd.model import PARTS, Problem, embed, heldout_gain  # noqa: E402
from envd.ckpt import cmap  # noqa: E402

HEMI = {"15e015ti": "L", "11e001ci": "T", "17e009ti": "L", "e6e002ci": "L", "17e008ci": "T", "g2e002ci": "T", "12e001ci": "T"}
# hemisphere composition prior (E1 only): design values following the ground-based hemispheric pattern
# (ice-dominated leading, sulfuric-acid-hydrate bullseye on the trailing side; Ligier et al. 2016)
M_REG = {"L": (0.9, 0.1), "T": (0.5, 0.5)}  # (ice, SAO) background, design values
K_REG = 10.0
D = TP = None


def init(obs, tp):
    global D, TP
    D = np.load(obs, allow_pickle=True); TP = np.load(tp, allow_pickle=True)
    for p in np.unique(D["product"]):  # hemisphere of observations outside the table: median west longitude
        if p not in HEMI:
            lon = D["lon"][D["product"] == p].astype(float); HEMI[p] = "L" if 0 <= np.nanmedian(lon) < 180 else "T"


def work(i):
    rng = np.random.default_rng(1000 + i); t0 = time.time()
    kw = dict(wl=D["wl"][i], y=D["y"][i], sigma=D["sigma"][i], inc=float(D["inc"][i]), emi=float(D["emi"][i]), ls=bool(D["ls"][i]),
              Tsamp=TP["Tsamp"][i])
    P0, P1 = Problem(h="H0", **kw), Problem(h="H1", **kw)
    x0, v0 = P0.fit(rng=rng, nrand=1); x1, v1 = P1.fit(rng=rng, starts=[embed(x0, P0, P1)], nrand=1)
    G, z0, z1 = heldout_gain(P0, P1, rng, x0, x1)
    hemi = HEMI[str(D["product"][i])]
    PR = Problem(h="H1", m_bg=M_REG[hemi], kappa=K_REG, **kw)
    xr, vr = PR.fit(rng=rng, starts=[x1], nrand=1)
    row = {"i": i, "G": G, "z0": z0, "z1": z1, "lp0": v0, "lp1": v1, "sec": time.time() - t0}
    row.update({f"H0_{k}": v for k, v in P0.summary(x0).items()}); row.update({f"H1_{k}": v for k, v in P1.summary(x1).items()})
    row.update({f"E1_{k}": v for k, v in PR.summary(xr).items()})
    return row, {"x0": x0, "x1": x1, "xr": xr}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--obs", required=True); ap.add_argument("--tprior", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--per", type=int, default=150); ap.add_argument("--products", default="15e015ti,11e001ci")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seed", type=int, default=20261208)
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    Dm = np.load(a.obs, allow_pickle=True); rng = np.random.default_rng(a.seed); jobs = []
    for p in a.products.split(","):
        ix = np.flatnonzero(Dm["product"] == p); jobs += sorted(rng.choice(ix, min(a.per, ix.size), replace=False).tolist())
    rows, phis = [], {}
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.obs, a.tprior)) as ex:
        for row, ph in cmap(ex, work, jobs, out / "ckpt"):
            rows.append(row); phis[row["i"]] = ph
    df = pd.DataFrame(rows)
    for k in ("product", "line", "sample", "lat", "lon", "lst", "inc", "emi", "pha"): df[k] = Dm[k][df["i"]]
    TPm = np.load(a.tprior, allow_pickle=True)
    df["Tprior_med"] = np.median(TPm["Tsamp"][df["i"]], 1); df["Tprior_sd"] = TPm["Tsamp"][df["i"]].std(1)
    df["Tlo"] = TPm["Tsamp"][df["i"]].min(1); df["Thi"] = TPm["Tsamp"][df["i"]].max(1)
    df["A"] = TPm["A"][df["i"]]; df["Gamma"] = TPm["Gamma"][df["i"]]; df["ppr"] = TPm["src"][df["i"]] == "Lange2026"
    df.to_csv(out / "pixels.csv", index=False, float_format="%.5g")
    np.savez(out / "phi.npz", i=np.array(list(phis)), **{k: np.array([phis[j][k] for j in phis]) for k in ("x0", "x1", "xr")})
    print(df.groupby("product")[["G", "H0_rms", "H1_rms", "E1_rms", "E1_T", "E1_Dice", "E1_c", "E1_w_ice", "E1_w_sao", "E1_f_salt", "H1_f_salt", "E1_s", "z0", "z1"]].median().round(3).T)
