"""Review sensitivity runs on the two representative observations (12/10).
Configurations
  areal     linear (areal) mixing instead of intimate mixing (model.reflectance mix="areal")
  kdn, kup  absorption coefficient of the digitized components (SAO, mirabilite, MgCl2 hydrates) x0.8 / x1.2
Modes
  obs   observed pixels (fixed subset of the E12 sample): G, z0, z1, f_salt; areal also refits the E1 regional state
  m0    H0 synthetic spectra at the same pixels (truth = the pixel's H0 MAP under the same configuration)
  e3    (areal only) common-prior fraction refit + C0 composition x environment cross, S_XY = mean G - m0(C0)
    python scripts/run_rev.py --cfg areal --mode obs --out outputs/rev_areal"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from envd.paths import DATA  # noqa: E402
from envd.model import PARTS, Problem, embed, heldout_gain, phi_from_state  # noqa: E402
from envd.ckpt import cmap  # noqa: E402
from envd.synth import corr_noise  # noqa: E402

DIG = ("sao", "mirabilite", "magnesium_chloride_hexahydrate", "magnesium_chloride_tetrahydrate")
CFG = {"areal": dict(mix="areal"), "kdn": dict(kscale={k: 0.8 for k in DIG}), "kup": dict(kscale={k: 1.2 for k in DIG}),
       "base": dict()}
HEMI = {"15e015ti": "L", "11e001ci": "T"}; M_REG = {"L": (0.9, 0.1), "T": (0.5, 0.5)}
D = TP = None


def init(obs, tp):
    global D, TP
    D = np.load(obs, allow_pickle=True); TP = np.load(tp, allow_pickle=True)


def kw(i, y=None):
    return dict(wl=D["wl"][i], y=D["y"][i] if y is None else y, sigma=D["sigma"][i], inc=float(D["inc"][i]), emi=float(D["emi"][i]),
                ls=bool(D["ls"][i]), Tsamp=TP["Tsamp"][i])


def work_obs(job):
    cfg, i = job; c = CFG[cfg]; rng = np.random.default_rng(1000 + i)
    P0, P1 = Problem(h="H0", **kw(i), **c), Problem(h="H1", **kw(i), **c)
    x0, v0 = P0.fit(rng=rng, nrand=1); x1, v1 = P1.fit(rng=rng, starts=[embed(x0, P0, P1)], nrand=1)
    G, z0, z1 = heldout_gain(P0, P1, rng, x0, x1)
    row = dict(cfg=cfg, i=i, product=str(D["product"][i]), G=G, z0=z0, z1=z1, f_H1=float(P1.unpack(x1)["f"][0]))
    out = {"x0": x0, "x1": x1}
    if cfg == "areal":
        h = HEMI[str(D["product"][i])]; PR = Problem(h="H1", m_bg=M_REG[h], kappa=10.0, **kw(i), **c)
        xr, _ = PR.fit(rng=rng, starts=[x1], nrand=1); out["xr"] = xr
        row.update({f"E1_{k}": v for k, v in PR.summary(xr).items()})
    return row, out


def work_m0(job):
    cfg, i, x0 = job; c = CFG[cfg]; rng = np.random.default_rng(97 * i)
    Pt = Problem(h="H0", **kw(i), **c); y = np.full(len(D["wl"][i]), np.nan); keep = np.asarray(D["wl"][i], float) >= 1.3
    y[keep] = Pt.predict(np.asarray(x0))[0] + corr_noise(Pt.wl, Pt.sg, rng)
    P0, P1 = Problem(h="H0", **kw(i, y), **c), Problem(h="H1", **kw(i, y), **c)
    a0, _ = P0.fit(rng=rng, nrand=1); a1, _ = P1.fit(rng=rng, starts=[embed(a0, P0, P1)], nrand=1)
    G, z0, z1 = heldout_gain(P0, P1, rng, a0, a1)
    return dict(cfg=cfg, i=i, product=str(D["product"][i]), G=G, z0=z0, z1=z1)


def refit_common(job):
    cfg, i, xr = job; c = CFG[cfg]; xr = np.asarray(xr)
    P = Problem(h="H1", m_bg=(0.5, 0.5), kappa=0.0, **kw(i), **c); lo, hi = P.bounds(); j = 3 + P.Ks
    lo[j:j + 4] = xr[j:j + 4]; hi[j:j + 4] = xr[j:j + 4]; P.bounds = lambda: (lo, hi)
    x, _ = P.fit(rng=np.random.default_rng(i), starts=[xr], nrand=0)
    return i, P.state(x)["w"]


C0 = None


def init_c0(c0):
    global C0
    C0 = c0


def score_c0(y, rng, c):
    k = dict(wl=C0["wl"], sigma=C0["sigma"], inc=C0["inc"], emi=C0["emi"], ls=False, Tsamp=C0["Tsamp"])
    P0, P1 = Problem(h="H0", y=y, **k, **c), Problem(h="H1", y=y, **k, **c)
    x0, _ = P0.fit(rng=rng, nrand=1); x1, _ = P1.fit(rng=rng, starts=[embed(x0, P0, P1)], nrand=1)
    G, z0, z1 = heldout_gain(P0, P1, rng, x0, x1)
    return dict(G=G, z0=z0, z1=z1, f_hat=float(P1.unpack(x1)["f"][0]))


def work_cell(job):
    cfg, kind, pid, X, Y, wX, eY, rep = job; c = CFG[cfg]
    Pg = Problem(h="H1", y=np.zeros(len(C0["wl"])), wl=C0["wl"], sigma=C0["sigma"], inc=C0["inc"], emi=C0["emi"], ls=False, Tlo=80.0, Thi=140.0, **c)
    w = np.array(wX, float)
    if kind == "base": w[2:] = 0; w[:2] /= w[:2].sum(); seed = 500_000 + 1000 * pid + rep
    else: seed = 1000 * pid + rep
    y = Pg.predict(phi_from_state(Pg, w, **eY))[0] + corr_noise(Pg.wl, Pg.sg, np.random.default_rng(seed))
    return dict(cfg=cfg, kind=kind, pair=pid, X=X, Y=Y, rep=rep, **score_c0(y, np.random.default_rng(seed + 7), c))


def subset(px, n):
    """The m0 validation pixels of outputs/valid (30 per observation), so that the intimate-mixing reference values
    (outputs/e12 G, outputs/valid h0 G) exist for exactly the same pixels."""
    v = pd.read_csv(ROOT / "outputs/valid/synthetic.csv"); v = v[v.kind == "h0"]
    return {p: sorted(d["i"].unique().tolist())[:n] for p, d in v.groupby("product")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg", required=True); ap.add_argument("--mode", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--obs", default=DATA + "/obs.npz"); ap.add_argument("--tprior", default=DATA + "/tprior3.npz")
    ap.add_argument("--n", type=int, default=20); ap.add_argument("--nm0", type=int, default=12); ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    px = pd.read_csv(ROOT / "outputs/e12/pixels.csv"); sub = subset(px, a.n)
    if a.mode == "obs":
        jobs = [(a.cfg, i) for p in sub for i in sub[p]]
        with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.obs, a.tprior)) as ex:
            res = cmap(ex, work_obs, jobs, out / "ckpt_obs")
        df = pd.DataFrame([r for r, _ in res]); df.to_csv(out / "obs.csv", index=False, float_format="%.5g")
        np.savez(out / "phi.npz", i=np.array([r["i"] for r, _ in res]), **{k: np.array([o[k] for _, o in res]) for k in res[0][1]})
        print(df.groupby("product")[["G", "z0", "z1", "f_H1"]].agg(["mean", "median"]).round(3))
    elif a.mode == "m0":
        z = np.load(out / "phi.npz"); X0 = {int(i): x for i, x in zip(z["i"], z["x0"])}
        jobs = [(a.cfg, i, tuple(np.round(X0[i], 10))) for p in sub for i in sub[p][:a.nm0]]
        with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.obs, a.tprior)) as ex:
            rows = cmap(ex, work_m0, jobs, out / "ckpt_m0")
        df = pd.DataFrame(rows); df.to_csv(out / "m0.csv", index=False, float_format="%.5g"); print(df.groupby("product").G.agg(["mean", "median", "size"]).round(4))
    elif a.mode == "e3":
        z = np.load(out / "phi.npz"); XR = {int(i): x for i, x in zip(z["i"], z["xr"])}; ob = pd.read_csv(out / "obs.csv")
        L, T = (ob[ob["product"] == p].reset_index(drop=True) for p in ("15e015ti", "11e001ci"))
        with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.obs, a.tprior)) as ex:
            WC = dict(cmap(ex, refit_common, [(a.cfg, i, tuple(np.round(XR[i], 10))) for i in sorted(XR)], out / "ckpt_w"))
        c0 = dict(np.load(ROOT / "outputs/e3_common/c0.npz")); c0 = {k: (float(v) if v.ndim == 0 else v) for k, v in c0.items()}
        rng = np.random.default_rng(20261210); jobs = []
        for pid in range(a.pairs):
            r = {"L": L.iloc[rng.integers(len(L))], "T": T.iloc[rng.integers(len(T))]}
            w = {h: tuple(np.round(WC[int(r[h]["i"])], 10)) for h in "LT"}
            e = {h: dict(T=float(r[h]["E1_T"]), Dice=float(r[h]["E1_Dice"]), Dnic=float(r[h]["E1_Dnic"]), c=float(r[h]["E1_c"])) for h in "LT"}
            for rep in range(2):
                for X in "LT":
                    for Y in "LT": jobs.append((a.cfg, "cell", pid, X, Y, w[X], e[Y], rep))
                for X in "LT":
                    if pid < a.pairs // 2: jobs.append((a.cfg, "base", pid, X, X, w[X], e[X], rep))
        with ProcessPoolExecutor(a.workers, initializer=init_c0, initargs=(c0,)) as ex:
            rows = cmap(ex, work_cell, jobs, out / "ckpt_e3")
        df = pd.DataFrame(rows); df.to_csv(out / "e3_cells.csv", index=False, float_format="%.5g")
        m00 = float(df[df.kind == "base"].G.mean()); cel = df[df.kind == "cell"]
        S = cel.groupby(["pair", "X", "Y"]).G.mean().unstack(["X", "Y"]) - m00; S.columns = [f"S_{x}{y}" for x, y in S.columns]
        S["total"] = S.S_LL - S.S_TT; S["inter"] = S.S_LL - S.S_LT - S.S_TL + S.S_TT
        keys = ["S_LL", "S_LT", "S_TL", "S_TT", "total", "inter"]
        B = np.random.default_rng(1); boot = np.array([S.iloc[B.integers(len(S), size=len(S))][keys].mean().values for _ in range(4000)])
        summ = pd.DataFrame({"mean": S[keys].mean()}); summ["lo95"], summ["hi95"] = np.percentile(boot, 2.5, 0), np.percentile(boot, 97.5, 0)
        summ.loc["m0_C0", "mean"] = m00; summ.to_csv(out / "e3_summary.csv", float_format="%.5f"); print(summ.round(4))
