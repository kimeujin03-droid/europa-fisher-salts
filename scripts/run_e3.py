"""E3: composition x environment counterfactual cross under one common instrument C0, plus the C0 baseline m0^(0)
and the Hayes & Li laboratory negative control (ice + SAO mixtures, scored under C0).
For N random pixel pairs (l in L, t in T) take the E1 states (regional prior, H1): composition w, environment
E = (T, D_ice, D_nic, c).  y_XY = C0[F(w_X, E_Y)] + eps, the same noise realization for the four cells of a pair and
replicate.  Score: held-out-band gain G with the common decision prior; S_XY = mean G - m0^(0).
    python scripts/run_e3.py --e12 outputs/e12 --out outputs/e3 [--pairs 40 --noise 2]"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from envd.ckpt import cmap  # noqa: E402
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from envd.paths import DATA, HL as HL_PATH  # noqa: E402
from envd.model import PARTS, Problem, embed, heldout_gain, phi_from_state, instrument  # noqa: E402
from envd.synth import corr_noise  # noqa: E402
HL = HL_PATH
C0 = None


def init(c0):
    global C0
    C0 = c0


def score(y, rng):
    kw = dict(wl=C0["wl"], sigma=C0["sigma"], inc=C0["inc"], emi=C0["emi"], ls=False, Tsamp=C0["Tsamp"])
    P0, P1 = Problem(h="H0", y=y, **kw), Problem(h="H1", y=y, **kw)
    x0, _ = P0.fit(rng=rng, nrand=1); x1, _ = P1.fit(rng=rng, starts=[embed(x0, P0, P1)], nrand=1)
    G, z0, z1 = heldout_gain(P0, P1, rng, x0, x1)
    return dict(G=G, z0=z0, z1=z1, f_hat=float(P1.unpack(x1)["f"][0]))


OBS = TPR = PHI = None


def init_refit(obs, tp, phi):
    global OBS, TPR, PHI
    OBS = np.load(obs, allow_pickle=True); TPR = np.load(tp, allow_pickle=True); z = np.load(phi); PHI = {int(i): x for i, x in zip(z["i"], z["xr"])}


def refit_common(i):
    """Fractions only, common background prior Dirichlet(1,1); T, D_ice, D_nic, c fixed at the E1 values (eta free)."""
    P = Problem(h="H1", wl=OBS["wl"][i], y=OBS["y"][i], sigma=OBS["sigma"][i], inc=float(OBS["inc"][i]), emi=float(OBS["emi"][i]),
                ls=bool(OBS["ls"][i]), Tsamp=TPR["Tsamp"][i], m_bg=(0.5, 0.5), kappa=0.0)
    xr = PHI[i]; lo, hi = P.bounds(); j = 3 + P.Ks
    lo[j:j + 4] = xr[j:j + 4]; hi[j:j + 4] = xr[j:j + 4]; P.bounds = lambda: (lo, hi)
    x, _ = P.fit(rng=np.random.default_rng(i), starts=[xr], nrand=0)
    return i, P.state(x)["w"]


def work(job):
    kind = job[0]
    Pg = Problem(h="H1", y=np.zeros(len(C0["wl"])), wl=C0["wl"], sigma=C0["sigma"], inc=C0["inc"], emi=C0["emi"], ls=False, Tlo=80.0, Thi=140.0)
    if kind == "cell":
        _, pid, X, Y, wX, eY, rep = job
        noise = corr_noise(Pg.wl, Pg.sg, np.random.default_rng(1000 * pid + rep))  # common random numbers across the 4 cells
        y = Pg.predict(phi_from_state(Pg, wX, **eY))[0] + noise
        return dict(kind=kind, pair=pid, X=X, Y=Y, rep=rep, **score(y, np.random.default_rng(1000 * pid + rep + 7)))
    if kind == "base":
        _, pid, X, wX, eX, rep = job; w = np.array(wX, float); w[2:] = 0; w[:2] /= w[:2].sum()
        y = Pg.predict(phi_from_state(Pg, w, **eX))[0] + corr_noise(Pg.wl, Pg.sg, np.random.default_rng(500_000 + 1000 * pid + rep))
        return dict(kind=kind, pair=pid, X=X, Y=X, rep=rep, **score(y, np.random.default_rng(1000 * pid + rep + 11)))
    _, name, spec, rep = job  # laboratory negative control
    y = spec + corr_noise(Pg.wl, Pg.sg, np.random.default_rng(900_000 + 31 * rep + len(name)))
    return dict(kind=kind, pair=-1, X=name, Y="lab", rep=rep, **score(y, np.random.default_rng(rep + 3)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--e12", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--obs", default=DATA + "/obs.npz"); ap.add_argument("--pairs", type=int, default=40); ap.add_argument("--noise", type=int, default=2)
    ap.add_argument("--lab-reps", type=int, default=16); ap.add_argument("--tprior", default=DATA + "/tprior3.npz")
    ap.add_argument("--L", default="15e015ti"); ap.add_argument("--T", default="11e001ci"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--common-w", action="store_true")
    ap.add_argument("--state", default="E1", choices=["E1", "H1"], help="E1: regional-prior states; H1: common-prior full-band H1 MAP (12/11 unified design)")
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    D = np.load(a.obs, allow_pickle=True); px = pd.read_csv(ROOT / a.e12 / "pixels.csv")
    parts = PARTS["H1"]; wcols = [f"{a.state}_w_{q}" for q in parts]
    sel = {h: px[px["product"] == p].reset_index(drop=True) for h, p in (("L", a.L), ("T", a.T))}
    ref = int(sel["L"]["i"].iloc[0]); wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
    sg = np.mean([np.median(np.vstack([np.interp(wl, D["wl"][i], D["sigma"][i]) for i in sel[h]["i"]]), 0) for h in "LT"], 0)
    both = pd.concat(sel.values())
    TPm = np.load(a.tprior, allow_pickle=True)["Tsamp"]
    pool = np.concatenate([TPm[sel[h]["i"].values].ravel() for h in "LT"]); pool = np.random.default_rng(3).choice(pool, 300, replace=False)
    c0 = dict(wl=wl, sigma=sg, inc=float(both["inc"].median()), emi=float(both["emi"].median()), Tsamp=pool)
    print("C0: inc %.1f emi %.1f bands %d common T prior: pooled samples %.0f-%.0f K" % (c0["inc"], c0["emi"], wl.size, pool.min(), pool.max()), flush=True)
    WC = {}
    if a.common_w:  # refit the fractions of the pixels the pairs draw from, under the common prior
        r0 = np.random.default_rng(20261208); need = sorted({int(sel[h].iloc[r0.integers(len(sel[h]))]["i"]) for _ in range(a.pairs) for h in "LT"})
        with ProcessPoolExecutor(a.workers, initializer=init_refit, initargs=(a.obs, a.tprior, str(ROOT / a.e12 / "phi.npz"))) as ex:
            WC = dict(cmap(ex, refit_common, need, ROOT / a.out / "ckpt_w"))
        pd.DataFrame([dict(i=i, **{f"w_{q}": v for q, v in zip(parts, WC[i])}) for i in WC]).to_csv(out / "w_common.csv", index=False, float_format="%.5g")
    rng = np.random.default_rng(20261208); jobs = []; states = []
    for pid in range(a.pairs):
        r = {h: sel[h].iloc[rng.integers(len(sel[h]))] for h in "LT"}
        w = {h: (WC[int(r[h]["i"])] if a.common_w else r[h][wcols].values.astype(float)) for h in "LT"}
        e = {h: dict(T=float(r[h][f"{a.state}_T"]), Dice=float(r[h][f"{a.state}_Dice"]), Dnic=float(r[h][f"{a.state}_Dnic"]), c=float(r[h][f"{a.state}_c"])) for h in "LT"}
        states.append(dict(pair=pid, iL=int(r["L"]["i"]), iT=int(r["T"]["i"])))
        for rep in range(a.noise):
            for X in "LT":
                for Y in "LT": jobs.append(("cell", pid, X, Y, w[X], e[Y], rep))
            if pid < a.pairs // 2:
                for X in "LT": jobs.append(("base", pid, X, w[X], e[X], rep))
    m = sio.loadmat(HL); lw = m["wvln"].ravel().astype(float); lw = lw / 1000.0 if lw.max() > 100 else lw
    M = instrument(wl) if False else None
    s = 0.025 / 2.3548; W = np.exp(-0.5 * ((wl[:, None] - lw[None, :]) / s) ** 2); W /= W.sum(1, keepdims=True)
    for name in ("H2O_endmember", "Mix_10pcentSAO", "Mix_25pcentSAO", "Mix_80pcentSAO", "SAO_endmember"):
        spec = W @ m[name].ravel().astype(float)
        for rep in range(a.lab_reps): jobs.append(("lab", name, spec, rep))
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(c0,)) as ex:
        rows = cmap(ex, work, jobs, ROOT / a.out / "ckpt")
    df = pd.DataFrame(rows); df.to_csv(out / "cells.csv", index=False, float_format="%.5g"); pd.DataFrame(states).to_csv(out / "pairs_pixels.csv", index=False)
    np.savez(out / "c0.npz", **{k: np.asarray(v) for k, v in c0.items()})
    m00 = float(df[df.kind == "base"]["G"].mean()); tau0 = float(df[df.kind == "base"]["G"].quantile(0.95))
    cel = df[df.kind == "cell"]
    S = cel.groupby(["pair", "X", "Y"])["G"].mean().unstack(["X", "Y"]) - m00
    S.columns = [f"S_{x}{y}" for x, y in S.columns]
    S["dEL"] = S.S_LL - S.S_LT; S["dET"] = S.S_TL - S.S_TT
    S["dcomp"] = 0.5 * ((S.S_LL - S.S_TL) + (S.S_LT - S.S_TT)); S["denv"] = 0.5 * (S.dEL + S.dET)
    S["inter"] = S.S_LL - S.S_LT - S.S_TL + S.S_TT; S["total"] = S.S_LL - S.S_TT
    S.to_csv(out / "pairs.csv", float_format="%.5g")
    keys = ["S_LL", "S_LT", "S_TL", "S_TT", "dEL", "dET", "dcomp", "denv", "inter", "total"]
    B = np.random.default_rng(1); boot = np.array([S.iloc[B.integers(len(S), size=len(S))][keys].mean().values for _ in range(4000)])
    summ = pd.DataFrame({"mean": S[keys].mean()}); summ["lo95"], summ["hi95"] = np.percentile(boot, 2.5, 0), np.percentile(boot, 97.5, 0)
    summ.loc["m0_C0", "mean"] = m00; summ.loc["tau95_C0", "mean"] = tau0
    summ.to_csv(out / "summary.csv", float_format="%.5f"); print(summ.round(4))
    lab = df[df.kind == "lab"].groupby("X").agg(G=("G", "mean"), S=("G", lambda v: v.mean() - m00), pass_tau=("G", lambda v: float(np.mean(v > tau0))), f_hat=("f_hat", "median"), z0=("z0", "median"), z1=("z1", "median"))
    lab.to_csv(out / "lab.csv", float_format="%.4f"); print(lab.round(4))
