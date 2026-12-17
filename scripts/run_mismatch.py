"""Paired salt x model-mismatch injection (12/11, unified design step 1).
For each representative observation p, condition C_p = its bands (>= 1.3 um), median sigma_pb, median incidence/emission,
pooled temperature prior samples.  Truth = the H0 MAP state of a pixel of p (common prior).  Cells:
    f   in {0, 0.1, 0.3}   endogenic salts added at volume fraction f (equal split over a random pair, as run_valid)
    tau in {0, 1}          model mismatch: multiply by an empirical mismatch ratio rho_l = y_lab / mu0(theta_hat_lab),
                           the H0 fit residual (ratio form) of a Hayes & Li laboratory spectrum made of H0 materials only
                           (pure ice, 10 and 25 wt% SAO), fitted under C_p
The six cells of a pixel share one noise realization (common random numbers).  Score: held-out-band gain G (eq. gain).
Contrast T(f, tau) = E[G(f, tau) - G(0, tau)]; mismatch shift E[G(0,1) - G(0,0)].
    python scripts/run_mismatch.py --out outputs/mismatch [--npix 20]"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np, pandas as pd, scipy.io as sio
SFX = os.environ.get("ENVD_SFX", "")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA, HL as HL_PATH  # noqa: E402
from envd.model import PARTS, Problem, embed, heldout_gain, phi_from_state  # noqa: E402
from envd.synth import corr_noise  # noqa: E402
from envd.ckpt import cmap  # noqa: E402
from run_labsalt import to_c0  # noqa: E402
HL = HL_PATH
LABS = ("H2O_endmember", "Mix_10pcentSAO", "Mix_25pcentSAO")
SALTS = PARTS["H1"][2:]
CP = None


def init(cp):
    global CP
    CP = cp


def kw():
    return dict(wl=CP["wl"], sigma=CP["sigma"], inc=CP["inc"], emi=CP["emi"], ls=False, Tsamp=CP["Tsamp"])


def work(job):
    kind = job[0]
    if kind == "labfit":  # H0 fit of a laboratory spectrum -> mismatch ratio
        _, name, spec = job
        P0 = Problem(h="H0", y=spec, **kw()); x0, _ = P0.fit(rng=np.random.default_rng(len(name)), nrand=3)
        mu = P0.predict(x0[None, :] if np.ndim(x0) == 1 else x0)[0]
        return dict(kind=kind, name=name, rho=(spec / mu).tolist(), rms=float(np.sqrt(np.mean(((spec - mu) / CP["sigma"]) ** 2))))
    _, k, st, pair, f, tau, rho = job
    Pg = Problem(h="H1", y=np.zeros(len(CP["wl"])), **kw())
    w = np.zeros(len(PARTS["H1"])); w[0], w[1] = st["w_ice"], st["w_sao"]; w[:2] /= w[:2].sum()
    if f > 0: w[:2] *= 1 - f; w[2 + np.asarray(pair)] = f / 2
    mu = Pg.predict(phi_from_state(Pg, w, T=st["T"], Dice=st["Dice"], Dnic=st["Dnic"], c=st["c"], s=st["s"]))[0]
    if tau: mu = mu * np.asarray(rho)
    y = mu + corr_noise(Pg.wl, Pg.sg, np.random.default_rng(7000 + k))  # same noise for the six cells of pixel k
    rng = np.random.default_rng(9000 + k)
    P0, P1 = Problem(h="H0", y=y, **kw()), Problem(h="H1", y=y, **kw())
    x0, _ = P0.fit(rng=rng, nrand=1); x1, _ = P1.fit(rng=rng, starts=[embed(x0, P0, P1)], nrand=1)
    G, z0, z1 = heldout_gain(P0, P1, rng, x0, x1)
    return dict(kind="cell", k=k, f=f, tau=tau, G=G, z0=z0, z1=z1, f_hat=float(P1.unpack(x1)["f"][0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--npix", type=int, default=20)
    ap.add_argument("--obs", default=DATA + "/obs.npz"); ap.add_argument("--tprior", default=DATA + "/tprior3.npz"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    D = np.load(a.obs, allow_pickle=True); TP = np.load(a.tprior, allow_pickle=True)["Tsamp"]; px = pd.read_csv(ROOT / f"outputs/e12{SFX}/pixels.csv")
    m = sio.loadmat(HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw
    allrows = []
    for p in ("15e015ti", "11e001ci"):
        d = px[px["product"] == p]; ref = int(d["i"].iloc[0]); wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
        sg = np.median(np.vstack([np.interp(wl, D["wl"][i], D["sigma"][i]) for i in d["i"]]), 0)
        pool = np.random.default_rng(3).choice(TP[d["i"].values].ravel(), 300, replace=False)
        cp = dict(wl=wl, sigma=sg, inc=float(d["inc"].median()), emi=float(d["emi"].median()), Tsamp=pool)
        with ProcessPoolExecutor(a.workers, initializer=init, initargs=(cp,)) as ex:
            lab = cmap(ex, work, [("labfit", n, to_c0(hw, m[n].ravel().astype(float), wl)) for n in LABS], out / f"ckpt_lab_{p}")
        rhos = {r["name"]: r["rho"] for r in lab}
        pd.DataFrame([dict(product=p, name=r["name"], rms_z=r["rms"], rho_min=min(r["rho"]), rho_max=max(r["rho"])) for r in lab]).to_csv(out / f"labfit_{p}.csv", index=False)
        np.savez(out / f"rho_{p}.npz", wl=wl, **{n: np.asarray(v) for n, v in rhos.items()})
        rng = np.random.default_rng(20261211); jobs = []
        for k, r in enumerate(d.sample(a.npix, random_state=11).itertuples()):
            st = dict(w_ice=r.H0_w_ice, w_sao=r.H0_w_sao, T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c, s=r.H0_s)
            pair = sorted(rng.choice(len(SALTS), 2, replace=False).tolist()); rho = rhos[LABS[k % len(LABS)]]
            for f in (0.0, 0.1, 0.3):
                for tau in (0, 1): jobs.append(("cell", k, st, pair, f, tau, rho))
        with ProcessPoolExecutor(a.workers, initializer=init, initargs=(cp,)) as ex:
            rows = cmap(ex, work, jobs, out / f"ckpt_{p}")
        for r in rows: r["product"] = p; r["lab"] = LABS[r["k"] % len(LABS)]
        allrows += rows
    df = pd.DataFrame(allrows); df.to_csv(out / "cells.csv", index=False, float_format="%.5g")
    W = df.pivot_table(index=["product", "k"], columns=["f", "tau"], values="G")
    B = np.random.default_rng(1); res = []
    for p, g in W.groupby(level=0):
        q = {"T(0.1,0)": g[(0.1, 0)] - g[(0.0, 0)], "T(0.3,0)": g[(0.3, 0)] - g[(0.0, 0)], "T(0.1,1)": g[(0.1, 1)] - g[(0.0, 1)],
             "T(0.3,1)": g[(0.3, 1)] - g[(0.0, 1)], "mismatch G(0,1)-G(0,0)": g[(0.0, 1)] - g[(0.0, 0)]}
        thr = float(np.quantile(g[(0.0, 0)], 0.95))
        for name, v in q.items():
            v = v.values; bs = [v[B.integers(len(v), size=len(v))].mean() for _ in range(4000)]
            res.append(dict(product=p, quantity=name, mean=v.mean(), lo95=np.percentile(bs, 2.5), hi95=np.percentile(bs, 97.5)))
        for (f, tau) in [(0.0, 1), (0.1, 0), (0.1, 1), (0.3, 0), (0.3, 1)]:
            res.append(dict(product=p, quantity=f"rate G>{'q95 of G(0,0)'} f={f} tau={tau}", mean=float(np.mean(g[(f, tau)] > thr))))
        for (f, tau) in [(0.0, 0), (0.0, 1), (0.1, 0), (0.1, 1), (0.3, 0), (0.3, 1)]:
            res.append(dict(product=p, quantity=f"Gbar f={f} tau={tau}", mean=float(g[(f, tau)].mean())))
    R = pd.DataFrame(res); R.to_csv(out / "summary.csv", index=False, float_format="%.4f"); print(R.round(4).to_string())
