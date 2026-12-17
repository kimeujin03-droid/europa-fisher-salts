"""Held-out residual vectors for the covariance-model z statistic (12/11 evening, error-covariance step 2).
Same fits as before (M0 likelihood, the paper's MAP); only the absolute-fit statistic changes:
    z_{H,Omega} = sqrt( (1/n) sum_k r_k^T Omega_kk^-1 r_k ),  r_k = held-out residual of block k (raw I/F units)
Spectra under the representative condition C_p (as run_mismatch.py):
  synthetic cells of run_mismatch (f in {0, 0.1, 0.3} x tau in {0, 1}, same states, pairs and noise seeds), for z*;
  laboratory spectra: Hayes & Li pure ice, Berdis et al. (2025) pure ice x4 and 50:50 ice-epsomite mixtures x6, 8 noise draws.
Saves residual vectors; z for each Omega is computed by scripts/zomega_eval.py.
    python scripts/run_zomega.py --out outputs/zomega"""
import argparse, sys, pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from envd.model import PARTS, Problem, embed, phi_from_state, BLOCKS  # noqa: E402
from envd.synth import corr_noise  # noqa: E402
from envd.ckpt import cmap  # noqa: E402
from run_labsalt import to_c0, LIB  # noqa: E402
import run_mismatch as RM  # noqa: E402
CP = None


def init(cp):
    global CP
    CP = cp; RM.init(cp)


def heldout_resid(P0, P1, rng, full0, full1):
    ok = P0.mask & P1.mask; g = np.full(P0.wl.size, np.nan); r0 = np.full(P0.wl.size, np.nan); r1 = r0.copy(); blkid = np.full(P0.wl.size, -1)
    for k in range(5):
        blk = (P0.wl >= BLOCKS[k]) & ((P0.wl < BLOCKS[k + 1]) if k < 4 else (P0.wl <= BLOCKS[5] + 1e-9))
        if not (blk & ok).any(): continue
        x0, _ = P0.fit(use=~blk, starts=[full0], rng=rng, nrand=0)
        x1, _ = P1.fit(use=~blk, starts=[embed(x0, P0, P1), full1], rng=rng, nrand=0)
        g[blk] = P1.band_ll(x1)[0, blk] - P0.band_ll(x0)[0, blk]
        r0[blk] = (P0.y - P0.predict(x0)[0])[blk]; r1[blk] = (P1.y - P1.predict(x1)[0])[blk]; blkid[blk] = k
    m = ok & np.isfinite(g)
    return float(g[m].mean()), r0, r1, blkid


def score(y, rng):
    P0, P1 = Problem(h="H0", y=y, **RM.kw()), Problem(h="H1", y=y, **RM.kw())
    x0, _ = P0.fit(rng=rng, nrand=1); x1, _ = P1.fit(rng=rng, starts=[embed(x0, P0, P1)], nrand=1)
    G, r0, r1, b = heldout_resid(P0, P1, rng, x0, x1)
    return dict(G=G, r0=r0, r1=r1, blk=b, f_hat=float(P1.unpack(x1)["f"][0]))


def work(job):
    if job[0] == "cell":
        _, k, st, pair, f, tau, rho = job
        Pg = Problem(h="H1", y=np.zeros(len(CP["wl"])), **RM.kw())
        w = np.zeros(len(PARTS["H1"])); w[0], w[1] = st["w_ice"], st["w_sao"]; w[:2] /= w[:2].sum()
        if f > 0: w[:2] *= 1 - f; w[2 + np.asarray(pair)] = f / 2
        mu = Pg.predict(phi_from_state(Pg, w, T=st["T"], Dice=st["Dice"], Dnic=st["Dnic"], c=st["c"], s=st["s"]))[0]
        if tau: mu = mu * np.asarray(rho)
        y = mu + corr_noise(Pg.wl, Pg.sg, np.random.default_rng(7000 + k))
        return dict(kind="cell", k=k, f=f, tau=tau, **score(y, np.random.default_rng(9000 + k)))
    _, name, spec, rep = job
    y = spec + corr_noise(CP["wl"], CP["sigma"], np.random.default_rng(900_000 + 31 * rep + len(name)))
    return dict(kind="lab", X=name, rep=rep, **score(y, np.random.default_rng(rep + 3)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--npix", type=int, default=20); ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    D = np.load(DATA + "/obs.npz", allow_pickle=True); TP = np.load(DATA + "/tprior3.npz", allow_pickle=True)["Tsamp"]
    px = pd.read_csv(ROOT / "outputs/e12/pixels.csv"); m = sio.loadmat(RM.HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw
    bm = pd.read_csv(LIB / "Berdis2025_Fig3_Fig6_digitized.csv")
    for p in ("15e015ti", "11e001ci"):
        d = px[px["product"] == p]; ref = int(d["i"].iloc[0]); wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
        sg = np.median(np.vstack([np.interp(wl, D["wl"][i], D["sigma"][i]) for i in d["i"]]), 0)
        pool = np.random.default_rng(3).choice(TP[d["i"].values].ravel(), 300, replace=False)
        cp = dict(wl=wl, sigma=sg, inc=float(d["inc"].median()), emi=float(d["emi"].median()), Tsamp=pool)
        Z = np.load(ROOT / "outputs/mismatch" / f"rho_{p}.npz"); rhos = {n: Z[n] for n in RM.LABS}
        rng = np.random.default_rng(20261211); jobs = []
        for k, r in enumerate(d.sample(a.npix, random_state=11).itertuples()):
            st = dict(w_ice=r.H0_w_ice, w_sao=r.H0_w_sao, T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c, s=r.H0_s)
            pair = sorted(rng.choice(len(RM.SALTS), 2, replace=False).tolist()); rho = rhos[RM.LABS[k % len(RM.LABS)]]
            for f in (0.0, 0.1, 0.3):
                for tau in (0, 1): jobs.append(("cell", k, st, pair, f, tau, rho))
        spec = {"HL_ice": to_c0(hw, m["H2O_endmember"].ravel().astype(float), wl), **{c: to_c0(bm.wavelength_um.values, bm[c].values, wl) for c in bm.columns[1:]}}
        jobs += [("lab", n, s, rep) for n, s in spec.items() for rep in range(a.reps)]
        with ProcessPoolExecutor(a.workers, initializer=init, initargs=(cp,)) as ex:
            rows = cmap(ex, work, jobs, out / f"ckpt_{p}")
        pickle.dump(dict(cp=cp, rows=rows), open(out / f"resid_{p}.pkl", "wb")); print(p, "done", flush=True)
