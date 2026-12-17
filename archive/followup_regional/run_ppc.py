"""MAP vs posterior predictive held-out gain on a few pixels of the two representative observations (12/10).
For each held-out block k and hypothesis H: MAP fit without block k (as in heldout_gain), then an affine-invariant
ensemble MCMC (emcee) of the same posterior started around that MAP.  Posterior predictive band score
  lppd_b = log mean_s p(y_b | theta_s),  G_pp = mean_b [lppd_b(H1) - lppd_b(H0)]
against G_MAP = mean_b [ell_b(MAP H1) - ell_b(MAP H0)].
    python scripts/run_ppc.py --out outputs/rev_ppc [--n 6 --steps 2000]"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, emcee
from scipy.special import logsumexp
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from envd.paths import DATA  # noqa: E402
from envd.model import Problem, embed, BLOCKS  # noqa: E402
from envd.ckpt import cmap  # noqa: E402
D = TP = PH = None; STEPS = 1500; WALK = 48


def init(obs, tp, phi):
    global D, TP, PH
    D = np.load(obs, allow_pickle=True); TP = np.load(tp, allow_pickle=True); z = np.load(phi); PH = {int(i): (a, b) for i, a, b in zip(z["i"], z["x0"], z["x1"])}


def chain(P, x, use, rng):
    lo, hi = P.bounds()

    def lp(X):
        X = np.atleast_2d(X); ok = np.all((X >= lo) & (X <= hi), 1); out = np.full(X.shape[0], -np.inf)
        if ok.any(): out[ok] = P.logpost(X[ok], use)
        return out
    span = np.maximum(1e-3, 0.01 * (hi - lo)); p0 = np.clip(x + span * rng.standard_normal((WALK, x.size)), lo, hi)
    s = emcee.EnsembleSampler(WALK, x.size, lp, vectorize=True); s.run_mcmc(p0, STEPS, progress=False)
    ch = s.get_chain(discard=STEPS // 2, thin=10, flat=True)
    return ch, float(np.mean(s.acceptance_fraction))


def work(job):
    i, blk_k = job; rng = np.random.default_rng(31 * i + blk_k)
    kw = dict(wl=D["wl"][i], y=D["y"][i], sigma=D["sigma"][i], inc=float(D["inc"][i]), emi=float(D["emi"][i]), ls=bool(D["ls"][i]), Tsamp=TP["Tsamp"][i])
    P0, P1 = Problem(h="H0", **kw), Problem(h="H1", **kw); f0, f1 = PH[i]
    ok = P0.mask & P1.mask; k = blk_k
    blk = (P0.wl >= BLOCKS[k]) & ((P0.wl < BLOCKS[k + 1]) if k < 4 else (P0.wl <= BLOCKS[5] + 1e-9)); m = blk & ok
    if not m.any(): return None
    x0, _ = P0.fit(use=~blk, starts=[f0], rng=rng, nrand=0); x1, _ = P1.fit(use=~blk, starts=[embed(x0, P0, P1), f1], rng=rng, nrand=0)
    c0, a0 = chain(P0, x0, ~blk & ok, rng); c1, a1 = chain(P1, x1, ~blk & ok, rng)
    l0 = P0.band_ll(c0)[:, m]; l1 = P1.band_ll(c1)[:, m]
    pp0 = logsumexp(l0, 0) - np.log(l0.shape[0]); pp1 = logsumexp(l1, 0) - np.log(l1.shape[0])
    g_map = P1.band_ll(x1)[0, m] - P0.band_ll(x0)[0, m]
    return dict(i=i, product=str(D["product"][i]), block=k, nb=int(m.sum()), sum_map=float(g_map.sum()), sum_pp=float((pp1 - pp0).sum()),
                acc0=a0, acc1=a1, f_map=float(P1.unpack(x1)["f"][0]), f_post_med=float(np.median(P1.unpack(c1)["f"])),
                f_post_lo=float(np.quantile(P1.unpack(c1)["f"], 0.05)), f_post_hi=float(np.quantile(P1.unpack(c1)["f"], 0.95)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=6); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--obs", default=DATA + "/obs.npz"); ap.add_argument("--tprior", default=DATA + "/tprior3.npz")
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    px = pd.read_csv(ROOT / "outputs/e12/pixels.csv"); r = np.random.default_rng(5)
    ids = [int(i) for p, d in px.groupby("product") for i in sorted(r.choice(d["i"].values, a.n, replace=False))]
    jobs = [(i, k) for i in ids for k in range(5)]
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.obs, a.tprior, str(ROOT / "outputs/e12/phi.npz"))) as ex:
        rows = [x for x in cmap(ex, work, jobs, out / "ckpt", log_every=5) if x is not None]
    df = pd.DataFrame(rows); df.to_csv(out / "blocks.csv", index=False, float_format="%.5g")
    g = df.groupby(["product", "i"]).agg(nb=("nb", "sum"), sm=("sum_map", "sum"), sp=("sum_pp", "sum"))
    g["G_map"] = g.sm / g.nb; g["G_pp"] = g.sp / g.nb; g = g[["G_map", "G_pp"]].reset_index()
    pxG = px.set_index("i")["G"]; g["G_e12"] = g["i"].map(pxG); g.to_csv(out / "pixels.csv", index=False, float_format="%.5g")
    print(g.round(4)); print(g.groupby("product")[["G_map", "G_pp", "G_e12"]].mean().round(4))
    print("sign agreement", float(np.mean(np.sign(g.G_map) == np.sign(g.G_pp))))
