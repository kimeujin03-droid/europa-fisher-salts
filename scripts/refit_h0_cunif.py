"""Reference-model (H0) MAP refit with a uniform crystallinity prior c ~ U(0,1) (= Beta(1,1)) instead of Beta(4,2)
(12/17, section 2.4 revision).  All other priors unchanged.  Pixels: every pixel of outputs/e12, e12_rest7 and
e12_ext (150 per representative observation, 40 per other observation; row order kept, so the Fisher scripts draw
the same 20-pixel samples).  Starts: the previous MAP state, the prior mode and one prior draw.
Writes outputs/<exp>_cu/pixels.csv (same columns; H0_* replaced, old value kept as H0_c_beta42) and phi.npz (x0).
    python scripts/refit_h0_cunif.py"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from envd.paths import DATA  # noqa: E402
from envd.model import Problem  # noqa: E402
DATA = {"e12": (DATA + "/obs.npz", DATA + "/tprior3.npz"),
        "e12_rest7": (DATA + "/obs_rest.npz", DATA + "/tprior3_rest.npz"),
        "e12_ext": (DATA + "/obs_rest.npz", DATA + "/tprior3_rest.npz")}
G = {}


def init():
    for k, (o, t) in DATA.items():
        if o not in G: G[o] = dict(np.load(o, allow_pickle=True))
        if t not in G: G[t] = np.array(np.load(t, allow_pickle=True)["Tsamp"])


def work(job):
    exp, j, x_old = job; o, t = DATA[exp]; D, TP = G[o], G[t]; t0 = time.time()
    Ts = TP[j]; Ts = Ts[np.isfinite(Ts)]
    P = Problem(h="H0", wl=D["wl"][j], y=D["y"][j], sigma=D["sigma"][j], inc=float(D["inc"][j]), emi=float(D["emi"][j]),
                ls=bool(D["ls"][j]), Tsamp=Ts, c_ab=(1.0, 1.0))
    x, v = P.fit(rng=np.random.default_rng(1000 + j), starts=[x_old] if x_old is not None else None, nrand=1)
    return dict(lp0_cu=v, sec_cu=time.time() - t0, **{f"H0_{k}": val for k, val in P.summary(x).items()}), x


if __name__ == "__main__":
    init(); jobs, meta = [], []
    for exp in DATA:
        px = pd.read_csv(ROOT / f"outputs/{exp}/pixels.csv"); ph = np.load(ROOT / f"outputs/{exp}/phi.npz"); xo = {int(i): x for i, x in zip(ph["i"], ph["x0"])}
        D = G[DATA[exp][0]]; prod = np.asarray(D["product"])
        for r in px.itertuples():
            ix = np.flatnonzero((prod == r.product) & (np.asarray(D["line"]) == r.line) & (np.asarray(D["sample"]) == r.sample))
            j = int(ix[0]); x0 = xo.get(int(r.i)) if exp == "e12" else None
            jobs.append((exp, j, x0)); meta.append((exp, r.Index))
        G[exp] = px
    print(len(jobs), "fits", flush=True)
    with ProcessPoolExecutor(4, initializer=init) as ex:
        res = list(ex.map(work, jobs, chunksize=4))
    for exp in DATA:
        px = G[exp].copy(); px["H0_c_beta42"] = px["H0_c"]; X = []
        sel = [k for k, (e, _) in enumerate(meta) if e == exp]
        for col in res[sel[0]][0]:
            px[col] = [res[k][0][col] for k in sel]
        out = ROOT / f"outputs/{exp}_cu"; out.mkdir(exist_ok=True)
        px.to_csv(out / "pixels.csv", index=False, float_format="%.5g")
        np.savez(out / "phi.npz", i=px["i"].values, x0=np.array([res[k][1] for k in sel]))
        print(exp, len(px), "c median", round(px.H0_c.median(), 3), "old", round(px.H0_c_beta42.median(), 3), flush=True)
