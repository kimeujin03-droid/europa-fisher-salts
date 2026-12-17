"""Validation at real pixels (bands, geometry, sigma, temperature prior of the pixel):
  h0     truth = the pixel's own H0 MAP state                -> m0 (mean G) and the H1 false-support rate
  ice    truth = the same state with SAO removed (pure ice)   -> negative control
  injF   truth = the H0 state with endogenic salts added at volume fraction F (equal split over a random
         pair of salts) -> recovery of G > tau95 and of the salt fraction (H1 fit)
    python scripts/run_valid.py --e12 outputs/e12 --out outputs/valid [--per 30]"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from envd.ckpt import cmap  # noqa: E402
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from envd.paths import DATA  # noqa: E402
from envd.model import PARTS, Problem, embed, heldout_gain, phi_from_state  # noqa: E402
from envd.synth import corr_noise  # noqa: E402
SALTS = PARTS["H1"][2:]; FR = (0.1, 0.3)
D = TP = PH = None


def init(obs, tp, phi):
    global D, TP, PH
    D = np.load(obs, allow_pickle=True); TP = np.load(tp, allow_pickle=True); z = np.load(phi); PH = {int(i): x for i, x in zip(z["i"], z["x0"])}


def work(job):
    i, kind = job; rng = np.random.default_rng(97 * i + ["h0", "ice", "inj0.1", "inj0.3"].index(kind))
    kw = dict(wl=D["wl"][i], sigma=D["sigma"][i], inc=float(D["inc"][i]), emi=float(D["emi"][i]), ls=bool(D["ls"][i]),
              Tsamp=TP["Tsamp"][i])
    Pt0 = Problem(h="H0", y=D["y"][i], **kw); st = Pt0.state(PH[i]); w = st.pop("w"); f = 0.0
    Pt1 = Problem(h="H1", y=D["y"][i], **kw)
    if kind == "ice": w[:2] = [1.0, 0.0]
    if kind.startswith("inj"):
        f = float(kind[3:]); pick = rng.choice(len(SALTS), 2, replace=False); w[:2] *= 1 - f; w[2 + pick] = f / 2
    s = float(Pt0.unpack(PH[i])["s"][0])
    y = np.full(len(D["wl"][i]), np.nan); keep = np.asarray(D["wl"][i], float) >= 1.3
    y[keep] = Pt1.predict(phi_from_state(Pt1, w, s=s, **st))[0] + corr_noise(Pt1.wl, Pt1.sg, rng)
    P0, P1 = Problem(h="H0", y=y, **kw), Problem(h="H1", y=y, **kw)
    x0, _ = P0.fit(rng=rng, nrand=1); x1, _ = P1.fit(rng=rng, starts=[embed(x0, P0, P1)], nrand=1)
    G, z0, z1 = heldout_gain(P0, P1, rng, x0, x1)
    return dict(i=i, product=str(D["product"][i]), kind=kind, f_true=f, f_hat=float(P1.unpack(x1)["f"][0]), G=G, z0=z0, z1=z1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--e12", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--obs", default=DATA + "/obs.npz"); ap.add_argument("--tprior", default=DATA + "/tprior3.npz")
    ap.add_argument("--per", type=int, default=30); ap.add_argument("--kinds", default="h0,ice,inj0.1,inj0.3"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    px = pd.read_csv(ROOT / a.e12 / "pixels.csv"); rng = np.random.default_rng(7); jobs = []
    for p, d in px.groupby("product"):
        for i in sorted(rng.choice(d["i"].values, min(a.per, len(d)), replace=False)):
            jobs += [(int(i), k) for k in a.kinds.split(",")]
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.obs, a.tprior, str(ROOT / a.e12 / "phi.npz"))) as ex:
        rows = cmap(ex, work, jobs, ROOT / a.out / "ckpt")
    df = pd.DataFrame(rows); df.to_csv(out / "synthetic.csv", index=False, float_format="%.5g")
    tau = df[df.kind == "h0"].groupby("product")["G"].quantile(0.95); m0 = df[df.kind == "h0"].groupby("product")["G"].mean()
    s = df.groupby(["product", "kind"]).agg(G_mean=("G", "mean"), G_med=("G", "median"), f_hat=("f_hat", "median"), n=("G", "size"))
    s["pass_tau95"] = df.groupby(["product", "kind"]).apply(lambda d: float(np.mean(d.G > tau[d.name[0]])))
    s["pos"] = df.groupby(["product", "kind"])["G"].apply(lambda v: float(np.mean(v > 0)))
    s.to_csv(out / "summary.csv", float_format="%.4f"); pd.DataFrame({"m0": m0, "tau95": tau}).to_csv(out / "m0_tau.csv", float_format="%.5f")
    print(s.round(3)); print(pd.DataFrame({"m0": m0, "tau95": tau}).round(4))
