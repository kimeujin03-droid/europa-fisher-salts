"""Review round 4: 11e001ci without the 1.82-1.85 um channels (alternating-channel sawtooth, grating-step seam).
40 pixels of the E2 sample (fixed seed): G with and without those channels (paired), and the pixel H0 synthetic baseline
(m0) under the same band set, as run_low4_sens.py ('pix' jobs).  S = mean G - mean G_syn.
    python scripts/run_sawtooth.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
import run_low4_sens as L  # noqa: E402
from envd.ckpt import cmap  # noqa: E402
OBS, TPF = DATA + "/obs.npz", DATA + "/tprior3.npz"


def init(drop):
    L.init(OBS, TPF, {})
    if drop:
        y = dict(L.D); Y = np.array(y["y"], dtype=object)
        for i in range(len(Y)):
            w = np.asarray(y["wl"][i]); v = np.asarray(Y[i], float).copy(); v[(w >= 1.815) & (w <= 1.855)] = np.nan; Y[i] = v
        y["y"] = Y; L.D = y


def work(job):
    drop, i = job; return dict(drop=drop, **L.work(("pix", "base", "11e001ci", i)))


if __name__ == "__main__":
    px = pd.read_csv(ROOT / "outputs/e12/pixels.csv"); d = px[px["product"] == "11e001ci"].sample(40, random_state=2)
    rows = []
    for drop in (0, 1):
        with ProcessPoolExecutor(4, initializer=init, initargs=(drop,)) as ex:
            rows += cmap(ex, work, [(drop, int(i)) for i in d["i"]], ROOT / f"outputs/rev_sawtooth/ckpt{drop}")
    R = pd.DataFrame(rows); R.to_csv(ROOT / "outputs/rev_sawtooth/cells.csv", index=False, float_format="%.5g")
    W = R.pivot_table(index="i", columns="drop", values=["G", "G_syn"]); rng = np.random.default_rng(0)
    for dr in (0, 1):
        S = W["G"][dr].mean() - W["G_syn"][dr].mean(); print(dr, "Gbar", round(W["G"][dr].mean(), 3), "m0", round(W["G_syn"][dr].mean(), 3), "S", round(S, 3))
    dG = (W["G"][1] - W["G"][0]).values; dS = dG - (W["G_syn"][1] - W["G_syn"][0]).values
    b = [rng.choice(dS, dS.size).mean() for _ in range(4000)]; print("paired dS", dS.mean().round(3), np.percentile(b, [2.5, 97.5]).round(3))
