"""Laboratory salt positive control at the common instrument condition C0 (12/10).
Cryogenic epsomite reflectance spectra measured outside this forward model:
  De Angelis et al. (2017, Icarus) Fig. 2, 93 K, grain sizes 20-50, 75-100, 125-150 um (digitized)
  Berdis et al. (2025, PSJ) Fig. 4, 115-117 K, 63-250 um (digitized)
and areal mixtures of the De Angelis 75-100 um spectrum with the Hayes & Li (2025) 77 K pure-ice spectrum
(epsomite 10, 30, 50 % by area).  Each spectrum: NIMS line spread (FWHM 0.025 um) -> C0 bands + C0 correlated noise,
scored with the same held-out-band procedure; S = mean G - m0(C0).
    python scripts/run_labsalt.py --out outputs/rev_labsalt"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import CRYO  # noqa: E402
from envd.ckpt import cmap  # noqa: E402
import run_e3  # noqa: E402
LIB = CRYO


def to_c0(lw, r, wl):
    fine = np.arange(1.15, 2.55, 0.001); rf = np.interp(fine, lw, r)  # held constant beyond the measured range
    s = 0.025 / 2.3548; W = np.exp(-0.5 * ((wl[:, None] - fine[None, :]) / s) ** 2); W /= W.sum(1, keepdims=True)
    return W @ rf


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=16); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    c0 = dict(np.load(ROOT / "outputs/e3_common/c0.npz")); c0 = {k: (float(v) if v.ndim == 0 else v) for k, v in c0.items()}; wl = c0["wl"]
    m = sio.loadmat(run_e3.HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw
    ice = to_c0(hw, m["H2O_endmember"].ravel().astype(float), wl)
    da = pd.read_csv(LIB / "DeAngelis2017_Fig2_digitized_93K.csv"); be = pd.read_csv(LIB / "Berdis2025_Fig4_digitized_115-117K.csv")
    spec = {f"epsDA_{c.split('_', 1)[1]}": to_c0(da.wavelength_um.values, da[c].values, wl) for c in da.columns[1:]}
    spec["epsBerdis_63_250um"] = to_c0(be.wavelength_um.values, be.iloc[:, 1].values, wl)
    for f in (0.1, 0.3, 0.5): spec[f"ice+epsDA75_{int(f * 100)}"] = (1 - f) * ice + f * spec["epsDA_75_100um"]
    spec["ice+epsBerdis_30"] = 0.7 * ice + 0.3 * spec["epsBerdis_63_250um"]
    spec["H2O_endmember"] = ice
    jobs = [("lab", n, tuple(np.round(s, 7)), r) for n, s in spec.items() for r in range(a.reps)]
    with ProcessPoolExecutor(a.workers, initializer=run_e3.init, initargs=(c0,)) as ex:
        rows = cmap(ex, lambda j: None, [], out / "ckpt") if False else cmap(ex, run_e3.work, [(k, n, np.array(s), r) for k, n, s, r in jobs], out / "ckpt")
    df = pd.DataFrame(rows); df.to_csv(out / "cells.csv", index=False, float_format="%.5g")
    sm = pd.read_csv(ROOT / "outputs/e3_common/summary.csv", index_col=0)["mean"]; m00, tau0 = sm["m0_C0"], sm["tau95_C0"]
    lab = df.groupby("X").agg(G=("G", "mean"), S=("G", lambda v: v.mean() - m00), S_se=("G", lambda v: v.std() / np.sqrt(v.size)),
                              pass_tau=("G", lambda v: float(np.mean(v > tau0))), f_hat=("f_hat", "median"), z0=("z0", "median"), z1=("z1", "median"))
    lab.to_csv(out / "lab.csv", float_format="%.4f"); print(lab.round(4))
    pd.DataFrame({k: v for k, v in spec.items()} | {"wl": wl}).to_csv(out / "spectra_c0.csv", index=False, float_format="%.5f")
