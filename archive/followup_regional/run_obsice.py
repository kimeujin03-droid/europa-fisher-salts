"""Laboratory controls at the instrument condition of each observation (12/10 round 2; 12/11 generalised to any observation).
C_p: the observation's bands (>= 1.3 um), median sigma_pb of its E2 pixels, median incidence/emission, pooled temperature
prior samples of its pixels.  m0(C_p): H0 synthetic spectra from 20 of its pixels' H0 MAP states.  Laboratory spectra:
Hayes & Li pure ice and ice + epsomite areal mixtures, scored as in run_labsalt.py.  Full-rule verdict for each lab
spectrum uses the observation's own z* (outputs/verdict/verdicts.csv).
    python scripts/run_obsice.py --out outputs/rev_obsice
    python scripts/run_obsice.py --out outputs/rev_obsice_low4 --obs DATA/obs_low4.npz --tprior DATA/tprior_low4.npz --px DATA/px_low4.csv \
        --products e6e002ci,c3e004ci,14e005ci,g2e002ci"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from envd.ckpt import cmap  # noqa: E402
import run_e3  # noqa: E402
from run_labsalt import to_c0, LIB  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=16); ap.add_argument("--nbase", type=int, default=20)
    ap.add_argument("--obs", default=DATA + "/obs.npz"); ap.add_argument("--tprior", default=DATA + "/tprior3.npz"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--px", default=str(ROOT / "outputs/e12/pixels.csv")); ap.add_argument("--products", default="15e015ti,11e001ci")
    ap.add_argument("--labset", default="hl", choices=["hl", "berdis"])  # berdis: Berdis et al. (2025) Fig. 3 ices and Fig. 6 measured 50/50 vol ice-epsomite mixtures (digitized)
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    D = np.load(a.obs, allow_pickle=True); TP = np.load(a.tprior, allow_pickle=True)["Tsamp"]; px = pd.read_csv(a.px)
    V = pd.read_csv(ROOT / "outputs/verdict/verdicts.csv").set_index("product")
    m = sio.loadmat(run_e3.HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw
    da = pd.read_csv(LIB / "DeAngelis2017_Fig2_digitized_93K.csv"); be = pd.read_csv(LIB / "Berdis2025_Fig4_digitized_115-117K.csv")
    allrows = []
    for p in a.products.split(","):
        d = px[px["product"] == p]; lens = pd.Series([len(D["wl"][i]) for i in d["i"]]); ref = int(d["i"].values[int(np.flatnonzero(lens.values == lens.mode().iloc[0])[0])]); wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
        sg = np.median(np.vstack([np.interp(wl, D["wl"][i], D["sigma"][i]) for i in d["i"]]), 0)
        pool = np.random.default_rng(3).choice((lambda t: t[np.isfinite(t)])(TP[d["i"].values].ravel()), 300, replace=False)
        cp = dict(wl=wl, sigma=sg, inc=float(d["inc"].median()), emi=float(d["emi"].median()), Tsamp=pool)
        ice = to_c0(hw, m["H2O_endmember"].ravel().astype(float), wl); epsDA = to_c0(da.wavelength_um.values, da["reflectance_75_100um"].values, wl)
        epsB = to_c0(be.wavelength_um.values, be.iloc[:, 1].values, wl)
        spec = {"H2O_endmember": ice, "ice+epsDA75_10": 0.9 * ice + 0.1 * epsDA, "ice+epsDA75_30": 0.7 * ice + 0.3 * epsDA,
                "ice+epsDA75_50": 0.5 * ice + 0.5 * epsDA, "ice+epsBerdis_30": 0.7 * ice + 0.3 * epsB}
        if a.labset == "berdis":
            bm = pd.read_csv(LIB / "Berdis2025_Fig3_Fig6_digitized.csv")
            spec = {"H2O_endmember": ice, **{c: to_c0(bm.wavelength_um.values, bm[c].values, wl) for c in bm.columns[1:]}}
        jobs = []
        for k, r in enumerate(d.sample(a.nbase, random_state=1).itertuples()):
            w = np.zeros(8); w[0], w[1] = r.H0_w_ice, r.H0_w_sao
            jobs.append(("base", k, "H0", w, dict(T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c), 0))
        jobs += [("lab", n, s, rep) for n, s in spec.items() for rep in range(a.reps)]
        with ProcessPoolExecutor(a.workers, initializer=run_e3.init, initargs=(cp,)) as ex:
            rows = cmap(ex, run_e3.work, jobs, out / f"ckpt_{p}")
        df = pd.DataFrame(rows); df["product"] = p; allrows.append(df)
    df = pd.concat(allrows); df.to_csv(out / "cells.csv", index=False, float_format="%.5g"); res = []
    for p, g in df.groupby("product"):
        base = g[g.kind == "base"].G.values; m0 = base.mean(); tau = np.quantile(base, 0.95); v = V.loc[p]
        for n, h in g[g.kind == "lab"].groupby("X"):
            Gs = h.G.values; rng = np.random.default_rng(0)
            bs = [rng.choice(Gs, Gs.size).mean() - rng.choice(base, base.size).mean() for _ in range(4000)]
            res.append(dict(product=p, X=n, m0=m0, S=Gs.mean() - m0, lo95=np.percentile(bs, 2.5), hi95=np.percentile(bs, 97.5), S_se=float(np.std(bs)),
                            z0=float(np.median(h.z0)), z1=float(np.median(h.z1)), z0_star=v.z0_star, z1_star=v.z1_star, f_hat=float(np.median(h.f_hat))))
    R = pd.DataFrame(res)
    ice = R[R.X == "H2O_endmember"].set_index("product")
    R["S_ice"] = R["product"].map(ice["S"]); R["S_minus_ice"] = R.S - R.S_ice
    R["fit1"] = R.z1 <= R.z1_star; R["fit0"] = R.z0 <= R.z0_star
    R.to_csv(out / "summary.csv", index=False, float_format="%.4f"); print(R.round(3).to_string(index=False))
