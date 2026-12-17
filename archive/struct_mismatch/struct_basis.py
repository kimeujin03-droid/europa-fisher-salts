"""Structural-mismatch basis from laboratory spectra made of H0 materials only (12/11 evening, structural-mismatch step 1-2).
Under each representative condition C_p (as run_mismatch.py), each H0-material lab spectrum l is fitted with H0;
e_l = rho_l - 1 = y_l / mu0(theta_hat_l) - 1 is its relative structural residual.
  Y = F(theta) (1 + B beta) + eps,  B = [e_1..e_L] / sqrt(L),  beta ~ N(0, I)   =>   Sigma_delta = E E^T / L (relative units)
Labs: Hayes & Li (pure ice, 10 and 25 wt% SAO; rho from outputs/mismatch) and Berdis et al. (2025) pure ice, four grain sizes.
Lab-unit cross check: share of lab B's residual energy inside span(lab A) and the ratio of energies.
Quick check (step 2): z_{H,Omega} with Omega = diag(sigma^2) + diag(mu) Sigma_delta diag(mu) on the stored held-out residuals
(outputs/zomega), mu = median observed spectrum of p on the C_p bands; z* recalibrated as in zomega_eval.py.
    python scripts/struct_basis.py"""
import sys, pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from envd.model import Problem  # noqa: E402
from envd.ckpt import cmap  # noqa: E402
from run_labsalt import to_c0, LIB  # noqa: E402
import run_mismatch as RM  # noqa: E402
OUT = ROOT / "outputs/struct"; OUT.mkdir(parents=True, exist_ok=True)
BICE = ["ice_fine_lt63", "ice_small_63_250", "ice_medium_250_500", "ice_large_gt500"]
MIX = ["epsFine_iceFine", "epsSmall_iceFine", "epsSmall_iceSmall", "epsMedium_iceFine", "epsMedium_iceMedium", "epsLarge_iceLarge"]
ICE = ["HL_ice"] + BICE


def labfit(job):
    _, name, spec = job
    P0 = Problem(h="H0", y=spec, **RM.kw()); x0, _ = P0.fit(rng=np.random.default_rng(len(name)), nrand=3)
    return dict(name=name, rho=(spec / P0.predict(x0)[0]).tolist())


def zval(r, blk, Om):
    tot, n = 0.0, 0
    for k in np.unique(blk[blk >= 0]):
        b = (blk == k) & np.isfinite(r); rb = r[b]; tot += rb @ np.linalg.solve(Om[np.ix_(b, b)], rb); n += b.sum()
    return np.sqrt(tot / n)


rng = np.random.default_rng(1)
def zstar(v, n=150): return float(np.quantile([np.median(rng.choice(v, n)) for _ in range(2000)], 0.95))


if __name__ == "__main__":
    D = dict(np.load(DATA + "/obs.npz", allow_pickle=True)); bm = pd.read_csv(LIB / "Berdis2025_Fig3_Fig6_digitized.csv")
    px = pd.read_csv(ROOT / "outputs/e12/pixels.csv"); cross, zrows, bas = [], [], {}
    for p in ("15e015ti", "11e001ci"):
        Z = pickle.load(open(ROOT / f"outputs/zomega/resid_{p}.pkl", "rb")); cp = Z["cp"]; wl, sg = cp["wl"], cp["sigma"]; RM.init(cp)
        with ProcessPoolExecutor(4, initializer=RM.init, initargs=(cp,)) as ex:
            lab = cmap(ex, labfit, [("labfit", n, to_c0(bm.wavelength_um.values, bm[n].values, wl)) for n in BICE], OUT / f"ckpt_lab_{p}")
        H = np.load(ROOT / f"outputs/mismatch/rho_{p}.npz")
        E = {"HL": np.column_stack([H[n] - 1 for n in RM.LABS]), "BE": np.column_stack([np.asarray(r["rho"]) - 1 for r in lab])}
        E["ALL"] = np.hstack([E["HL"], E["BE"]])
        bas[p] = dict(wl=wl, **{k: v for k, v in E.items()})
        for a, b in (("HL", "BE"), ("BE", "HL")):
            U, s, _ = np.linalg.svd(E[a], full_matrices=False); U = U[:, s > 1e-8 * s[0]]
            for j in range(E[b].shape[1]):
                e = E[b][:, j]; cross.append(dict(product=p, basis=a, target=b, j=j, share_in_span=float(np.sum((U.T @ e) ** 2) / np.sum(e ** 2)),
                                                  rms_target=float(np.sqrt(np.mean(e ** 2))), rms_basis=float(np.sqrt(np.mean(E[a] ** 2)))))
        sv = np.linalg.svd(E["ALL"], compute_uv=False); print(p, "ALL singular share", np.round(sv ** 2 / np.sum(sv ** 2), 3))
        ix = np.flatnonzero(np.asarray(D["product"]) == p); mu = np.median(np.vstack([np.interp(wl, D["wl"][i], D["y"][i]) for i in ix]), 0)
        Oms = {"M1": np.diag(sg ** 2)}
        for k in ("HL", "BE", "ALL"):
            Sd = E[k] @ E[k].T / E[k].shape[1]; Oms[f"S_{k}"] = np.diag(sg ** 2) + np.outer(mu, mu) * Sd
        for r in Z["rows"]:
            r0, r1, blk = (np.asarray(r[k], float) for k in ("r0", "r1", "blk"))
            for nm, Om in Oms.items():
                zrows.append(dict(product=p, model=nm, kind=r["kind"], X=r.get("X", ""), f=r.get("f", np.nan), tau=r.get("tau", np.nan),
                                  z0=zval(r0, blk.astype(int), Om), z1=zval(r1, blk.astype(int), Om)))
    np.savez(OUT / "basis.npz", **{f"{p}_{k}": v for p, d in bas.items() for k, v in d.items()})
    C = pd.DataFrame(cross); C.to_csv(OUT / "cross.csv", index=False, float_format="%.4g")
    print(C.groupby(["product", "basis", "target"])[["share_in_span", "rms_target", "rms_basis"]].agg(["min", "median", "max"]).round(3).to_string())
    R = pd.DataFrame(zrows); R.to_csv(OUT / "zquick_all.csv", index=False, float_format="%.4g"); out = []
    for (p, nm), g in R.groupby(["product", "model"]):
        c = g[g.kind == "cell"]; lb = g[g.kind == "lab"]; rec = dict(product=p, model=nm)
        for tau in (0, 1):
            rec[f"z0*_tau{tau}"] = zstar(c[(c.f == 0) & (c.tau == tau)].z0.values); rec[f"z1*_tau{tau}"] = zstar(c[(c.f > 0) & (c.tau == tau)].z1.values)
        for X, h in lb.groupby("X"): rec[f"z0|{X}"] = float(h.z0.median()); rec[f"z1|{X}"] = float(h.z1.median())
        out.append(rec)
    O = pd.DataFrame(out); O.to_csv(OUT / "zquick_summary.csv", index=False, float_format="%.4g")
    for _, r in O.iterrows():
        pm = sum(r[f"z1|{x}"] <= r["z1*_tau1"] for x in MIX); pi = sum(r[f"z0|{x}"] <= r["z0*_tau1"] for x in ICE)
        print(f"{r['product']} {r['model']:6s} z0* {r['z0*_tau0']:.2f}/{r['z0*_tau1']:.2f} z1* {r['z1*_tau0']:.2f}/{r['z1*_tau1']:.2f} | mix pass z1 {pm}/6 "
              f"({min(r[f'z1|{x}'] for x in MIX):.2f}-{max(r[f'z1|{x}'] for x in MIX):.2f}) | ice pass z0 {pi}/5 ({min(r[f'z0|{x}'] for x in ICE):.2f}-{max(r[f'z0|{x}'] for x in ICE):.2f})")
