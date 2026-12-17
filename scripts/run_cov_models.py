"""Error-covariance models and the Fisher decomposition (12/11 evening, error-covariance study step 2; two
representative observations, the 20 pixels and the mismatch basis of run_fisher_prior.py).
  M0  independent Student-t:        I = (nu+1)/(nu+3) J^T diag(sigma^-2) J
  M1  multivariate t, diagonal:     I = (nu+n)/(nu+n+2) J^T Omega^-1 J,  Omega = diag(sigma^2)
  M2  multivariate t, old full:     Omega = diag(sigma) R_2 diag(sigma),  R_2 = shrunk second-difference correlation (run_fisher.noise_cov)
  M3  multivariate t, components:   Omega(alpha) = alpha^2 D_s R_N D_s + diag(sigma^2 - s_scat^2)  (calibration + floor terms kept diagonal)
s_scat: second-difference noise scale of eq. sigma on the variogram grid (outputs/variogram); R_N: correlation of the
nugget N of the matrix variogram (run_variogram.fit; 15e015ti pooled exponential lags 1-8; 11e001ci three fits spanning the
unidentified range: exponential lags 1-4 / exponential 1-8 / Gaussian 2-8).  alpha in {0.6, 1, 1.5, 2.5, 4, 5.7}.
Reported per pixel: remaining information (likelihood only and with the MAP prior precision), sulfate / chloride shares,
top-3 eigen-subspace of I_eff^(pi) against M0 (smallest principal cosine), Q^(pi) of the injection pair.
    python scripts/run_cov_models.py --out outputs/cov_models"""
import argparse, sys
from pathlib import Path
import os
import numpy as np, pandas as pd
SFX = os.environ.get("ENVD_SFX", "")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from envd.model import Problem  # noqa: E402
from run_fisher import jac, noise_cov, NU, SALTS  # noqa: E402
from run_fisher_all import LABS, SUL, CHL, proj_resid  # noqa: E402
from run_fisher_prior import prec, kde_prec  # noqa: E402
import run_variogram as RV  # noqa: E402
ALPHAS = (0.6, 1.0, 1.5, 2.5, 4.0, 5.7)


def corr(M):
    d = np.sqrt(np.clip(np.diag(M), 1e-30, None)); return M / np.outer(d, d)


def nugget_corr(p, variant):
    Z = np.load(ROOT / f"outputs/variogram/vario_{p}_pooled.npz"); G, w, H = Z["G"], Z["w"], np.array(Z["h"], float)
    sub, form = {"exp1-8": ([0, 1, 2, 3, 4, 5], "exp"), "exp1-4": ([0, 1, 2, 3], "exp"), "gau2-8": ([1, 2, 3, 4, 5], "gau")}[variant]
    L0 = RV.LGRID
    if form == "gau": RV.LGRID = tuple(l * l for l in (0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 20)); hh = tuple(H[sub] ** 2)
    else: hh = tuple(H[sub])
    _, _, N, _ = RV.fit(G[sub], w[sub], hh); RV.LGRID = L0
    return Z["wl"], Z["s_scat"], corr(N)


def metrics(Jb, Js, B, pr, V0=None, pair=None, nb=None):
    A = np.column_stack([Jb, B]); raw = Js.T @ Js; out = {}
    for lab, P in (("lik", None), ("prior", pr)):
        Aa = A if P is None else np.vstack([A, np.diag(np.sqrt(np.r_[P, np.zeros(B.shape[1])]))])
        Ja = Js if P is None else np.vstack([Js, np.zeros((A.shape[1], Js.shape[1]))])
        R = proj_resid(Aa, Ja); Ie = R.T @ R
        out[f"remain_{lab}"] = np.trace(Ie) / np.trace(raw); out[f"sul_{lab}"] = np.trace(Ie[np.ix_(SUL, SUL)]) / np.trace(raw[np.ix_(SUL, SUL)])
        out[f"chl_{lab}"] = np.trace(Ie[np.ix_(CHL, CHL)]) / np.trace(raw[np.ix_(CHL, CHL)])
        if lab == "prior":
            w, V = np.linalg.eigh(Ie); V3 = V[:, np.argsort(w)[::-1][:3]]; out["top3"] = float(np.sort(w)[::-1][:3].sum() / w.sum()); out["V3"] = V3
            if V0 is not None: out["cos3_vs_M0"] = float(np.linalg.svd(V0.T @ V3, compute_uv=False).min())
            for f in (0.1, 0.3):
                fp = np.zeros(6); fp[pair] = f / 2; out[f"Qpi_{f}"] = float(0.5 * fp @ Ie @ fp) / nb
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--npix", type=int, default=20)
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    px = pd.read_csv(ROOT / f"outputs/e12{SFX}/pixels.csv"); D = dict(np.load(DATA + "/obs.npz", allow_pickle=True))
    TP = np.load(DATA + "/tprior3.npz", allow_pickle=True)["Tsamp"]; rows, omg = [], []
    for p, variants in (("15e015ti", ("exp1-8",)), ("11e001ci", ("exp1-4", "exp1-8", "gau2-8"))):
        d = px[px["product"] == p]; ix = np.flatnonzero(np.asarray(D["product"]) == p)
        key = {(int(l), int(s)): i for l, s, i in zip(D["line"][ix], D["sample"][ix], ix)}
        d = d.sample(a.npix, random_state=11); ids = [key[(int(r.line), int(r.sample))] for r in d.itertuples()]
        lens = pd.Series([len(D["wl"][i]) for i in ids]); ref = ids[int(np.flatnonzero(lens.values == lens.mode().iloc[0])[0])]
        wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]; nb = wl.size
        sg = np.median(np.vstack([np.interp(wl, np.asarray(D["wl"][i], float), np.asarray(D["sigma"][i], float)) for i in ids]), 0)
        P = Problem(h="H1", y=np.zeros(nb), wl=wl, sigma=sg, inc=float(d["inc"].median()), emi=float(d["emi"].median()), ls=False, Tlo=80.0, Thi=140.0)
        Z = np.load(ROOT / "outputs/mismatch" / f"rho_{p}.npz"); rho = [Z[n] for n in LABS]
        S2, _ = noise_cov(D, ix, wl, sg); R2 = corr(S2)
        cmv = (NU + nb) / (NU + nb + 2); c0 = (NU + 1) / (NU + 3)
        models = {"M0": ("ind", np.diag(sg ** 2)), "M1": ("mvt", np.diag(sg ** 2)), "M2": ("mvt", np.outer(sg, sg) * R2)}
        for v in variants:
            wv, ss, RN = nugget_corr(p, v)
            idx = np.array([int(np.argmin(abs(wv - x))) for x in wl]); ss = ss[idx]; RNi = RN[np.ix_(idx, idx)].copy()  # nearest variogram band
            RNi = 0.5 * (RNi + RNi.T); np.fill_diagonal(RNi, 1.0); rest = np.clip(sg ** 2 - ss ** 2, 0.005 ** 2, None)
            for al in ALPHAS:
                models[f"M3_{v}_a{al}"] = ("mvt", al ** 2 * np.outer(ss, ss) * RNi + np.diag(rest))
        for nm, (kind, Om) in models.items():
            C = corr(Om); ev = np.linalg.eigvalsh(C)
            omg.append(dict(product=p, model=nm, adjcorr=float(np.median(np.diag(C, 1))), corr_eig_min=float(ev.min()), corr_eig_max=float(ev.max()),
                            diag_ratio_med=float(np.median(np.diag(Om) / sg ** 2)), noise_share_med=float(np.median((ss ** 2) / sg ** 2))))
        rng = np.random.default_rng(20261211); pairs = [sorted(rng.choice(len(SALTS), 2, replace=False).tolist()) for _ in ids]
        for k, r in enumerate(d.itertuples()):
            st = dict(w_ice=r.H0_w_ice / (r.H0_w_ice + r.H0_w_sao), T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c, s=r.H0_s)
            pr = prec(st, 1 / r.Tprior_sd ** 2); J0 = jac(P, st, rho); V0 = None
            for nm, (kind, Om) in models.items():
                if kind == "ind": Wf = lambda M: np.sqrt(c0) * M / sg[:, None]  # noqa: E731
                else:
                    Lc = np.linalg.cholesky(Om); Wf = lambda M, Lc=Lc: np.sqrt(cmv) * np.linalg.solve(Lc, M)  # noqa: E731
                Jb, Js, B = (Wf(M) for M in J0)
                m = metrics(Jb, Js, B, pr, V0, pairs[k], nb)
                if nm == "M0": V0 = m["V3"]
                m.pop("V3"); rows.append(dict(product=p, k=k, model=nm, **m))
        print(p, "done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(out / "pixels.csv", index=False, float_format="%.5g"); O = pd.DataFrame(omg); O.to_csv(out / "omega.csv", index=False, float_format="%.4g")
    print(O.round(3).to_string(index=False))
    print((R.groupby(["product", "model"])[["remain_lik", "remain_prior", "sul_prior", "chl_prior", "top3", "cos3_vs_M0"]].median() * [100, 100, 100, 100, 100, 1]).round(3).to_string())
