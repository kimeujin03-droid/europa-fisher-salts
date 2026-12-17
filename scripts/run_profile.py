"""Profile likelihood vs the Fisher quadratic at finite salt fractions (12/17, ENVD_SFX=_cu; the single added analysis).
Representative observations (15e015ti, 11e001ci), condition C_p and the 20 paper pixels; salts epsomite and MgCl2.6H2O.
Noise-free synthetic data at the pixel's H0 MAP state (f = 0).  For fixed f of one salt (w = (1-f) w_bg + f e_k), the
nuisance (w_ice, T, ln D_ice, ln D_nic, c, ln s, a0, a1 and the three mismatch coefficients beta,
mu = F(theta, f) (1 + sum_l beta_l (rho_l - 1))) is re-optimised by bounded weighted least squares with the Student-t
expected-information weights (nu+1)/(nu+3) / sigma^2, i.e. the same nuisance treatment as I_eff:
    Lambda(f) = min_eta 1/2 || W (mu(f, eta) - mu0) ||^2  (+ 1/2 prior penalty of run_fisher_prior.prec for 'prior')
Fisher quadratic: 1/2 f^2 I_eff[k,k] (I_eff^(0) for 'lik', I_eff^(pi) for 'prior').  Lambda(f) is the expected (noise-free)
log-likelihood-ratio profile; its value 1/2 (or 2) marks the 1-sigma (2-sigma) range of f for one pixel.
    python scripts/run_profile.py  ->  outputs/profile{SFX}/profile.csv"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
SFX = os.environ.get("ENVD_SFX", "")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from envd.model import PARTS, Problem  # noqa: E402
from run_fisher import jac, mu, NU, SALTS  # noqa: E402
from run_fisher_all import LABS, proj_resid  # noqa: E402
from run_fisher_prior import prec  # noqa: E402
FS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)
SEL = {"epsomite": 1, "magnesium_chloride_hexahydrate": 4}


def one(args):
    p, cp, k, st, rho = args
    P = Problem(h="H1", y=np.zeros(cp["wl"].size), wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
    W = np.sqrt((NU + 1) / (NU + 3)) / cp["sigma"]; R = np.array(rho) - 1.0
    w0 = np.zeros(len(PARTS["H1"])); w0[0], w0[1] = st["w_ice"], 1 - st["w_ice"]
    m0 = mu(P, w0, st["T"], st["Dice"], st["Dnic"], st["c"], st["s"])
    pr = prec(st, st["Tprec"]); x0 = np.r_[st["w_ice"], st["T"], np.log(st["Dice"]), np.log(st["Dnic"]), st["c"], np.log(st["s"]), 0, 0, 0, 0, 0]
    lo = np.r_[0, 80, np.log(1), np.log(1), 0, -3, -1, -1, -np.inf, -np.inf, -np.inf]; hi = np.r_[1, 140, np.log(1e4), np.log(1e4), 1, 3, 1, 1, np.inf, np.inf, np.inf]
    Jb, Js, B = jac(P, st, rho); Wd = W[:, None]; A = np.column_stack([Wd * Jb, Wd * B]); nb = A.shape[1]; Jsw = Wd * Js
    out = []
    for lab in ("lik", "prior"):
        sq = np.sqrt(np.r_[pr, 0, 0, 0]) if lab == "prior" else np.zeros(11)
        Aa = np.vstack([A, np.diag(sq)]); Ja = np.vstack([Jsw, np.zeros((nb, Jsw.shape[1]))])
        Rr = proj_resid(Aa, Ja); Ie = Rr.T @ Rr
        for salt, j in SEL.items():
            x = x0.copy()
            for f in FS:
                def res(z):
                    w = w0.copy(); w[0], w[1] = z[0], 1 - z[0]; w = (1 - f) * w; w[2 + j] += f
                    m = mu(P, w, z[1], np.exp(z[2]), np.exp(z[3]), z[4], np.exp(z[5]), z[6], z[7]) * (1 + R.T @ z[8:11] if R.ndim == 2 else 1)
                    return np.r_[W * (m - m0), sq * (z - x0)]
                best = None
                for s0 in (x, x0):
                    r = least_squares(res, np.clip(s0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), x_scale="jac", xtol=1e-10, ftol=1e-12, max_nfev=400)
                    if best is None or r.cost < best.cost: best = r
                x = best.x
                out.append(dict(product=p, k=k, info=lab, salt=salt, f=f, prof=best.cost, quad=0.5 * f**2 * Ie[j, j], quad_raw=0.5 * f**2 * (Jsw[:, j] @ Jsw[:, j]),
                                dT=x[1] - x0[1], dlnDice=x[2] - x0[2], dlnDnic=x[3] - x0[3], dc=x[4] - x0[4], dwice=x[0] - x0[0]))
    return out


if __name__ == "__main__":
    px = pd.read_csv(ROOT / f"outputs/e12{SFX}/pixels.csv"); D = dict(np.load(DATA + "/obs.npz", allow_pickle=True)); jobs = []
    for p in ("15e015ti", "11e001ci"):
        d = px[px["product"] == p]; prod = np.asarray(D["product"]); ix = np.flatnonzero(prod == p)
        key = {(int(l), int(s)): i for l, s, i in zip(np.asarray(D["line"])[ix], np.asarray(D["sample"])[ix], ix)}
        d = d.sample(20, random_state=11); ids = [key[(int(r.line), int(r.sample))] for r in d.itertuples()]
        lens = pd.Series([len(D["wl"][i]) for i in ids]); ref = ids[int(np.flatnonzero(lens.values == lens.mode().iloc[0])[0])]
        wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
        sg = np.median(np.vstack([np.interp(wl, np.asarray(D["wl"][i], float), np.asarray(D["sigma"][i], float)) for i in ids]), 0)
        cp = dict(wl=wl, sigma=sg, inc=float(d["inc"].median()), emi=float(d["emi"].median()))
        rho = [np.load(ROOT / "outputs/mismatch" / f"rho_{p}.npz")[n] for n in LABS]
        for k, r in enumerate(d.itertuples()):
            st = dict(w_ice=r.H0_w_ice / (r.H0_w_ice + r.H0_w_sao), T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c, s=r.H0_s, Tprec=1 / r.Tprior_sd**2)
            jobs.append((p, cp, k, st, rho))
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, jobs): rows += r
    out = ROOT / f"outputs/profile{SFX}"; out.mkdir(exist_ok=True); R = pd.DataFrame(rows); R.to_csv(out / "profile.csv", index=False, float_format="%.6g")
    R["ratio"] = R.prof / R.quad
    print(R[R.f > 0].groupby(["product", "info", "salt", "f"])[["prof", "quad", "ratio"]].median().round(3).to_string())
