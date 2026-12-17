"""Absolute local precision of salt fractions from the remaining (efficient) Fisher information (12/17, ENVD_SFX=_cu).
Same pixels, conditions, mismatch directions and nuisance priors as run_fisher_prior.py (Gaussian temperature prior).
Per pixel, for I_eff^(0) (likelihood only) and I_eff^(pi) (with the state-estimation prior):
    sd_k    = 1 / sqrt(I_eff[k, k])          one salt k alone (other salts absent), nuisance profiled
    sd_chl  = 1 / sqrt(u' I_eff u)           total Mg-chloride hydrate amount, u = (0,0,0,0,1/2,1/2)
    sd_sul  = same for the four sulfates split equally
    sd_joint_k = sqrt((I_eff^-1)[k, k])      all six salts estimated together
Cramer-Rao lower bounds at f = 0 (one-sided derivative), in volume fraction.  Observation value: median over pixels;
pooled bound for N pixels sd / sqrt(N) assumes independent pixel errors (reference only).
    python scripts/run_fisher_crb.py   ->  outputs/fisher_crb{SFX}/pixels.csv, obs.csv"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio
SFX = os.environ.get("ENVD_SFX", "")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from envd.model import Problem  # noqa: E402
from run_fisher import jac, NU, SALTS  # noqa: E402
from run_labsalt import to_c0  # noqa: E402
from run_fisher_all import HL, LABS, proj_resid  # noqa: E402
from run_fisher_prior import prec  # noqa: E402


def one_obs(args):
    p, cp, states, rho = args
    P = Problem(h="H1", y=np.zeros(cp["wl"].size), wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
    if rho is None:
        m = sio.loadmat(HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw; rho = []
        for n in LABS:
            spec = to_c0(hw, m[n].ravel().astype(float), cp["wl"])
            P0 = Problem(h="H0", y=spec, wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
            x0, _ = P0.fit(rng=np.random.default_rng(len(n)), nrand=3); rho.append(spec / P0.predict(x0)[0])
    Wd = (np.sqrt((NU + 1) / (NU + 3)) / cp["sigma"])[:, None]; out = []
    uc = np.r_[0, 0, 0, 0, 0.5, 0.5]; us = np.r_[0.25, 0.25, 0.25, 0.25, 0, 0]
    for k, st in enumerate(states):
        Jb, Js, B = (Wd * M for M in jac(P, st, rho)); A = np.column_stack([Jb, B]); nb = A.shape[1]
        pr = np.r_[prec(st, st["Tprec"]), np.zeros(B.shape[1])]
        for lab, use in (("lik", False), ("prior", True)):
            Aa = np.vstack([A, np.diag(np.sqrt(pr))]) if use else A; Ja = np.vstack([Js, np.zeros((nb, Js.shape[1]))]) if use else Js
            R = proj_resid(Aa, Ja); Ie = R.T @ R; d = np.diag(Ie)
            rec = dict(product=p, k=k, info=lab, sd_chl=1 / np.sqrt(uc @ Ie @ uc), sd_sul=1 / np.sqrt(us @ Ie @ us))
            Ci = np.linalg.pinv(Ie, rcond=1e-12)
            for j, s in enumerate(SALTS):
                rec[f"sd_{s}"] = 1 / np.sqrt(d[j]); rec[f"sdj_{s}"] = np.sqrt(max(Ci[j, j], 0))
            out.append(rec)
    return out


if __name__ == "__main__":
    px = pd.concat([pd.read_csv(ROOT / f"outputs/{e}/pixels.csv") for e in (x + SFX for x in ("e12", "e12_rest7", "e12_ext"))])
    DS = [dict(np.load(f, allow_pickle=True)) for f in (DATA + "/obs.npz", DATA + "/obs_rest.npz")]; jobs = []
    npx = {}
    for p, d in px.groupby("product"):
        D = next(x for x in DS if p in set(x["product"])); prod = np.asarray(D["product"]); ix = np.flatnonzero(prod == p)
        key = {(int(l), int(s)): i for l, s, i in zip(np.asarray(D["line"])[ix], np.asarray(D["sample"])[ix], ix)}
        d = d.sample(min(20, len(d)), random_state=11); ids = [key[(int(r.line), int(r.sample))] for r in d.itertuples()]
        lens = pd.Series([len(D["wl"][i]) for i in ids]); L = lens.mode().iloc[0]; ref = ids[int(np.flatnonzero(lens.values == L)[0])]
        wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
        sg = np.median(np.vstack([np.interp(wl, np.asarray(D["wl"][i], float), np.asarray(D["sigma"][i], float)) for i in ids]), 0)
        cp = dict(wl=wl, sigma=sg, inc=float(d["inc"].median()), emi=float(d["emi"].median()))
        states = [dict(w_ice=r.H0_w_ice / (r.H0_w_ice + r.H0_w_sao), T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c, s=r.H0_s, Tprec=1 / r.Tprior_sd**2) for r in d.itertuples()]
        rp = ROOT / "outputs/mismatch" / f"rho_{p}.npz"; rho = [np.load(rp)[n] for n in LABS] if rp.exists() else None
        jobs.append((p, cp, states, rho))
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one_obs, jobs): rows += r
    R = pd.DataFrame(rows); out = ROOT / f"outputs/fisher_crb{SFX}"; out.mkdir(exist_ok=True); R.to_csv(out / "pixels.csv", index=False, float_format="%.5g")
    cols = [c for c in R.columns if c.startswith("sd")]
    M = R.groupby(["product", "info"])[cols].median().reset_index(); M.to_csv(out / "obs.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print((M.groupby("info")[cols].median() * 100).round(2).T.to_string())
    print((M.groupby("info")[cols].agg(["min", "max"]) * 100).round(2).T.to_string())
