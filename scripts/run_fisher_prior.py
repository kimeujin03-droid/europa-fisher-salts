"""Fisher decomposition with the MAP prior precision added to the nuisance block (12/11, review round 3):
    I_eff = I_ff - I_fe (I_ee + Pi_e)^-1 I_ef,   e = [w_ice, T, ln D_ice, ln D_nic, c, ln s, a0, a1, mismatch (q = 3)]
Pi_e (natural coordinates of run_fisher.jac): w_ice 0 (Dirichlet(1,1)); T = -d2/dT2 log prior at the state
(rep. observations: kernel density of the pixel's own thermal-model samples, bandwidth 2 K, curvature clipped at 0;
also a Gaussian with the pixel's prior SD; other observations: Gaussian with the pixel's prior SD, outputs/e12*/pixels.csv);
ln D: 1, 1; c ~ Beta(4,2): 3/c^2 + 1/(1-c)^2; ln s: 1/0.25^2; a0, a1: 1/0.02^2; mismatch coefficients 0.
Implemented by appending sqrt(Pi) rows to the whitened nuisance matrix.  Salt fractions keep a flat local prior
(Beta(1,4) on f is the quantity under test).  Same pixels, conditions and mismatch directions as run_fisher_all.py.
Representative observations: local KL at f = 0.1, 0.3 with the salt pair of run_mismatch (Q-T check).
    python scripts/run_fisher_prior.py --out outputs/fisher_prior"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np, pandas as pd, scipy.io as sio
SFX = os.environ.get("ENVD_SFX", "")  # "_cu": states refit with c ~ U(0,1) (refit_h0_cunif.py)
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from envd.model import Problem  # noqa: E402
from run_fisher import jac, NU, SALTS  # noqa: E402
from run_labsalt import to_c0  # noqa: E402
from run_fisher_all import HL, LABS, GROUPS, SUL, CHL, proj_resid  # noqa: E402
TBW = 2.0


def kde_prec(T, Ts):
    h = 0.05; f = lambda t: np.log(np.mean(np.exp(-0.5 * ((t - Ts) / TBW) ** 2)) + 1e-300)
    return max(0.0, -(f(T + h) - 2 * f(T) + f(T - h)) / h**2)


def prec(st, Tp):
    c = np.clip(st["c"], 0.02, 0.98)
    pc = 0.0 if SFX == "_cu" else 3 / c**2 + 1 / (1 - c) ** 2  # c ~ U(0,1): no curvature inside (0,1)
    return np.array([0.0, Tp, 1.0, 1.0, pc, 1 / 0.25**2, 1 / 0.02**2, 1 / 0.02**2])


def one_obs(args):
    p, cp, states, rho, pairs = args
    P = Problem(h="H1", y=np.zeros(cp["wl"].size), wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
    if rho is None:
        m = sio.loadmat(HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw; rho = []
        for n in LABS:
            spec = to_c0(hw, m[n].ravel().astype(float), cp["wl"])
            P0 = Problem(h="H0", y=spec, wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
            x0, _ = P0.fit(rng=np.random.default_rng(len(n)), nrand=3); rho.append(spec / P0.predict(x0)[0])
    Wd = (np.sqrt((NU + 1) / (NU + 3)) / cp["sigma"])[:, None]; out = []
    for k, st in enumerate(states):
        Jb, Js, B = (Wd * M for M in jac(P, st, rho)); A = np.column_stack([Jb, B]); raw = Js.T @ Js; nb = A.shape[1]
        for tag, Tp in st["Tprec"].items():
            pr = np.r_[prec(st, Tp), np.zeros(B.shape[1])]
            for lab, use_prior in (("lik", False), ("lik+prior", True)):
                if not use_prior and tag != "gauss": continue
                Aa = np.vstack([A, np.diag(np.sqrt(pr))]) if use_prior else A
                Ja = np.vstack([Js, np.zeros((nb, Js.shape[1]))]) if use_prior else Js
                R = proj_resid(Aa, Ja); Ie = R.T @ R; ev = np.sort(np.linalg.eigvalsh(Ie))[::-1]; fv = np.full(6, 0.1 / 6)
                rec = dict(product=p, k=k, tprior=tag, info=lab, n_bands=cp["wl"].size, T=st["T"], Tprec=Tp,
                           remain=np.trace(Ie) / np.trace(raw), sul=np.trace(Ie[np.ix_(SUL, SUL)]) / np.trace(raw[np.ix_(SUL, SUL)]),
                           chl=np.trace(Ie[np.ix_(CHL, CHL)]) / np.trace(raw[np.ix_(CHL, CHL)]), top3=float(ev[:3].sum() / ev.sum()),
                           ev3_ev4=float(ev[2] / ev[3]), KL01=float(0.5 * fv @ Ie @ fv), KL01_raw=float(0.5 * fv @ raw @ fv))
                for g, cols in GROUPS.items():  # knockouts: the group's columns and prior rows removed
                    keep = [c for c in range(nb) if c not in cols]
                    Ag = Aa[:, keep]; Rg = proj_resid(Ag, Ja); Ig = Rg.T @ Rg; rec[f"remain_wo_{g}"] = np.trace(Ig) / np.trace(raw)
                if pairs is not None:
                    for f in (0.1, 0.3):
                        fp = np.zeros(6); fp[pairs[k]] = f / 2; rec[f"KLpair_{f}"] = float(0.5 * fp @ Ie @ fp)
                out.append(rec)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--npix", type=int, default=20); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    px = pd.concat([pd.read_csv(ROOT / f"outputs/{e}/pixels.csv") for e in (x + SFX for x in ("e12", "e12_rest7", "e12_ext"))])
    DS = [dict(np.load(f, allow_pickle=True)) for f in (DATA + "/obs.npz", DATA + "/obs_rest.npz")]
    TP = np.load(DATA + "/tprior3.npz", allow_pickle=True)["Tsamp"]; jobs = []
    for p, d in px.groupby("product"):
        D = next(x for x in DS if p in set(x["product"])); prod = np.asarray(D["product"]); ix = np.flatnonzero(prod == p)
        key = {(int(l), int(s)): i for l, s, i in zip(np.asarray(D["line"])[ix], np.asarray(D["sample"])[ix], ix)}
        rep = p in ("15e015ti", "11e001ci"); d = d.sample(min(a.npix, len(d)), random_state=11)
        ids = [key[(int(r.line), int(r.sample))] for r in d.itertuples()]
        lens = pd.Series([len(D["wl"][i]) for i in ids]); L = lens.mode().iloc[0]; ref = ids[int(np.flatnonzero(lens.values == L)[0])]
        wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
        sg = np.median(np.vstack([np.interp(wl, np.asarray(D["wl"][i], float), np.asarray(D["sigma"][i], float)) for i in ids]), 0)
        cp = dict(wl=wl, sigma=sg, inc=float(d["inc"].median()), emi=float(d["emi"].median()))
        states = []
        for r in d.itertuples():
            tp = {"gauss": 1 / r.Tprior_sd**2}
            if rep: tp["kde"] = kde_prec(r.H0_T, TP[int(r.i)][np.isfinite(TP[int(r.i)])])
            states.append(dict(w_ice=r.H0_w_ice / (r.H0_w_ice + r.H0_w_sao), T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c, s=r.H0_s, Tprec=tp))
        rp = ROOT / "outputs/mismatch" / f"rho_{p}.npz"; rho = None; pairs = None
        if rp.exists():
            Z = np.load(rp); rho = [Z[n] for n in LABS]
        if rep:
            rng = np.random.default_rng(20261211); pairs = [sorted(rng.choice(len(SALTS), 2, replace=False).tolist()) for _ in states]
        jobs.append((p, cp, states, rho, pairs))
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one_obs, jobs):
            rows += r; print(r[0]["product"], "done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(out / "obs_prior.csv", index=False, float_format="%.5g")
    print(R.groupby(["tprior", "info"])[["remain", "sul", "chl", "top3", "remain_wo_phys", "remain_wo_nuis"]].median().to_string())
