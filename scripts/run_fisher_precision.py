"""Review round 4 (12/11 night).  Two Fisher-only analyses on the 18 observations (same pixels, conditions and mismatch
directions as run_fisher_prior.py; no new fits).
(A) Recovery as a function of the precision of independent constraints.  Prior precision is put on one group of nuisance
    parameters at a time, all others (including ln s, a0, a1) left without prior precision:
        T     sigma_T  = pixel thermal-prior SD / t
        D     sigma_lnD = 1 / t (both grain sizes)
        c     sigma_c  = SD_Beta(4,2)-equivalent at the state / t   (precision t^2 (3/c^2 + 1/(1-c)^2))
        Dc, DcT  jointly, same t
    t in {0.5, 1, 2, 3, 5, 10, 20} (t = 1 is the paper's prior width).  Output: remaining share (all, sulfates, chlorides).
(B) Chloride shape: the MgCl2-hydrate absorption coefficients shifted by -0.01 / +0.01 um or smoothed (Gaussian, sigma 0.02 um
    in ln kappa) before computing J; remaining share and leading-eigenvector chloride weight, likelihood only and with the
    paper's prior.
    With ENVD_SFX=_cu (states refit with c ~ U(0,1)), (A) uses absolute precisions instead of the paper's prior widths:
        sigma_T = thermal-prior SD / t, sigma_lnD = 1 / t, sigma_c = 0.2 / t; groups T, D, Dice, Dnic, c, Dc, Dicec, Dnicc, DcT.
    python scripts/run_fisher_precision.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np, pandas as pd
SFX = os.environ.get("ENVD_SFX", "")  # "_cu": states refit with c ~ U(0,1) (refit_h0_cunif.py)
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from envd import model as EM  # noqa: E402
from envd.model import Problem  # noqa: E402
from run_fisher import jac, NU  # noqa: E402
from run_fisher_all import LABS, SUL, CHL, proj_resid  # noqa: E402
from run_fisher_prior import prec  # noqa: E402
TS = (0.5, 1, 2, 3, 5, 10, 20)
CHLN = ("magnesium_chloride_hexahydrate", "magnesium_chloride_tetrahydrate")
FIX0 = {k: (v[0].copy(), v[1].copy()) for k, v in EM.FIX.items()}


def set_chl(mode):
    for k in CHLN:
        n, kk = FIX0[k]; g = EM.GRID; lk = np.log(np.maximum(kk, 1e-30))
        if mode == "shift-": lk = np.interp(g + 0.01, g, lk)        # band centres move 0.01 um shorter
        elif mode == "shift+": lk = np.interp(g - 0.01, g, lk)
        elif mode == "smooth":
            s = 0.02; W = np.exp(-0.5 * ((g[:, None] - g[None, :]) / s) ** 2); W /= W.sum(1, keepdims=True); lk = W @ lk
        EM.FIX[k] = (n, np.exp(lk))


def rem(Aa, Ja, raw):
    R = proj_resid(Aa, Ja); Ie = R.T @ R; ev, V = np.linalg.eigh(Ie); v1 = V[:, -1]
    return dict(remain=np.trace(Ie) / np.trace(raw), sul=np.trace(Ie[np.ix_(SUL, SUL)]) / np.trace(raw[np.ix_(SUL, SUL)]),
                chl=np.trace(Ie[np.ix_(CHL, CHL)]) / np.trace(raw[np.ix_(CHL, CHL)]), v1_chl=float(np.sum(v1[CHL] ** 2)))


def one_obs(args):
    p, cp, states, rho = args; out = []
    if rho is None:  # H0 fits of the Hayes & Li H0-material spectra under C_p, as run_fisher_all.py
        import scipy.io as sio
        from run_fisher_all import HL
        from run_labsalt import to_c0
        m = sio.loadmat(HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw; rho = []
        for n in LABS:
            spec = to_c0(hw, m[n].ravel().astype(float), cp["wl"])
            P0 = Problem(h="H0", y=spec, wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
            x0, _ = P0.fit(rng=np.random.default_rng(len(n)), nrand=3); rho.append(spec / P0.predict(x0)[0])
    Wd = (np.sqrt((NU + 1) / (NU + 3)) / cp["sigma"])[:, None]
    for mode in ("none", "shift-", "shift+", "smooth"):
        set_chl(mode)
        P = Problem(h="H1", y=np.zeros(cp["wl"].size), wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
        for k, st in enumerate(states):
            Jb, Js, B = (Wd * M for M in jac(P, st, rho)); A = np.column_stack([Jb, B]); raw = Js.T @ Js; nb = A.shape[1]
            Ja = np.vstack([Js, np.zeros((nb, Js.shape[1]))]); base = np.r_[prec(st, st["Tprec"]), np.zeros(B.shape[1])]
            scen = [("lik", 1, np.zeros(nb)), ("prior", 1, base)]
            if mode == "none":  # Laplace posterior SD of the H0 physical parameters vs prior SD (shrinkage), H0 block with the paper's prior
                C = np.linalg.pinv(Jb.T @ Jb + np.diag(base[:Jb.shape[1]])); sdp = np.sqrt(np.diag(C))
                for j, nm in ((1, "T"), (2, "lnDice"), (3, "lnDnic"), (4, "c")):
                    out.append(dict(product=p, k=k, mode="shrink", group=nm, t=1, n_bands=cp["wl"].size, post_sd=float(sdp[j]),
                                    prior_sd=float(1 / np.sqrt(base[j])) if base[j] > 0 else np.nan, value=float(st[{1: "T", 2: "Dice", 3: "Dnic", 4: "c"}[j]])))
            if mode == "none" and SFX == "_cu":
                # independent measurements of absolute precision: sigma_T = thermal-prior SD / t, sigma_lnD = 1 / t,
                # sigma_c = 0.2 / t  (t = 10: 10 % grain size, 0.02 in crystalline fraction)
                ref = np.zeros(nb); ref[1] = base[1]; ref[2] = ref[3] = 1.0; ref[4] = 1 / 0.2**2
                for t in TS:
                    for g, idx in (("T", [1]), ("D", [2, 3]), ("Dice", [2]), ("Dnic", [3]), ("c", [4]), ("Dc", [2, 3, 4]),
                                   ("Dicec", [2, 4]), ("Dnicc", [3, 4]), ("DcT", [1, 2, 3, 4])):
                        pr = np.zeros(nb); pr[idx] = ref[idx] * t**2; scen.append((g, t, pr))
            elif mode == "none":
                for t in TS:
                    for g, idx in (("T", [1]), ("D", [2, 3]), ("c", [4]), ("Dc", [2, 3, 4]), ("DcT", [1, 2, 3, 4])):
                        pr = np.zeros(nb); pr[idx] = base[idx] * t**2; scen.append((g, t, pr))
            for g, t, pr in scen:
                out.append(dict(product=p, k=k, mode=mode, group=g, t=t, n_bands=cp["wl"].size, **rem(np.vstack([A, np.diag(np.sqrt(pr))]), Ja, raw)))
    set_chl("none"); return out


if __name__ == "__main__":
    px = pd.concat([pd.read_csv(ROOT / f"outputs/{e}/pixels.csv") for e in (x + SFX for x in ("e12", "e12_rest7", "e12_ext"))])
    DS = [dict(np.load(f, allow_pickle=True)) for f in (DATA + "/obs.npz", DATA + "/obs_rest.npz")]; jobs = []
    for p, d in px.groupby("product"):
        D = next(x for x in DS if p in set(x["product"])); prod = np.asarray(D["product"]); ix = np.flatnonzero(prod == p)
        key = {(int(l), int(s)): i for l, s, i in zip(np.asarray(D["line"])[ix], np.asarray(D["sample"])[ix], ix)}
        d = d.sample(min(20, len(d)), random_state=11); ids = [key[(int(r.line), int(r.sample))] for r in d.itertuples()]
        lens = pd.Series([len(D["wl"][i]) for i in ids]); L = lens.mode().iloc[0]; ref = ids[int(np.flatnonzero(lens.values == L)[0])]
        wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
        sg = np.median(np.vstack([np.interp(wl, np.asarray(D["wl"][i], float), np.asarray(D["sigma"][i], float)) for i in ids]), 0)
        cp = dict(wl=wl, sigma=sg, inc=float(d["inc"].median()), emi=float(d["emi"].median()))
        states = [dict(w_ice=r.H0_w_ice / (r.H0_w_ice + r.H0_w_sao), T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c, s=r.H0_s, Tprec=1 / r.Tprior_sd**2) for r in d.itertuples()]
        rp = ROOT / "outputs/mismatch" / f"rho_{p}.npz"
        rho = [np.load(rp)[n] for n in LABS] if rp.exists() else None
        jobs.append((p, cp, states, rho))
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one_obs, jobs):
            rows += r; print(r[0]["product"], "done", flush=True)
    R = pd.DataFrame(rows); out = ROOT / f"outputs/fisher_precision{SFX}"; out.mkdir(exist_ok=True); R.to_csv(out / "pixels.csv", index=False, float_format="%.5g")
    S = R[R["mode"] == "shrink"]; S.groupby(["product", "group"])[["post_sd", "prior_sd", "value"]].median().to_csv(out / "shrink.csv", float_format="%.4g")
    R = R[R["mode"] != "shrink"]
    M = R.groupby(["product", "mode", "group", "t"])[["remain", "sul", "chl", "v1_chl"]].median().reset_index(); M.to_csv(out / "obs_median.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    print(M[M["mode"] == "none"].groupby(["group", "t"])[["remain", "sul", "chl"]].median().mul(100).round(2).to_string())
    print(M[M.group.isin(["lik", "prior"])].groupby(["mode", "group"])[["remain", "sul", "chl", "v1_chl"]].median().round(4).to_string())
