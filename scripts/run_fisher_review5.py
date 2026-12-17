"""Pre-submission checks (12/17, review list A2, B2, B3).  Fisher-only; H0 MAP states and conditions as
run_fisher_precision.py (no new fits of the observations).
(B3) pixel sample: every pixel of outputs/e12*/pixels.csv (150 for the two representative observations, 40 for the
     others) is evaluated; the paper's 20-pixel subsample (random_state=11) is flagged, other subsamples are drawn later.
(B2) grain sizes: prior precision on one group at a time (nuisance priors otherwise 0), t = 1, 3, 10:
     D (both), Dice, Dnic, Dc (both + c), Dicec, Dnicc;  knockouts of ln D_ice or ln D_nic alone.
(A2) line spread: for the two representative observations (paper subsample), the Gaussian kernel (FWHM 0.025 um)
     replaced by a triangle of the same FWHM in both the model and the laboratory mismatch spectra.
    python scripts/run_fisher_review5.py   ->  outputs/fisher_review5/pixels.csv, tri.csv"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np, pandas as pd, scipy.io as sio
SFX = os.environ.get("ENVD_SFX", "")  # "_cu": states refit with c ~ U(0,1) (refit_h0_cunif.py)
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from envd import model as EM  # noqa: E402
from envd.model import Problem  # noqa: E402
from run_fisher import jac, NU  # noqa: E402
from run_fisher_all import LABS, SUL, CHL, HL, proj_resid  # noqa: E402
from run_fisher_prior import prec  # noqa: E402
REPS = ("15e015ti", "11e001ci"); TS = (1, 3, 10)
GRP = {"D": [2, 3], "Dice": [2], "Dnic": [3], "Dc": [2, 3, 4], "Dicec": [2, 4], "Dnicc": [3, 4]}
GAUSS = EM.instrument


def tri_instrument(wl):
    wl = np.asarray(wl, float); W = np.clip(1 - np.abs(wl[:, None] - EM.GRID[None, :]) / EM.FWHM, 0, None)
    return W / W.sum(1, keepdims=True)


def conv(lw, r, wl, kind):
    fine = np.arange(1.15, 2.55, 0.001); rf = np.interp(fine, lw, r); d = wl[:, None] - fine[None, :]
    W = np.exp(-0.5 * (d / (0.025 / 2.3548)) ** 2) if kind == "gauss" else np.clip(1 - np.abs(d) / 0.025, 0, None)
    return (W / W.sum(1, keepdims=True)) @ rf


def lab_rho(cp, kind):
    m = sio.loadmat(HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw; rho = []
    for n in LABS:
        spec = conv(hw, m[n].ravel().astype(float), cp["wl"], kind)
        P0 = Problem(h="H0", y=spec, wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
        x0, _ = P0.fit(rng=np.random.default_rng(len(n)), nrand=3); rho.append(spec / P0.predict(x0)[0])
    return rho


def shares(Aa, Ja, raw):
    R = proj_resid(Aa, Ja); Ie = R.T @ R; ev = np.sort(np.linalg.eigvalsh(Ie))[::-1]
    return dict(remain=np.trace(Ie) / np.trace(raw), sul=np.trace(Ie[np.ix_(SUL, SUL)]) / np.trace(raw[np.ix_(SUL, SUL)]),
                chl=np.trace(Ie[np.ix_(CHL, CHL)]) / np.trace(raw[np.ix_(CHL, CHL)]), top3=float(ev[:3].sum() / ev.sum()))


def evaluate(P, st, rho, Wd):
    Jb, Js, B = (Wd * M for M in jac(P, st, rho)); A = np.column_stack([Jb, B]); raw = Js.T @ Js; nb = A.shape[1]
    Ja = np.vstack([Js, np.zeros((nb, Js.shape[1]))]); base = np.r_[prec(st, st["Tprec"]), np.zeros(B.shape[1])]
    out = {}
    for k, v in shares(A, Js, raw).items(): out[f"lik_{k}"] = v
    for k, v in shares(np.vstack([A, np.diag(np.sqrt(base))]), Ja, raw).items(): out[f"prior_{k}"] = v
    for g, idx in GRP.items():
        for t in TS:
            pr = np.zeros(nb); pr[idx] = base[idx] * t**2
            r = shares(np.vstack([A, np.diag(np.sqrt(pr))]), Ja, raw); out[f"{g}_t{t}"] = r["remain"]; out[f"{g}_t{t}_sul"] = r["sul"]; out[f"{g}_t{t}_chl"] = r["chl"]
    for nm, col in (("Dice", 2), ("Dnic", 3)):
        keep = [c for c in range(A.shape[1]) if c != col]; out[f"wo_{nm}"] = shares(A[:, keep], Js, raw)["remain"]
    return out


def one_obs(args):
    p, cp, states, base_ids, rho = args
    EM.instrument = GAUSS
    if rho is None: rho = lab_rho(cp, "gauss")
    Wd = (np.sqrt((NU + 1) / (NU + 3)) / cp["sigma"])[:, None]
    P = Problem(h="H1", y=np.zeros(cp["wl"].size), wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
    rows = [dict(product=p, k=k, in_paper=k in base_ids, **evaluate(P, st, rho, Wd)) for k, st in enumerate(states)]
    tri = []
    if p in REPS:
        P0g = Problem(h="H0", y=np.zeros(cp["wl"].size), wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
        EM.instrument = tri_instrument; rho_t = lab_rho(cp, "tri")
        Pt = Problem(h="H1", y=np.zeros(cp["wl"].size), wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
        P0t = Problem(h="H0", y=np.zeros(cp["wl"].size), wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
        from run_fisher import mu
        for k in base_ids:
            st = states[k]; w0 = np.zeros(len(EM.PARTS["H1"])); w0[0], w0[1] = st["w_ice"], 1 - st["w_ice"]
            kw = dict(T=st["T"], Dice=st["Dice"], Dnic=st["Dnic"], c=st["c"], s=st["s"])
            dg = mu(P, w0, **kw); dt = mu(Pt, w0, **kw)
            e = evaluate(Pt, st, rho_t, Wd); e.update(product=p, k=k, rms_diff_sigma=float(np.sqrt(np.mean(((dt - dg) / cp["sigma"]) ** 2))),
                                                     max_diff_sigma=float(np.max(np.abs(dt - dg) / cp["sigma"])))
            tri.append(e)
        EM.instrument = GAUSS
    return rows, tri


if __name__ == "__main__":
    px = pd.concat([pd.read_csv(ROOT / f"outputs/{e}/pixels.csv") for e in (x + SFX for x in ("e12", "e12_rest7", "e12_ext"))])
    DS = [dict(np.load(f, allow_pickle=True)) for f in (DATA + "/obs.npz", DATA + "/obs_rest.npz")]; jobs = []
    for p, d in px.groupby("product"):
        D = next(x for x in DS if p in set(x["product"])); prod = np.asarray(D["product"]); ix = np.flatnonzero(prod == p)
        key = {(int(l), int(s)): i for l, s, i in zip(np.asarray(D["line"])[ix], np.asarray(D["sample"])[ix], ix)}
        d20 = d.sample(min(20, len(d)), random_state=11)
        ids = [key[(int(r.line), int(r.sample))] for r in d20.itertuples()]
        lens = pd.Series([len(D["wl"][i]) for i in ids]); L = lens.mode().iloc[0]; ref = ids[int(np.flatnonzero(lens.values == L)[0])]
        wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
        sg = np.median(np.vstack([np.interp(wl, np.asarray(D["wl"][i], float), np.asarray(D["sigma"][i], float)) for i in ids]), 0)
        cp = dict(wl=wl, sigma=sg, inc=float(d20["inc"].median()), emi=float(d20["emi"].median()))
        d = d.reset_index(drop=True); base_ids = [int(np.flatnonzero((d.line == r.line).values & (d["sample"] == r.sample).values)[0]) for r in d20.itertuples()]
        states = [dict(w_ice=r.H0_w_ice / (r.H0_w_ice + r.H0_w_sao), T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c, s=r.H0_s, Tprec=1 / r.Tprior_sd**2) for r in d.itertuples()]
        rp = ROOT / "outputs/mismatch" / f"rho_{p}.npz"; rho = [np.load(rp)[n] for n in LABS] if rp.exists() else None
        jobs.append((p, cp, states, base_ids, rho))
    R, T = [], []
    with ProcessPoolExecutor(4) as ex:
        for r, t in ex.map(one_obs, jobs):
            R += r; T += t; print(r[0]["product"], "done", flush=True)
    out = ROOT / f"outputs/fisher_review5{SFX}"; out.mkdir(exist_ok=True)
    pd.DataFrame(R).to_csv(out / "pixels.csv", index=False, float_format="%.5g"); pd.DataFrame(T).to_csv(out / "tri.csv", index=False, float_format="%.5g")
