"""Fisher-information decomposition for all 18 observations (12/11), plus nuisance-group knockouts.
Condition C_p: bands >= 1.3 um of the most common band set among the observation's sampled pixels, median sigma_pb,
median incidence/emission.  States: H0 MAP states of up to 20 sampled pixels (outputs/e12*, matched by line/sample).
Mismatch directions: H0-fit ratio residuals of the Hayes & Li H0-material spectra under C_p (temperature range 80-140 K;
the two representative observations reuse outputs/mismatch/rho_<p>.npz).
Knockouts (diag Student-t, err basis q = 3): nuisance space without one group
    comp = w_ice;  phys = T, ln D_ice, ln D_nic, c;  nuis = ln s, a0, a1
reporting tr(I_eff)/tr(I_raw) for sulfates (4) and chlorides (2) and the median KL of f = 0.1 split over all 6 salts.
    python scripts/run_fisher_all.py --out outputs/fisher_all"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np, pandas as pd, scipy.io as sio
SFX = os.environ.get("ENVD_SFX", "")  # "_cu": states refit with c ~ U(0,1) (refit_h0_cunif.py)
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA, HL as HL_PATH  # noqa: E402
from envd.model import PARTS, Problem  # noqa: E402
from run_fisher import jac, noise_cov, NU, SALTS  # noqa: E402
from run_labsalt import to_c0  # noqa: E402
HL = HL_PATH
LABS = ("H2O_endmember", "Mix_10pcentSAO", "Mix_25pcentSAO")
GROUPS = {"comp": [0], "phys": [1, 2, 3, 4], "nuis": [5, 6, 7]}
SUL, CHL = [0, 1, 2, 3], [4, 5]


def proj_resid(N, M):
    U, s, _ = np.linalg.svd(N, full_matrices=False); U = U[:, s > s[0] * 1e-10]; return M - U @ (U.T @ M)


def one_obs(args):
    p, cp, states, rho_given, triples = args
    P = Problem(h="H1", y=np.zeros(cp["wl"].size), wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
    if rho_given is None:
        m = sio.loadmat(HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw; rho = []
        for n in LABS:
            spec = to_c0(hw, m[n].ravel().astype(float), cp["wl"])
            P0 = Problem(h="H0", y=spec, wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
            x0, _ = P0.fit(rng=np.random.default_rng(len(n)), nrand=3); rho.append(spec / P0.predict(x0)[0])
    else:
        rho = rho_given
    Sig, info = triples if triples is not None else (None, {})
    Wd = (np.sqrt((NU + 1) / (NU + 3)) / cp["sigma"])[:, None]
    WH = {"diag-t": lambda M: Wd * M}
    if Sig is not None:
        Lc = np.linalg.cholesky(Sig); WH["fullcov-gauss"] = lambda M: np.linalg.solve(Lc, M)
    rows, ko = [], []
    for k, st in enumerate(states):
        J0 = jac(P, st, rho)
        for nm, wh in WH.items():
            Jb, Js, B = (wh(M) for M in J0); A = np.column_stack([Jb, B])
            raw = Js.T @ Js; Rb = proj_resid(Jb, Js); Ra = proj_resid(A, Js)
            Ib, Ie = Rb.T @ Rb, Ra.T @ Ra; ev = np.sort(np.linalg.eigvalsh(Ie))[::-1]
            fv = np.full(6, 0.1 / 6)
            for j, s in enumerate(SALTS):
                rows.append(dict(product=p, k=k, noise=nm, salt=s, share_bg=1 - Ib[j, j] / raw[j, j], share_err_extra=(Ib[j, j] - Ie[j, j]) / raw[j, j], share_remain=Ie[j, j] / raw[j, j]))
            rec = dict(product=p, k=k, noise=nm, n_bands=cp["wl"].size, tr_raw=np.trace(raw), tr_bg=np.trace(Ib), tr_eff=np.trace(Ie),
                       top3=float(ev[:3].sum() / ev.sum()), ev3_ev4=float(ev[2] / ev[3]), KL01=float(0.5 * fv @ Ie @ fv), KL01_raw=float(0.5 * fv @ raw @ fv),
                       **{f"ev{i+1}": e for i, e in enumerate(ev)})
            if nm == "diag-t":
                for g, cols in GROUPS.items():
                    keep = [c for c in range(Jb.shape[1]) if c not in cols]; Rg = proj_resid(np.column_stack([Jb[:, keep], B]), Js); Ig = Rg.T @ Rg
                    rec[f"tr_eff_wo_{g}"] = np.trace(Ig); rec[f"sul_wo_{g}"] = np.trace(Ig[np.ix_(SUL, SUL)]); rec[f"chl_wo_{g}"] = np.trace(Ig[np.ix_(CHL, CHL)])
                    rec[f"KL01_wo_{g}"] = float(0.5 * fv @ Ig @ fv)
                rec["sul_raw"] = np.trace(raw[np.ix_(SUL, SUL)]); rec["chl_raw"] = np.trace(raw[np.ix_(CHL, CHL)])
                rec["sul_eff"] = np.trace(Ie[np.ix_(SUL, SUL)]); rec["chl_eff"] = np.trace(Ie[np.ix_(CHL, CHL)])
            ko.append(rec)
    info.update(product=p)
    return rows, ko, info, [r.tolist() for r in rho]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--npix", type=int, default=20); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    px = pd.concat([pd.read_csv(ROOT / f"outputs/{e}/pixels.csv") for e in (x + SFX for x in ("e12", "e12_rest7", "e12_ext"))])
    DS = [dict(np.load(f, allow_pickle=True)) for f in (DATA + "/obs.npz", DATA + "/obs_rest.npz")]
    jobs = []
    for p, d in px.groupby("product"):
        D = next(x for x in DS if p in set(x["product"])); prod = np.asarray(D["product"]); ix = np.flatnonzero(prod == p)
        key = {(int(l), int(s)): i for l, s, i in zip(np.asarray(D["line"])[ix], np.asarray(D["sample"])[ix], ix)}
        d = d.sample(min(a.npix, len(d)), random_state=11) if p not in ("15e015ti", "11e001ci") else d.sample(a.npix, random_state=11)
        ids = [key[(int(r.line), int(r.sample))] for r in d.itertuples()]
        lens = pd.Series([len(D["wl"][i]) for i in ids]); L = lens.mode().iloc[0]; ref = ids[int(np.flatnonzero(lens.values == L)[0])]
        wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
        sg = np.median(np.vstack([np.interp(wl, np.asarray(D["wl"][i], float), np.asarray(D["sigma"][i], float)) for i in ids]), 0)
        cp = dict(wl=wl, sigma=sg, inc=float(d["inc"].median()), emi=float(d["emi"].median()))
        states = [dict(w_ice=r.H0_w_ice / (r.H0_w_ice + r.H0_w_sao), T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c, s=r.H0_s) for r in d.itertuples()]
        rp = ROOT / "outputs/mismatch" / f"rho_{p}.npz"; rho = None
        if rp.exists():
            Z = np.load(rp); rho = [Z[n] for n in LABS]
        trip = noise_cov(D, ix, wl, sg) if len(ix) >= 30 else None
        jobs.append((p, cp, states, rho, trip))
    R, K, I = [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for rows, ko, info, rho in ex.map(one_obs, jobs):
            R += rows; K += ko; I.append(info); print(info["product"], "done", flush=True)
    pd.DataFrame(R).to_csv(out / "salt_shares.csv", index=False, float_format="%.5g"); pd.DataFrame(K).to_csv(out / "obs_info.csv", index=False, float_format="%.5g")
    pd.DataFrame(I).to_csv(out / "noise_cov.csv", index=False, float_format="%.4f")
