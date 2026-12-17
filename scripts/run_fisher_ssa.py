"""Model-mismatch directions transferred at the single-scattering-albedo (SSA) level (12/17, user proposal).

Old (paper, eq. B): b_jl = mu0_j * (rho_l - 1), rho_l = y_lab / mu0(theta_hat_lab) fitted under the observation's C_p.
New: the laboratory residual is explained as an SSA mismatch delta_l(lambda) on the optical-constant grid, estimated
under the laboratory geometry, and pushed through each pixel's own Hapke model and instrument:
    r_lab,l = y_lab,l - mu_lab(theta_hat_l) ~ G_lab,l delta_l + eps,   G_lab = s * M_lab * diag(dRF/dw at w_mix,lab)
    delta_l = argmin ||r - G delta||^2 / sigma_lab^2 + lam ||D2 delta||^2 + 1e-6 ||delta||^2
    b_jl = s_j * M_p * diag(dRF/dw at w_mix,j, geometry of p) delta_l
Laboratory spectra: Hayes & Li (2025) pure ice, 10 and 25 wt% SAO (same three as the paper); geometry i = 30, e = 0
(--lab-inc, --lab-emi); bands 1.30-2.50 um every 5 nm, laboratory spectrum convolved with the NIMS line spread (to_c0);
laboratory noise sigma_lab = 0.005 (weights only).  Note: the H0 fits of the ~77 K spectra put T near the 140 K upper bound (prior range 80-140 K).
lam: the largest (smoothest) value whose band fit keeps R2 >= 0.95 of the residual energy; variants R2 0.99, 0.90.  Fisher information as run_fisher_all / run_fisher_prior (diag Student-t, same
20 pixels per observation, same nuisance prior precision with the Gaussian temperature prior), for B = ratio and B = SSA.
    python scripts/run_fisher_ssa.py --out outputs/fisher_ssa"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np, pandas as pd, scipy.io as sio
SFX = os.environ.get("ENVD_SFX", "")  # "_cu": states refit with c ~ U(0,1) (refit_h0_cunif.py)
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from envd.model import GRID, FIX, PARTS, Problem, ice_nk, ssa, radiance_factor, XC, XH  # noqa: E402
from run_fisher import jac, NU  # noqa: E402
from run_labsalt import to_c0  # noqa: E402
from run_fisher_all import HL, LABS, SUL, CHL, proj_resid  # noqa: E402
from run_fisher_prior import prec  # noqa: E402
SIG_LAB = 0.005; LAMF = (0.99, 0.95, 0.90)
# laboratory conditions (Hayes & Li 2025 as used by Emran et al.): ~77 K, 90-106 um, SAO 0/10/25 wt%.
# wt% -> volume fraction with ice 0.93 g/cm3 and SAO 1.3-1.8 g/cm3 (density bracket, not fixed)
WT = {"H2O_endmember": 0.0, "Mix_10pcentSAO": 0.10, "Mix_25pcentSAO": 0.25}
CONSTRAINED = False


def vfrac(wt, rho_sao, rho_ice=0.93):
    return (wt / rho_sao) / (wt / rho_sao + (1 - wt) / rho_ice)


class LabProblem(Problem):
    """H0 fit of a laboratory spectrum with the known sample state: T at the 80 K lower edge of the optical-constant
    support, both grain diameters in 90-106 um, SAO volume fraction inside the density bracket."""
    def __init__(self, name, **kw):
        super().__init__(h="H0", **{**kw, "Tlo": 80.0, "Thi": 81.0}); wt = WT[name]
        self.vs = (vfrac(wt, 1.8), vfrac(wt, 1.3)) if wt > 0 else (0.0, 0.0)

    def bounds(self):
        lo, hi = super().bounds(); a, b = self.vs
        lo[0], hi[0] = 1 - b, max(1 - a, 1 - b + 1e-9); lo[1], hi[1] = a, max(b, a + 1e-9)
        lo[2], hi[2] = -8.0, -7.9                        # T = 80.0-80.0 K
        lo[3], hi[3] = np.log(90.0), np.log(106.0); lo[4], hi[4] = np.log(90.0), np.log(106.0)
        return lo, hi


def lab_problem(name, **kw):
    return LabProblem(name, **kw) if CONSTRAINED else Problem(h="H0", **{**kw, "Tlo": 80.0, "Thi": 140.0})


def wmix(w_ice, T, Dice, Dnic, c):
    """Mixture SSA of the H0 state on GRID (intimate branch of model.reflectance)."""
    n, k, nA, kA = (a[0] for a in ice_nk(np.array([T])))
    num = (c * w_ice / Dice) * ssa(n, k, Dice) + ((1 - c) * w_ice / Dice) * ssa(nA, kA, Dice); den = w_ice / Dice
    nn, kk = FIX["sao"]; ws = 1 - w_ice
    num = num + (ws / Dnic) * ssa(nn, kk, Dnic); den = den + ws / Dnic
    return num / den


def dRF(w, inc, emi, h=1e-5):
    lo, hi = np.clip(w - h, 0, 1 - 2e-9), np.clip(w + h, 0, 1 - 1e-9)
    return (radiance_factor(hi, inc, emi) - radiance_factor(lo, inc, emi)) / (hi - lo)


def lab_deltas(inc, emi):
    m = sio.loadmat(HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw
    wl = np.round(np.arange(1.30, 2.5001, 0.005), 4); sg = np.full(wl.size, SIG_LAB)
    D2 = np.diff(np.eye(GRID.size), 2, axis=0); out = {}
    for name in LABS:
        y = to_c0(hw, m[name].ravel().astype(float), wl)
        P = lab_problem(name, y=y, wl=wl, sigma=sg, inc=inc, emi=emi, ls=False)
        x, _ = P.fit(rng=np.random.default_rng(len(name)), nrand=3); st = P.summary(x)
        wm = wmix(st["w_ice"], st["T"], st["Dice"], st["Dnic"], st["c"])
        r = (y - P.predict(x)[0]) / SIG_LAB
        G = st["s"] * P.M * dRF(wm, inc, emi)[None, :] / SIG_LAB
        # lam: the smoothest delta whose band-level fit keeps a target share R2 of the residual energy
        lams = 10.0 ** np.arange(-2, 8, 0.1); sols = []
        for lam in lams:
            A = np.vstack([G, np.sqrt(lam) * D2, 1e-3 * np.eye(GRID.size)]); rhs = np.r_[r, np.zeros(A.shape[0] - r.size)]
            d = np.linalg.lstsq(A, rhs, rcond=None)[0]; fit = G @ d; sols.append((lam, d, float(1 - ((r - fit) @ (r - fit)) / (r @ r))))
        dd = {}
        for f in LAMF:
            ok = [x for x in sols if x[2] >= f]; lam, d, r2 = ok[-1]
            d = np.clip(wm + d, 0, 1 - 1e-9) - wm; dd[f] = dict(delta=d, r2=float(1 - ((r - G @ d) @ (r - G @ d)) / (r @ r)), lam=lam)
        lam0 = dd[0.95]["lam"]
        out[name] = dict(state=st, wm=wm, lam=lam0, rms=float(np.sqrt(np.mean((r * SIG_LAB) ** 2))), d=dd)
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in st.items()}, "lam", lam0,
              "R2", {f: round(v["r2"], 3) for f, v in dd.items()}, "max|delta|", round(float(np.abs(dd[0.95]["delta"]).max()), 4), flush=True)
    return out


def one_obs(args):
    p, cp, states, rho, deltas, cons = args
    global CONSTRAINED; CONSTRAINED = cons
    P = Problem(h="H1", y=np.zeros(cp["wl"].size), wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False, Tlo=80.0, Thi=140.0)
    if rho is None:
        m = sio.loadmat(HL); hw = m["wvln"].ravel().astype(float); hw = hw / 1000.0 if hw.max() > 100 else hw; rho = []
        for n in LABS:
            spec = to_c0(hw, m[n].ravel().astype(float), cp["wl"])
            P0 = lab_problem(n, y=spec, wl=cp["wl"], sigma=cp["sigma"], inc=cp["inc"], emi=cp["emi"], ls=False)
            x0, _ = P0.fit(rng=np.random.default_rng(len(n)), nrand=3); rho.append(spec / P0.predict(x0)[0])
    Wd = (np.sqrt((NU + 1) / (NU + 3)) / cp["sigma"])[:, None]; rows = []
    for k, st in enumerate(states):
        Jb, Js, Bratio = (Wd * M for M in jac(P, st, rho))
        g = dRF(wmix(st["w_ice"], st["T"], st["Dice"], st["Dnic"], st["c"]), cp["inc"], cp["emi"])
        bases = {"ratio": Bratio}
        for f in LAMF:
            bases[f"ssa_R2_{f:g}"] = Wd * np.column_stack([st["s"] * (P.M @ (g * deltas[n][f])) for n in LABS])
        raw = Js.T @ Js; pr = prec(st, st["Tprec"]); top = {}
        Rb = proj_resid(Jb, Js); Ib = Rb.T @ Rb
        for bn, B in bases.items():
            A = np.column_stack([Jb, B]); nb = A.shape[1]
            for lab, use_prior in (("lik", False), ("lik+prior", True)):
                Aa = np.vstack([A, np.diag(np.sqrt(np.r_[pr, np.zeros(B.shape[1])]))]) if use_prior else A
                Ja = np.vstack([Js, np.zeros((nb, Js.shape[1]))]) if use_prior else Js
                R = proj_resid(Aa, Ja); Ie = R.T @ R; ev, V = np.linalg.eigh(Ie); ev, V = ev[::-1], V[:, ::-1]
                top[(bn, lab)] = V[:, :3]
                rows.append(dict(product=p, k=k, basis=bn, info=lab, remain=np.trace(Ie) / np.trace(raw),
                                 sul=np.trace(Ie[np.ix_(SUL, SUL)]) / np.trace(raw[np.ix_(SUL, SUL)]),
                                 chl=np.trace(Ie[np.ix_(CHL, CHL)]) / np.trace(raw[np.ix_(CHL, CHL)]),
                                 err_loss=(np.trace(Ib) - np.trace(Ie)) / np.trace(Ib) if lab == "lik" else np.nan,
                                 top3=float(ev[:3].sum() / ev.sum()), Bnorm=float(np.linalg.norm(B) / np.linalg.norm(Bratio))))
        for (bn, lab), V in top.items():  # smallest cosine of the principal angles between top-3 subspaces vs ratio
            rows[-len(top) + list(top).index((bn, lab))]["cos_top3_vs_ratio"] = float(np.linalg.svd(top[("ratio", lab)].T @ V, compute_uv=False).min())
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--npix", type=int, default=20); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lab-inc", type=float, default=30.0); ap.add_argument("--lab-emi", type=float, default=0.0); ap.add_argument("--lab-constrained", action="store_true")
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True); CONSTRAINED = a.lab_constrained
    L = lab_deltas(a.lab_inc, a.lab_emi)
    np.savez(out / "deltas.npz", grid=GRID, **{f"{n}_R2_{f:g}": L[n]["d"][f]["delta"] for n in LABS for f in LAMF}, **{f"{n}_wmix": L[n]["wm"] for n in LABS})
    pd.DataFrame([dict(lab=n, lam=L[n]["lam"], resid_rms=L[n]["rms"], **{f"R2_at_{f:g}": L[n]["d"][f]["r2"] for f in LAMF},
                       **{f"maxabs_{f:g}": float(np.abs(L[n]["d"][f]["delta"]).max()) for f in LAMF}, **L[n]["state"]) for n in LABS]).to_csv(out / "lab.csv", index=False, float_format="%.5g")
    deltas = {n: {f: L[n]["d"][f]["delta"] for f in LAMF} for n in LABS}
    px = pd.concat([pd.read_csv(ROOT / f"outputs/{e}/pixels.csv") for e in (x + SFX for x in ("e12", "e12_rest7", "e12_ext"))])
    DS = [dict(np.load(f, allow_pickle=True)) for f in (DATA + "/obs.npz", DATA + "/obs_rest.npz")]; jobs = []
    for p, d in px.groupby("product"):
        D = next(x for x in DS if p in set(x["product"])); prod = np.asarray(D["product"]); ix = np.flatnonzero(prod == p)
        key = {(int(l), int(s)): i for l, s, i in zip(np.asarray(D["line"])[ix], np.asarray(D["sample"])[ix], ix)}
        d = d.sample(min(a.npix, len(d)), random_state=11)
        ids = [key[(int(r.line), int(r.sample))] for r in d.itertuples()]
        lens = pd.Series([len(D["wl"][i]) for i in ids]); Lm = lens.mode().iloc[0]; ref = ids[int(np.flatnonzero(lens.values == Lm)[0])]
        wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
        sg = np.median(np.vstack([np.interp(wl, np.asarray(D["wl"][i], float), np.asarray(D["sigma"][i], float)) for i in ids]), 0)
        cp = dict(wl=wl, sigma=sg, inc=float(d["inc"].median()), emi=float(d["emi"].median()))
        states = [dict(w_ice=r.H0_w_ice / (r.H0_w_ice + r.H0_w_sao), T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c, s=r.H0_s, Tprec=1 / r.Tprior_sd**2) for r in d.itertuples()]
        rp = ROOT / "outputs/mismatch" / f"rho_{p}.npz"; rho = None
        if rp.exists() and not a.lab_constrained:
            Z = np.load(rp); rho = [Z[n] for n in LABS]
        jobs.append((p, cp, states, rho, deltas, a.lab_constrained))
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one_obs, jobs):
            rows += r; print(r[0]["product"], "done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(out / "pixels.csv", index=False, float_format="%.5g")
    O = R.groupby(["product", "basis", "info"]).median(numeric_only=True).reset_index(); O.to_csv(out / "obs_median.csv", index=False, float_format="%.5g")
    S = O.groupby(["basis", "info"])[["remain", "sul", "chl", "err_loss", "top3", "cos_top3_vs_ratio", "Bnorm"]].agg(["median", "min", "max"])
    S.to_csv(out / "summary.csv", float_format="%.5g"); print(S.to_string())
