"""Local Fisher-information decomposition (12/11, unified design: identifiability of the salt information).
Working model: Y_b ~ t_nu(mu_b(Theta), sigma_b), nu = 4  ->  I(Theta) = (nu+1)/(nu+3) J^T W J,  W = diag(sigma^-2).
Parameter groups at the H0 MAP state of a pixel (salt fractions 0), condition C_p of the observation (as run_mismatch):
  bg  (8): w_ice (SAO = 1 - w_ice), T, ln D_ice, ln D_nic, c, ln s, a0, a1          (central differences)
  salt(6): individual salt volume fractions f_k, one-sided derivative at f_k = 0 (w = (1-eps) w_bg + eps e_k)
  err (3): empirical mismatch directions mu0 * (rho_l - 1), rho_l = H0-fit ratio residual of a Hayes & Li spectrum
           made of H0 materials only (outputs/mismatch/rho_<p>.npz)
Per salt k (sequential weighted projection): share of ||v_k||^2 inside col(J_bg), extra share inside col([J_bg, B]),
remaining share.  Efficient information I_eff = I_ss - I_s,eta I_eta,eta^+ I_eta,s (eta = bg + err) and its eigenvalues.
Local KL of the injected salt vectors of run_mismatch (f/2 on a pair) for the comparison with the held-out gain.
    python scripts/run_fisher.py --out outputs/fisher"""
import argparse, sys
from pathlib import Path
import os
import numpy as np, pandas as pd
SFX = os.environ.get("ENVD_SFX", "")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from envd.paths import DATA  # noqa: E402
from envd.model import PARTS, Problem, reflectance  # noqa: E402
NU = 4.0; SALTS = PARTS["H1"][2:]; EPS = 1e-3


def mu(P, w, T, Dice, Dnic, c, s=1.0, a0=0.0, a1=0.0):
    r = reflectance(np.atleast_2d(w), P.parts, np.array([T]), np.array([Dice]), np.array([Dnic]), np.array([c]), P.inc, P.emi, P.ls, P.mix, P.kscale)
    return (s * (r @ P.M.T) + a0 + a1 * P.x[None, :])[0]


def jac(P, st, rho, hs=1.0):
    w0 = np.zeros(len(PARTS["H1"])); w0[0], w0[1] = st["w_ice"], 1 - st["w_ice"]
    base = dict(T=st["T"], Dice=st["Dice"], Dnic=st["Dnic"], c=st["c"], s=st["s"])
    m0 = mu(P, w0, **base); cols, names = [], []

    def cdiff(f, h):
        return (f(h) - f(-h)) / (2 * h)
    wi = np.clip(st["w_ice"], 0.01, 0.99)

    def fw(h):
        w = w0.copy(); w[0], w[1] = wi + h, 1 - wi - h; return mu(P, w, **base)
    cols.append(cdiff(fw, 0.005 * hs)); names.append("w_ice")
    cols.append(cdiff(lambda h: mu(P, w0, **{**base, "T": st["T"] + h}), 0.5 * hs)); names.append("T")
    cols.append(cdiff(lambda h: mu(P, w0, **{**base, "Dice": st["Dice"] * np.exp(h)}), 0.01 * hs)); names.append("lnDice")
    cols.append(cdiff(lambda h: mu(P, w0, **{**base, "Dnic": st["Dnic"] * np.exp(h)}), 0.01 * hs)); names.append("lnDnic")
    cc = np.clip(st["c"], 0.02, 0.98)
    cols.append(cdiff(lambda h: mu(P, w0, **{**base, "c": cc + h}), 0.01 * hs)); names.append("c")
    cols += [m0, np.ones_like(m0), P.x.copy()]; names += ["lns", "a0", "a1"]
    Jb = np.column_stack(cols)
    Js = np.column_stack([(mu(P, (1 - EPS * hs) * w0 + EPS * hs * np.eye(len(w0))[2 + k], **base) - m0) / (EPS * hs) for k in range(len(SALTS))])
    B = np.column_stack([m0 * (r - 1) for r in rho])
    return Jb, Js, B


def noise_cov(D, ix, wl, sg):
    """Band covariance of the observation noise from vector second differences along lines (eq. sigma extended):
    Cov(d) = 1.5 Sigma for independent, identically distributed noise of the three pixels.  Rows with any band beyond
    6 robust SDs are dropped (edges, spikes).  Correlation shrunk toward the identity (Schafer & Strimmer 2005), and the
    diagonal reset to the sigma_pb^2 of the main analysis, so only the band correlation changes."""
    L = np.asarray(D["line"])[ix]; S = np.asarray(D["sample"])[ix]; key = {(l, s): i for l, s, i in zip(L, S, ix)}
    Y = {i: np.interp(wl, np.asarray(D["wl"][i], float), np.asarray(D["y"][i], float)) for i in ix}
    d = np.array([Y[key[(l, s)]] - 0.5 * (Y[key[(l - 1, s)]] + Y[key[(l + 1, s)]]) for (l, s) in key if (l - 1, s) in key and (l + 1, s) in key])
    d = d[np.all(np.isfinite(d), 1)]; mad = 1.4826 * np.median(np.abs(d - np.median(d, 0)), 0)
    d = d[np.all(np.abs(d - np.median(d, 0)) < 6 * mad, 1)]; n = len(d)
    C = np.cov(d.T) / 1.5; sd = np.sqrt(np.diag(C)); Z = (d - d.mean(0)) / (sd * np.sqrt(1.5))
    Rr = np.corrcoef(d.T); W = np.einsum("ni,nj->nij", Z, Z); var_r = W.var(0) * n / (n - 1) ** 2
    off = ~np.eye(len(wl), dtype=bool); lam = float(np.clip(var_r[off].sum() / (Rr[off] ** 2).sum(), 0, 1))
    Rs = (1 - lam) * Rr + lam * np.eye(len(wl))
    return np.outer(sg, sg) * Rs, dict(n_triples=n, lambda_shrink=lam, mean_adj_corr=float(np.mean(np.diag(Rr, 1))),
                                       mean_abs_offdiag=float(np.mean(np.abs(Rr[off]))), scat_over_sigma=float(np.median(sd / sg)))


def resid_norm2(A, v):
    """squared norm of v after projection onto col(A) (Euclidean in the whitened space)."""
    if A is None: return float(v @ v)
    U, s, _ = np.linalg.svd(A, full_matrices=False); U = U[:, s > s[0] * 1e-10]
    r = v - U @ (U.T @ v); return float(r @ r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--npix", type=int, default=20); ap.add_argument("--products", default="15e015ti,11e001ci"); ap.add_argument("--hscale", type=float, default=1.0)
    ap.add_argument("--obs", default=DATA + "/obs.npz"); ap.add_argument("--tprior", default=DATA + "/tprior3.npz")
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    D = np.load(a.obs, allow_pickle=True); TP = np.load(a.tprior, allow_pickle=True)["Tsamp"]; px = pd.read_csv(ROOT / f"outputs/e12{SFX}/pixels.csv")
    rows, eig, kl, covinfo, vecs = [], [], [], [], []
    for p in a.products.split(","):
        d = px[px["product"] == p]; ref = int(d["i"].iloc[0]); wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
        sg = np.median(np.vstack([np.interp(wl, D["wl"][i], D["sigma"][i]) for i in d["i"]]), 0)
        pool = np.random.default_rng(3).choice(TP[d["i"].values].ravel(), 300, replace=False)
        P = Problem(h="H1", y=np.zeros(wl.size), wl=wl, sigma=sg, inc=float(d["inc"].median()), emi=float(d["emi"].median()), ls=False, Tsamp=pool)
        Z = np.load(ROOT / "outputs/mismatch" / f"rho_{p}.npz"); rho = [Z[n] for n in Z.files if n != "wl"]
        ix = np.flatnonzero(np.asarray(D["product"]) == p); Sig, info = noise_cov(D, ix, wl, sg); info["product"] = p; covinfo.append(info)
        Lc = np.linalg.cholesky(Sig)
        WH = {"diag-t": lambda M: (np.sqrt((NU + 1) / (NU + 3)) / sg)[:, None] * M,  # independent Student-t: (5/7) J^T W J
              "fullcov-gauss": lambda M: np.linalg.solve(Lc, M)}                     # correlated Gaussian: J^T Sigma^-1 J
        rng = np.random.default_rng(20261211)
        for k, r in enumerate(d.sample(a.npix, random_state=11).itertuples()):
            st = dict(w_ice=r.H0_w_ice / (r.H0_w_ice + r.H0_w_sao), T=r.H0_T, Dice=r.H0_Dice, Dnic=r.H0_Dnic, c=r.H0_c, s=r.H0_s)
            pair = sorted(rng.choice(len(SALTS), 2, replace=False).tolist())  # same draw order as run_mismatch
            J0 = jac(P, st, rho, a.hscale)
            for nm, wh in WH.items():
              Jb, Js, B = (wh(M) for M in J0)
              Ub, sb, _ = np.linalg.svd(B, full_matrices=False)
              for q in (1, 2, 3):
                A = np.column_stack([Jb, Ub[:, :q] * sb[:q]])
                for j, sname in enumerate(SALTS):
                    v = Js[:, j]; t = v @ v; r1 = resid_norm2(Jb, v); r2 = resid_norm2(A, v)
                    rows.append(dict(product=p, k=k, noise=nm, q=q, salt=sname, I_ss=t, share_bg=1 - r1 / t, share_err_extra=(r1 - r2) / t, share_remain=r2 / t))
              A = np.column_stack([Jb, B])
              for lab, N in (("bg+err", A), ("bg", Jb)):
                U, s, _ = np.linalg.svd(N, full_matrices=False); U = U[:, s > s[0] * 1e-10]; R = Js - U @ (U.T @ Js)
                Ieff = R.T @ R; evals, evecs = np.linalg.eigh(Ieff); o = np.argsort(evals)[::-1]; ev = evals[o]; vecs.append(dict(product=p, k=k, noise=nm, nuisance=lab, V=evecs[:, o]))
                eig.append(dict(product=p, k=k, noise=nm, nuisance=lab, **{f"ev{i+1}": e for i, e in enumerate(ev)}, Iss_trace=float(np.trace(Js.T @ Js))))
                for f in (0.1, 0.3):
                    fv = np.zeros(len(SALTS)); fv[pair] = f / 2
                    kl.append(dict(product=p, k=k, noise=nm, nuisance=lab, f=f, KL_eff=0.5 * fv @ Ieff @ fv, KL_full=0.5 * fv @ (Js.T @ Js) @ fv))
        print(p, "done", flush=True)
    R = pd.DataFrame(rows); E = pd.DataFrame(eig); K = pd.DataFrame(kl)
    import pickle; pickle.dump(vecs, open(out / "eff_eigvecs.pkl", "wb"))
    pd.DataFrame(covinfo).to_csv(out / "noise_cov.csv", index=False, float_format="%.4f"); print(pd.DataFrame(covinfo).round(3).to_string())
    R.to_csv(out / "salt_shares.csv", index=False, float_format="%.5g"); E.to_csv(out / "eff_eigen.csv", index=False, float_format="%.5g"); K.to_csv(out / "local_kl.csv", index=False, float_format="%.5g")
    print(R.groupby(["product", "noise", "q", "salt"])[["share_bg", "share_err_extra", "share_remain"]].median().round(3).to_string())
    print(E.groupby(["product", "noise", "nuisance"])[[c for c in E.columns if c.startswith("ev")]].median().to_string())
    print(K.groupby(["product", "noise", "nuisance", "f"])[["KL_eff", "KL_full"]].median().round(3).to_string())
