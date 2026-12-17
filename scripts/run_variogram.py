"""Matrix variogram of the spectra and nugget/sill separation (12/11 evening, error-covariance study step 1).
    Gamma_hat(h) = 1/2 mean[ (Y(s+h) - Y(s)) (Y(s+h) - Y(s))^T ],  h = 1, 2, 3, 4, 6, 8 pixels along lines and along samples
Pixels: the observation's modal band set (bands >= 1.3 um), excluding the pixels used for the verdict gain G
(outputs/e12/pixels.csv); pairs with any band beyond 6 robust SDs of the lag-h differences are dropped.
Model (per direction and pooled):  Gamma(h) = N + (1 - exp(-h/l)) K,  N, K PSD,  l on a grid;
for fixed l the entries are fitted by weighted least squares (weights = number of pairs), then N, K are projected
onto the PSD cone and refitted alternately (10 sweeps).  Also the second-difference estimate of the current paper
(eq. sigma: 1.4826/sqrt(1.5) MAD of d = y(u) - [y(u-1) + y(u+1)]/2 along lines) and its band correlation.
    python scripts/run_variogram.py --out outputs/variogram"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from envd.paths import DATA  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
H = (1, 2, 3, 4, 6, 8); LGRID = (0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 20, 40, 80)


def psd(M):
    w, V = np.linalg.eigh(0.5 * (M + M.T)); return (V * np.clip(w, 0, None)) @ V.T


def cube(D, ix, wl):
    L = np.asarray(D["line"])[ix]; S = np.asarray(D["sample"])[ix]; nb = len(wl)
    Y = np.full((L.max() + 1, S.max() + 1, nb), np.nan)
    for i, l, s in zip(ix, L, S):
        w = np.asarray(D["wl"][i], float)
        if w.size and np.all(np.isin(np.round(wl, 4), np.round(w, 4))):
            Y[l, s] = np.asarray(D["y"][i], float)[np.isin(np.round(w, 4), np.round(wl, 4))]
    return Y


def lag_diffs(Y, h, axis):
    A = Y[h:] - Y[:-h] if axis == 0 else Y[:, h:] - Y[:, :-h]
    A = A.reshape(-1, Y.shape[2]); A = A[np.all(np.isfinite(A), 1)]
    med = np.median(A, 0); mad = 1.4826 * np.median(np.abs(A - med), 0)
    return A[np.all(np.abs(A - med) < 6 * mad, 1)]


def fit(G, w, hs):
    best = None
    for l in LGRID:
        g = 1 - np.exp(-np.asarray(hs, float) / l); X = np.column_stack([np.ones_like(g), g]); W = np.diag(w / w.sum())
        P = np.linalg.solve(X.T @ W @ X, X.T @ W)  # (2, nh)
        C = np.tensordot(P, G, axes=(1, 0)); N, K = psd(C[0]), psd(C[1])
        for _ in range(10):  # alternate: fix K, fit N; fix N, fit K (closed form for weighted LS), PSD projection
            N = psd(np.tensordot(w, G - g[:, None, None] * K, axes=(0, 0)) / w.sum())
            K = psd(np.tensordot(w * g, G - N, axes=(0, 0)) / (w * g * g).sum())
        res = sum(wi * np.sum((Gi - N - gi * K) ** 2) for wi, Gi, gi in zip(w, G, g)) / w.sum()
        if best is None or res < best[0]: best = (res, l, N, K)
    return best


def corr(M):
    d = np.sqrt(np.clip(np.diag(M), 1e-30, None)); return M / np.outer(d, d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--products", default="15e015ti,11e001ci")
    ap.add_argument("--obs", default=DATA + "/obs.npz")
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    D = dict(np.load(a.obs, allow_pickle=True)); px = pd.read_csv(ROOT / "outputs/e12/pixels.csv"); summ = []
    for p in a.products.split(","):
        ix = np.flatnonzero(np.asarray(D["product"]) == p); lens = pd.Series([len(D["wl"][i]) for i in ix])
        ref = ix[int(np.flatnonzero(lens.values == lens.mode().iloc[0])[0])]; wl0 = np.asarray(D["wl"][ref], float)
        used = set(zip(px[px["product"] == p].line, px[px["product"] == p]["sample"]))
        ix_v = np.array([i for i in ix if (D["line"][i], D["sample"][i]) not in used])
        Y = cube(D, ix_v, wl0); keep = wl0 >= 1.3; Y = Y[:, :, keep]; wl = wl0[keep]; nb = wl.size
        sg = np.median(np.vstack([np.interp(wl, D["wl"][i], D["sigma"][i]) for i in ix]), 0)
        # second-difference (eq. sigma) on the same grid, along lines
        d2 = (Y[1:-1] - 0.5 * (Y[:-2] + Y[2:])).reshape(-1, nb); d2 = d2[np.all(np.isfinite(d2), 1)]
        med = np.median(d2, 0); mad = 1.4826 * np.median(np.abs(d2 - med), 0); d2 = d2[np.all(np.abs(d2 - med) < 6 * mad, 1)]
        s_scat = 1.4826 / np.sqrt(1.5) * np.median(np.abs(d2 - np.median(d2, 0)), 0); R2 = np.corrcoef(d2.T)
        res = {}
        for dname, axes in (("line", (0,)), ("sample", (1,)), ("pooled", (0, 1))):
            G, w = [], []
            for h in H:
                A = np.vstack([lag_diffs(Y, h, ax) for ax in axes]); G.append(0.5 * A.T @ A / len(A)); w.append(len(A))
            G = np.array(G); w = np.array(w, float); r, l, N, K = fit(G, w, H)
            res[dname] = dict(G=G, w=w, N=N, K=K, l=l, rss=r)
            np.savez(out / f"vario_{p}_{dname}.npz", wl=wl, h=np.array(H), G=G, w=w, N=N, K=K, l=l, s_scat=s_scat, sigma=sg, R2=R2)
            tot = np.trace(G[-1]); RN = corr(N); RK = corr(K)
            row = dict(product=p, direction=dname, n_pairs_h1=int(w[0]), ell=l, rel_rss=r / np.mean([np.sum(g ** 2) for g in G]),
                       nugget_frac_of_G1=float(np.trace(N) / np.trace(G[0])), nugget_frac_of_G8=float(np.trace(N) / np.trace(G[-1])),
                       sqrtN_over_sscat_med=float(np.median(np.sqrt(np.clip(np.diag(N), 0, None)) / s_scat)),
                       sqrtN_over_sigma_med=float(np.median(np.sqrt(np.clip(np.diag(N), 0, None)) / sg)),
                       sscat_over_sigma_med=float(np.median(s_scat / sg)),
                       adjcorr_N=float(np.median(np.diag(RN, 1))), adjcorr_K=float(np.median(np.diag(RK, 1))), adjcorr_d2=float(np.median(np.diag(R2, 1))),
                       rankN_90=int(np.searchsorted(np.cumsum(np.sort(np.linalg.eigvalsh(N))[::-1]) / max(np.trace(N), 1e-30), 0.9) + 1),
                       G1_over_G8=float(np.trace(G[0]) / tot))
            # adjacent-band correlation of the total scale matrix Omega_new = Ds R_N Ds + Dc^2 + floor^2 I
            Ds = np.diag(s_scat); rest = np.clip(sg ** 2 - s_scat ** 2, 0, None); Om = Ds @ RN @ Ds + np.diag(rest)
            row["adjcorr_Omega_new"] = float(np.median(np.diag(corr(Om), 1)))
            row["adjcorr_Omega_old"] = float(np.median(np.diag(R2, 1)))
            summ.append(row)
        print(p, "done", flush=True)
    S = pd.DataFrame(summ); S.to_csv(out / "summary.csv", index=False, float_format="%.4g"); print(S.round(3).T.to_string())
