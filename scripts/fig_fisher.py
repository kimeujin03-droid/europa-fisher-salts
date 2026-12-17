"""Chapter 4 figures for the Fisher-information results (12/11).
  fig_fisher_shares : (a) remaining share of each salt's information, 18 observations; (b) recovery of tr(I_eff) when a
                      nuisance group is removed from the nuisance space
  fig_fisher_eigen  : (a) eigenvalue spectrum of I_eff (share of the trace), 18 observations; (b, c) eigenvector loadings of
                      the two representative observations (median over pixels, sign aligned)
  fig_fisher_qt     : local information Q = KL/n versus the paired-injection contrast T(f), same pixels
    python scripts/fig_fisher.py"""
import pickle, sys
from pathlib import Path
import os
import numpy as np, pandas as pd
SFX = os.environ.get("ENVD_SFX", "")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from figstyle import plt, save, LC, TC, INK, MUTED, GRID, FULL  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
O = ROOT / "outputs"; FIG = ROOT / "figures"
SALTS = ["hexahydrite", "epsomite", "bloedite", "mirabilite", "magnesium_chloride_hexahydrate", "magnesium_chloride_tetrahydrate"]
LAB = ["hexahydrite", "epsomite", "bloedite", "mirabilite", r"MgCl$_2$·6H$_2$O", r"MgCl$_2$·4H$_2$O"]
REPS = ("15e015ti", "11e001ci")
V = pd.read_csv(O / "verdict/verdicts.csv").set_index("product"); HEMI = V["hemi"].to_dict()


def col(p): return LC if HEMI[p] == "L" else TC


def fig_shares():
    R = pd.read_csv(O / f"fisher_all{SFX}/salt_shares.csv"); R = R[R.noise == "diag-t"]
    M = R.groupby(["product", "salt"]).share_remain.median().unstack()[SALTS] * 100
    K = pd.read_csv(O / f"fisher_all{SFX}/obs_summary_v2.csv", index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw=dict(width_ratios=[1.6, 1.1], wspace=0.3))
    a = ax[0]; rng = np.random.default_rng(2)
    a.axvspan(3.5, 5.5, color=GRID, alpha=0.35, lw=0)
    for p, r in M.iterrows():
        x = np.arange(6) + rng.uniform(-0.18, 0.18)
        rep = p in REPS
        a.scatter(x, r.values, s=22 if rep else 11, facecolor=col(p) if rep else "white", edgecolor=col(p), lw=0.9, zorder=3 if rep else 2)
    med = M.median()
    a.hlines(med.values, np.arange(6) - 0.32, np.arange(6) + 0.32, color=INK, lw=1.2, zorder=4)
    a.set_yscale("log"); a.set_xticks(range(6)); a.set_xticklabels(LAB, rotation=20, ha="right"); a.set_xlim(-0.6, 5.6)
    a.set_ylabel("remaining information (% of salt total)"); a.set_title("(a) information left after background + mismatch", loc="left")
    a.text(4.5, 0.035, "chlorides", ha="center", color=MUTED, fontsize=7); a.text(1.5, 0.035, "sulfates", ha="center", color=MUTED, fontsize=7)
    a.set_ylim(0.02, 10)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=LC, label="leading"), plt.Line2D([], [], marker="o", ls="", mfc="white", mec=TC, label="trailing"),
         plt.Line2D([], [], marker="o", ls="", mfc=MUTED, mec=MUTED, ms=6, label="representative"), plt.Line2D([], [], color=INK, label="median of 18")]
    a.legend(handles=h, loc="upper left", ncol=2)
    b = ax[1]; groups = [("rec_comp", "ice / SAO\nratio"), ("rec_phys", "ice physical\nstate"), ("rec_nuis", "nuisance\n(s, a$_0$, a$_1$)")]
    for gi, (c, _) in enumerate(groups):
        for p, v in K[c].items():
            b.scatter(gi + rng.uniform(-0.16, 0.16), v, s=22 if p in REPS else 11, facecolor=col(p) if p in REPS else "white", edgecolor=col(p), lw=0.9, zorder=3)
        b.hlines(K[c].median(), gi - 0.3, gi + 0.3, color=INK, lw=1.2, zorder=4)
    b.axhline(1, color=MUTED, lw=0.7, ls=":")
    b.set_yscale("log"); b.set_xticks(range(3)); b.set_xticklabels([g[1] for g in groups]); b.set_xlim(-0.6, 2.6); b.set_ylim(0.8, 25)
    b.set_ylabel(r"tr($I_{\rm eff}$) gain when group is removed (×)"); b.set_title("(b) which nuisance group takes the information", loc="left")
    save(fig, FIG / "fig_fisher_shares")


def fig_eigen():
    K = pd.read_csv(O / f"fisher_all{SFX}/obs_info.csv"); K = K[K.noise == "diag-t"]
    ev = [f"ev{i}" for i in range(1, 7)]
    S = K[ev].div(K[ev].sum(axis=1), axis=0) * 100; S["product"] = K["product"].values
    E = S.groupby("product")[ev].median()  # per-pixel shares, then median over pixels (same as Table A2 top-3)
    Vv = pickle.load(open(O / f"fisher_h1{SFX}/eff_eigvecs.pkl", "rb"))
    fig = plt.figure(figsize=(FULL, 2.55)); gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1], wspace=0.62)
    a = fig.add_subplot(gs[0])
    for p, r in E.iterrows():
        rep = p in REPS
        a.plot(range(1, 7), r.values, color=col(p), lw=1.6 if rep else 0.7, alpha=1 if rep else 0.55, marker="o" if rep else None, ms=3.5, zorder=3 if rep else 2)
    a.set_yscale("log"); a.set_xticks(range(1, 7)); a.set_xlabel("eigenvalue rank"); a.set_ylabel("share of tr($I_{\\rm eff}$) (%)")
    a.set_title("(a) eigenvalue spectrum, 18 obs.", loc="left")
    a.legend(handles=[plt.Line2D([], [], color=LC, label="leading"), plt.Line2D([], [], color=TC, label="trailing"),
                      plt.Line2D([], [], color=MUTED, lw=1.6, marker="o", ms=3.5, label="representative")], loc="lower left")
    cmap = plt.get_cmap("RdBu_r")
    for k, p in enumerate(REPS):
        Vs = [v["V"] for v in Vv if v["product"] == p and v["noise"] == "diag-t" and v["nuisance"] == "bg+err"]
        L = np.zeros((6, 6))
        for j in range(6):
            vv = np.array([x[:, j] * np.sign(x[np.argmax(np.abs(x[:, j])), j]) for x in Vs]); L[:, j] = np.median(vv, 0)
        b = fig.add_subplot(gs[k + 1]); im = b.imshow(L, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        for i in range(6):
            for j in range(6):
                if abs(L[i, j]) >= 0.25: b.text(j, i, f"{L[i, j]:+.2f}".replace("+0.", "+.").replace("-0.", "\u2212."), ha="center", va="center", fontsize=5.8, color="white" if abs(L[i, j]) > 0.6 else INK)
        b.set_xticks(range(6)); b.set_xticklabels([f"v{j+1}" for j in range(6)])
        b.set_yticks(range(6)); b.set_yticklabels(LAB if k == 0 else [""] * 6, fontsize=6.8)
        b.tick_params(top=False, right=False, length=0)
        b.set_title(f"({'bc'[k]}) eigenvectors, {p}", loc="left", color=col(p))
    cb = fig.colorbar(im, ax=fig.axes[1:], fraction=0.03, pad=0.02); cb.set_label("loading", fontsize=7); cb.ax.tick_params(labelsize=6.5, direction="in")
    save(fig, FIG / "fig_fisher_eigen")


def fig_qt():
    C = pd.read_csv(O / "mismatch/cells.csv"); W = C.pivot_table(index=["product", "k"], columns=["f", "tau"], values="G")
    K = pd.read_csv(O / "fisher_h1/local_kl.csv"); K = K[(K.noise == "diag-t") & (K.nuisance == "bg+err")]
    nb = {"15e015ti": 91, "11e001ci": 93}
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
    for a, p in zip(ax, REPS):
        for f, mk in ((0.1, "o"), (0.3, "s")):
            q = K[(K["product"] == p) & (K.f == f)].set_index("k")["KL_eff"] / nb[p]
            T = (W.loc[p][(f, 1)] - W.loc[p][(0.0, 1)]).reindex(q.index)
            r = spearmanr(q, T)[0]
            a.scatter(q, T, s=16, marker=mk, facecolor=col(p) if f == 0.3 else "white", edgecolor=col(p), lw=0.9, label=f"f = {f}  (ρ = {r:.2f})")
        a.axhline(0, color=MUTED, lw=0.6, ls=":")
        a.set_xscale("log"); a.set_xlabel(r"local information $Q = D_{\rm KL}/n$ (nat band$^{-1}$)")
        a.set_title(f"({'ab'[REPS.index(p)]}) {p}", loc="left", color=col(p)); a.legend(loc="upper left")
    ax[0].set_ylabel(r"$T(f) = G(f,1) - G(0,1)$ (nat band$^{-1}$)")
    save(fig, FIG / "fig_fisher_qt")


if __name__ == "__main__":
    fig_shares(); fig_eigen()
    if not SFX: fig_qt()
    print("ok")
