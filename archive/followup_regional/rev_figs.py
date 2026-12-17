"""Review figures (12/10): observation covariates of S_obs; f_salt histograms against the Beta(1,4) prior.
    python scripts/rev_figs.py [fig_covariates fig_fsalt]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import beta
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import plt, LC, TC, INK, MUTED, GRID, FULL, save  # noqa: E402
ROOT = Path(__file__).resolve().parents[2]; FIG = ROOT / "figures"; OUT = ROOT / "outputs"


def fig_covariates():
    d = pd.read_csv(OUT / "verdict/conditions.csv"); d["tube"] = d["product"].str.endswith("ti")
    P = [("nband", "spectral channels"), ("pha", "phase angle (°)"), ("inc", "incidence angle (°)"), ("lst", "local solar time (h)"), ("f_PPR", r"$f_{PPR}$")]
    fig, ax = plt.subplots(1, 5, figsize=(FULL, 2.35), sharey=True, gridspec_kw=dict(wspace=0.08))
    for a, (k, lab) in zip(ax, P):
        a.axhline(0, color=INK, lw=0.6); a.axhline(d.S_lab.iloc[0], color=MUTED, lw=0.8, ls="--")
        for h, col in (("L", LC), ("T", TC)):
            for tb, mk in ((False, "o"), (True, "^")):
                s = d[(d.hemi == h) & (d.tube == tb)]
                for _, r in s.iterrows(): a.plot([r[k], r[k]], [r.lo95, r.hi95], color=col, lw=0.9, alpha=0.4)
                a.scatter(s[k], s.S_obs, marker=mk, s=22, color="white" if tb else col, edgecolors=col, linewidths=1.0, zorder=3)
        for p in ("15e015ti", "11e001ci"):
            r = d[d["product"] == p].iloc[0]
            a.scatter(r[k], r.S_obs, s=70, facecolors="none", edgecolors=INK, linewidths=0.9, zorder=4)
        a.set_xlabel(lab); a.locator_params(axis="x", nbins=4)
    ax[0].set_ylabel(r"$S^{obs}$ (nat band$^{-1}$)")
    h = [plt.Line2D([], [], marker="o", ls="", color=LC, label="leading, image"), plt.Line2D([], [], marker="^", ls="", color=LC, mfc="white", label="leading, tube"),
         plt.Line2D([], [], marker="o", ls="", color=TC, label="trailing, image"), plt.Line2D([], [], marker="^", ls="", color=TC, mfc="white", label="trailing, tube"),
         plt.Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=8, label="representative (15e015ti, 11e001ci)"),
         plt.Line2D([], [], ls="--", color=MUTED, label="$S_{ice}$")]
    fig.legend(handles=h, loc="lower center", ncol=6, columnspacing=1.0, handletextpad=0.3, bbox_to_anchor=(0.5, 0.98))
    save(fig, FIG / "fig_covariates")


def fig_fsalt():
    px = pd.read_csv(OUT / "e12/pixels.csv"); x = np.linspace(0, 0.95, 300); b = np.linspace(0, 0.6, 25)
    fig, ax = plt.subplots(1, 2, figsize=(FULL * 0.85, 2.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    for a, (p, col, nm) in zip(ax, (("15e015ti", LC, "leading"), ("11e001ci", TC, "trailing"))):
        v = px[px["product"] == p]["E1_f_salt"].values
        a.hist(v, bins=b, density=True, color=col, alpha=0.8, lw=0, rwidth=0.9)
        a.plot(x, beta(1, 4).pdf(x), color=INK, lw=1, ls="--", label="prior Beta(1, 4)")
        a.axvline(0.2, color="#7a7a7a", lw=0.7, ls=":"); a.axvline(np.median(v), color=col, lw=1.2, label=f"median {np.median(v):.2f}")
        a.set_xlim(0, 0.6); a.set_xlabel(r"$f_{salt}$ (E1 MAP)"); a.set_title(f"{p} ({nm}), n = {v.size}", color=col, loc="left"); a.legend(loc="upper right")
        sd = np.std(v); iqr = np.subtract(*np.percentile(v, [75, 25])); print(p, "median", round(np.median(v), 3), "IQR", round(iqr, 3), "sd", round(sd, 3), "frac<0.01", round(np.mean(v < 0.01), 3))
    print("prior IQR", round(beta(1, 4).ppf(.75) - beta(1, 4).ppf(.25), 3), "prior sd", round(beta(1, 4).std(), 3), "prior median", round(beta(1, 4).median(), 3))
    ax[0].set_ylabel("density")
    save(fig, FIG / "fig_fsalt_prior")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["fig_covariates", "fig_fsalt"]: globals()[f](); print("ok", f)
