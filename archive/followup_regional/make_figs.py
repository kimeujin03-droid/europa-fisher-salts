"""Figures for the composition-environment paper (English labels, Inter, boxed axes, ticks inward).
    python scripts/make_figs.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import plt, LC, TC, INK, MUTED, GRID, FULL, save  # noqa: E402
ROOT = Path(__file__).resolve().parents[2]; FIG = ROOT / "figures"; OUT = ROOT / "outputs"
E3DIR = "e3_h1common"  # 12/11: common-prior H1 states (was e3_common)
SALT_GROUPS = {"Mg sulfate": ["hexahydrite", "epsomite"], "Na sulfate": ["bloedite", "mirabilite"],
               "Mg chloride": ["magnesium_chloride_hexahydrate", "magnesium_chloride_tetrahydrate"]}


def fig_e3():
    S = pd.read_csv(OUT / E3DIR / "summary.csv", index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.8), gridspec_kw=dict(width_ratios=[1, 1.7], wspace=0.35))
    M = np.array([[S.loc["S_LL", "mean"], S.loc["S_LT", "mean"]], [S.loc["S_TL", "mean"], S.loc["S_TT", "mean"]]])
    lim = np.abs(M).max() * 1.1
    im = ax[0].imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for (r, c), v in np.ndenumerate(M):
        ax[0].text(c, r, f"{v:+.3f}", ha="center", va="center", color="white" if abs(v) > 0.6 * lim else INK, fontsize=9)
    ax[0].set_xticks([0, 1], ["leading\nenvironment", "trailing\nenvironment"]); ax[0].set_yticks([0, 1], ["leading\ncomposition", "trailing\ncomposition"])
    ax[0].tick_params(length=0); ax[0].set_title("(a) Support $S_{XY}$ under $C_0$", loc="left")
    cb = fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.04); cb.ax.tick_params(direction="in", labelsize=6.5); cb.outline.set_linewidth(0.5)
    keys = [("dEL", r"$\Delta E_L$"), ("dET", r"$\Delta E_T$"), ("dcomp", r"$\Delta_{comp}$"), ("denv", r"$\Delta_{env}$"), ("inter", "$I$")]
    vals = [S.loc[k, "mean"] for k, _ in keys]; lo = [S.loc[k, "lo95"] for k, _ in keys]; hi = [S.loc[k, "hi95"] for k, _ in keys]
    R = pd.read_csv(OUT / E3DIR / "residual.csv", index_col=0)
    for k, lab in (("dS_obs", r"$\Delta S_{LT}$"), ("R", "$R$")):
        keys.append((k, lab)); vals.append(R.loc[k, "mean"]); lo.append(R.loc[k, "lo95"]); hi.append(R.loc[k, "hi95"])
    x = np.arange(len(keys)); a = ax[1]
    face = ["#4d4d4d", "#4d4d4d", "#9a9a9a", "#9a9a9a", "white", "white", "white"]
    edge = ["#4d4d4d", "#4d4d4d", "#9a9a9a", "#9a9a9a", "#4d4d4d", INK, INK]
    a.bar(x, vals, width=0.55, color=face, edgecolor=edge, linewidth=1.0, hatch=[None, None, None, None, "////", None, None])
    a.errorbar(x, vals, yerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
    a.axhline(0, color=INK, lw=0.6); a.set_xticks(x, [l for _, l in keys]); a.set_ylabel("support difference (nat band$^{-1}$)")
    a.axvline(4.5, color=GRID, lw=0.8, ls=":")
    yt = a.get_ylim()[1]
    for xc, t in ((0.5, "environment swap"), (2.5, "Shapley"), (5.5, "observed")):
        a.text(xc, yt, t, ha="center", va="bottom", fontsize=6.5, color=MUTED)
    a.set_title("(b) Environment swap, decomposition and residual (95% CI)", loc="left", pad=12)
    save(fig, FIG / "fig_e3_decomposition")


def fig_verdicts():
    V = pd.read_csv(OUT / "verdict/verdicts.csv").sort_values("lonW")
    sup = V.verdict_lab.str.startswith("추가") if "verdict_lab" in V else V.lo95_vs_lab > 0
    fig, ax = plt.subplots(figsize=(FULL, 2.7))
    ax.axvspan(180, 360, color="#f4f4f4", lw=0, zorder=0)
    ax.axhline(0, color=INK, lw=0.6, zorder=1)
    ax.axhline(V.S_lab.iloc[0], color=MUTED, lw=0.8, ls="--", zorder=1)
    for _, r in V.iterrows():
        col = LC if r.hemi == "L" else TC
        ax.plot([r.lonW, r.lonW], [r.lo95, r.hi95], color=col, lw=1.0, alpha=0.45, solid_capstyle="round", zorder=2)
        ax.scatter(r.lonW, r.S_obs, s=34, color=col if r.f_PPR > 0 else "white", edgecolors=col, linewidths=1.2, zorder=3)
    lab = set(V[sup]["product"]) | {"15e015ti", "11e001ci"}
    for _, r in V[V["product"].isin(lab)].iterrows():
        if r["product"] in ("15e015ti", "11e001ci"):
            ax.annotate(r["product"], (r.lonW, r.S_obs), xytext=(-7, 0), textcoords="offset points", ha="right", va="center", fontsize=6.5, color=INK)
        else:
            ax.annotate(r["product"], (r.lonW, r.hi95), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.text(3, V.S_lab.iloc[0], " lab pure-ice support $S_{ice}$", fontsize=6.5, color=MUTED, va="bottom")
    ax.set_xlim(0, 360); ax.set_xticks(range(0, 361, 45))
    lo, hi = V.lo95.min(), V.hi95.max(); ax.set_ylim(lo - 0.12, hi + 0.15)
    ax.set_xlabel("West longitude (°)"); ax.set_ylabel(r"$S_p = \overline{G}_p - m_{0,p}$ (nat band$^{-1}$)")
    ax.text(90, ax.get_ylim()[1] - 0.02, "leading hemisphere", color=LC, ha="center", va="top", fontsize=7.5)
    ax.text(270, ax.get_ylim()[1] - 0.02, "trailing hemisphere", color=TC, ha="center", va="top", fontsize=7.5)
    h = [plt.Line2D([], [], marker="o", ls="", mfc=MUTED, mec=MUTED, label="PPR thermal map overlap"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, label="no PPR overlap")]
    ax.legend(handles=h, loc="lower right", ncol=2, fontsize=6.5, handletextpad=0.2)
    save(fig, FIG / "fig_e2_verdicts")


def fig_e1_maps():
    px = pd.read_csv(OUT / "e12/pixels.csv")
    cols = [("E1_f_salt", "salt fraction $f_{salt}$", "viridis"), ("E1_T", "temperature (K)", "inferno"), ("E1_Dice", r"ice grain size (µm)", "cividis"),
            ("E1_c", "crystalline fraction $c$", "magma"), ("G", "held-out gain $G$", "RdBu_r")]
    prods = [("15e015ti", "15e015ti (leading)", LC), ("11e001ci", "11e001ci (trailing)", TC)]
    fig = plt.figure(figsize=(FULL, 4.3))
    gs = fig.add_gridspec(3, len(cols), height_ratios=[1, 1, 0.06], hspace=0.25, wspace=0.12)
    for j, (k, lab, cm) in enumerate(cols):
        v = px[k]; lo, hi = np.nanpercentile(v, [2, 98])
        if k == "G": lim = max(abs(lo), abs(hi)); lo, hi = -lim, lim
        for i, (p, pl, pc) in enumerate(prods):
            d = px[px["product"] == p]; a = fig.add_subplot(gs[i, j])
            sc = a.scatter(d["sample"], d["line"], c=d[k], cmap=cm, vmin=lo, vmax=hi, s=16, marker="s", linewidths=0)
            a.invert_yaxis(); a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal", adjustable="datalim"); a.set_facecolor("#f4f4f4")
            if j == 0: a.set_ylabel(pl, color=pc, fontsize=7.5)
            if i == 0: a.set_title(lab, fontsize=7.5)
        ca = fig.add_subplot(gs[2, j]); cb = fig.colorbar(sc, cax=ca, orientation="horizontal"); cb.ax.tick_params(labelsize=6.5, direction="in"); cb.outline.set_linewidth(0.5)
        cb.ax.locator_params(nbins=4)
    save(fig, FIG / "fig_e1_maps")


def fig_selection():
    px = pd.read_csv(OUT / "e12/pixels.csv"); prods = [("15e015ti", "15e015ti (leading)", LC), ("11e001ci", "11e001ci (trailing)", TC)]
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.3), sharey=True, gridspec_kw=dict(wspace=0.08))
    groups = ["SAO"] + list(SALT_GROUPS)
    for i, (p, nm, col) in enumerate(prods):
        d = px[px["product"] == p]
        sel = {"SAO": (d["E1_w_sao"] > 0.005).mean()}; frac = {"SAO": d["E1_w_sao"].median()}
        for g, mem in SALT_GROUPS.items():
            w = d[[f"E1_w_{m}" for m in mem]].sum(1); sel[g] = (w > 0.005).mean(); frac[g] = w.median()
        ax[i].barh(range(len(groups)), [sel[g] for g in groups], color=col, height=0.55)
        for y, g in enumerate(groups): ax[i].text(sel[g] + 0.02, y, f"{sel[g]:.0%}  (median {frac[g]:.2f})", va="center", fontsize=6.5, color=INK)
        ax[i].set_xlim(0, 1.62); ax[i].set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax[i].set_xlabel("fraction of pixels with $w > 0.005$")
        ax[i].set_title(nm, color=col, loc="left")
    ax[0].set_yticks(range(len(groups)), ["sulfuric acid hydrate"] + list(SALT_GROUPS)); ax[0].invert_yaxis()
    save(fig, FIG / "fig_e1_selection")


def fig_valid():
    sy = pd.read_csv(OUT / "valid/synthetic.csv"); lab = pd.read_csv(OUT / "e3/lab.csv", index_col=0); S = pd.read_csv(OUT / "e3/summary.csv", index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw=dict(wspace=0.28))
    order = ["ice", "h0", "inj0.1", "inj0.3"]; names = ["pure ice", "$H_0$ state", "+10% salt", "+30% salt"]
    for i, (p, nm) in enumerate((("15e015ti", "15e015ti (leading)"), ("11e001ci", "11e001ci (trailing)"))):
        d = sy[sy["product"] == p]; col = LC if i == 0 else TC
        m = np.array([d[d.kind == k]["G"].median() for k in order]); q1 = np.array([d[d.kind == k]["G"].quantile(0.25) for k in order]); q3 = np.array([d[d.kind == k]["G"].quantile(0.75) for k in order])
        x = np.arange(4) + (i - 0.5) * 0.2
        ax[0].errorbar(x, m, yerr=[m - q1, q3 - m], fmt="o", color=col, ms=4.5, elinewidth=1.1, capsize=0, label=nm)
    ax[0].axhline(0, color=INK, lw=0.6); ax[0].set_xticks(range(4), names); ax[0].set_ylabel("held-out gain $G$ (median, IQR)"); ax[0].legend(loc="upper left")
    ax[0].set_title("(a) Synthetic spectra at real pixels", loc="left")
    nm = {"H2O_endmember": "ice", "Mix_10pcentSAO": "10%", "Mix_25pcentSAO": "25%", "Mix_80pcentSAO": "80%", "SAO_endmember": "100%"}
    L = lab.loc[[k for k in nm if k in lab.index]]; thr = S.loc["tau95_C0", "mean"] - S.loc["m0_C0", "mean"]
    ax[1].bar(range(len(L)), L["S"], color=MUTED, width=0.55)
    ax[1].axhline(0, color=INK, lw=0.6); ax[1].axhline(thr, color=TC, lw=0.9, ls="--")
    ax[1].text(len(L) - 0.6, thr + 0.008, "95% $H_0$ threshold", ha="right", va="bottom", fontsize=6.5, color=TC)
    ax[1].set_ylim(min(L["S"].min(), 0) - 0.03, thr + 0.07)
    ax[1].set_xticks(range(len(L)), [nm[k] for k in L.index]); ax[1].set_xlabel("sulfuric acid hydrate (wt%)"); ax[1].set_ylabel("support $S$")
    ax[1].set_title("(b) Laboratory negative control (Hayes and Li)", loc="left")
    save(fig, FIG / "fig_validation")


def fig_conditions():
    d = pd.read_csv(OUT / "verdict/conditions.csv", index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for a, (k, lab) in zip(ax, (("nband", "number of spectral channels"), ("pha", "phase angle (°)"))):
        for h, col, nm in (("L", LC, "leading"), ("T", TC, "trailing")):
            s = d[d.hemi == h]
            a.errorbar(s[k], s.S_obs, yerr=[s.S_obs - s.lo95, s.hi95 - s.S_obs], fmt="o", color=col, ms=4, elinewidth=0.8, ecolor=GRID, label=nm)
        a.axhline(0, color=INK, lw=0.6); a.axhline(d.S_lab.iloc[0], color="#7a7a7a", lw=0.8, ls="--"); a.set_xlabel(lab)
    ax[0].set_ylabel(r"$S^{obs}$"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig_conditions.png"); fig.savefig(FIG / "fig_conditions.pdf"); plt.close(fig)


if __name__ == "__main__":  # noqa
    for f in sys.argv[1:] or ["fig_e1_maps", "fig_selection", "fig_verdicts", "fig_e3", "fig_valid", "fig_conditions"]:
        try: globals()[f](); print("ok", f)
        except Exception as e: print("skip", f, repr(e))
