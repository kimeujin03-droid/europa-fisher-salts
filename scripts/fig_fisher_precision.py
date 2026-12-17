"""Remaining salt information vs the precision of constraints on temperature, grain sizes and crystallinity (review round 4).
    python scripts/fig_fisher_precision.py"""
import sys
from pathlib import Path
import os
import numpy as np, pandas as pd
SFX = os.environ.get("ENVD_SFX", "")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import plt, INK, MUTED, GRID, FULL, save  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
M = pd.read_csv(ROOT / f"outputs/fisher_precision{SFX}/obs_median.csv"); M = M[M["mode"] == "none"]
ref = M[M.group.isin(["lik", "prior"])].groupby("group")[["remain", "sul", "chl"]].median() * 100
G = {"T": ("temperature", "#6b6b6b", "s", ":"), "c": ("crystallinity", "#E69F00", "^", "--"), "D": ("grain sizes", "#009E73", "o", "-."),
     "Dc": ("grain sizes + crystallinity", "#0072B2", "D", "-"), "DcT": ("all three", "#262626", "o", "-")}
fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.5), gridspec_kw=dict(wspace=0.32))
for a, col, title in zip(ax, ("remain", "sul", "chl"), ("(a) all six salts", "(b) sulfates", "(c) Mg chlorides")):
    for g, (lab, c, mk, ls) in G.items():
        d = M[M.group == g].groupby("t")[col]; med = d.median() * 100; q1, q3 = d.quantile(0.25) * 100, d.quantile(0.75) * 100
        if g in ("DcT",): a.fill_between(med.index, q1, q3, color=c, alpha=0.12, lw=0)
        a.plot(med.index, med.values, color=c, ls=ls, marker=mk, ms=3, label=lab)
    a.axhline(ref.loc["lik", col], color=MUTED, lw=0.7, ls=(0, (1, 2))); a.axhline(ref.loc["prior", col], color=INK, lw=0.7, ls=(0, (4, 2)))
    if SFX: a.axvline(10, color=GRID, lw=0.8, ls="--")
    a.axvline(1, color=GRID, lw=0.8)
    a.set_xscale("log"); a.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"]); a.set_xlabel(r"precision level $t$" + ("\n" + r"($\sigma_{\ln D}=1/t$, $\sigma_c=0.2/t$, $\sigma_T=\sigma_{T,\rm th}/t$)" if SFX else r" ($\sigma=\sigma_{\rm prior}/t$)"), fontsize=7)
    a.set_title(title, loc="left"); a.set_ylim(0, None)
ax[0].set_ylabel("remaining information (%)")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.2))
save(fig, ROOT / "figures/fig_fisher_precision")
print(ref.round(2))
