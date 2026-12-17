"""Profile likelihood vs Fisher quadratic (outputs/profile_cu/profile.csv), 2 x 2 panels (rows: observations, cols: salts).
    python scripts/fig_profile.py"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import plt, LC, TC, INK, MUTED, GRID, FULL, save  # noqa: E402
SFX = os.environ.get("ENVD_SFX", "_cu")
ROOT = Path(__file__).resolve().parents[1]
R = pd.read_csv(ROOT / f"outputs/profile{SFX}/profile.csv")
SAL = [("epsomite", "epsomite"), ("magnesium_chloride_hexahydrate", r"MgCl$_2\cdot$6H$_2$O")]
fig, ax = plt.subplots(2, 2, figsize=(FULL, 4.4), sharex=True, gridspec_kw=dict(hspace=0.14, wspace=0.2))
for r, (p, col) in enumerate((("15e015ti", LC), ("11e001ci", TC))):
    for c, (s, lab) in enumerate(SAL):
        a = ax[r, c]
        for info, cc, nm in (("lik", col, "likelihood only"), ("prior", INK, "with estimation prior")):
            d = R[(R["product"] == p) & (R.salt == s) & (R["info"] == info)]; g = d.groupby("f")
            f = np.array(sorted(d.f.unique())) * 100
            a.fill_between(f, g.prof.quantile(0.16), g.prof.quantile(0.84), color=cc, alpha=0.13, lw=0)
            a.plot(f, g.prof.median(), color=cc, lw=1.6, label=f"profile, {nm}")
            a.plot(f, g.quad.median(), color=cc, lw=1.0, ls="--", label=f"Fisher quadratic, {nm}")
        for y, t in ((0.5, r"1$\sigma$"), (2.0, r"2$\sigma$")):
            a.axhline(y, color=MUTED, lw=0.6, ls=":"); a.text(30, y, t, ha="right", va="bottom", fontsize=6, color=MUTED)
        a.set_ylim(0, 6 if c == 0 else 22); a.set_xlim(0, 30)
        a.set_title(f"({'abcd'[2 * r + c]}) {p}, {lab}", loc="left", color=col)
        if c == 0: a.set_ylabel(r"$\Lambda(f)$ (log-likelihood ratio)")
        if r == 1: a.set_xlabel("salt volume fraction f (%)")
ax[0, 0].legend(loc="upper left", fontsize=6.3)
save(fig, ROOT / "figures/fig_profile"); print("ok")
