"""Matrix-variogram diagnostics (12/11 evening): (a) mean diagonal of Gamma_hat(h) in units of the second-difference
noise variance s_scat^2, by direction; (b) adjacent-band correlation of Gamma_hat(h) and of the second differences.
    python scripts/fig_variogram.py"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from figstyle import plt, save, LC, TC, MUTED, FULL  # noqa: E402
O = ROOT / "outputs/variogram"
def corr(M): d = np.sqrt(np.clip(np.diag(M), 1e-30, None)); return M / np.outer(d, d)
fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.3), gridspec_kw=dict(wspace=0.38))
for p, c, nm in (("15e015ti", LC, "15e015ti (tube)"), ("11e001ci", TC, "11e001ci (image)")):
    for dn, ls, mk in (("line", "-", "o"), ("sample", "--", "s")):
        Z = np.load(O / f"vario_{p}_{dn}.npz"); h = Z["h"]; s2 = np.mean(Z["s_scat"] ** 2)
        y = [np.trace(g) / len(Z["s_scat"]) / s2 for g in Z["G"]]
        ax[0 if p == "15e015ti" else 1].plot(h, y, ls, marker=mk, ms=3.5, color=c, label=f"{dn}")
        ax[2].plot(h, [np.median(np.diag(corr(g), 1)) for g in Z["G"]], ls, marker=mk, ms=3.5, color=c, label=f"{nm}, {dn}")
    ax[2].axhline(float(np.median(np.diag(Z["R2"], 1))), color=c, lw=0.8, ls=":")
for k, (a, t) in enumerate(zip(ax[:2], ("15e015ti (tube)", "11e001ci (image)"))):
    a.set_title(t); a.set_xlabel("lag h (pixels)"); a.set_ylabel(r"mean diag $\hat\Gamma(h)$ / $s_{\rm scat}^2$"); a.axhline(1, color=MUTED, lw=0.7, ls=":")
    a.legend(loc="center right" if k == 0 else "upper left"); a.set_ylim(bottom=0)
ax[2].set_xlabel("lag h (pixels)"); ax[2].set_ylabel("adjacent-band correlation"); ax[2].set_title(r"band correlation of $\hat\Gamma(h)$")
ax[2].legend(loc="upper center", bbox_to_anchor=(-0.95, -0.3), ncol=4, fontsize=6.5); ax[2].set_ylim(-0.1, 1.05)
for a in ax: a.set_xticks([1, 2, 3, 4, 6, 8])
save(fig, ROOT / "figures/fig_variogram")
