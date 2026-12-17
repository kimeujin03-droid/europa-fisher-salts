"""Reference-model (H0) MAP fits of the two representative observations: observed vs. fitted spectra and
residuals in sigma units, at the saved full-band MAP states (outputs/e12/phi.npz; no refitting).
The Fisher information of the paper is evaluated at these states.
    python scripts/fig_fit_h0.py"""
import sys
from pathlib import Path
import os
import numpy as np, pandas as pd
SFX = os.environ.get("ENVD_SFX", "")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from figstyle import plt, LC, TC, INK, MUTED, FULL, save  # noqa: E402
from envd.model import Problem  # noqa: E402
D = np.load(DATA + "/obs.npz", allow_pickle=True); TP = np.load(DATA + "/tprior3.npz", allow_pickle=True)
ph = np.load(ROOT / f"outputs/e12{SFX}/phi.npz"); idx = {int(i): k for k, i in enumerate(ph["i"])}
BANDS = [(1.48, 1.56, "1.5"), (1.63, 1.67, "1.65"), (1.93, 2.07, "2.0"), (2.20, 2.30, "")]
G = np.round(np.arange(1.30, 2.501, 0.01), 3)
fig, ax = plt.subplots(2, 2, figsize=(FULL, 4.3), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1], hspace=0.06, wspace=0.18))
rows = []
for j, (p, col) in enumerate((("15e015ti", LC), ("11e001ci", TC))):
    Y, F, R = [], [], []
    for i in [i for i in idx if D["product"][i] == p]:
        P = Problem(h="H0", wl=D["wl"][i], y=D["y"][i], sigma=D["sigma"][i], inc=float(D["inc"][i]), emi=float(D["emi"][i]),
                    ls=bool(D["ls"][i]), Tsamp=TP["Tsamp"][i])
        f = P.predict(ph["x0"][idx[i]][None])[0]
        put = lambda v: np.interp(G, P.wl, v, left=np.nan, right=np.nan)
        Y.append(put(P.y)); F.append(put(f)); R.append(put((P.y - f) / P.sg))
    Y, F, R = map(np.array, (Y, F, R))
    for lo, hi, _ in BANDS:
        for a in ax[:, j]: a.axvspan(lo, hi, color="#ececec", lw=0, zorder=0)
    a = ax[0, j]
    a.fill_between(G, *np.nanpercentile(Y, [16, 84], 0), color=INK, alpha=0.12, lw=0, label="observed 16–84%")
    a.plot(G, np.nanmedian(Y, 0), color=INK, lw=1.6, label="observed (median)")
    a.plot(G, np.nanmedian(F, 0), color=col, lw=1.1, ls="--", label="reference-model fit")
    a.set_title(f"{p} ({'leading' if j == 0 else 'trailing'}, {len(Y)} pixels)", color=col, loc="left")
    b = ax[1, j]; m = np.nanmean(R, 0)
    b.fill_between(G, *np.nanpercentile(R, [16, 84], 0), color=col, alpha=0.15, lw=0, label="pixel 16–84%")
    b.axhline(0, color=INK, lw=0.6); b.plot(G, m, color=col, lw=1.2, label="mean")
    b.set_xlabel("Wavelength (µm)")
    ok = np.isfinite(m); big = np.argsort(-np.abs(np.where(ok, m, 0)))[:4]
    rows.append(dict(product=p, npix=len(Y), mean_abs_resid=np.nanmean(np.abs(m)), rms_pix=np.sqrt(np.nanmean(R ** 2)),
                     within05=float(np.mean(np.abs(m[ok]) <= 0.5)), largest=", ".join(f"{G[q]:.2f}:{m[q]:+.2f}" for q in sorted(big))))
ax[0, 0].set_ylabel("I/F"); ax[1, 0].set_ylabel(r"residual ($\sigma$)")
ax[0, 0].legend(loc="upper right", bbox_to_anchor=(1, 0.78), fontsize=7); ax[1, 0].legend(loc="lower left", fontsize=7)
yl = max(abs(np.array(ax[1, 0].get_ylim())).max(), abs(np.array(ax[1, 1].get_ylim())).max())
for b in ax[1]: b.set_ylim(-yl, yl)
for lo, hi, lab in BANDS[:3]:
    ax[0, 0].text((lo + hi) / 2, ax[0, 0].get_ylim()[1], lab + " µm", rotation=90, va="top", ha="center", fontsize=6, color=MUTED)
save(fig, ROOT / "figures/fig_fit_h0")
print(pd.DataFrame(rows).round(3).to_string())
