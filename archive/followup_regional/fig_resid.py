"""Fit residuals of H0 and H1 across the analysis range for the two representative observations,
with the diagnostic absorption bands shaded (pixel sample of outputs/e12, full-band MAP fits).
    python scripts/fig_resid.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from figstyle import plt, LC, TC, INK, MUTED, GRID, FULL, save  # noqa: E402
from envd.model import Problem  # noqa: E402
D = np.load(DATA + "/obs.npz", allow_pickle=True); TP = np.load(DATA + "/tprior3.npz", allow_pickle=True)
ph = np.load(ROOT / "outputs/e12/phi.npz"); idx = {int(i): k for k, i in enumerate(ph["i"])}

BANDS = [(1.48, 1.56, "1.5 ice/hydrate"), (1.63, 1.67, "1.65 cryst. ice"), (1.93, 2.07, "2.0 ice/hydrate"), (2.20, 2.30, "")]
GRID_WL = np.round(np.arange(1.30, 2.501, 0.01), 3)
rows = []
fig, ax = plt.subplots(2, 2, figsize=(FULL, 4.3), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1], hspace=0.06, wspace=0.18))
for j, (p, col) in enumerate((("15e015ti", LC), ("11e001ci", TC))):
    R0, R1, Y, F0, F1 = [], [], [], [], []
    for i in [i for i in idx if D["product"][i] == p]:
        kw = dict(wl=D["wl"][i], y=D["y"][i], sigma=D["sigma"][i], inc=float(D["inc"][i]), emi=float(D["emi"][i]), ls=bool(D["ls"][i]), Tsamp=TP["Tsamp"][i])
        P0, P1 = Problem(h="H0", **kw), Problem(h="H1", **kw); k = idx[i]
        f0, f1 = P0.predict(ph["x0"][k][None])[0], P1.predict(ph["x1"][k][None])[0]
        put = lambda v: np.interp(GRID_WL, P0.wl, v, left=np.nan, right=np.nan)
        Y.append(put(P0.y)); F0.append(put(f0)); F1.append(put(f1)); R0.append(put((P0.y - f0) / P0.sg)); R1.append(put((P0.y - f1) / P0.sg))
    Y, F0, F1, R0, R1 = map(np.array, (Y, F0, F1, R0, R1))
    for lo, hi, lab in BANDS:
        for a in ax[:, j]: a.axvspan(lo, hi, color="#ececec", lw=0, zorder=0)
    ax[0, j].plot(GRID_WL, np.nanmedian(Y, 0), color=INK, lw=1.6, label="observed")
    ax[0, j].plot(GRID_WL, np.nanmedian(F0, 0), color=MUTED, lw=1, ls="--", label="H0 fit")
    ax[0, j].plot(GRID_WL, np.nanmedian(F1, 0), color=col, lw=1, label="H1 fit")
    ax[0, j].set_title(p + (" (leading)" if j == 0 else " (trailing)"), color=col, loc="left")
    m0, m1 = np.nanmean(R0, 0), np.nanmean(R1, 0)
    ax[1, j].axhline(0, color=INK, lw=0.6)
    ax[1, j].plot(GRID_WL, m0, color=MUTED, lw=1, ls="--", label="H0"); ax[1, j].plot(GRID_WL, m1, color=col, lw=1.2, label="H1")
    ax[1, j].set_xlabel("Wavelength (µm)")
    for e in np.linspace(1.30, 2.50, 6)[1:-1]:  # held-out block boundaries (E2)
        for a in ax[:, j]: a.axvline(e, color=MUTED, lw=0.6, ls=":")
    for lo, hi, lab in BANDS:
        s = (GRID_WL >= lo) & (GRID_WL <= hi)
        rows.append(dict(product=p, band=f"{lo:.2f}-{hi:.2f}", r0=np.nanmean(m0[s]), r1=np.nanmean(m1[s]),
                         rms0=np.sqrt(np.nanmean(m0[s] ** 2)), rms1=np.sqrt(np.nanmean(m1[s] ** 2))))
    out = np.ones_like(GRID_WL, bool)
    for lo, hi, _ in BANDS: out &= ~((GRID_WL >= lo) & (GRID_WL <= hi))
    rows.append(dict(product=p, band="continuum", r0=np.nanmean(m0[out]), r1=np.nanmean(m1[out]), rms0=np.sqrt(np.nanmean(m0[out] ** 2)), rms1=np.sqrt(np.nanmean(m1[out] ** 2))))
ax[0, 0].set_ylabel("I/F"); ax[1, 0].set_ylabel(r"mean residual ($\sigma$)"); ax[0, 0].legend(loc="upper right"); ax[1, 0].legend(loc="lower left")
yl = max(abs(np.array(ax[1, 0].get_ylim())).max(), abs(np.array(ax[1, 1].get_ylim())).max())
for a in ax[1]: a.set_ylim(-yl, yl)
for lo, hi, lab in BANDS[:3]: ax[0, 0].text((lo + hi) / 2, ax[0, 0].get_ylim()[1], lab, rotation=90, va="top", ha="center", fontsize=6, color=MUTED)
save(fig, ROOT / "figures/fig_residuals")
T = pd.DataFrame(rows); T.to_csv(ROOT / "outputs/e12/residual_bands.csv", index=False, float_format="%.3f"); print(T.round(3).to_string())
