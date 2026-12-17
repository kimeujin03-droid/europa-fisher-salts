"""Spectral derivative directions at one representative pixel of each representative observation (review B1, 12/17).
Pixel: the paper's 20-pixel subsample member whose remaining share is closest to the observation median
(outputs/fisher_review5/pixels.csv).  Left: background derivatives (change in sigma units for the step given in the
legend).  Right: derivative for 1 % (volume) of a salt, before (thin) and after (thick) removing the part reproduced by
the nuisance space A = [background, mismatch] (eq. ieff).
    python scripts/fig_derivs.py"""
import sys
from pathlib import Path
import os
import numpy as np, pandas as pd
SFX = os.environ.get("ENVD_SFX", "")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from envd.paths import DATA  # noqa: E402
from figstyle import plt, LC, TC, INK, MUTED, FULL, save  # noqa: E402
from envd.model import Problem  # noqa: E402
from run_fisher import jac, NU  # noqa: E402
from run_fisher_all import LABS, proj_resid  # noqa: E402
R = pd.read_csv(ROOT / f"outputs/fisher_review5{SFX}/pixels.csv")
px = pd.read_csv(ROOT / f"outputs/e12{SFX}/pixels.csv"); D = dict(np.load(DATA + "/obs.npz", allow_pickle=True))
BGN = {1: ("T", "+5 K", 5.0, "#d95f02"), 2: ("ln D_ice", "+20 %", np.log(1.2), "#1b9e77"), 3: ("ln D_nic", "+20 %", np.log(1.2), "#7570b3"), 4: ("c", "+0.1", 0.1, "#e7298a")}
SAL = {1: ("epsomite", "#666666"), 4: ("MgCl$_2\\cdot$6H$_2$O", None)}
fig, ax = plt.subplots(2, 2, figsize=(FULL, 4.4), sharex=True, gridspec_kw=dict(hspace=0.12, wspace=0.22))
for r, (p, col) in enumerate((("15e015ti", LC), ("11e001ci", TC))):
    d = px[px["product"] == p].reset_index(drop=True); rr = R[(R["product"] == p) & R.in_paper]
    k = int(rr.iloc[(rr.lik_remain - rr.lik_remain.median()).abs().argmin()].k); st0 = d.iloc[k]
    prod = np.asarray(D["product"]); ix = np.flatnonzero(prod == p)
    i = ix[np.flatnonzero((np.asarray(D["line"])[ix] == st0.line) & (np.asarray(D["sample"])[ix] == st0["sample"]))[0]]
    d20 = d.sample(20, random_state=11)  # observation condition C_p of the paper (modal band set, median sigma and angles)
    key = {(int(l), int(s)): j for l, s, j in zip(np.asarray(D["line"])[ix], np.asarray(D["sample"])[ix], ix)}
    ids = [key[(int(q.line), int(q.sample))] for q in d20.itertuples()]
    lens = pd.Series([len(D["wl"][j]) for j in ids]); ref = ids[int(np.flatnonzero(lens.values == lens.mode().iloc[0])[0])]
    wl = np.asarray(D["wl"][ref], float); wl = wl[wl >= 1.3]
    sg = np.median(np.vstack([np.interp(wl, np.asarray(D["wl"][j], float), np.asarray(D["sigma"][j], float)) for j in ids]), 0)
    P = Problem(h="H1", y=np.zeros(wl.size), wl=wl, sigma=sg, inc=float(d20["inc"].median()), emi=float(d20["emi"].median()), ls=False, Tlo=80.0, Thi=140.0)
    st = dict(w_ice=st0.H0_w_ice / (st0.H0_w_ice + st0.H0_w_sao), T=st0.H0_T, Dice=st0.H0_Dice, Dnic=st0.H0_Dnic, c=st0.H0_c, s=st0.H0_s)
    rho = [np.load(ROOT / "outputs/mismatch" / f"rho_{p}.npz")[n] for n in LABS]
    Jb, Js, B = jac(P, st, rho); W = (1 / sg)[:, None]
    A = W * np.column_stack([Jb, B]); a = ax[r, 0]
    for j, (nm, lab, step, c) in BGN.items():
        a.plot(wl, W[:, 0] * Jb[:, j] * step, color=c, lw=1.1, label=f"{nm} {lab}")
    a.axhline(0, color=INK, lw=0.5); a.set_ylabel(r"$\Delta\mu/\sigma$"); a.set_title(f"({'ac'[r]}) {p}: background", loc="left", color=col)
    b = ax[r, 1]
    for j, (nm, c) in SAL.items():
        v = W[:, 0] * Js[:, j] * 0.01; res = proj_resid(A, v[:, None])[:, 0]; cc = c or col
        b.plot(wl, v, color=cc, lw=0.8, alpha=0.6); b.plot(wl, res, color=cc, lw=1.8, label=f"{nm}: remaining {100 * (res @ res) / (v @ v):.1f} %"); print(p, nm, round(100 * (res @ res) / (v @ v), 2))
    b.axhline(0, color=INK, lw=0.5); b.set_title(f"({'bd'[r]}) {p}: 1 % salt", loc="left", color=col); b.legend(loc="lower left", fontsize=6.5)
    if r == 1: a.legend(loc="center right", bbox_to_anchor=(1, 0.38), fontsize=6.5, ncol=2)
for a in ax[1]: a.set_xlabel("Wavelength (µm)")
save(fig, ROOT / "figures/fig_derivs"); print("ok")
