"""Optical constants on one grid (1.11-2.50 um, v3 grid points), absolute values, original tables where published.

crystalline ice   Grundy & Schmitt (1998) k + Warren (1984) n, SSHADE, 80..140 K (10 K), ln k linear in T
amorphous ice     Mastrapa et al. (2009) low-density amorphous, n and k, 80/100/120 K (held at 120 K above)
hexahydrite, epsomite, bloedite   Dalton & Pitman (2012) 120 K (library v4 rebin)
mirabilite, SAO   Cruz Mermy et al. (2023, Fig. 2) digitized (library v4)
MgCl2.6H2O, MgCl2.4H2O, NaCl, Mg(ClO3)2.6H2O, Mg(ClO4)2.6H2O
                  k digitized from the same figure (Cruz Mermy et al. 2023, Fig. 2; k derived there from
                  Hanley et al. 2014, NaCl from Querry 1987); n constant (see N_CONST)
Missing k inside the range: linear interpolation in ln k (flagged)."""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np, pandas as pd

from envd.paths import INPUTS
V3 = INPUTS / "optical_constants/v3_digitized"
V4 = INPUTS / "optical_constants/library_v4"
ICE_T = INPUTS / "optical_constants/ice_T"
MRAW = INPUTS / "optical_constants/mastrapa2009"
LMIN, LMAX = 1.20, 2.50   # grid; analysis bands are 1.3-2.5 um (BAND_MIN)
BAND_MIN = 1.30
TS = np.arange(80.0, 141.0, 10.0)
AM_T = {80.0: 6, 100.0: 7, 120.0: 8}  # Mastrapa 2009 ApJ dataset ids (LDA)
# constant n for salts whose n is not resolved in the figure: bischofite mean index ~1.51 (MgCl2 hydrates),
# halite 1.53 in the near IR, chlorate set to the perchlorate value of the same figure (1.54)
N_CONST = {"magnesium_chloride_hexahydrate": 1.51, "magnesium_chloride_tetrahydrate": 1.51, "sodium_chloride": 1.53,
           "magnesium_chlorate_hexahydrate": 1.54}
SALTS = ("hexahydrite", "epsomite", "bloedite", "mirabilite", "magnesium_chloride_hexahydrate",
         "magnesium_chloride_tetrahydrate")  # NaCl excluded (no band in 1.3-2.5 um)
SHORT = {"crystalline_ice": "c-ice", "amorphous_ice": "a-ice", "sao": "SAO", "hexahydrite": "hexa", "epsomite": "epso",
         "bloedite": "bloed", "mirabilite": "mirab", "magnesium_chloride_hexahydrate": "MgCl2·6", "magnesium_chloride_tetrahydrate": "MgCl2·4",
         "sodium_chloride": "NaCl", "magnesium_chlorate_hexahydrate": "Mg-chlorate", "magnesium_perchlorate_hexahydrate": "Mg-perchl"}


def grid():
    g = pd.read_csv(V3 / "crystalline_ice.csv").wavelength_um.values
    return g[(g >= LMIN) & (g <= LMAX)]


def _edges(g):
    return np.r_[g[0] - (g[1] - g[0]) / 2, (g[1:] + g[:-1]) / 2, g[-1] + (g[-1] - g[-2]) / 2]


def _rebin(g, wl, n, k):
    e = _edges(g); o = np.argsort(wl); wl, n, k = wl[o], n[o], np.maximum(k[o], 1e-8)
    N, K = np.empty(g.size), np.empty(g.size)
    for j in range(g.size):
        m = (wl >= e[j]) & (wl < e[j + 1])
        if m.sum():
            N[j], K[j] = n[m].mean(), np.exp(np.log(k[m]).mean())
        else:
            N[j], K[j] = np.interp(g[j], wl, n), np.exp(np.interp(g[j], wl, np.log(k)))
    return N, K


def _fill(g, d, name):
    wl = d.wavelength_um.values; n = d.n.values.astype(float); k = d.k.values.astype(float)
    mk = np.isfinite(k) & (k > 0)
    K = np.exp(np.interp(g, wl[mk], np.log(k[mk])))
    if name in N_CONST:
        N = np.full(g.size, N_CONST[name])
    else:
        mn = np.isfinite(n); N = np.interp(g, wl[mn], n[mn])
    filled = ~np.isin(np.round(g, 6), np.round(wl[mk], 6))
    return N, K, filled


def ice_T(g):
    Ns, Ks = [], []
    for T in TS:
        a = np.array([[float(x) for x in l.split()[:3]] for l in open(ICE_T / f"ice_Ih_{int(T)}K_GrundySchmitt1998_SSHADE.data.txt")
                      if re.match(r"^\s*\d", l) and len(l.split()) >= 3])
        N, K = _rebin(g, 1e4 / a[:, 0], a[:, 1], a[:, 2]); Ns.append(N); Ks.append(K)
    return np.array(Ns), np.array(Ks)


def _mastrapa(i):
    f = next(MRAW.glob(f"Mastrapa_2009_ApJ_dataset-{i}_*"))
    txt = f.read_bytes().decode("utf-16")
    a = np.array([[float(r.split("\t")[0]), float(r.split("\t")[1]), float(r.split("\t")[4])]
                  for r in txt.splitlines() if re.match(r"^\d", r)])
    return a[(a[:, 0] > 1.0) & (a[:, 0] < 2.7)]


def amorph_T(g):
    Ns, Ks = [], []
    for T in TS:
        a = _mastrapa(AM_T[min(max(T, 80.0), 120.0) if T in AM_T else (120.0 if T > 120 else (100.0 if T >= 100 else 80.0))])
        N, K = _rebin(g, a[:, 0], a[:, 1], a[:, 2]); Ns.append(N); Ks.append(K)
    # temperatures between the measured ones: interpolate ln k between neighbours
    Ns, Ks = np.array(Ns), np.array(Ks)
    meas = {T: _rebin(g, *_mastrapa(i).T) for T, i in AM_T.items()}
    for j, T in enumerate(TS):
        lo = max(t for t in AM_T if t <= min(T, 120.0)); hi = min(t for t in AM_T if t >= min(T, 120.0))
        x = 0.0 if hi == lo else (min(T, 120.0) - lo) / (hi - lo)
        Ns[j] = (1 - x) * meas[lo][0] + x * meas[hi][0]
        Ks[j] = np.exp((1 - x) * np.log(meas[lo][1]) + x * np.log(meas[hi][1]))
    return Ns, Ks


def build():
    """Returns dict: grid, TS, ice (N,K arrays (nT, L)), amorph (nT, L), fixed {name: (N, K, filled)}."""
    g = grid()
    fixed = {}
    for s in ("hexahydrite", "epsomite", "bloedite", "mirabilite", "sao"):
        fixed[s] = _fill(g, pd.read_csv(V4 / f"{s}.csv"), s)
    for s in SALTS[4:]:
        fixed[s] = _fill(g, pd.read_csv(V3 / f"{s}.csv"), s)
    return dict(grid=g, TS=TS, ice=ice_T(g), amorph=amorph_T(g), fixed=fixed)


if __name__ == "__main__":
    L = build(); g = L["grid"]
    print("grid", g.size, g[0], g[-1])
    print("ice k(1.65) per T", np.round(L["ice"][1][:, np.argmin(abs(g - 1.65))] * 1e6, 2))
    print("amorph k(2.0) per T", np.round(L["amorph"][1][:, np.argmin(abs(g - 2.0))] * 1e4, 3))
    for s, (N, K, F) in L["fixed"].items():
        print(f"{s:36s} n {N.min():.3f}-{N.max():.3f} k {K.min():.1e}-{K.max():.1e} filled {F.mean():.2f}")
