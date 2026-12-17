"""Temperature prior per pixel, no parametric form: thermal-model temperatures for M = 25 (A, Gamma) combinations
of the pixel, used as a kernel density (2 K bandwidth) prior on T.
  A, Gamma where the Lange et al. (2026) Galileo PPR maps cover the pixel (0.5 deg grid): the map values,
      A_i + {-0.06, -0.03, 0, 0.03, 0.06}, Gamma_i x {0.70, 0.85, 1, 1.15, 1.30}
  elsewhere: A from the Voyager-Galileo SSI mosaic DN (2 deg box) calibrated on Lange A where both exist
      (linear fit; +-2 sd in 5 steps, sd = spatial-block (10 deg) cross-validated prediction error),
      Gamma = 10/30/50/70/90 % quantiles of the area-weighted (cos lat) Lange thermal-inertia values
The thermal model runs on a (lat, ln Gamma, A) grid; values are interpolated.
    python scripts/tprior3.py DATA/obs.npz --out DATA/tprior3.npz [--products ...]"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from envd.paths import INPUTS  # noqa: E402
from envd.thermal import run  # noqa: E402

LATS = np.arange(-90.0, 90.1, 5.0); GG = np.geomspace(15.0, 400.0, 12); AA = np.round(np.arange(0.25, 0.901, 0.05), 2)
DN = np.load(INPUTS / "thermal/albedo_quarterdeg.npz")["dn"]
LG = pd.read_csv(INPUTS / "thermal/Europa_Lange2026.csv")
LA_A = np.full((361, 720), np.nan); LA_G = np.full((361, 720), np.nan)
_r = np.round((LG.latitude_deg_N + 90) * 2).astype(int); _c = np.round((LG.longitude_deg_W % 360) * 2).astype(int) % 720
LA_A[_r, _c] = LG.Bond_albedo; LA_G[_r, _c] = LG.iloc[:, 4]
_la = np.repeat(np.arange(-90, 90.01, 0.5)[:, None], 720, 1); _ok = np.isfinite(LA_G)
_v, _w = LA_G[_ok], np.cos(np.radians(_la[_ok])); _o = np.argsort(_v); _cw = np.cumsum(_w[_o]) / _w.sum()
GQ = np.interp([0.1, 0.3, 0.5, 0.7, 0.9], _cw, _v[_o])


def dn_box(lat, lon_w):
    east = (360.0 - lon_w) % 360.0; r = int((90.0 - lat) / 0.25); c = int(east / 0.25)
    v = DN[np.ix_(np.clip(np.arange(r - 4, r + 4), 0, 719), np.arange(c - 4, c + 4) % 1440)]; v = v[v > 0]
    return v.mean() if v.size else np.nan


def calibrate():
    la, lo = np.meshgrid(np.arange(-90, 90.01, 0.5), np.arange(0, 360, 0.5), indexing="ij"); ok = np.isfinite(LA_A)
    x = np.array([dn_box(a, b) for a, b in zip(la[ok][::7], lo[ok][::7])]); y = LA_A[ok][::7]; g = np.isfinite(x)
    b, a = np.polyfit(x[g], y[g], 1)
    blk = (np.floor(la[ok][::7][g] / 10) * 100 + np.floor(lo[ok][::7][g] / 10)).astype(int); X, Y = x[g], y[g]; err = np.empty(Y.size)
    for k in np.unique(blk):  # spatial block cross-validation (10 deg tiles)
        tr = blk != k; bb, aa = np.polyfit(X[tr], Y[tr], 1); err[~tr] = Y[~tr] - (aa + bb * X[~tr])
    return a, b, err.std(), np.corrcoef(X, Y)[0, 1], g.sum()


def thermal_job(args):
    lats, r_au, dec = args
    return run(lats[:, None, None], GG[None, :, None], AA[None, None, :], r_au, dec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("obs"); ap.add_argument("--out", required=True); ap.add_argument("--products", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); D = np.load(a.obs, allow_pickle=True)
    ca, cb, csd, cr, cn = calibrate(); print(f"mosaic->Lange A: A = {ca:.3f} + {cb:.5f} DN, block-CV sd {csd:.3f}, r {cr:.2f}, n {cn}; Gamma quantiles {np.round(GQ, 1)}", flush=True)
    prods = a.products.split(",") if a.products else list(dict.fromkeys(D["product"]))
    n = len(D["product"]); Tsamp = np.full((n, 25), np.nan); src = np.full(n, "", dtype=object); Ai = np.full(n, np.nan); Gi = np.full(n, np.nan)
    jobs, info = [], []
    for p in prods:
        m = np.flatnonzero(D["product"] == p); lat, lon, ls = (D[k][m].astype(float) for k in ("lat", "lon", "lst"))
        bad = ~(np.isfinite(lat) & np.isfinite(lon) & np.isfinite(ls)); lat[bad], lon[bad], ls[bad] = np.nanmedian(lat), np.nanmedian(lon), np.nanmedian(ls)
        li = np.flatnonzero((LATS >= np.floor(lat.min() / 5) * 5 - 5) & (LATS <= np.ceil(lat.max() / 5) * 5 + 5))
        jobs.append((LATS[li], float(D["r_au"][m[0]]), float(D["dec"][m[0]]))); info.append((p, m, lat, lon, ls, li))
    cache = [Path(a.out).with_name(f"thermal3_{q[0]}.npz") for q in info]
    todo = [k for k, f in enumerate(cache) if not f.exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        got = dict(zip(todo, ex.map(thermal_job, [jobs[k] for k in todo])))
    res = [got[k] if k in got else (lambda z: (z["lst"], z["T"]))(np.load(cache[k])) for k in range(len(jobs))]
    for (p, m, lat, lon, ls, li), (lst, Tg) in zip(info, res):
        np.savez(Path(a.out).with_name(f"thermal3_{p}.npz"), lst=lst, T=Tg, lats=LATS[li], gam=GG, alb=AA)
        r = np.round((lat + 90) * 2).astype(int); c = np.round((lon % 360) * 2).astype(int) % 720
        A0, G0 = LA_A[r, c], LA_G[r, c]; cov = np.isfinite(A0) & np.isfinite(G0)
        dn = np.array([dn_box(x, y) for x, y in zip(lat, lon)]); Am = ca + cb * np.where(np.isfinite(dn), dn, np.nanmean(DN[DN > 0]))
        Aset = np.where(cov[:, None], A0[:, None] + np.linspace(-0.06, 0.06, 5)[None, :], Am[:, None] + np.linspace(-2, 2, 5)[None, :] * csd)
        Gset = np.where(cov[:, None], G0[:, None] * np.linspace(0.7, 1.3, 5)[None, :], GQ[None, :])
        # interpolate Tg (nlat_sub, nG, nA, nlst) at each pixel's lat, local time, and the 25 (A, Gamma) pairs
        fl = np.clip((lat - LATS[li][0]) / 5.0, 0, len(li) - 1.0001); i0 = fl.astype(int); wl = fl - i0
        ft = (ls / 24.0 * len(lst)) % len(lst); j0 = ft.astype(int); wt = ft - j0; j1 = (j0 + 1) % len(lst)
        Tp = ((1 - wl)[:, None, None] * ((1 - wt)[:, None, None] * Tg[i0, :, :, j0] + wt[:, None, None] * Tg[i0, :, :, j1])
              + wl[:, None, None] * ((1 - wt)[:, None, None] * Tg[i0 + 1, :, :, j0] + wt[:, None, None] * Tg[i0 + 1, :, :, j1]))  # (npix, nG, nA)
        AQ = np.clip(Aset, AA[0], AA[-1]); GQs = np.clip(np.log(Gset), np.log(GG[0]), np.log(GG[-1]))
        xa = (AQ - AA[0]) / 0.05; ia = np.clip(xa.astype(int), 0, len(AA) - 2); fa = xa - ia
        xg = (GQs - np.log(GG[0])) / np.diff(np.log(GG))[0]; ig = np.clip(xg.astype(int), 0, len(GG) - 2); fg = xg - ig
        out = np.empty((len(m), 5, 5)); P = np.arange(len(m))
        for u in range(5):
            for v in range(5):
                g0, g1, a0, a1 = ig[:, v], ig[:, v] + 1, ia[:, u], ia[:, u] + 1
                out[:, u, v] = ((1 - fg[:, v]) * ((1 - fa[:, u]) * Tp[P, g0, a0] + fa[:, u] * Tp[P, g0, a1])
                                + fg[:, v] * ((1 - fa[:, u]) * Tp[P, g1, a0] + fa[:, u] * Tp[P, g1, a1]))
        Tsamp[m] = out.reshape(len(m), 25); src[m] = np.where(cov, "Lange2026", "mosaic"); Ai[m] = Aset[:, 2]; Gi[m] = Gset[:, 2]
        print(f"{p}: Lange coverage {cov.mean():.2f}, A {np.median(Aset[:, 2]):.3f}, Gamma {np.median(Gset[:, 2]):.0f}, "
              f"T median {np.median(Tsamp[m]):.1f} K, spread(sd) {np.median(Tsamp[m].std(1)):.1f} K", flush=True)
    np.savez(a.out, Tsamp=Tsamp, src=src.astype(str), A=Ai, Gamma=Gi, calib=np.array([ca, cb, csd, cr, cn]))
