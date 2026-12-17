"""1-D thermal model for Europa's surface temperature (KRC-type set-up, Kieffer 2013; Trumbo et al. 2018).

Surface:  (1 - A) S0 / r^2 max(cos i, 0) + k dT/dz|0 = eps sigma T^4     eps = 0.9 (bolometric)
Interior: rho c dT/dt = d/dz(k dT/dz),  thermal inertia Gamma = sqrt(k rho c), rho c = 4.2e5 J m^-3 K^-1
Bottom:   heat flux 20 mW m^-2 into the column
Rotation period 3.551 d (synchronous). Explicit finite differences, run to a periodic steady state.
Jupiter eclipses, Jupiter's thermal and reflected light, and sub-surface sunlight are not included."""
from __future__ import annotations
import numpy as np

SIGMA, S0, P = 5.670374e-8, 1361.0, 3.551 * 86400.0
RHOC, EPS, QB = 4.2e5, 0.9, 0.020


def run(lat_deg, gamma, albedo, r_au, dec_deg=0.0, ndays=25, nlst=96):
    """Vectorized over broadcastable lat_deg, gamma, albedo. Returns (lst_hours (nlst,), T (..., nlst))."""
    lat, G, A = np.broadcast_arrays(np.radians(np.asarray(lat_deg, float)), np.asarray(gamma, float), np.asarray(albedo, float))
    shp = lat.shape; lat, G, A = lat.ravel(), G.ravel(), A.ravel()
    k = G**2 / RHOC; kap = k / RHOC
    delta = np.sqrt(kap * P / np.pi)  # diurnal skin depth
    nz = 40; xi = np.r_[0, np.cumsum(0.02 * 1.12 ** np.arange(nz - 1))]  # depth in skin depths, to ~ 8 delta
    z = xi[None, :] * delta[:, None]; dz = np.diff(z, axis=1)
    dt = 0.4 * np.min(dz[:, 0] ** 2 / kap); nstep = int(np.ceil(P / dt)); dt = P / nstep
    dec = np.radians(dec_deg); flux = (1 - A) * S0 / r_au**2
    Teq = ((flux / np.pi) / (EPS * SIGMA)) ** 0.25 * np.cos(lat) ** 0.25 + 1.0  # start near the diurnal mean
    T = np.repeat(Teq[:, None], nz, axis=1)
    out = np.empty((lat.size, nlst)); rec = np.linspace(0, nstep, nlst, endpoint=False).astype(int)
    for day in range(ndays):
        last = day == ndays - 1
        for s in range(nstep):
            h = 2 * np.pi * s / nstep - np.pi  # hour angle, local noon at s = nstep/2
            mu = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(h)
            q = flux * np.maximum(mu, 0)
            F = k[:, None] * np.diff(T, axis=1) / dz  # downward-positive conductive flux gradient terms
            dTdt = np.zeros_like(T)
            dTdt[:, 1:-1] = (F[:, 1:] - F[:, :-1]) / (0.5 * (dz[:, 1:] + dz[:, :-1])) / RHOC
            dTdt[:, 0] = (q + F[:, 0] - EPS * SIGMA * T[:, 0] ** 4) / (RHOC * 0.5 * dz[:, 0])
            dTdt[:, -1] = (QB - F[:, -1]) / (RHOC * 0.5 * dz[:, -1])
            T = T + dt * dTdt
            if last and s in rec_set(rec):
                out[:, np.searchsorted(rec, s)] = T[:, 0]
    lst = np.linspace(0, 24, nlst, endpoint=False)
    return lst, out.reshape(*shp, nlst)


_cache = {}
def rec_set(rec):
    key = id(rec)
    if key not in _cache: _cache[key] = set(rec.tolist())
    return _cache[key]


def local_solar_time(lon_w, subsolar_lon_w):
    """West-longitude system, prograde rotation: points west of the sub-solar point are in the morning."""
    return (12.0 + (subsolar_lon_w - lon_w) / 15.0) % 24.0


if __name__ == "__main__":
    import time; t0 = time.time()
    lst, T = run([0, 30, 60], 90.0, 0.6, 5.2)
    print(f"{time.time()-t0:.1f}s"); i = np.argmax(T[0])
    print("equator max", T[0].max().round(1), "at LST", lst[i], "min", T[0].min().round(1))
    print("lat30 max", T[1].max().round(1), "lat60 max", T[2].max().round(1))
