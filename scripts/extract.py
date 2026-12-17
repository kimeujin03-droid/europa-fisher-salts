"""Usable pixels of the representative observations: spectra 1.11-2.50 um, sigma_pb, geometry, lat/lon,
label sub-solar point and solar distance, local solar time.
    python scripts/extract.py PDS_DIR --out DATA/obs.npz [--products 15e015ti,11e001ci]"""
import argparse, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nimscore import read_cube  # noqa: E402
from nimscore.noise import band_sigma_model  # noqa: E402
from nimscore.pixels import pixel_class, spectrum  # noqa: E402
from envd.optics import LMIN, LMAX  # noqa: E402
from envd.thermal import local_solar_time  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("pds", type=Path); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--products", default="15e015ti,11e001ci"); a = ap.parse_args()
R = {k: [] for k in ("product", "line", "sample", "wl", "y", "sigma", "inc", "emi", "pha", "lat", "lon", "lst", "ls", "r_au", "dec")}
for p in a.products.split(","):
    f = next(a.pds.rglob(f"{p}.qub")); cube = read_cube(f)
    lab = f.read_bytes()[:200000].decode("latin-1")
    g = lambda key: float(re.search(rf"\b{key}\s*=\s*([-\d.eE+]+)", lab).group(1))  # noqa: E731
    sslon, sslat = g("START_SUB_SOLAR_LONGITUDE"), g("START_SUB_SOLAR_LATITUDE")
    try: r_au = g("MIN_SPACECRAFT_SOLAR_DISTANCE") / 1.495978707e8
    except AttributeError: r_au = 5.2
    ls = "LOMMEL" in re.search(r"PHOTOMETRIC_CORRECTION_TYPE\s*=\s*(\S+)", lab).group(1).upper()
    sig = band_sigma_model(cube, 0.05, 0.005); cls = pixel_class(cube)
    I, E, G = (cube.plane(k) for k in ("INCIDENCE_ANGLE", "EMISSION_ANGLE", "PHASE_ANGLE"))
    if "LATITUDE" in cube.backplanes:
        LA, LO = cube.plane("LATITUDE"), cube.plane("LONGITUDE")
    else:  # tube: mean over grating positions (circular for longitude)
        la = np.array([v for k, v in cube.backplanes.items() if k.startswith("GR_POS_") and k.endswith("_LATITUDE")], float)
        lo = np.radians(np.array([v for k, v in cube.backplanes.items() if k.startswith("GR_POS_") and k.endswith("_LONGITUDE")], float))
        la[np.abs(la) > 90] = np.nan
        LA = np.nanmean(la, 0); LO = np.degrees(np.arctan2(np.nanmean(np.sin(lo), 0), np.nanmean(np.cos(lo), 0))) % 360
    n = 0
    for line, sample in np.argwhere(cls == "usable"):
        sp = spectrum(cube, int(line), int(sample), exclude=((0.0, LMIN), (LMAX, 99.0)))
        if sp.wl.size < 20: continue
        R["product"].append(p); R["line"].append(int(line)); R["sample"].append(int(sample))
        R["wl"].append(sp.wl.astype(float)); R["y"].append(sp.y.astype(float)); R["sigma"].append(sig[sp.band].astype(float))
        for k, P in (("inc", I), ("emi", E), ("pha", G), ("lat", LA), ("lon", LO)): R[k].append(float(P[line, sample]))
        R["lst"].append(local_solar_time(R["lon"][-1], sslon)); R["ls"].append(ls); R["r_au"].append(r_au); R["dec"].append(sslat); n += 1
    m = np.array(R["product"]) == p
    print(p, n, "lat", np.round(np.median(np.array(R["lat"])[m]), 1), "lonW", np.round(np.median(np.array(R["lon"])[m]), 1),
          "LST", np.round(np.median(np.array(R["lst"])[m]), 2), "inc", np.round(np.median(np.array(R["inc"])[m]), 1),
          "phase", np.round(np.median(np.array(R["pha"])[m]), 1), "r_au", round(r_au, 2), "LS", ls,
          "bands", int(np.median([len(w) for w, q in zip(R["wl"], R["product"]) if q == p])))
a.out.parent.mkdir(parents=True, exist_ok=True)
obj = lambda L: np.array(L, dtype=object)  # noqa: E731
np.savez(a.out, **{k: (obj(v) if k in ("wl", "y", "sigma") else np.array(v)) for k, v in R.items()})
