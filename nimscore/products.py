"""Per-product summaries and the label-versus-backplane geometry check.

Two things live here:

``summarize``         one row of the product table (paper section 2.2)
``check_geometry``    compares decoded backplanes with the numbers the label
                      states independently (paper section 2.3)

The geometry check is what validates the VAX decoding and the backplane
naming at the same time: the label gives MINIMUM/MAXIMUM_LATITUDE, the
longitude limits, the slant-distance limits and the mean incidence, emission
and phase angles as plain text, so a decoder that is off by a factor of two,
or a reader that picks the wrong plane, fails it.
"""

from __future__ import annotations

import numpy as np

from .cube import Cube

FIT_RANGE_UM = (0.7, 5.2)
SIGNAL_WINDOWS_UM = ((0.7, 1.0), (1.0, 2.5), (2.5, 3.2), (3.2, 5.2))


# ---------------------------------------------------------------- pixels ----
def eligible_pixels(cube: Cube, min_fraction: float = 0.7, min_bands: int = 10) -> np.ndarray:
    """Pixel mask used by the manuscripts.

    A pixel is eligible when more than ``min_fraction`` of all core bands are
    finite and at least ``min_bands`` finite bands lie inside 0.7-5.2 um.
    Negative I/F values count as valid data.
    """
    finite = np.isfinite(cube.core)
    in_range = (cube.wavelength >= FIT_RANGE_UM[0]) & (cube.wavelength <= FIT_RANGE_UM[1])
    return (finite.mean(axis=0) > min_fraction) & (finite[in_range].sum(axis=0) >= min_bands)


def _planes(cube: Cube, suffix: str) -> np.ndarray:
    """All backplanes whose name is ``suffix`` or ends with ``_suffix``.

    Mosaic cubes have one LATITUDE plane; tubes have one per grating position
    (GR_POS_00_LATITUDE ...).  Returned stacked along axis 0.
    """
    names = [k for k in cube.backplanes if k == suffix or k.endswith("_" + suffix)]
    names = [k for k in names if not k.endswith("_STD_DEV")]
    if not names:
        raise KeyError(f"{cube.name}: no {suffix} backplane")
    return np.stack([cube.backplanes[k] for k in names])


def _rng(a: np.ndarray) -> tuple[float, float, float]:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return (np.nan, np.nan, np.nan)
    return (float(a.min()), float(np.median(a)), float(a.max()))


def lon_span_west(lon: np.ndarray) -> tuple[float, float]:
    """Smallest arc containing all longitudes, as (start, end) going west.

    Longitude is 0-360 and may wrap through 0, so min/max is not enough: the
    arc is found by removing the largest gap between sorted values.
    """
    v = np.sort(np.unique(np.round(lon[np.isfinite(lon)] % 360.0, 4)))
    if v.size == 0:
        return (np.nan, np.nan)
    if v.size == 1:
        return (float(v[0]), float(v[0]))
    gaps = np.diff(np.concatenate([v, v[:1] + 360.0]))
    i = int(np.argmax(gaps))
    start = v[(i + 1) % v.size]
    end = v[i]
    return (float(start), float(end))


# ----------------------------------------------------------------- table ----
def summarize(cube: Cube) -> dict:
    """One row of the product table."""
    L = cube.label
    nb, nl, ns = cube.shape
    lat = _planes(cube, "LATITUDE")
    lon = _planes(cube, "LONGITUDE")
    inc = cube.plane("INCIDENCE_ANGLE")
    emi = cube.plane("EMISSION_ANGLE")
    pha = cube.plane("PHASE_ANGLE")
    elig = eligible_pixels(cube)
    # INTERCEPT_ALTITUDE is 0 on the body, positive above the limb and NULL
    # beyond the expanded radius.
    hit = cube.on_target()
    on_target = hit & np.isfinite(inc)
    use = elig & np.isfinite(inc)

    def geo(a: np.ndarray) -> tuple[float, float, float]:
        return _rng(a[use]) if use.any() else (np.nan, np.nan, np.nan)

    lat_e = lat[:, elig] if elig.any() else lat
    lon_e = lon[:, elig] if elig.any() else lon
    lon_w0, lon_w1 = lon_span_west(lon_e)
    in_fit = (cube.wavelength >= FIT_RANGE_UM[0]) & (cube.wavelength <= FIT_RANGE_UM[1])
    finite = np.isfinite(cube.core)
    n_fit = finite[in_fit][:, elig].sum(axis=0) if elig.any() else np.array([])

    row = {
        "product": cube.name,
        "kind": ("tube" if cube.is_tube else "mosaic"),
        "core": cube.core_name,
        "observation": L.get("QUBE.OBSERVATION_NAME"),
        "mission_phase": L.get("QUBE.MISSION_PHASE_NAME"),
        "start_time": L.get("QUBE.START_TIME"),
        "instrument_mode": L.get("QUBE.INSTRUMENT_MODE_ID"),
        "gain_mode": L.get("QUBE.GAIN_MODE_ID"),
        "projection": L.get("QUBE.IMAGE_MAP_PROJECTION.MAP_PROJECTION_TYPE"),
        "map_scale_km_per_pixel": L.get("QUBE.IMAGE_MAP_PROJECTION.MAP_SCALE"),
        "photometric_correction": L.get("QUBE.PHOTOMETRIC_CORRECTION_TYPE"),
        "samples": ns,
        "lines": nl,
        "bands": nb,
        "detectors": " ".join(str(d) for d in cube.detectors_present),
        "n_detectors": len(cube.detectors_present),
        "grating_positions": int(np.unique(cube.grating_position).size),
        "wavelength_min_um": float(cube.wavelength.min()),
        "wavelength_max_um": float(cube.wavelength.max()),
        "bands_in_0.7_5.2um": int(in_fit.sum()),
        "pixels_total": nl * ns,
        "pixels_on_target": int(on_target.sum()),
        "pixels_eligible": int(elig.sum()),
        "eligible_on_target": int((elig & hit).sum()),
        "eligible_off_limb": int((elig & ~hit).sum()),
        "eligible_incidence_gt_80": int((elig & (inc > 80.0)).sum()),
        "eligible_incidence_gt_90": int((elig & (inc > 90.0)).sum()),
        "fit_bands_min": int(n_fit.min()) if n_fit.size else 0,
        "fit_bands_median": float(np.median(n_fit)) if n_fit.size else np.nan,
        "fit_bands_max": int(n_fit.max()) if n_fit.size else 0,
        "lat_min": _rng(lat_e)[0],
        "lat_max": _rng(lat_e)[2],
        "lon_west_start": lon_w0,
        "lon_west_end": lon_w1,
    }
    for name, arr in (("incidence", inc), ("emission", emi), ("phase", pha)):
        lo, med, hi = geo(arr)
        row[f"{name}_min"] = lo
        row[f"{name}_median"] = med
        row[f"{name}_max"] = hi
    # Signal level: median core value over eligible pixels in four windows.
    # For RADIANCE_FACTOR cores this is I/F and can be read against sigma.
    for lo_um, hi_um in SIGNAL_WINDOWS_UM:
        m = (cube.wavelength >= lo_um) & (cube.wavelength < hi_um)
        key = f"core_median_{lo_um:g}_{hi_um:g}um"
        if elig.any() and m.any():
            vals = cube.core[m][:, elig]
            row[key] = float(np.nanmedian(vals)) if np.isfinite(vals).any() else np.nan
        else:
            row[key] = np.nan
    row["sub_spacecraft_lat"] = L.get("QUBE.IMAGE_MAP_PROJECTION.SUB_SPACECRAFT_LATITUDE")
    row["sub_spacecraft_lon_w"] = L.get("QUBE.IMAGE_MAP_PROJECTION.SUB_SPACECRAFT_LONGITUDE")
    row["sub_solar_lat"] = L.get("QUBE.START_SUB_SOLAR_LATITUDE")
    row["sub_solar_lon_w"] = L.get("QUBE.START_SUB_SOLAR_LONGITUDE")
    try:
        sd_name, sd, sd_band = cube.std_dev_plane()
        row["std_dev_plane"] = sd_name
        row["std_dev_band_number"] = sd_band
        row["std_dev_band_um"] = float(cube.wavelength[sd_band - 1]) if 1 <= sd_band <= nb else np.nan
        sd_iof = std_dev_as_radiance_factor(cube)
        signal = cube.core[sd_band - 1] * (1.0 if cube.core_name == "RADIANCE_FACTOR" else radiance_to_iof(cube, sd_band))
        ok = elig & np.isfinite(sd_iof) & (sd_iof > 0.0) & np.isfinite(signal)
        row["std_dev_pixels_positive"] = int(ok.sum())
        row["std_dev_pixels_zero"] = int((elig & (sd == 0.0)).sum())
        row["std_dev_median_as_iof"] = float(np.median(sd_iof[ok])) if ok.any() else np.nan
        row["iof_median_at_std_dev_band"] = float(np.median(signal[ok])) if ok.any() else np.nan
    except KeyError:
        row["std_dev_plane"] = ""
        row["std_dev_band_number"] = ""
        row["std_dev_band_um"] = np.nan
        row["std_dev_pixels_positive"] = 0
        row["std_dev_pixels_zero"] = 0
        row["std_dev_median_as_iof"] = np.nan
        row["iof_median_at_std_dev_band"] = np.nan
    return row


# ----------------------------------------------------------- uncertainty ----
def radiance_to_iof(cube: Cube, band_number: int) -> float:
    """Factor turning spectral radiance into radiance factor at one band.

    The label defines radiance factor = pi * radiance / solar_flux, with the
    solar flux at the target given per band in BAND_BIN_SOLAR_FLUX.  The ratio
    of a ci core to its cr partner equals this factor to six digits.
    """
    return float(np.pi / cube.solar_flux[band_number - 1])


def std_dev_as_radiance_factor(cube: Cube) -> np.ndarray:
    """The data standard-deviation backplane expressed in I/F.

    ASSUMPTION: the plane is in spectral-radiance units in both the ci and cr
    products.  Evidence: it is named SPECTRAL_RADIANCE_STD_DEV in both, the cr
    label gives it radiance units, and its bytes are identical in ci and cr
    although the cores differ by pi / solar_flux.  The ci label calls it
    DIMENSIONLESS; read as I/F it would be tens of times the signal.

    It is the scatter of the raw samples averaged into a map pixel at ONE band
    (STD_DEV_SELECTED_BAND_NUMBER).  It is zero where a single sample fell in
    the pixel, and it includes real variation inside the pixel, so it is an
    upper guide to single-sample noise at that band, not a per-band error.
    """
    _, sd, band = cube.std_dev_plane()
    return sd * radiance_to_iof(cube, band)


# -------------------------------------------------------------- geometry ----
def _within(lo: float, hi: float, lab_lo: float, lab_hi: float, tol: float) -> bool:
    return (lo >= lab_lo - tol) and (hi <= lab_hi + tol)


def check_geometry(cube: Cube, scale: float = 1.0) -> dict:
    """Compare decoded backplanes with the label's own statements.

    ``scale`` multiplies every decoded value before the comparison; passing
    2.0 reproduces a decoder whose exponent is off by one.

    Tolerances: 0.5 degree on latitude, longitude and the angles, 0.5 % on
    distance.  With the correct decoding the limits agree to the label's two
    printed decimals in most products.
    """
    L = cube.label
    P = "QUBE.IMAGE_MAP_PROJECTION."
    # The label limits describe pixels that hold data.  Global mosaics also
    # carry geometry for empty and off-limb pixels, so restrict to pixels with
    # at least one finite core value.
    has_data = np.isfinite(cube.core).any(axis=0)

    def masked(a: np.ndarray) -> np.ndarray:
        return np.where(has_data, a, np.nan) * scale

    lat = masked(_planes(cube, "LATITUDE"))
    lon = masked(_planes(cube, "LONGITUDE"))
    inc = masked(cube.plane("INCIDENCE_ANGLE"))
    emi = masked(cube.plane("EMISSION_ANGLE"))
    pha = masked(cube.plane("PHASE_ANGLE"))
    dist = cube.plane("SLANT_DISTANCE")
    # Tubes store 0 (not NULL) in SLANT_DISTANCE for mirror steps with no data.
    dist = masked(np.where(dist > 0.0, dist, np.nan))
    out: dict = {"product": cube.name, "scale": scale, "pixels_with_data": int(has_data.sum())}

    la = _rng(lat)
    out["lat_min"], out["lat_max"] = la[0], la[2]
    out["label_lat_min"] = float(L.require(P + "MINIMUM_LATITUDE"))
    out["label_lat_max"] = float(L.require(P + "MAXIMUM_LATITUDE"))
    out["ok_lat_physical"] = bool(la[0] >= -90.0 and la[2] <= 90.0)
    out["ok_lat_label"] = _within(la[0], la[2], out["label_lat_min"], out["label_lat_max"], 0.5)

    lo = _rng(lon)
    out["lon_min"], out["lon_max"] = lo[0], lo[2]
    out["ok_lon_physical"] = bool(lo[0] >= 0.0 and lo[2] <= 360.0)
    east = float(L.require(P + "EASTERNMOST_LONGITUDE"))
    west = float(L.require(P + "WESTERNMOST_LONGITUDE"))
    out["label_lon_east"], out["label_lon_west"] = east, west
    # West-positive: the label arc runs from EASTERNMOST up to WESTERNMOST.
    width = (west - east) % 360.0
    if width == 0.0 and west != east:
        width = 360.0
    v = lon[np.isfinite(lon)]
    off = (v - east) % 360.0
    off = np.where(off > 360.0 - 0.5, off - 360.0, off)
    out["ok_lon_label"] = bool(width >= 359.0 or ((off >= -0.5) & (off <= width + 0.5)).all())

    d = _rng(dist)
    out["slant_min"], out["slant_max"] = d[0], d[2]
    out["label_slant_min"] = float(L.require("QUBE.MINIMUM_SLANT_DISTANCE"))
    out["label_slant_max"] = float(L.require("QUBE.MAXIMUM_SLANT_DISTANCE"))
    out["ok_slant_label"] = _within(
        d[0], d[2], out["label_slant_min"] * 0.995, out["label_slant_max"] * 1.005, 0.0
    )

    for name, arr, key in (
        ("incidence", inc, "QUBE.INCIDENCE_ANGLE"),
        ("emission", emi, "QUBE.EMISSION_ANGLE"),
        ("phase", pha, "QUBE.PHASE_ANGLE"),
    ):
        r = _rng(arr)
        lab = float(L.require(key))
        out[f"{name}_min"], out[f"{name}_max"] = r[0], r[2]
        out[f"label_{name}"] = lab
        # The label gives one representative value; it must fall inside the
        # range the backplane spans.
        out[f"ok_{name}_label"] = bool(r[0] - 0.5 <= lab <= r[2] + 0.5)

    # Spherical-triangle identity: |i - e| <= phase <= i + e for every pixel.
    ok = np.isfinite(inc) & np.isfinite(emi) & np.isfinite(pha)
    tri = (pha[ok] >= np.abs(inc[ok] - emi[ok]) - 0.5) & (pha[ok] <= inc[ok] + emi[ok] + 0.5)
    out["ok_phase_triangle"] = bool(tri.all()) if ok.any() else False
    out["all_ok"] = all(v for k, v in out.items() if k.startswith("ok_"))
    return out
