"""Reader for Galileo NIMS ISIS-2 QUB products (mosaic cubes and tubes).

Everything structural is taken from the attached label: where the QUBE starts,
its shape, the item type, and, for the backplanes, their *names* and units.
Nothing is assumed about which suffix plane holds latitude or longitude.

Storage (all products handled here have no sample or line suffix)::

    for plane in core bands ..., then band-suffix planes ...:
        for line:
            for sample:
                one VAX_REAL

Arrays are returned as ``(plane, line, sample)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .label import Label, LabelError, parse_label
from .vax import SPECIAL_WORD2, special_code, vax_f_to_float

# Backplane names shared by every mosaic cube ("c" products).
GEOMETRY_PLANES = (
    "LATITUDE",
    "LONGITUDE",
    "INCIDENCE_ANGLE",
    "EMISSION_ANGLE",
    "PHASE_ANGLE",
    "SLANT_DISTANCE",
    "INTERCEPT_ALTITUDE",
)


@dataclass
class Cube:
    name: str
    path: Path
    label: Label
    core: np.ndarray  # (bands, lines, samples), NaN where special
    wavelength: np.ndarray  # (bands,) micrometres, in file order
    detector: np.ndarray  # (bands,) NIMS detector number 1..17
    grating_position: np.ndarray  # (bands,)
    original_band: np.ndarray  # (bands,) band number in the full 408-band set
    solar_flux: np.ndarray  # (bands,) label BAND_BIN_SOLAR_FLUX
    sensitivity: np.ndarray  # (bands,) DN per radiance unit
    backplanes: dict[str, np.ndarray] = field(default_factory=dict)
    backplane_units: dict[str, str] = field(default_factory=dict)
    core_special_counts: dict[str, int] = field(default_factory=dict)

    # ---- identity -------------------------------------------------------
    @property
    def core_name(self) -> str:
        return str(self.label.require("QUBE.CORE_NAME"))

    @property
    def core_unit(self) -> str:
        return str(self.label.require("QUBE.CORE_UNIT"))

    @property
    def is_tube(self) -> bool:
        """Tubes keep native (mirror position, scan line) sampling."""
        return any(k.startswith("GR_POS_") for k in self.backplanes)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.core.shape  # (bands, lines, samples)

    # ---- spectral axis --------------------------------------------------
    @property
    def band_order(self) -> np.ndarray:
        """Indices that sort the bands by wavelength.

        NIMS bands are stored detector by detector and adjacent detectors
        overlap in wavelength, so the file order is NOT monotonic.
        """
        return np.argsort(self.wavelength, kind="stable")

    @property
    def detectors_present(self) -> list[int]:
        return sorted(int(d) for d in np.unique(self.detector))

    # ---- backplanes -----------------------------------------------------
    def plane(self, name: str) -> np.ndarray:
        """Backplane by its label name, e.g. ``LATITUDE``."""
        try:
            return self.backplanes[name]
        except KeyError:
            raise KeyError(
                f"{self.name}: no backplane named {name!r}; "
                f"available: {list(self.backplanes)[:12]}..."
            ) from None

    def std_dev_plane(self) -> tuple[str, np.ndarray, int]:
        """The data-band standard-deviation backplane and the band it refers to.

        Returns ``(plane name, values, 1-based band number)``.  The label says
        this is the standard deviation of ONE selected band
        (``STD_DEV_SELECTED_BAND_NUMBER``), not a per-band uncertainty.
        """
        names = [k for k in self.backplanes if k.endswith("_STD_DEV") and "ANGLE" not in k]
        if len(names) != 1:
            raise KeyError(f"{self.name}: expected one data STD_DEV plane, found {names}")
        band = int(self.label.require("QUBE.STD_DEV_SELECTED_BAND_NUMBER"))
        return names[0], self.backplanes[names[0]], band

    # ---- pixels ---------------------------------------------------------
    def finite_band_fraction(self) -> np.ndarray:
        """Per pixel, the fraction of core bands that hold a real value."""
        return np.isfinite(self.core).mean(axis=0)

    def on_target(self) -> np.ndarray:
        """Pixels whose line of sight hits the body (INTERCEPT_ALTITUDE == 0)."""
        if "INTERCEPT_ALTITUDE" not in self.backplanes:
            raise KeyError(f"{self.name}: no INTERCEPT_ALTITUDE backplane")
        return self.backplanes["INTERCEPT_ALTITUDE"] == 0.0


def _as_list(v) -> list:
    return v if isinstance(v, list) else [v]


def read_label(path: str | Path) -> tuple[Label, int]:
    """Read the attached label.  Returns the label and RECORD_BYTES."""
    path = Path(path)
    with path.open("rb") as fh:
        head = fh.read(4096)
        m_rec = _find_int(head, b"RECORD_BYTES")
        m_lab = _find_int(head, b"LABEL_RECORDS")
        if m_rec is None or m_lab is None:
            raise LabelError(f"{path.name}: RECORD_BYTES / LABEL_RECORDS not in first 4 kB")
        fh.seek(0)
        raw = fh.read(m_rec * m_lab)
    text = raw.replace(b"\x00", b" ").decode("latin-1")
    return parse_label(text), m_rec


def _find_int(buf: bytes, key: bytes) -> int | None:
    i = buf.find(key)
    if i < 0:
        return None
    rest = buf[i + len(key) : i + len(key) + 40].split(b"\n", 1)[0]
    rest = rest.replace(b"=", b" ").split()
    return int(rest[0]) if rest else None


def read_cube(path: str | Path) -> Cube:
    """Read one NIMS QUB file."""
    path = Path(path)
    label, record_bytes = read_label(path)

    if _as_list(label.require("QUBE.AXIS_NAME")) != ["SAMPLE", "LINE", "BAND"]:
        raise LabelError(f"{path.name}: unsupported AXIS_NAME {label.get('QUBE.AXIS_NAME')}")
    ns, nl, nb = (int(x) for x in label.require("QUBE.CORE_ITEMS"))
    s_suf, l_suf, b_suf = (int(x) for x in label.require("QUBE.SUFFIX_ITEMS"))
    if s_suf or l_suf:
        raise LabelError(f"{path.name}: sample/line suffixes are not supported")
    if label.require("QUBE.CORE_ITEM_TYPE") != "VAX_REAL" or int(label.require("QUBE.CORE_ITEM_BYTES")) != 4:
        raise LabelError(f"{path.name}: only 4-byte VAX_REAL cores are supported")

    suffix_names = [str(x) for x in _as_list(label.get("QUBE.BAND_SUFFIX_NAME", []))]
    suffix_units = [str(x) for x in _as_list(label.get("QUBE.BAND_SUFFIX_UNIT", []))]
    suffix_types = [str(x) for x in _as_list(label.get("QUBE.BAND_SUFFIX_ITEM_TYPE", []))]
    if len(suffix_names) != b_suf:
        raise LabelError(
            f"{path.name}: {b_suf} suffix planes but {len(suffix_names)} BAND_SUFFIX_NAME entries"
        )
    if len(set(suffix_names)) != len(suffix_names):
        raise LabelError(f"{path.name}: duplicate backplane names")
    if any(t != "VAX_REAL" for t in suffix_types):
        raise LabelError(f"{path.name}: non-VAX_REAL backplane types {set(suffix_types)}")

    offset = (int(label.require("^QUBE")) - 1) * record_bytes
    n_plane = nl * ns
    n_values = (nb + b_suf) * n_plane
    with path.open("rb") as fh:
        fh.seek(offset)
        buf = fh.read(n_values * 4)
    if len(buf) != n_values * 4:
        raise LabelError(
            f"{path.name}: file too short, wanted {n_values * 4} bytes after offset {offset}, got {len(buf)}"
        )

    values = vax_f_to_float(buf).reshape(nb + b_suf, nl, ns)
    codes = special_code(buf).reshape(nb + b_suf, nl, ns)

    core = values[:nb]
    base = float(label.get("QUBE.CORE_BASE", 0.0))
    mult = float(label.get("QUBE.CORE_MULTIPLIER", 1.0))
    if base != 0.0 or mult != 1.0:
        core = base + mult * core
    core = core.astype(np.float32)

    s_base = [float(x) for x in _as_list(label.get("QUBE.BAND_SUFFIX_BASE", [0.0] * b_suf))]
    s_mult = [float(x) for x in _as_list(label.get("QUBE.BAND_SUFFIX_MULTIPLIER", [1.0] * b_suf))]
    backplanes = {
        name: (s_base[i] + s_mult[i] * values[nb + i]).astype(np.float32)
        for i, name in enumerate(suffix_names)
    }
    units = dict(zip(suffix_names, suffix_units)) if len(suffix_units) == b_suf else {}

    core_codes = codes[:nb]
    special_counts = {
        name: int((core_codes == w2).sum()) for w2, name in SPECIAL_WORD2.items()
    }
    special_counts["OTHER_SPECIAL"] = int(
        (~np.isfinite(values[:nb])).sum() - sum(special_counts.values())
    )

    def band_array(key: str, dtype) -> np.ndarray:
        arr = np.asarray(_as_list(label.require(f"QUBE.BAND_BIN.{key}")), dtype=dtype)
        if arr.size != nb:
            raise LabelError(f"{path.name}: {key} has {arr.size} entries, expected {nb}")
        return arr

    return Cube(
        name=path.stem,
        path=path,
        label=label,
        core=core,
        wavelength=band_array("BAND_BIN_CENTER", np.float64),
        detector=band_array("BAND_BIN_DETECTOR", np.int64),
        grating_position=band_array("BAND_BIN_GRATING_POSITION", np.int64),
        original_band=band_array("BAND_BIN_ORIGINAL_BAND", np.int64),
        solar_flux=band_array("BAND_BIN_SOLAR_FLUX", np.float64),
        sensitivity=band_array("BAND_BIN_SENSITIVITY", np.float64),
        backplanes=backplanes,
        backplane_units=units,
        core_special_counts=special_counts,
    )
