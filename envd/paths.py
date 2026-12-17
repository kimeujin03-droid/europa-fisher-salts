"""Repository paths. Input tables ship in inputs/; extracted NIMS spectra and temperature priors
(obs.npz, obs_rest.npz, tprior3.npz) are written to data/ or to $EUROPA_DATA."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
DATA = os.environ.get("EUROPA_DATA", str(ROOT / "data"))
HL = str(INPUTS / "hayes_li_2025" / "ReflSpectra_SAO_Water_Mixes.mat")
CRYO = INPUTS / "cryogenic_reflectance"
