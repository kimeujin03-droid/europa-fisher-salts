# data/

Extracted NIMS spectra and temperature priors are written here (or to `$EUROPA_DATA`).
They are not in the repository (size, and they are derived from PDS cubes).

- `obs.npz`        representative observations 15e015ti, 11e001ci (`scripts/extract.py`)
- `obs_rest.npz`   the other 16 observations (`scripts/extract.py --products ...`)
- `tprior3.npz`, `tprior3_rest.npz`   per-pixel temperature priors (`scripts/tprior3.py`)
