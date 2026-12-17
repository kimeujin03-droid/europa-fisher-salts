"""Delta S_obs = S_L^obs - S_T^obs (representative pair, verdict table) and R = Delta S_obs - (Delta comp + Delta env).
CIs: normal combination of the block-bootstrap CI (observed) and the pair-bootstrap CI (E3), independent resamplings.
    python scripts/residual.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "outputs"
V = pd.read_csv(OUT / "verdict/verdicts.csv").set_index("product"); S = pd.read_csv(OUT / (sys.argv[1] if len(sys.argv) > 1 else "e3") / "summary.csv", index_col=0)
se = lambda lo, hi: (hi - lo) / 3.92
L, T = V.loc["15e015ti"], V.loc["11e001ci"]
d = L.S_obs - T.S_obs; sd = np.hypot(se(L.lo95, L.hi95), se(T.lo95, T.hi95))
tot = S.loc["total", "mean"]; st = se(S.loc["total", "lo95"], S.loc["total", "hi95"])
r = d - tot; sr = np.hypot(sd, st)
out = pd.DataFrame({"mean": [d, r], "lo95": [d - 1.96 * sd, r - 1.96 * sr], "hi95": [d + 1.96 * sd, r + 1.96 * sr]}, index=["dS_obs", "R"])
out.to_csv(OUT / (sys.argv[1] if len(sys.argv) > 1 else "e3") / "residual.csv", float_format="%.5f"); print(out.round(4))
