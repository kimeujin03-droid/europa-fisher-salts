"""LaTeX rows for tab:obs and tab:verdict_all from the obs files and outputs/verdict/verdicts.csv.
    python scripts/make_tables.py OBS.npz [OBS2.npz ...]  -> paper/tab_obs_rows.tex, paper/tab_verdict_rows.tex"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
V = pd.read_csv(ROOT / "outputs/verdict/verdicts.csv").set_index("product")
REP = {"15e015ti", "11e001ci"}; HK = {"L": "선행", "T": "후행"}
rows_o, rows_v = [], []
for f in sys.argv[1:]:
    D = np.load(f, allow_pickle=True)
    for p in dict.fromkeys(D["product"]):
        if p not in V.index: continue
        m = D["product"] == p; v = V.loc[p]
        med = lambda k: np.nanmedian(D[k][m].astype(float))
        tag = r"\obs{" + p + "}" + (r"$^\dagger$" if p in REP else "")
        rows_o.append((v.lonW, f"{tag} & {HK[v.hemi]} & {int(m.sum()):,} & {med('lat'):.1f} & {v.lonW:.1f} & {med('inc'):.1f} & {med('pha'):.1f} & {med('lst'):.1f} & {v.f_PPR:.2f} \\\\".replace(",", "{,}")))
        rows_v.append((v.lonW, f"{tag} & {HK[v.hemi]} & {int(v.n)} & {v.m0:+.3f} & {v.S_obs:+.3f} & [{v.lo95:+.3f}, {v.hi95:+.3f}] & {v.lo95_vs_lab:+.3f} & {v.z0_med:.2f} & {v.z1_med:.2f} & {v.f_salt_E1:.2f} & {v.verdict_lab}{'$^{a}$' if v.verdict_lab == '추가 염 지지' else ''} \\\\"))
(ROOT / "paper/tab_obs_rows.tex").write_text("\n".join(r for _, r in sorted(rows_o)) + "\n")
(ROOT / "paper/tab_verdict_rows.tex").write_text("\n".join(r for _, r in sorted(rows_v)) + "\n")
print(len(rows_o), "observations")
