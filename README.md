# europa-fisher-salts

유로파 Galileo/NIMS 근적외선 분광(1.3–2.5 µm)에서 수화염 정보가 얼음 물리 상태·장애모수와 얼마나 겹치는지를 국소 Fisher 정보로 분해하고, 사전 제약으로 회복되는 정보를 계산하는 코드이다. 논문의 그림·표와 본문 수치는 이 저장소의 스크립트로 다시 만들 수 있다. 다른 연구자의 자료는 `inputs/README.md`의 출처에서 받아 넣는다.

*Local Fisher-information decomposition of hydrated-salt information in Europa NIMS spectra: loss to ice physical state and nuisance parameters, and recovery under prior constraints.*

## 구성

```
envd/                 순방향 모형(Hapke, 온도·입경·결정도), 사전분포, MAP, 열모형, 경로 설정(paths.py)
nimscore/             NIMS PDS 큐브 읽기·잡음 모형 (extract.py에서 사용)
scripts/              원고에 쓰인 계산과 그림
inputs/               광학상수, 실험실 스펙트럼, 열물성 지도를 둘 위치와 출처 (inputs/README.md)
outputs/              원고에 인용된 계산 결과(CSV·작은 NPZ)
figures/              논문 그림 (scripts/fig_*.py 출력)
archive/              원고 본문에서 뺀 실험 (심사 대응용 보관, 아래 참조)
data/                 추출한 관측 스펙트럼·온도 사전분포 위치 (저장소에 없음)
```

## 설치

Python 3.11 이상.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OMP_NUM_THREADS=1          # 병렬 작업 시 권장
export EUROPA_DATA=$PWD/data      # 기본값과 같음, 다른 위치를 쓸 때만 바꿈
```

그림 글꼴은 Inter이다. 없으면 matplotlib 기본 글꼴로 그려진다.

## 재현 순서

논문 수치는 결정질 분율 사전분포를 균등분포 c ~ U(0,1)로 둔 기준 모형(H0) 재적합 상태에서 계산하였다. 재적합 이후 단계는 환경변수 `ENVD_SFX=_cu`로 실행하며, 이 경우 스크립트는 `outputs/*_cu`를 읽고 쓴다. 환경변수 없이 실행하면 이전 사전분포 Beta(4,2) 상태(`outputs/e12` 등)를 쓴다. 두 상태의 비교는 `scripts/summ_cu.py`로 출력한다.

```bash
export ENVD_SFX=_cu
```

모든 명령은 저장소 최상위에서 실행한다. 4단계 이후는 `outputs/`에 이미 있는 결과를 덮어쓴다. 그림만 다시 그리려면 6단계만 실행하면 된다.

| 단계 | 명령 | 출력 |
|---|---|---|
| 1. 스펙트럼 추출 | `python scripts/extract.py PDS_DIR --out data/obs.npz --products 15e015ti,11e001ci` | `data/obs.npz` |
| | `python scripts/extract.py PDS_DIR --out data/obs_rest.npz --products 14e005ci,15e001ci,15e014ci,17e005ci,11e002ci,12e005ci,17e010ci,c3e001ci,c3e004ci,e6e001ti,e6e006ci,17e008ci,17e009ti,e6e002ci,g2e002ci,12e001ci` | `data/obs_rest.npz` |
| 2. 온도 사전분포 | `python scripts/tprior3.py data/obs.npz --out data/tprior3.npz` | `data/tprior3.npz` |
| | `python scripts/tprior3.py data/obs_rest.npz --out data/tprior3_rest.npz` (약 40분) | `data/tprior3_rest.npz` |
| 3. 기준 모형 MAP 상태 | `python scripts/run_e12.py --obs data/obs.npz --tprior data/tprior3.npz --out outputs/e12` | `outputs/e12` |
| | 나머지 16관측은 `obs_rest.npz`와 그 온도 사전분포로 같은 명령을 `--per 40 --products ...`로 실행 → `outputs/e12_ext`, `outputs/e12_rest7` | |
| 3b. 결정도 균등 사전 재적합 | `python scripts/refit_h0_cunif.py` | `outputs/e12_cu`, `e12_rest7_cu`, `e12_ext_cu` |
| 4. 불일치 방향(실험실 잔차) | `python scripts/run_mismatch.py --out outputs/mismatch` | `outputs/mismatch/rho_*.npz` |
| 5. Fisher 분해 | `python scripts/run_fisher.py --out outputs/fisher_h1` (`--hscale 0.5`, `2` → `fisher_h0.5`, `fisher_h2`) | 대표 두 관측 |
| | `python scripts/run_fisher_all.py --out outputs/fisher_all` | 18관측 |
| | `python scripts/run_fisher_prior.py --out outputs/fisher_prior` | 사전 포함 $I_{\rm eff}^{(\pi)}$ |
| | `python scripts/run_fisher_precision.py` | 정밀도 곡선, 염화물 흡수 이동·평활 |
| | `python scripts/run_variogram.py --out outputs/variogram` → `python scripts/run_cov_models.py --out outputs/cov_models` | 오차 공분산(부록) |
| | `python scripts/run_fisher_ssa.py --out outputs/fisher_ssa` (`--lab-constrained --out outputs/fisher_ssa_labc`) | SSA 단계 불일치 강건성 |
| 6. 그림·표 | `python scripts/fig_fit_h0.py`, `fig_fisher.py`, `fig_fisher_precision.py`, `fig_variogram.py`, `make_tables.py data/obs.npz data/obs_rest.npz` | `figures/`, `paper/tab_*_rows.tex` (`paper/` 폴더를 먼저 만듦) |

NIMS 큐브는 NASA PDS Imaging Node에서 받는다. 계산 시간은 10스레드 기준 3단계가 가장 길다(수 시간). `envd/ckpt.py`가 작업별 결과를 저장하므로 중단 후 다시 실행하면 이어서 계산한다.

## 원고 대응표

결과 폴더는 `ENVD_SFX=_cu` 기준 이름에 `_cu`를 붙인 폴더이다(예: `outputs/fisher_all_cu/`).

| 원고 | 스크립트 | 결과 |
|---|---|---|
| 그림 `fig:fit_h0` (2.4절) | `fig_fit_h0.py` | `outputs/e12/phi.npz` |
| 그림 `fig_derivs` (3장, 분광 미분 방향) | `fig_derivs.py` | `outputs/fisher_review5/pixels.csv` |
| 2.4절 결정도 균등 사전 재적합 | `refit_h0_cunif.py`, `summ_cu.py` | `outputs/e12*_cu/` |
| 투고 전 점검(전 화소 평가, 입경 제약 분리 등) | `run_fisher_review5.py` | `outputs/fisher_review5_cu/` |
| 염 분율 정밀도 하한 | `run_fisher_crb.py` | `outputs/fisher_crb_cu/` |
| 프로파일 가능도, 그림 `fig_profile` | `run_profile.py`, `fig_profile.py` | `outputs/profile_cu/` |
| 표 `tab:fisher`, 4.1절 | `run_fisher_all.py` | `outputs/fisher_all/obs_summary.csv`, `salt_shares.csv` |
| 그림 `fig:fisher_shares`, `fig:fisher_eigen` (4.1–4.2절) | `fig_fisher.py` | `outputs/fisher_all/` |
| 4.3절 사전 포함 회복 | `run_fisher_prior.py` | `outputs/fisher_prior/` |
| 그림 `fig:fisher_precision` (4.3절) | `run_fisher_precision.py`, `fig_fisher_precision.py` | `outputs/fisher_precision/` |
| 4.4절 수치 미분 간격 | `run_fisher.py --hscale` | `outputs/fisher_h0.5`, `fisher_h1`, `fisher_h2` |
| 4.4절 염화물 흡수 이동·평활 | `run_fisher_precision.py` (B) | `outputs/fisher_precision/` |
| 4.4절 SSA 단계 불일치 | `run_fisher_ssa.py` | `outputs/fisher_ssa/`, `fisher_ssa_labc/` |
| 표 `tab:obs` (부록 A) | `make_tables.py` | `outputs/verdict/verdicts.csv` 및 관측 파일 |
| 표 `tab:fisher_all` (부록 A) | `run_fisher_all.py`, `run_fisher_prior.py` | `outputs/fisher_all/`, `fisher_prior/` |
| 표 `tab:oc`, `tab:prior` (부록) | `envd/optics.py`, `envd/model.py` (설정값) | `inputs/optical_constants/` |
| 부록 B 오차 공분산, 그림 `fig:variogram` | `run_variogram.py`, `run_cov_models.py`, `fig_variogram.py` | `outputs/variogram/`, `cov_models/` |

## 보관 실험 (`archive/`)

원고 본문에는 쓰지 않았지만 심사 대응을 위해 보관한 계산이다. 각 폴더의 스크립트는 저장소 최상위 경로를 기준으로 실행되며 `scripts/`의 모듈을 불러온다. 보관 결과는 각 폴더의 `outputs/`에 있고, 다시 계산하면 최상위 `outputs/`에 쓴다.

- **9절 진단(본문 삭제)**: 국소 KL 지표(`scripts/run_fisher.py`의 `local_kl` 출력, `outputs/fisher_h*/local_kl.csv`), 염×불일치 대응 주입(`scripts/run_mismatch.py`의 `cells.csv`), 지표–주입 대비 상관(`scripts/fig_fisher.py`의 `fig_fisher_qt`). 원고 계산과 같은 스크립트에서 함께 나오므로 `scripts/`에 둔다.
- `archive/struct_mismatch/`: 구조적 불일치를 장애모수 β로 넣은 적합 실험(`run_struct.py`, `struct_basis.py`, `struct_eval.py`).
- `archive/followup_regional/`: 관측별 판정, 지역 차이·반사실 교차, 실험실 대조, 검토 민감도 등 후속 연구로 넘긴 계산. `archive/struct_mismatch/`의 스크립트는 `run_zomega.py`를 불러오므로 `PYTHONPATH=archive/followup_regional`로 실행한다.

## 입력 자료

광학상수(Grundy & Schmitt 1998, Mastrapa et al. 2009, Dalton & Pitman 2012, Cruz Mermy et al. 2023 그림 판독), 실험실 스펙트럼(Hayes & Li 2025, De Angelis et al. 2017, Berdis et al. 2025), 열물성 지도(Lange et al. 2026)는 배포 조건을 지키기 위해 저장소에 넣지 않았다. 받는 곳과 둘 경로는 [`inputs/README.md`](inputs/README.md)에 있다.

## 인용

원고 게재 후 서지 정보를 추가한다.
