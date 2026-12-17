# inputs/

다른 연구자가 배포한 자료와 문헌 그림 판독값은 저장소에 넣지 않았다. 아래 출처에서 받아 표의 경로에 두면 `envd/optics.py`, `scripts/tprior3.py`, `scripts/run_labsalt.py`, `scripts/run_mismatch.py` 등이 그대로 읽는다. 저장소에 있는 것은 `thermal/albedo_quarterdeg.npz`(USGS 모자이크에서 만든 0.25° 평균 밝기)뿐이다.

| 경로 | 내용 | 출처 |
|---|---|---|
| `optical_constants/ice_T/ice_Ih_{80..140}K_GrundySchmitt1998_SSHADE.data.txt` (+ `.header.txt`) | 결정질 얼음 k, 80–140 K(10 K 간격) | Grundy & Schmitt (1998), SSHADE: https://doi.org/10.26302/SSHADE/EXPERIMENT_BS_20120924_011 |
| `optical_constants/mastrapa2009/Mastrapa_2009_ApJ_dataset-{6,7,8}_*.txt` | 저밀도 비정질 얼음 n, k (80, 100, 120 K) | Mastrapa et al. (2009), ApJ 701, 1347. NASA PDS SBN 얼음 분광 자료: https://sbn.psi.edu/pds/resource/icespec.html |
| `optical_constants/library_v4/{hexahydrite,epsomite,bloedite,...}.csv` | 황산염 광학상수(원 수치표) | Dalton & Pitman (2012), JGR 117, E09001 보충자료: https://doi.org/10.1029/2011JE004036 |
| `optical_constants/v3_digitized/*.csv` | 수화 염화마그네슘·미라빌라이트·SAO 등(그림 판독) | Cruz Mermy et al. (2023), Icarus 394, 115379의 광학상수 그림(원 자료: Hanley et al. 2014; Carlson et al. 2005). 열 `wavelength_um, n, k, n_status, k_status` |
| `hayes_li_2025/ReflSpectra_SAO_Water_Mixes.mat` | 실험실 얼음–SAO 혼합 반사 스펙트럼 | Hayes & Li (2025), Icarus 434, 116543. 자료: https://doi.org/10.5281/zenodo.13852483 (CC BY 4.0) |
| `cryogenic_reflectance/DeAngelis2017_Fig2_digitized_93K.csv` | 93 K 에프소마이트 반사율(그림 2 판독) | De Angelis et al. (2017), Icarus: https://doi.org/10.1016/j.icarus.2016.07.022 |
| `cryogenic_reflectance/Berdis2025_Fig4_digitized_115-117K.csv`, `Berdis2025_Fig3_Fig6_digitized.csv` | 에프소마이트·얼음 혼합 반사율(그림 판독) | Berdis et al. (2025), PSJ 6, 238: https://doi.org/10.3847/PSJ/ae0a24 |
| `thermal/Europa_Lange2026.csv` | 0.5° 격자 Bond 알베도·열관성 (`latitude_deg_N, longitude_deg_W, longitude_deg_E, Bond_albedo, thermal_inertia_J_m-2_K-1_s-0.5`) | Lange et al. (2026), arXiv:2604.14374. 자료: https://doi.org/10.7910/DVN/QE5QXM |

판독값을 만든 방법(축 보정, 보간 규칙)은 원고 부록 A에 적었다. 같은 그림에서 다시 판독한 값은 소수 자리에서 다를 수 있다.
