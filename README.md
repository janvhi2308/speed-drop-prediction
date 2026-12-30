<div align="center">

# Does Weather Help Predict Hazardous Freeway Speed Drops?

**A Controlled Evaluation of Multimodal Fusion, Gating, and Missing Data on METR-LA & PEMS-BAY**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-9ACD32)](https://lightgbm.readthedocs.io/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](paper/Weather_gating_and_missing_data_in_speed_drop_prediction.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*Official reproducible codebase for the paper by Janvhi Chaurasia, Anand Rawat, Maahi Chaurasiya, Malishka Chawdhery, Khushi Burman, and Brijesh Kumar Chaurasia.*

[Key Findings](#-key-findings) · [Results](#-benchmark-results) · [Pipeline](#-experimental-pipeline) · [Quickstart](#-quickstart--reproducibility) · [Paper & Citation](#-paper--citation)

</div>

---

## Overview

This project studies **30-minute-ahead prediction of hazardous freeway speed drops** (a drop of at least **15 mph and 35%** from the current speed within the next 30 minutes) across two public loop-detector networks:

- **METR-LA** — 207 detectors, Los Angeles freeways (Mar–Jun 2012, 6.5M valid records)
- **PEMS-BAY** — 325 detectors, San Francisco Bay Area (Jan–Jun 2017, 16.9M records)

Traffic streams are paired with hourly **ERA5 weather reanalysis** (via Open-Meteo in local time) and **road-context features** (coordinates, local sensor density, distance to city center, elevation). Using chronological splits, repeated seeds, placebo controls, and **day-block bootstrap 95% confidence intervals**, the codebase rigorously tests three common assumptions in multimodal traffic-safety modeling:

1. **RQ1 — Weather:** Does adding weather improve prediction, and if not, why?
2. **RQ2 — Gated Fusion:** Does a learned fusion gate add value beyond parameter count and plain averaging, and do gate weights reflect true importance?
3. **RQ3 — Missing Data:** How robust are models to sensor outages once indirect leakage through derived context inputs is removed?

---

## Key Findings

| Research Question | Headline Finding |
| :--- | :--- |
| **RQ1: Weather** | Adding weather **lowers test PR-AUC in all 6 test windows** (5 of which contain rain) for both LightGBM and MLP. On main splits, LightGBM drops by **−0.029** (METR-LA) and **−0.038** (PEMS-BAY dry). **Random-day weather** is just as harmful (**−0.025** / **−0.043**), while **shuffled weather** has near-zero effect (**+0.000** / **+0.001**) — pointing to **day-level memorization** via slowly varying inputs like pressure. |
| **RQ2: Learned Gate** | The gate's value **does not transfer across networks**: on METR-LA it matches plain encoder averaging (**+0.001**, 95% CI [−0.006, +0.008]); on PEMS-BAY it beats averaging by **+0.022** (dry) and **+0.037** (wet) by limiting weather damage. In **no window** does gated fusion beat LightGBM without weather. Gate weights rank modalities correctly (19/20 seed–regime pairs) but **misstate effect sizes** (e.g., weather gets 22% weight in free flow yet removing it improves PR-AUC by ~4%). |
| **RQ3: Missing Data** | Masking only the traffic encoder leaves derived `congestion_level` visible in the gate context, inflating apparent robustness from **0.248 → 0.279** at 30% missing traffic and **0.100 → 0.171** at 100% missing traffic. Under complete traffic outage, every model falls below the **historical-rate table (0.216)**. |

---

## Key Figures

### 1. Weather Ablation & Placebo Controls (METR-LA)
*Effect on test PR-AUC of adding weather features to LightGBM (`traffic+road`). Slowly varying day-level signals like sea-level pressure drive the drop; random-day placebo weather matches observed weather, while record-shuffled weather is harmless.*

<p align="center">
  <img src="reference_results/figures/weather.png" alt="Weather ablation and placebo controls on METR-LA" width="540">
</p>

### 2. Gate Weights vs. Measured Source Importance (METR-LA)
*(a) Mean learned gate weights by congestion regime. (b) Relative PR-AUC lost when each modality (and its derived context) is removed. Error bars show seed range across 5 seeds.*

<p align="center">
  <img src="reference_results/figures/gate.png" alt="Gate weights vs measured importance by congestion regime" width="760">
</p>

---

## Experimental Pipeline

```mermaid
flowchart LR
    A["Public Data<br/>METR-LA & PEMS-BAY<br/>(Zenodo / DCRNN)"] --> D["Feature & Label Builder<br/>30-min speed drop >= 15 mph & 35%"]
    B["ERA5 Weather<br/>(Open-Meteo, local time)"] --> D
    C["Road Context<br/>coords, density, dist, elev"] --> D
    D --> E["Chronological Splits<br/>4 METR-LA + 2 PEMS-BAY windows<br/>(+ purged boundary check)"]
    E --> F["Models & Controls<br/>Historical Rate · LogReg · LightGBM<br/>MLP · Avg Fusion · Gated Fusion<br/>Random-day & Shuffled Placebos"]
    F --> G["Evaluation & Stress Tests<br/>PR-AUC · Day-Block Bootstrap CIs<br/>Missing-Modality Leak Audit · Calibration"]
    G --> H["Outputs<br/>Tables, JSON Logs & Figures"]
```

---

## Benchmark Results

### METR-LA Main Test Window (5–27 June 2012 · 1,201,845 records · 3.52% positive)
*Random ranking PR-AUC = 0.035. Intervals are 95% day-block bootstrap (1,000 replicates over 23 test days).*

| Model | Seeds | PR-AUC | 95% CI | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Historical rate (`sensor × hour × weekday`) | 1 | 0.216 | [0.189, 0.238] | 0.870 |
| Logistic regression, all inputs | 1 | 0.102 | [0.096, 0.109] | 0.778 |
| LightGBM, weather only | 1 | 0.058 | [0.053, 0.064] | 0.666 |
| LightGBM, road only | 1 | 0.072 | [0.065, 0.078] | 0.714 |
| LightGBM, traffic only | 1 | 0.301 | [0.280, 0.318] | 0.890 |
| LightGBM, weather + traffic | 1 | 0.274 | [0.257, 0.289] | 0.878 |
| **LightGBM, traffic + road** | **5** | **0.367 ± 0.001** | **[0.335, 0.393]** | **0.914** |
| LightGBM, all three | 5 | 0.338 ± 0.002 | [0.312, 0.360] | 0.908 |
| MLP, traffic + road | 5 | 0.321 ± 0.004 | [0.292, 0.345] | 0.901 |
| MLP, all three | 5 | 0.307 ± 0.004 | [0.279, 0.329] | 0.896 |
| MLP, all three (parameter-matched) | 5 | 0.313 ± 0.004 | [0.285, 0.336] | 0.897 |
| MLP, all three (modality dropout) | 5 | 0.296 ± 0.004 | [0.272, 0.316] | 0.893 |
| Gated fusion (no modality dropout) | 5 | 0.319 ± 0.005 | [0.288, 0.345] | 0.897 |
| Gated fusion (full) | 5 | 0.317 ± 0.004 | [0.287, 0.342] | 0.897 |
| LightGBM, traffic + historical rate | 3 | 0.378 ± 0.001 | [0.340, 0.407] | 0.915 |
| LightGBM, traffic + road + neighbours + lags | 3 | 0.380 ± 0.001 | [0.353, 0.401] | 0.918 |

### PEMS-BAY Wet & Dry Windows (3 seeds · 1.0% positive)

| Model | Wet Window PR-AUC (2 Mar–5 Apr) | Dry Window PR-AUC (27 May–30 Jun) |
| :--- | :---: | :---: |
| Historical rate | 0.244 [0.222, 0.267] | 0.215 [0.188, 0.241] |
| **LightGBM, traffic + road** | **0.315 ± 0.003** | **0.310 ± 0.003** |
| LightGBM, all three | 0.290 ± 0.008 | 0.272 ± 0.011 |
| LightGBM, random-day weather | 0.257 ± 0.016 | 0.267 ± 0.008 |
| LightGBM, shuffled weather | 0.311 ± 0.007 | 0.312 ± 0.006 |
| MLP, traffic + road | 0.238 ± 0.006 | 0.269 ± 0.002 |
| MLP, all three | 0.190 ± 0.004 | 0.239 ± 0.005 |
| Average fusion, all three | 0.176 ± 0.013 | 0.263 ± 0.013 |
| Gated fusion, all three | 0.213 ± 0.011 | 0.284 ± 0.008 |

### Missing-Modality Stress Test (METR-LA · Test PR-AUC)

| Model | Weather 30% / 100% | Traffic 30% / 100% | Road 30% / 100% |
| :--- | :---: | :---: | :---: |
| Gated fusion, context left visible *(leaked)* | 0.318 / 0.319 | 0.279 / 0.171 | 0.294 / 0.234 |
| Gated fusion, context masked at test | 0.318 / 0.320 | 0.248 / 0.100 | 0.294 / 0.234 |
| Gated fusion, context masked in training too | 0.316 / 0.317 | 0.265 / 0.107 | 0.294 / 0.236 |
| MLP, no modality dropout | 0.307 / 0.309 | 0.226 / 0.046 | 0.276 / 0.207 |
| MLP, modality dropout | 0.296 / 0.299 | 0.245 / 0.091 | 0.278 / 0.235 |
| LightGBM, native missing values | 0.276 / 0.254 | 0.248 / 0.047 | 0.291 / 0.179 |
| LightGBM, modality dropout | 0.337 / 0.347 | 0.275 / 0.103 | 0.308 / 0.245 |

---

## Repository Structure

```text
speed-drop-prediction/
├── paper/
│   └── Weather_gating_and_missing_data_in_speed_drop_prediction.pdf
├── reference_results/        # Archived metrics, logs, summaries & figures for every run
│   ├── figures/              # weather.png, gate.png
│   ├── logs/                 # Per-run METR-LA JSON logs
│   ├── bay_logs/             # Per-run PEMS-BAY JSON logs
│   ├── summary.csv           # Compact METR-LA results table
│   ├── summary.json          # Full METR-LA stats & bootstrap CIs
│   ├── bay_summary.json      # Full PEMS-BAY & purge stats
│   ├── stress_lgb.json       # LightGBM missing-modality results
│   └── stress_nn.json        # Neural missing-modality & gate weight logs
├── src/                      # Self-contained experiment scripts (data → stats → figures)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Quickstart & Reproducibility

**Requirements:** Python 3.11+, ~8 GB free RAM, ~10 GB disk space. For neural network experiments, a CUDA-enabled PyTorch build (6 GB VRAM is sufficient).

```bash
git clone https://github.com/janvhi2308/speed-drop-prediction.git
cd speed-drop-prediction
pip install -r requirements.txt
```

> Run every command from the repository root. Completed runs are automatically skipped, so interrupted batches can be safely resumed.

### 1. Download & Prepare Data
```bash
python src/download.py         # METR-LA & PEMS-BAY speeds (Zenodo 5724362) + sensor graphs (DCRNN)
python src/fetch_context.py    # Hourly ERA5 weather in local time & elevation (Open-Meteo)
python src/build.py            # METR-LA features & labels
python src/label_audit.py      # Label diagnostics; writes data/low.npy
python src/bay_build.py        # PEMS-BAY features & weather
```

### 2. Run METR-LA Experiments
```bash
python src/simple.py           # Historical-rate table & logistic regression
python src/run_lgb_main.py     # LightGBM baselines & weather controls (CPU)
python src/run_lgb_extra.py    # Historical rate as feature & sustained-drop label
python src/nn.py main 42,1,2,3,4 caf,mlp,mlpdrop,cafnodrop,noctx,mean,cafstrict,mlpwide,mlptr
python src/nn.py F1 42,1,2 caf,mlp,mlpdrop,mean,mlptr   # Repeat for F2 and F3
python src/stress_nn.py        # Missing-modality stress tests & gate weights
python src/stress_lgb.py       # LightGBM missing-modality tests
python src/stats.py            # Writes results/summary.json
python src/make_figures.py     # Writes results/figures/ and results/summary.csv
```

### 3. Run PEMS-BAY & Split-Boundary Checks
```bash
python src/bay_clim.py
python src/bay_lgb.py bay 42,1,2 tr,all,placebo,iid          # Repeat for baywet
python src/bay_nn.py bay 42,1,2 mlptr,mlp,mlpwide,mean,caf   # Repeat for baywet

# Linux / macOS:
PART=lgb python src/purge.py
PART=nn  python src/purge.py

# Windows PowerShell:
# $env:PART="lgb"; python src/purge.py
# $env:PART="nn";  python src/purge.py

python src/bay_stats.py        # Writes results/bay_summary.json
```

> `reference_results/` preserves the exact metrics from every published run; new runs write to `results/`. LightGBM reproduces closely; GPU neural runs may vary slightly across hardware.

---

## Naming Reference

| Key | Description |
| :--- | :--- |
| `traffic_road`, `tr` | Traffic + road inputs (no weather) |
| `all_concat`, `all` | Traffic + road + weather inputs |
| `placebo` | Weather swapped with a random other day (same split & time of day) |
| `iid` | Weather randomly shuffled across records |
| `md` | Trained with modality dropout |
| `caf` | Learned gated fusion network (59,524 params) |
| `cafnodrop` / `noctx` / `cafstrict` | Gate without modality dropout / without context vector / with context masked in training |
| `mean` | Same separate encoders, plain average instead of a learned gate |
| `mlp` / `mlpdrop` / `mlpwide` / `mlptr` | Concat MLP / with modality dropout / size-matched (55,553 params) / without weather |
| `F1`–`F3` | Earlier rolling-origin METR-LA test windows |
| `bay` / `baywet` | PEMS-BAY dry and wet test windows |
| `purge` | Boundary records whose 30-min label crosses a split removed |

---

## Practical Checklist for Multimodal Traffic-Safety Studies

1. **Always report a historical-rate table** (`sensor × hour × weekday`) to separate recurring patterns from real-time forecasting skill.
2. **Add a random-day placebo control** for any network-wide input (weather, holidays, calendar signals) — zero extra data, one extra run.
3. **Compare learned gates fairly** against both a plain average and a parameter-matched MLP across **more than one network**.
4. **Audit gate/attention weights** via direct modality-removal ablations rather than reading weights as importance.
5. **Eliminate indirect leakage in missing-data tests** by masking every feature derived from the dropped modality.
6. **Use day-block bootstrap intervals**, not record-level CIs, to respect within-day autocorrelation.

---

## Paper & Citation

Full manuscript available here: **[Weather_gating_and_missing_data_in_speed_drop_prediction.pdf](paper/Weather_gating_and_missing_data_in_speed_drop_prediction.pdf)**

```bibtex
@article{chaurasia2026weather,
  title   = {Does Weather Help Predict Hazardous Freeway Speed Drops? A Controlled Evaluation of Fusion, Gating and Missing Data on Two Networks},
  author  = {Chaurasia, Janvhi and Rawat, Anand and Chaurasiya, Maahi and Chawdhery, Malishka and Burman, Khushi and Chaurasia, Brijesh Kumar},
  year    = {2026},
  note    = {Department of Computer Science and Engineering, Pranveer Singh Institute of Technology, Kanpur, India}
}
```

*(You can also use GitHub's native **"Cite this repository"** button via [`CITATION.cff`](CITATION.cff).)*

## Data Sources & License

- **METR-LA & PEMS-BAY speed data:** Originally released with DCRNN (Li et al., ICLR 2018), hosted at [Zenodo 5724362](https://zenodo.org/records/5724362). Sensor locations from [liyaguang/DCRNN](https://github.com/liyaguang/DCRNN).
- **ERA5 weather & elevation:** Retrieved via [Open-Meteo](https://open-meteo.com).
- No raw datasets are redistributed in this repository; please consult each provider's license and terms.
- Code is released under the [MIT License](LICENSE).
