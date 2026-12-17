# Early-Life Lithium-Ion Battery State of Health Prediction Using a 1D-CNN

**Valerie Karana and Emmett Larrison** | University of Detroit Mercy | ELEE 5750 — Deep Learning | Fall 2026

## Overview

This research investigates how much historical battery cycling data is needed to forecast future state of health (SOH). A lightweight residual 1D-CNN learns a correction to the persistence baseline using five cycle-level features: SOH, average discharge voltage, current, temperature and cycle number.

### Architecture

```text
5 × W input → Conv1d(5,16,3) → ReLU → Conv1d(16,32,3) → ReLU
→ AdaptiveAvgPool1d(1) → Flatten → Linear(32,1) → ΔSOH
```

Both convolutions use padding 1 and stride 1. The final forecast is the latest measured SOH plus the predicted change. The model has **1,857 trainable parameters**.

### Results

| Experiment | CNN MAE (pp) | Persistence MAE (pp) |
|---|---:|---:|
| MIT rolling, W=50, H=10 | 0.121 | 0.201 |
| MIT early life, W=25, H=10 | 0.106 | 0.016 |
| XJTU early life, W=25, H=10 | 0.124 | 0.569 |
| CALCE early life, W=25, H=10 | 15.118 | 4.547 |
| MIT rolling, W=25, H=100 | 0.537 | 1.567 |

- 30 of 31 early-life CNN forecasts at W=25/H=10 were within ±5 percentage points; persistence met that tolerance on all 31.
- XJTU early-life MAE decreased by 78.3% compared with persistence.
- MIT 100-cycle rolling MAE decreased by 65.7%.
- Generalization remained inconsistent on external datasets.

## Data sources

| Dataset | Batteries | Retained cycles | Use |
|---|---:|---:|---|
| [NASA](https://www.nasa.gov/ames/intelligent-systems/pcoe-2/pcoe-data-set-repository/) | 4 | 636 | Training |
| [MIT/Stanford](https://data.matr.io/1/) | 46 | 38,765 | 32 train, 7 validation, 7 test |
| [CALCE](https://calce.umd.edu/battery-data) | 1 | 1,203 | External test |
| [XJTU](https://zenodo.org/records/10963339) | 23 | 6,938 | External test |

MIT reference: Severson et al., Nature Energy (2019), doi:10.1038/s41560-019-0356-8. XJTU reference: Wang et al., Nature Communications (2024), doi:10.1038/s41467-024-48779-z. Follow the original providers' access and redistribution terms.

## Reproduction

The main training and early-life evaluation source files are available here. The remaining scripts, processed arrays, checkpoints, figures and report are in the prepared project package and have not yet been synchronized to this repository.

From the complete project folder, install Python 3.13 and create an environment:

```sh
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

With the supplied processed arrays and checkpoints in their original directories, run:

```sh
python test_full_history_windows.py
python test_full_history.py
python test_xjtu.py
python test_xjtu_early_life.py
python test_rolling_horizons.py
python test_horizon50.py
python test_horizon75.py
python test_horizon100.py
```

The eight final evaluations were verified against archived summaries on CPU. Full retraining from scratch was not independently repeated. See the full submission README for raw-data extraction, precise paths, training settings, and additional experiments.
