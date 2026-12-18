# Early-Life Lithium-Ion Battery State of Health Prediction Using a 1D-CNN
Valerie Karana and Emmett Larrison | ELEE 5750 | University of Detroit Mercy | Fall 2026

[Final IEEE report (PDF)](Final_Report.pdf) · [Final presentation (PowerPoint)](Final_Presentation.pptx) · [Citation](CITATION.cff)

## Overview and key findings
A residual 1D convolutional neural network predicts changes in state of health (SOH) from five cycle-level features. The network has 1,857 trainable parameters and supports multiple input-window lengths without changing the architecture.

| Experiment | CNN MAE (pp) | Persistence MAE (pp) |
|---|---:|---:|
| MIT rolling, 50-cycle input, 10-cycle horizon | 0.121 | 0.201 |
| MIT early life, 25-cycle input | 0.106 | 0.016 |
| XJTU early life, 25-cycle input | 0.124 | 0.569 |
| CALCE early life, 25-cycle input | 15.118 | 4.547 |
| MIT rolling, 100-cycle horizon | 0.537 | 1.567 |

- 30/31 CNN early-life forecasts fell within ±5 SOH percentage points; persistence achieved 31/31 at the same tolerance.
- XJTU early-life MAE decreased 78.3% relative to persistence.
- MIT rolling MAE decreased 65.7% at a 100-cycle horizon.
- The CNN did not consistently outperform persistence; external generalization remains a limitation.

![Rolling-window prediction results](final_comparison_results/Rolling_Window.png)

## 1. Start here
This repository contains the supplied original Python scripts, processed arrays for 74 battery records, fixed battery split, trained checkpoints, recorded CSVs, plots, and LaTeX report source. Clone the repository and open a terminal in the folder containing this README. All commands below are run from that folder. No raw downloads are necessary to reproduce the **final checkpoint-based evaluations**. Raw archives are excluded due to size. Keep an untouched copy: scripts overwrite their output files when rerun.

The final eight evaluation scripts were run successfully on CPU with the included checkpoints and arrays; all numeric summary fields matched archived values within 0.00001 (percentage-point metrics or percentage rates). See `documentation/verification_log.txt`. Original CSVs were restored after verification. Full retraining and extraction from raw archives were not repeated. Original preliminary cross-battery tests on the single-cell checkpoint are documented in the project history; the exact original standalone test scripts from the other computer are not in the supplied workspace. The final training and evaluation pipeline is present.

## 2. Installation
Verified evaluation environment: Linux x86-64, Python 3.13.5, CPU PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, h5py 3.15.1, Matplotlib 3.10.8. Original development used a Dell Windows laptop and a university Ubuntu computer; exact original CPU, RAM and final package versions were not recorded. Python 3.13 is recommended for matching this verification environment. Install in a fresh virtual environment:

```sh
python -m venv .venv
```

Activate on Windows PowerShell: `.\.venv\Scripts\Activate.ps1` or Linux/macOS: `source .venv/bin/activate`.

```sh
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The CPU index command is for Windows/Linux; on macOS use ordinary pip installation of torch. In PowerShell set `$env:MPLBACKEND='Agg'; $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'`. In Bash use `export MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`. Exact reproducibility after retraining may vary with PyTorch version and platform.

## 3. Dataset access and preprocessing
| Dataset | Source | Raw file location relative to this folder | Processed arrays |
|---|---|---|---|
| NASA | https://www.nasa.gov/ames/intelligent-systems/pcoe-2/pcoe-data-set-repository/ | `datasets/NASA/B0005.mat`, B0006, B0007, B0018 | `datasets/NASA_features/` |
| MIT/Stanford | https://data.matr.io/1/ | `datasets/MIT/2017-05-12_batchdata_updated_struct_errorcorrect.mat` | `datasets/MIT_features/` |
| CALCE | https://calce.umd.edu/battery-data | `datasets/CALCE/CX2_4/source data/` (extract CX2_4 archive) | `datasets/CALCE_features/` |
| XJTU | https://zenodo.org/records/10963339 | `datasets/XJTU/Battery Dataset/Batch-1/` and `Batch-2/` | `datasets/XJTU_features/` |

MIT citation: K. A. Severson et al., Nature Energy 4, 383–391 (2019), doi:10.1038/s41560-019-0356-8. XJTU citation: F. Wang et al., Nature Communications 15, 4332 (2024), doi:10.1038/s41467-024-48779-z. NASA and CALCE repository citations are in the paper. Follow repository download/access terms. See [Dataset notice and citations](DATASET_NOTICE.md).

Each `.npy` array is cycle-major float32 with five columns: SOH fraction, average discharge voltage (V), average discharge current (A), average discharge temperature (°C), cycle number. Counts: NASA 4 records/636 rows; MIT 46/38,765; CALCE corrected 1/1,203; XJTU 23/6,938. The additional uncorrected CALCE array is a historical variant, not another battery. NASA includes all four cells in training; MIT fixed split is 32 train, 7 validation, 7 test. CALCE and XJTU are external tests. `dataset_split.json` retains the original battery identities/order with forward slashes for cross-platform compatibility; `dataset_split_original.json` is the unchanged original. Do not regenerate the split for reproduction.

To regenerate arrays from raw downloads (optional; not needed for training/evaluation):

```sh
python preprocess_multichannel.py
python preprocess_mit.py
python preprocess_xjtu.py
python preprocess_calce.py
python reorder_calce.py
python clean_calce_corrected.py
```

NASA extracts the discharge operation and averages recorded measurements. MIT uses QDischarge and finite I/V/T with I < -0.1 A, removes nonpositive capacities and rebases cycle indices. XJTU selects only the named 2C/1C and 3C/1C charge/discharge protocols in batches 1/2. CALCE groups discharge rows by discharge counter, integrates negative current over minutes converted to hours, averages voltage/current/temperature, and saves `discharge_audit.csv`. `reorder_calce.py` sorts using raw file modification timestamps and discharge counter; extraction may change timestamps, so preserve the supplied `chronological_audit.csv` for exact cleaning reproduction. `clean_calce_corrected.py` removes repeated six-value summaries and questionable voltage (final >3.2 V or mean >4.3 V), generates the corrected array, exclusions CSV and SOH plot. Separate thermocouple files are not merged. The supplied audit retains original order; running just `python clean_calce_corrected.py` on it regenerates corrected features without raw data. Expected 1,203 retained, 34 flagged, reference capacity 1.2756315 Ah. For the original uncorrected variant, `python clean_calce.py` uses the discharge audit. Do not assume raw chronology is perfectly known.

## 4. Reproduce the final results (recommended first)
These commands use the supplied trained checkpoints. Run in order:

| Command | Output |
|---|---|
| `python test_full_history_windows.py` | `full_history_test_results/summary.csv`, `detailed_results.csv`, MIT/CALCE plots |
| `python test_full_history.py` | `full_history_early_life_results/summary.csv` |
| `python test_xjtu.py` | `xjtu_test_results/summary.csv`, `detailed_results.csv`, XJTU plot |
| `python test_xjtu_early_life.py` | `xjtu_early_life_results/summary.csv` |
| `python test_rolling_horizons.py` | `rolling_horizon_results/summary.csv`, `detailed_results.csv`, dataset plots |
| `python test_horizon50.py` | `horizon50_early_life_results/summary.csv` |
| `python test_horizon75.py` | `horizon75_early_life_results/summary.csv` |
| `python test_horizon100.py` | `horizon100_early_life_results/summary.csv` |
| `python final_comparison.py` | `final_comparison_results/Rolling_Window.png`, `Early_Life.png` |
| `python individual_comparison.py` | Three dataset-specific early-life bar charts in `final_comparison_results/` |

Expected key results (MAE in SOH percentage points): MIT W50 rolling .121 vs .201 persistence; XJTU W25 early-life .124 vs .569; CALCE W25 early-life 15.118 vs 4.547. 30/31 CNN and 31/31 persistence forecasts meet ±5 pp at W25/H10. MIT rolling H100 .537 vs 1.567. Rolling summaries average per-battery metrics; early-life summaries use one prediction per battery. Window comparison requires 100 prior cycles and 10 future cycles; horizon comparison requires 25 prior and 100 future cycles. Both reject nonconsecutive cycle indices. The 10-cycle values in the two rolling tables differ because eligible forecast origins differ.

## 5. Retrain the final models (optional)
Run in a separate copy if preserving submitted checkpoints:

```sh
python train_full_history.py
python train_horizon50.py
python train_horizon75.py
python train_horizon100.py
```

The first script writes `full_history_results/cnn_{25,50,75,100}.pth` and `validation_comparison.csv`; the three horizon scripts write `horizon{50,75,100}_results/cnn_25.pth` and validation CSVs. Then repeat Section 4. No command-line arguments are required. All parameters are defined in the scripts. The architecture is Conv1d(5,16,3,padding=1), ReLU, Conv1d(16,32,3,padding=1), ReLU, AdaptiveAvgPool1d(1), Flatten, Linear(32,1); 1,857 parameters. Adam lr=.001, batch 256, shuffled, max 500 epochs, seed 42, patience 30 based on battery-weighted MIT validation MAE. The target is future SOH minus last observed SOH, in fraction units. V/I/T are transformed as (x-x0)/max(abs(x0),1e-6); cycle number divided by 100. Training-only weighted means and stds (floored at 1e-6) are stored in checkpoints. Window weight = 1/(battery window count × number of batteries in its source), normalized by the overall mean weight before minibatch MSE. W=25/50/75/100 H=10 training/validation counts: 25854/5890, 24954/5715, 24054/5540, 23154/5365. W25 H=50/75/100: 24414/5610, 23514/5435, 22614/5260. Training prints validation MAE every 10 epochs, saves best checkpoint and final validation summary. The archived final H10 validation MAEs are approximately .209/.169/.200/.184. Training from scratch was not run in the packaging audit.

## 6. Preliminary and intermediate experiments
These are not prerequisites for Section 4. Use a separate copy; outputs may overwrite archived results.

| Script(s) | Purpose and output |
|---|---|
| `battery.py`, `train_cnn.py` | Original B0005 SOH plot, direct CNN weights, loss and predictions. Requires `B0005.mat` in the workspace root (copy from NASA raw directory). |
| `train_multi.py`, `train_multi_nasa.py` | `train_multi.py` defines prototype helper functions; `train_multi_nasa.py` uses NASA raw files in `datasets/NASA/`, trains on three, tests B0018; `multi_dataset_results/`. |
| `train_multichannel.py` | Five-channel direct NASA prediction; `multichannel_results/`. |
| `train_ablation.py`, `train_residual.py` | Three-fold NASA feature comparison, `ablation_results/comparison.csv`, `residual_results/comparison.csv`. |
| `test_cross_dataset.py` | NASA-trained residual feature comparisons on MIT; retrains for each battery/feature configuration; `cross_dataset_results/NASA_to_MIT.csv`. |
| `train_combined_residual.py`, `test_combined_residual.py`, `test_calce.py` | Earlier combined model with per-battery weighting, not final dataset-balanced training; combined results/test directories and CALCE plot. |
| `train_windows.py`, `train_windows_balanced.py`, `test_balanced_windows.py`, `test_early_life.py` | Earlier window experiments; window/balanced results and early-life summaries. Not the final full-history results. |
| `inspect_mit.py`, `inspect_mit_details.py` | Raw MIT structure inspection; no training. |
| `split_datasets.py` | Generates a seeded split; included for provenance, not necessary when using supplied exact split. |
| `create_residual.py`, `create_balanced.py`, `create_full_history.py` | Historical script generators that write other Python files; generated files already included. Do not run unless intentionally reconstructing historical scripts. |

Original preliminary B0005 MAE .60 pp, original NASA-to-MIT 4.328 pp (recorded history; exact transfer script not supplied), direct/residual five-feature ablation 20.906/3.650 pp. The historical preliminary metrics are recorded in the final report; the public repository excludes private conversation and terminal logs. The preliminary metrics are not independent reruns.

## 7. Report and packaging
`report_source/paper.tex` uses standard IEEEtran conference format; compile twice with `pdflatex paper.tex` from `report_source/` or upload the folder to Overleaf. The course-specific template was not supplied. The revised paper is available as [Final_Report.pdf](Final_Report.pdf) and the presentation as [Final_Presentation.pptx](Final_Presentation.pptx). The report describes the verified results and limitations. Raw data are available via the links above; original raw data extraction and all historical exploratory scripts from both computers could not be fully verified, but the supplied final pipeline and checkpoints are complete for the verified final evaluations.
