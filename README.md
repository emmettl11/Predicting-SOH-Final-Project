# Early-Life Lithium-Ion Battery State of Health Prediction Using a 1D-CNN

**Valerie Karana and Emmett Larrison** — University of Detroit Mercy, ELEE 5750 Deep Learning, Fall 2026.

This project investigates how much historical cycling data is needed to forecast battery state of health using a lightweight residual 1D-CNN. The network contains 1,857 trainable parameters and predicts changes in SOH from five cycle-level features.

## Key findings

- 25 initial cycles were sufficient for forecasts within five SOH percentage points on 30 of 31 test batteries; persistence met this tolerance on all 31.
- XJTU early-life MAE decreased from 0.569 to 0.124 percentage points (78.3%).
- On held-out MIT rolling forecasts, the 100-cycle horizon reduced MAE by 65.7% relative to persistence.
- Cross-dataset performance was inconsistent, particularly on CALCE.

The project uses NASA, MIT/Stanford, CALCE and XJTU battery data. The full submission includes Python scripts, processed features, model checkpoints, recorded results, dataset citations and reproduction instructions. Raw dataset redistribution is not included.
