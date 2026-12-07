# Pipeline: reproduce every current number

`project_start_to_finish.ipynb` (also exported as `project_start_to_finish.py`, same code) goes from the raw OASIS-1 download to every table, figure and number in the report: slice extraction, cohorts, all 36 cross-validated training runs (5 seeds), age-only baselines, bootstrap confidence intervals, class weighting, learning curve, stacking, error analysis and figures.

## Dependencies

Python 3.10 or later. `pip install -r requirements.txt`
(numpy, pandas, openpyxl, scikit-learn, matplotlib, torch, torchvision; nibabel and scikit-image only for re-extracting slices from the raw OASIS discs). The original runs used Python 3.13, PyTorch 2.14.1, torchvision 0.29.1 and scikit-learn 1.6.1 on a Colab T4 GPU.

## Data (not included)

OASIS-1 images and the clinical spreadsheet are not redistributed here. Get them from https://www.oasis-brains.org (OASIS-1: Cross-Sectional):

- the clinical spreadsheet, saved in this folder as `oasis_cross-sectional-5708aa0a98d82080.xlsx` (or edit `XLSX_NAME` in the configuration cell)
- for retraining only: the 12 `oasis_cross-sectional_disc*.tar.gz` files

## Reproduce the results

**Quick check (no GPU, a few minutes).** All 36 runs' out-of-fold predictions are saved in `runs/`, so nothing is retrained. With the spreadsheet in this folder:

    ICAAD_ROOT=. ICAAD_TRAIN=0 jupyter nbconvert --to notebook --execute project_start_to_finish.ipynb

or open the notebook, set `ROOT` to this folder and `RUN_TRAINING = False`, and run all cells. Sections 4–10 print every number in the report's tables.

**Full retrain (about 1.5 h on a Colab T4 GPU).** Put the 12 OASIS disc files and the spreadsheet in the folder named `RAW`, empty `runs/`, and run all cells. Step 1 extracts the middle axial slice of each session (about 30–60 min); the runs then train and are saved as they finish (a disconnect loses at most one run). GPU training is not bit-reproducible, so a retrain differs from the saved runs by a few thousandths.

Section 11 (the "ledger") compares results against an earlier paper draft; its FAIL lines are differences from that draft, not errors.

## Files

| File | Contents |
|---|---|
| `runs/*.npy` | out-of-fold predictions for all 36 runs |
| `oof_release_five_seeds.npz` | all five-seed predictions, labels and folds in one file |
| `cohorts_and_folds.csv` | cohort membership, labels and fold assignment per session |
| `figure1_auc.*` | Figure 1 |

The final model (`alz_resnet18_3class_v3.pt`, 45 MB) is in the Hugging Face Space linked from the main README.

Research prototype. Not a diagnostic tool.
