# RPL Attack Detection in IoT (6LoWPAN) Traffic

Detecting malicious packets in RPL (Routing Protocol for Low-Power and Lossy Networks) traffic with machine learning.
Originally a hackathon project (Dec 2024), rebuilt in Oct 2026 with leakage-aware validation, a feature ablation study and a reproducible pipeline.

## Key results

Group-aware 5-fold cross-validation on 11,663 labelled packets (36.4% malicious), 7 models compared.

**1. The signal is in the traffic, not in the packet.** Same model (XGBoost), same folds, three feature sets:

| Feature set | Features | Val F1 | Val ROC-AUC |
|---|---|---|---|
| Baseline (duration, protocol, info, IP type) | 17 | 0.576 | 0.821 |
| + packet engineering | 31 | 0.571 | 0.821 |
| **+ per-second traffic statistics** | 37 | **0.894** | **0.977** |

**2. Model comparison** (validation, mean over folds):

| Model | F1 | ROC-AUC | Avg. precision |
|---|---|---|---|
| Random Forest (selected) | 0.893 | 0.979 | 0.967 |
| CatBoost | 0.894 | 0.978 | 0.967 |
| LightGBM | 0.899 | 0.977 | 0.967 |
| XGBoost | 0.894 | 0.977 | 0.966 |
| Extra Trees | 0.886 | 0.974 | 0.960 |
| Gradient Boosting | 0.882 | 0.973 | 0.961 |
| Decision Tree | 0.835 | 0.932 | 0.869 |

The top models are within noise of each other (validation F1 std ~0.01); Random Forest was selected on ROC-AUC.

**3. ROC-AUC and operating points** (Random Forest, out-of-fold): pooled ROC-AUC **0.978** with group-bootstrap 95% CI **[0.972, 0.983]**; per-fold ROC-AUC **0.979 ± 0.002**. At the Youden threshold (**0.3979**), TPR is **0.9294**, FPR **0.0896**, and precision **0.8561**. At the FPR ≤ 5% operating point, TPR is **0.8720**.

## Method

- **No leakage between packets of the same second.** Traffic features are computed per `second_frame`, so a plain K-fold would put packets of the same second on both sides. `StratifiedGroupKFold` keeps each group entirely in train or validation, and the folds are built once and reused everywhere.
- **Train and test are different worlds:** 153 of 154 test source IPs are unseen, and no `second_frame` group is shared. Raw IPs are therefore replaced by coarse categories (multicast, link-local, global, none).
- **Rows without IP are kept:** they are all IEEE 802.15.4 Ack frames, where a missing IP is expected and informative.
- **Operating point chosen on out-of-fold probabilities** and then used for inference; ROC-AUC itself is threshold-free.

## Limitations

- The operating point is selected on the same out-of-fold predictions used to report its TPR/FPR, so those rates are slightly optimistic.
- The AUC confidence interval bootstraps groups from the same labelled data; it is not an interval from a held-out test set.
- Tree ensembles overfit the training groups (e.g. Random Forest F1 ~1.00 train vs ~0.89 validation); validation numbers are the ones to trust.
- The provided test set is unlabelled, so there is no held-out test score. Generalisation to other networks or attack types is untested.

## Repository structure

```
├── notebooks/
│   ├── 01_eda.ipynb                          # data quality, train/test shift, bursts
│   ├── 02_feature_engineering_ablation.ipynb # what each feature family brings
│   └── 03_modeling_evaluation.ipynb          # 7 models, threshold, SHAP
├── src/
│   ├── config.py          # paths, column names, feature groups
│   ├── features.py        # create_features, classify_ip
│   ├── preprocessing.py   # loading, one-hot encoding, train/test alignment
│   └── evaluation.py      # models, group-aware folds, ablation, AUC and operating points
├── predict.py             # final training + inference on the unlabelled set
├── requirements.txt
└── data/                  # not versioned (see below)
```

## Reproduce

```bash
pip install -r requirements.txt
# place train_data.csv and test_data.csv in data/
jupyter lab                         # run notebooks 01 -> 03
python predict.py                   # writes models/ and outputs/predictions.csv
```

## Data

The datasets come from the hackathon and are **not redistributed** in this repository. Expected files in `data/`:

- `train_data.csv`: labelled packets (`packet_duration`, `src_ip`, `dest_ip`, `protocol`, `length`, `info`, `second_frame`, `target`)
- `test_data.csv`: same columns plus `packet_id`, without `target`

## Stack

Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, matplotlib, seaborn.
