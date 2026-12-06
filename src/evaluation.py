"""Models, group-aware folds, model comparison, ablation and evaluation."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (StratifiedGroupKFold, cross_val_predict,
                                     cross_validate)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import CATEGORICAL_FEATURES, N_SPLITS, RANDOM_STATE
from .preprocessing import encode_features

SCORING = ["accuracy", "balanced_accuracy", "precision", "recall",
           "f1", "roc_auc", "average_precision"]

# CatBoost's cat_features is passed at fit time (sklearn's clone() rejects it
# as a constructor parameter)
FIT_PARAMS = {"CatBoost": {"cat_features": CATEGORICAL_FEATURES}}


def make_xgb():
    return XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1)


def get_models() -> dict:
    return {
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=2,
                                                random_state=RANDOM_STATE, n_jobs=1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=2,
                                            random_state=RANDOM_STATE, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3,
                                                        random_state=RANDOM_STATE),
        "XGBoost": make_xgb(),
        "CatBoost": CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05,
                                       random_seed=RANDOM_STATE, verbose=0, thread_count=1),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_STATE,
                                   n_jobs=1, verbose=-1),
    }


def get_model_inputs(ds) -> dict:
    """CatBoost uses the string categoricals, every other model the one-hot matrix."""
    inputs = {name: ds.X for name in get_models()}
    inputs["CatBoost"] = ds.X_raw
    return inputs


def make_folds(X, y, groups, n_splits=N_SPLITS, seed=RANDOM_STATE):
    """Build the folds ONCE and reuse them everywhere. Packets from the same
    second never appear on both sides of a split."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(X, y, groups))
    for tr, va in folds:
        assert not (set(groups.iloc[tr]) & set(groups.iloc[va])), "group leakage!"
    return folds


def compare_models(models, inputs, y, folds, verbose=True) -> pd.DataFrame:
    rows = []
    for name, model in models.items():
        if verbose:
            print(f"Evaluating {name}...")
        s = cross_validate(model, inputs[name], y, cv=folds, scoring=SCORING,
                           return_train_score=True, n_jobs=-1, params=FIT_PARAMS.get(name, {}))
        row = {"Model": name}
        for m in SCORING:
            row[f"Train {m}"] = s[f"train_{m}"].mean()
            row[f"Val {m}"] = s[f"test_{m}"].mean()
        row["Train F1 Std"] = s["train_f1"].std()
        row["Val F1 Std"] = s["test_f1"].std()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Val roc_auc", ascending=False).reset_index(drop=True)


def run_ablation(X_raw, y, folds, experiments: dict) -> pd.DataFrame:
    """Same model (XGBoost), same folds, different feature sets."""
    rows = []
    for name, cols in experiments.items():
        X_exp = encode_features(X_raw[cols])
        s = cross_validate(make_xgb(), X_exp, y, cv=folds, n_jobs=-1,
                           scoring=["f1", "roc_auc", "average_precision", "balanced_accuracy"])
        rows.append({"Experiment": name, "n_features": X_exp.shape[1],
                     "Val f1": s["test_f1"].mean(), "Val f1 std": s["test_f1"].std(),
                     "Val roc_auc": s["test_roc_auc"].mean(),
                     "Val average_precision": s["test_average_precision"].mean(),
                     "Val balanced_accuracy": s["test_balanced_accuracy"].mean()})
    return pd.DataFrame(rows)


def oof_probabilities(model, X, y, folds, fit_params=None):
    """Out-of-fold probability of the malicious class."""
    return cross_val_predict(model, X, y, cv=folds, method="predict_proba",
                             n_jobs=-1, params=fit_params or {})[:, 1]


def fold_auc_scores(model, X, y, folds, fit_params=None) -> pd.DataFrame:
    """Score validation folds using the supplied (group-aware) split indices.

    Returns a DataFrame with one row per fold and ``roc_auc`` and
    ``average_precision`` columns.
    """
    rows = []
    for fold_number, (train_idx, valid_idx) in enumerate(folds, 1):
        fold_model = clone(model)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx], **(fit_params or {}))
        proba = fold_model.predict_proba(X.iloc[valid_idx])[:, 1]
        valid_y = y.iloc[valid_idx]
        rows.append({
            "fold": fold_number,
            "roc_auc": roc_auc_score(valid_y, proba),
            "average_precision": average_precision_score(valid_y, proba),
        })
    return pd.DataFrame(rows)


def group_bootstrap_auc(y, proba, groups, n_boot=1000, seed=RANDOM_STATE) -> tuple:
    """Return a percentile 95% CI for pooled OOF ROC-AUC.

    Each bootstrap sample draws whole groups with replacement, preserving all
    rows within each sampled group. The result is ``(lower, upper)``.
    """
    y = np.asarray(y)
    proba = np.asarray(proba)
    group_values = np.asarray(groups)
    if not (len(y) == len(proba) == len(group_values)):
        raise ValueError("y, proba, and groups must have the same length")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    if pd.isna(group_values).any():
        raise ValueError("groups must not contain missing values")

    group_codes, unique_groups = pd.factorize(group_values, sort=False)
    rows_by_group = [np.flatnonzero(group_codes == code)
                     for code in range(len(unique_groups))]
    rng = np.random.default_rng(seed)
    scores = []
    attempts = 0
    while len(scores) < n_boot and attempts < n_boot * 10:
        sampled_groups = rng.integers(0, len(rows_by_group), size=len(rows_by_group))
        sampled_rows = np.concatenate([rows_by_group[i] for i in sampled_groups])
        if np.unique(y[sampled_rows]).size == 2:
            scores.append(roc_auc_score(y[sampled_rows], proba[sampled_rows]))
        attempts += 1
    if len(scores) < n_boot:
        raise ValueError("Could not draw enough bootstrap samples containing both classes")

    lower, upper = np.percentile(scores, [2.5, 97.5])
    return float(lower), float(upper)


def operating_points(y, proba, target_fpr=0.05) -> dict:
    """Return Youden-J and false-positive-budget operating points.

    The result has ``youden`` and ``fpr5`` entries, each containing the
    threshold, TPR, FPR, and precision for that operating point.
    """
    y = np.asarray(y)
    proba = np.asarray(proba)
    if len(y) != len(proba):
        raise ValueError("y and proba must have the same length")
    if not 0 <= target_fpr <= 1:
        raise ValueError("target_fpr must be between 0 and 1")

    fpr, tpr, thresholds = roc_curve(y, proba, drop_intermediate=False)
    youden_idx = int(np.argmax(tpr - fpr))
    eligible = np.flatnonzero(fpr <= target_fpr)
    fpr_idx = int(eligible[np.argmax(tpr[eligible])])

    def point(index):
        threshold = float(thresholds[index])
        if not np.isfinite(threshold):
            threshold = float(np.nextafter(np.max(proba), np.inf))
        predicted = proba >= threshold
        return {
            "threshold": threshold,
            "tpr": float(tpr[index]),
            "fpr": float(fpr[index]),
            "precision": float(precision_score(y, predicted, zero_division=0)),
        }

    return {"youden": point(youden_idx), "fpr5": point(fpr_idx)}


def best_f1_threshold(y, proba):
    """Choose an F1-based operating point; this does not optimise ROC-AUC."""
    precision, recall, thresholds = precision_recall_curve(y, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(f1[i])
