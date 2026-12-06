"""Train the final model on all labelled data and predict the unlabelled test set.

    python predict.py                      # Random Forest (default)
    python predict.py --model LightGBM
    python predict.py --operating-point fpr5  # default operating point: youden

Outputs: models/model.joblib, models/threshold.json, outputs/predictions.csv
"""
import argparse
import json

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from src.config import MODELS_DIR, N_SPLITS, OUTPUTS_DIR, RANDOM_STATE
from src.evaluation import (FIT_PARAMS, best_f1_threshold, get_model_inputs,
                            get_models, group_bootstrap_auc, make_folds,
                            oof_probabilities, operating_points)
from src.preprocessing import build_datasets, load_data


def main(model_name: str, operating_point_name: str = "youden") -> None:
    train_raw, test_raw = load_data()
    ds = build_datasets(train_raw, test_raw)

    models, inputs = get_models(), get_model_inputs(ds)
    X_train = inputs[model_name]
    X_test = ds.X_test_raw if model_name == "CatBoost" else ds.X_test
    assert list(X_train.columns) == list(X_test.columns)

    # 1) decision threshold from group-aware out-of-fold probabilities
    folds = make_folds(ds.X, ds.y, ds.groups, n_splits=N_SPLITS)
    proba_oof = oof_probabilities(clone(models[model_name]), X_train, ds.y, folds,
                                  FIT_PARAMS.get(model_name, {}))
    oof_auc = roc_auc_score(ds.y, proba_oof)
    auc_ci = group_bootstrap_auc(ds.y, proba_oof, ds.groups, seed=RANDOM_STATE)
    points = operating_points(ds.y, proba_oof)
    if operating_point_name == "f1":
        threshold, _ = best_f1_threshold(ds.y, proba_oof)
    else:
        threshold = points[operating_point_name]["threshold"]
    print(f"{model_name}: operating point={operating_point_name}  threshold={threshold:.4f}")
    print(f"OOF ROC-AUC={oof_auc:.4f}  95% CI=[{auc_ci[0]:.4f}, {auc_ci[1]:.4f}]")

    # 2) final fit on all labelled data, then inference on the unlabelled set
    model = clone(models[model_name]).fit(X_train, ds.y, **FIT_PARAMS.get(model_name, {}))
    proba_test = model.predict_proba(X_test)[:, 1]
    pred = (proba_test >= threshold).astype(int)

    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / "model.joblib")
    (MODELS_DIR / "threshold.json").write_text(
        json.dumps({
            "model": model_name,
            "operating_point": operating_point_name,
            "threshold": threshold,
            "oof_roc_auc": oof_auc,
            "oof_roc_auc_ci_95": list(auc_ci),
        }, indent=2))
    out = pd.DataFrame({
        "packet_id": ds.test_ids.values,
        "proba": proba_test,
        "target": pred,
    })
    out.to_csv(OUTPUTS_DIR / "predictions.csv", index=False)
    print(out["target"].value_counts(normalize=True).round(4).to_dict(), "->", OUTPUTS_DIR / "predictions.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Random Forest")
    ap.add_argument("--operating-point", choices=["youden", "fpr5", "f1"], default="youden")
    args = ap.parse_args()
    main(args.model, args.operating_point)
