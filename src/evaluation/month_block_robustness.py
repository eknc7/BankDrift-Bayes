"""Separate indivisible month-block chronological robustness check (without altering Protocol B)."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble._hist_gradient_boosting.gradient_boosting import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.load_data import load_dataset
from src.evaluation.evaluate_models import expected_calibration_error
from src.models.train_models import (
    LEAKAGE_FEATURES,
    MODEL_LABELS_TR,
    TARGET,
    TREE_MODELS_AVAILABLE,
    _select_f1_threshold,
    make_preprocessor,
)

if TREE_MODELS_AVAILABLE:
    from sklearn.ensemble import RandomForestClassifier


def main():
    data = load_dataset()
    n = len(data)
    t1 = int(round(0.70 * n))
    t2 = int(round(0.85 * n))

    # Measure exact Protocol B month-boundary overlap
    apr_block = data.iloc[27972:30430]  # Block 9: apr 2009 (n=2458)
    may_block = data.iloc[30430:36224]  # Block 10: may 2009 (n=5794)
    overlap_audit = {
        "apr_2009_total": int(len(apr_block)),
        "apr_2009_in_train": int(t1 - 27972),
        "apr_2009_in_val": int(30430 - t1),
        "may_2009_total": int(len(may_block)),
        "may_2009_in_val": int(t2 - 30430),
        "may_2009_in_test": int(36224 - t2),
    }

    # Indivisible month-block split:
    # Blocks 1-8: May 2008 - Mar 2009 (rows 0..27971, n=27972)
    # Blocks 9-10: Apr 2009 - May 2009 (rows 27972..36223, n=8252)
    # Blocks 11-26: Jun 2009 - Nov 2010 (rows 36224..41187, n=4964)
    cut1, cut2 = 27972, 36224
    X = data.drop(columns=[TARGET] + LEAKAGE_FEATURES)
    y = data[TARGET].map({"no": 0, "yes": 1})
    X_tr, y_tr = X.iloc[:cut1], y.iloc[:cut1]
    X_val, y_val = X.iloc[cut1:cut2], y.iloc[cut1:cut2]
    X_tv, y_tv = X.iloc[:cut2], y.iloc[:cut2]
    X_te, y_te = X.iloc[cut2:], y.iloc[cut2:]

    analysis = json.loads((ROOT / "reports" / "analysis_results.json").read_text(encoding="utf-8"))
    t_bp = analysis["model_selection"]["temporal_best_params"]

    estimators = {
        "logistic_regression_unweighted": LogisticRegression(
            C=t_bp["logistic_regression_unweighted"]["model__C"], max_iter=2000, class_weight=None, random_state=42
        ),
        "logistic_regression": LogisticRegression(
            C=t_bp["logistic_regression"]["model__C"], max_iter=2000, class_weight="balanced", random_state=42
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            class_weight="balanced",
            learning_rate=t_bp["hist_gradient_boosting"]["model__learning_rate"],
            max_iter=t_bp["hist_gradient_boosting"]["model__max_iter"],
            max_leaf_nodes=t_bp["hist_gradient_boosting"]["model__max_leaf_nodes"],
            random_state=42,
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=tuple(t_bp["mlp"]["model__hidden_layer_sizes"]),
            alpha=t_bp["mlp"]["model__alpha"],
            learning_rate_init=t_bp["mlp"]["model__learning_rate_init"],
            early_stopping=True,
            n_iter_no_change=10,
            max_iter=150,
            random_state=42,
        ),
    }
    if TREE_MODELS_AVAILABLE:
        estimators["random_forest"] = RandomForestClassifier(
            n_estimators=250,
            max_depth=t_bp["random_forest"]["model__max_depth"],
            min_samples_leaf=t_bp["random_forest"]["model__min_samples_leaf"],
            max_features=t_bp["random_forest"]["model__max_features"],
            class_weight=t_bp["random_forest"]["model__class_weight"],
            random_state=42,
            n_jobs=-1,
        )

    pre_tr = make_preprocessor(X_tr)
    pre_tv = make_preprocessor(X_tv)
    y_te_arr = y_te.to_numpy(dtype=int)

    rows = []
    baseline = DummyClassifier(strategy="prior").fit(X_tv, y_tv)
    base_prob = baseline.predict_proba(X_te)[:, 1]
    base_pred = (base_prob >= 0.5).astype(int)
    rows.append({
        "model_key": "baseline",
        "model": MODEL_LABELS_TR["baseline"],
        "threshold": 0.5,
        "accuracy": float(accuracy_score(y_te_arr, base_pred)),
        "precision_yes": 0.0,
        "recall_yes": 0.0,
        "f1_yes": 0.0,
        "roc_auc": float(roc_auc_score(y_te_arr, base_prob)),
        "pr_auc_average_precision": float(average_precision_score(y_te_arr, base_prob)),
        "brier_score": float(brier_score_loss(y_te_arr, base_prob)),
        "ece": expected_calibration_error(y_te_arr, base_prob),
    })

    for key, est in estimators.items():
        pipe_tr = Pipeline([("prep", clone(pre_tr)), ("model", clone(est))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe_tr.fit(X_tr, y_tr)
        val_scores = pipe_tr.predict_proba(X_val)[:, 1]
        thr = _select_f1_threshold(y_val.to_numpy(), val_scores)

        pipe_tv = Pipeline([("prep", clone(pre_tv)), ("model", clone(est))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe_tv.fit(X_tv, y_tv)
        prob = pipe_tv.predict_proba(X_te)[:, 1]
        pred = (prob >= thr).astype(int)
        rows.append({
            "model_key": key,
            "model": MODEL_LABELS_TR[key],
            "threshold": float(thr),
            "accuracy": float(accuracy_score(y_te_arr, pred)),
            "precision_yes": float(precision_score(y_te_arr, pred, zero_division=0)),
            "recall_yes": float(recall_score(y_te_arr, pred, zero_division=0)),
            "f1_yes": float(f1_score(y_te_arr, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_te_arr, prob)),
            "pr_auc_average_precision": float(average_precision_score(y_te_arr, prob)),
            "brier_score": float(brier_score_loss(y_te_arr, prob)),
            "ece": expected_calibration_error(y_te_arr, prob),
        })

    out_dir = ROOT / "reports" / "tables"
    pd.DataFrame(rows).to_csv(out_dir / "month_block_robustness.csv", index=False, encoding="utf-8-sig")
    summary = {
        "protocol_b_month_boundary_overlap": overlap_audit,
        "month_block_split": {
            "train_blocks": "1–8 (Mayıs 2008 – Mart 2009)",
            "val_blocks": "9–10 (Nisan 2009 – Mayıs 2009)",
            "test_blocks": "11–26 (Haziran 2009 – Kasım 2010)",
            "sizes": {"train": len(X_tr), "validation": len(X_val), "test": len(X_te)},
            "target_rates": {"train": float(y_tr.mean()), "validation": float(y_val.mean()), "test": float(y_te.mean())},
        },
        "metrics": rows,
    }
    (out_dir / "month_block_robustness.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Month-block robustness saved. Overlap:", overlap_audit)
    print(pd.DataFrame(rows)[["model", "roc_auc", "pr_auc_average_precision", "f1_yes"]].to_string(index=False))


if __name__ == "__main__":
    main()
