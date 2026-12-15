from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble._hist_gradient_boosting.gradient_boosting import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    GroupShuffleSplit,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    TREE_MODELS_AVAILABLE = True
    TREE_IMPORT_ERROR = None
except Exception as exc:
    DecisionTreeClassifier = None
    RandomForestClassifier = None
    TREE_MODELS_AVAILABLE = False
    TREE_IMPORT_ERROR = str(exc)


TARGET = "y"
LEAKAGE_FEATURES = ["duration"]  # Call duration is observed after the customer conversation.
MACRO_FEATURES = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]

MODEL_LABELS_TR = {
    "baseline": "Baseline (çoğunluk/prior)",
    "naive_bayes": "Naive Bayes (Gaussian)",
    "logistic_regression_unweighted": "Lojistik regresyon (ağırlıksız)",
    "logistic_regression": "Lojistik regresyon (dengeli)",
    "decision_tree": "Karar ağacı (CART)",
    "random_forest": "Rastgele orman",
    "hist_gradient_boosting_unweighted": "Histogram gradyan artırma (ağırlıksız)",
    "hist_gradient_boosting": "Histogram gradyan artırma (dengeli)",
    "mlp": "Çok katmanlı algılayıcı (MLP)",
}

PRIMARY_MODEL_ORDER = [
    "naive_bayes",
    "logistic_regression_unweighted",
    "logistic_regression",
    *(["decision_tree", "random_forest"] if TREE_MODELS_AVAILABLE else []),
    "hist_gradient_boosting_unweighted",
    "hist_gradient_boosting",
    "mlp",
]


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        (
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical,
        ),
    ])


def _model_specs() -> dict:
    specs = {
        "naive_bayes": (
            GaussianNB(),
            {"model__var_smoothing": [1e-6, 1e-3, 1e-1]},
        ),
        "logistic_regression_unweighted": (
            LogisticRegression(max_iter=2000, class_weight=None, random_state=42),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "hist_gradient_boosting_unweighted": (
            HistGradientBoostingClassifier(class_weight=None, random_state=42),
            {"model__learning_rate": [0.05, 0.1], "model__max_iter": [150, 250], "model__max_leaf_nodes": [15, 31]},
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
            {"model__learning_rate": [0.05, 0.1], "model__max_iter": [150, 250], "model__max_leaf_nodes": [15, 31]},
        ),
        "mlp": (
            MLPClassifier(early_stopping=True, n_iter_no_change=10, max_iter=150, random_state=42),
            {"model__hidden_layer_sizes": [(64, 32), (128, 64)], "model__alpha": [1e-3, 1e-2], "model__learning_rate_init": [1e-3, 3e-3]},
        ),
    }
    if TREE_MODELS_AVAILABLE:
        specs["decision_tree"] = (
            DecisionTreeClassifier(random_state=42),
            {"model__max_depth": [4, 6, 8, 12], "model__min_samples_leaf": [15, 30], "model__class_weight": [None, "balanced"]},
        )
        specs["random_forest"] = (
            RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1),
            {
                "model__max_depth": [None, 12],
                "model__min_samples_leaf": [3, 10],
                "model__max_features": ["sqrt", 0.5],
                "model__class_weight": [None, "balanced_subsample"],
            },
        )
    return specs


def _select_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    candidates = np.linspace(0.05, 0.95, 181)
    y_arr = np.asarray(y_true, dtype=int)
    pos_total = int(y_arr.sum())
    f1_values = [
        2 * int(((scores >= t) & (y_arr == 1)).sum()) / max(1, int((scores >= t).sum()) + pos_total)
        for t in candidates
    ]
    return float(candidates[int(np.argmax(f1_values))])


class PostHocCalibrator:
    """Leak-free post-hoc probability calibrator fitted strictly on validation scores."""

    def __init__(self, method: str = "isotonic"):
        self.method = method
        self._cal = None

    def fit(self, raw_scores: np.ndarray, y_val: np.ndarray):
        s = np.clip(np.asarray(raw_scores, dtype=float), 1e-6, 1 - 1e-6)
        y = np.asarray(y_val, dtype=int)
        if self.method == "platt":
            logits = np.log(s / (1.0 - s)).reshape(-1, 1)
            lr = LogisticRegression(C=1e6, max_iter=1000)
            lr.fit(logits, y)
            self._cal = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(s, y)
            self._cal = iso
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")
        return self

    def predict(self, raw_scores: np.ndarray) -> np.ndarray:
        s = np.clip(np.asarray(raw_scores, dtype=float), 1e-6, 1 - 1e-6)
        if self.method == "platt":
            logits = np.log(s / (1.0 - s)).reshape(-1, 1)
            return self._cal.predict_proba(logits)[:, 1]
        return np.asarray(self._cal.predict(s), dtype=float)


def _fit_protocol(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_trainval: pd.DataFrame,
    y_trainval: pd.Series,
    cv_splitter,
    model_names: list[str] | None = None,
    protocol_label: str = "Protocol",
) -> dict:
    specs = _model_specs()
    if model_names is not None:
        specs = {k: specs[k] for k in model_names}
    pre = make_preprocessor(X_train)
    fitted_train_only = {}
    fitted_refit = {}
    val_ap = {}
    thresholds = {}
    calibrators_platt = {}
    calibrators_iso = {}
    best_params = {}
    cv_ap = {}
    overfit_rows = []

    for name, (estimator, grid) in specs.items():
        pipe = Pipeline([("prep", clone(pre)), ("model", estimator)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv_splitter, n_jobs=-1, refit=True, verbose=0)
            search.fit(X_train, y_train)
        best_train = search.best_estimator_
        fitted_train_only[name] = best_train
        best_params[name] = search.best_params_
        cv_ap[name] = float(search.best_score_)

        train_scores = best_train.predict_proba(X_train)[:, 1]
        val_scores = best_train.predict_proba(X_val)[:, 1]
        train_ap = float(average_precision_score(y_train, train_scores))
        v_ap = float(average_precision_score(y_val, val_scores))
        train_auc = float(roc_auc_score(y_train, train_scores))
        val_auc = float(roc_auc_score(y_val, val_scores))
        val_ap[name] = v_ap
        thresholds[name] = _select_f1_threshold(y_val.to_numpy(), val_scores)

        est_inner = best_train.named_steps["model"]
        n_iter_val = getattr(est_inner, "n_iter_", np.nan)
        overfit_rows.append({
            "protocol": protocol_label,
            "model_key": name,
            "model": MODEL_LABELS_TR[name],
            "train_pr_auc": train_ap,
            "val_pr_auc": v_ap,
            "pr_auc_gap": train_ap - v_ap,
            "train_roc_auc": train_auc,
            "val_roc_auc": val_auc,
            "roc_auc_gap": train_auc - val_auc,
            "n_iter": int(n_iter_val) if pd.notna(n_iter_val) else None,
        })

        calibrators_platt[name] = PostHocCalibrator("platt").fit(val_scores, y_val.to_numpy())
        calibrators_iso[name] = PostHocCalibrator("isotonic").fit(val_scores, y_val.to_numpy())

        refit_est = clone(best_train)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refit_est.fit(X_trainval, y_trainval)
        fitted_refit[name] = refit_est

    baseline = DummyClassifier(strategy="prior").fit(X_trainval, y_trainval)
    return {
        "fitted_train_only": fitted_train_only,
        "fitted_refit": fitted_refit,
        "baseline": baseline,
        "val_ap": val_ap,
        "thresholds": thresholds,
        "calibrators_platt": calibrators_platt,
        "calibrators_iso": calibrators_iso,
        "best_params": best_params,
        "cv_ap": cv_ap,
        "overfit_rows": overfit_rows,
        "selected": max(val_ap, key=val_ap.get),
    }


def _fit_cloned_subset(
    base_fitted: dict,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_tv: pd.DataFrame,
    y_tv: pd.Series,
    model_names: list[str],
) -> dict:
    """Fit ceteris-paribus cloned hyperparameters from primary protocol onto controlled robustness/ablation splits."""
    pre = make_preprocessor(X_tr)
    fitted_refit = {}
    thresholds = {}
    for name in model_names:
        est_clone = clone(base_fitted[name].named_steps["model"])
        pipe_tr = Pipeline([("prep", clone(pre)), ("model", clone(est_clone))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe_tr.fit(X_tr, y_tr)
        val_scores = pipe_tr.predict_proba(X_val)[:, 1]
        thresholds[name] = _select_f1_threshold(y_val.to_numpy(), val_scores)

        pipe_tv = Pipeline([("prep", clone(pre)), ("model", est_clone)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe_tv.fit(X_tv, y_tv)
        fitted_refit[name] = pipe_tv
    return {"fitted_refit": fitted_refit, "thresholds": thresholds}


def train(data: pd.DataFrame, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    X = data.drop(columns=[TARGET] + LEAKAGE_FEATURES)
    y = data[TARGET].map({"no": 0, "yes": 1})
    tables_dir = out.parent / "reports" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Protocol A: Stratified Random Split (70 / 15 / 15)
    # ------------------------------------------------------------------
    X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.1764705882, random_state=42, stratify=y_trainval
    )
    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    proto_random = _fit_protocol(
        X_train, y_train, X_val, y_val, X_trainval, y_trainval, cv_strat, protocol_label="Protokol A (Rastgele)"
    )

    # Training-only 5x5 repeated stratified CV for descriptive fold variability
    repeated = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }
    repeat_cv = {}
    for name, model in proto_random["fitted_train_only"].items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv_result = cross_validate(model, X_train, y_train, cv=repeated, scoring=scoring, n_jobs=-1, error_score="raise")
        repeat_cv[name] = {}
        for metric in scoring:
            vals = cv_result[f"test_{metric}"]
            repeat_cv[name][metric + "_mean"] = float(np.mean(vals))
            repeat_cv[name][metric + "_sd"] = float(np.std(vals, ddof=1))
    pd.DataFrame([{"model": name, **metrics} for name, metrics in repeat_cv.items()]).to_csv(
        tables_dir / "repeated_cv_mean_sd.csv", index=False, encoding="utf-8-sig"
    )

    # ------------------------------------------------------------------
    # Protocol B: Chronological Forward Split (70 / 15 / 15)
    # ------------------------------------------------------------------
    n_total = len(data)
    t_cut1 = int(round(0.70 * n_total))
    t_cut2 = int(round(0.85 * n_total))
    Xt_train, yt_train = X.iloc[:t_cut1], y.iloc[:t_cut1]
    Xt_val, yt_val = X.iloc[t_cut1:t_cut2], y.iloc[t_cut1:t_cut2]
    Xt_trainval, yt_trainval = X.iloc[:t_cut2], y.iloc[:t_cut2]
    Xt_test, yt_test = X.iloc[t_cut2:], y.iloc[t_cut2:]
    cv_time = TimeSeriesSplit(n_splits=5)
    proto_temporal = _fit_protocol(
        Xt_train, yt_train, Xt_val, yt_val, Xt_trainval, yt_trainval, cv_time, protocol_label="Protokol B (Kronolojik)"
    )

    # Save overfitting & convergence audit
    overfit_df = pd.DataFrame(proto_random["overfit_rows"] + proto_temporal["overfit_rows"])
    overfit_df.to_csv(tables_dir / "overfitting_audit.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Group-Based Robustness Experiment (Zero Feature-Identical Overlap)
    # ------------------------------------------------------------------
    profile_groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tv_idx, g_te_idx = next(gss_outer.split(X, y, groups=profile_groups))
    X_g_tv, y_g_tv, grp_tv = X.iloc[tv_idx], y.iloc[tv_idx], profile_groups[tv_idx]
    X_g_test, y_g_test = X.iloc[g_te_idx], y.iloc[g_te_idx]
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.1764705882, random_state=42)
    g_tr_idx, g_val_idx = next(gss_inner.split(X_g_tv, y_g_tv, groups=grp_tv))
    X_g_tr, y_g_tr = X_g_tv.iloc[g_tr_idx], y_g_tv.iloc[g_tr_idx]
    X_g_val, y_g_val = X_g_tv.iloc[g_val_idx], y_g_tv.iloc[g_val_idx]

    group_models = ["logistic_regression", "hist_gradient_boosting", "mlp"]
    if TREE_MODELS_AVAILABLE:
        group_models.append("random_forest")
    proto_group = _fit_cloned_subset(
        proto_random["fitted_train_only"], X_g_tr, y_g_tr, X_g_val, y_g_val, X_g_tv, y_g_tv, group_models
    )

    # ------------------------------------------------------------------
    # Macroeconomic Feature Ablation (Random vs. Temporal)
    # ------------------------------------------------------------------
    ablation_models = ["logistic_regression", "hist_gradient_boosting", "mlp"]
    if TREE_MODELS_AVAILABLE:
        ablation_models.append("random_forest")
    X_nomacro = X.drop(columns=MACRO_FEATURES)
    Xnm_tv, Xnm_test, ynm_tv, ynm_test = train_test_split(X_nomacro, y, test_size=0.15, random_state=42, stratify=y)
    Xnm_tr, Xnm_val, ynm_tr, ynm_val = train_test_split(
        Xnm_tv, ynm_tv, test_size=0.1764705882, random_state=42, stratify=ynm_tv
    )
    proto_random_nomacro = _fit_cloned_subset(
        proto_random["fitted_train_only"], Xnm_tr, ynm_tr, Xnm_val, ynm_val, Xnm_tv, ynm_tv, ablation_models
    )
    Xtnm_tr, ytnm_tr = X_nomacro.iloc[:t_cut1], y.iloc[:t_cut1]
    Xtnm_val, ytnm_val = X_nomacro.iloc[t_cut1:t_cut2], y.iloc[t_cut1:t_cut2]
    Xtnm_tv, ytnm_tv = X_nomacro.iloc[:t_cut2], y.iloc[:t_cut2]
    Xtnm_test, ytnm_test = X_nomacro.iloc[t_cut2:], y.iloc[t_cut2:]
    proto_temporal_nomacro = _fit_cloned_subset(
        proto_temporal["fitted_train_only"], Xtnm_tr, ytnm_tr, Xtnm_val, ytnm_val, Xtnm_tv, ytnm_tv, ablation_models
    )

    # Check identical pre-call feature overlap stats for leakage transparency
    tv_set = set(map(tuple, X_trainval.to_numpy()))
    rand_overlap = int(sum(1 for r in X_test.to_numpy() if tuple(r) in tv_set))
    ttv_set = set(map(tuple, Xt_trainval.to_numpy()))
    temp_overlap = int(sum(1 for r in Xt_test.to_numpy() if tuple(r) in ttv_set))
    gtv_set = set(map(tuple, X_g_tv.to_numpy()))
    grp_overlap = int(sum(1 for r in X_g_test.to_numpy() if tuple(r) in gtv_set))

    from joblib import dump

    dump(
        {
            "tree_models_available": TREE_MODELS_AVAILABLE,
            "tree_import_error": TREE_IMPORT_ERROR,
            "models": proto_random["fitted_refit"],
            "models_train_only": proto_random["fitted_train_only"],
            "baseline": proto_random["baseline"],
            "thresholds": proto_random["thresholds"],
            "calibrators_platt": proto_random["calibrators_platt"],
            "calibrators_iso": proto_random["calibrators_iso"],
            "temporal_models": proto_temporal["fitted_refit"],
            "temporal_models_train_only": proto_temporal["fitted_train_only"],
            "temporal_thresholds": proto_temporal["thresholds"],
        },
        out / "trained_models.joblib",
    )

    results = {
        "tree_models_available": TREE_MODELS_AVAILABLE,
        "tree_import_error": TREE_IMPORT_ERROR,
        "features_used": X.columns.tolist(),
        "excluded_features": LEAKAGE_FEATURES,
        "macro_features": MACRO_FEATURES,
        "split_sizes": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "split_target_rates": {
            "train": float(y_train.mean()),
            "validation": float(y_val.mean()),
            "test": float(y_test.mean()),
        },
        "temporal_split_sizes": {"train": len(Xt_train), "validation": len(Xt_val), "test": len(Xt_test)},
        "temporal_split_target_rates": {
            "train": float(yt_train.mean()),
            "validation": float(yt_val.mean()),
            "test": float(yt_test.mean()),
        },
        "group_split_sizes": {"train": len(X_g_tr), "validation": len(X_g_val), "test": len(X_g_test)},
        "feature_identical_test_overlap": {
            "random_split_overlap_rows": rand_overlap,
            "temporal_split_overlap_rows": temp_overlap,
            "group_split_overlap_rows": grp_overlap,
        },
        "thresholds_selected_on_validation": proto_random["thresholds"],
        "validation_average_precision": proto_random["val_ap"],
        "temporal_thresholds_selected_on_validation": proto_temporal["thresholds"],
        "temporal_validation_average_precision": proto_temporal["val_ap"],
        "repeated_cv_train_mean_sd": repeat_cv,
        "selected_model_by_validation_pr_auc": proto_random["selected"],
        "temporal_selected_model_by_validation_pr_auc": proto_temporal["selected"],
        "best_params": proto_random["best_params"],
        "temporal_best_params": proto_temporal["best_params"],
        "cv_average_precision_train_only": proto_random["cv_ap"],
        "temporal_cv_average_precision_train_only": proto_temporal["cv_ap"],
        "overfitting_audit": overfit_df.to_dict(orient="records"),
        "_models": proto_random["fitted_refit"],
        "_models_train_only": proto_random["fitted_train_only"],
        "_baseline": proto_random["baseline"],
        "_calibrators_platt": proto_random["calibrators_platt"],
        "_calibrators_iso": proto_random["calibrators_iso"],
        "_X_train": X_train,
        "_y_train": y_train,
        "_X_val": X_val,
        "_y_val": y_val,
        "_X_test": X_test,
        "_y_test": y_test,
        "_X_trainval": X_trainval,
        "_y_trainval": y_trainval,
        "_temporal": {
            "models": proto_temporal["fitted_refit"],
            "models_train_only": proto_temporal["fitted_train_only"],
            "baseline": proto_temporal["baseline"],
            "thresholds": proto_temporal["thresholds"],
            "calibrators_platt": proto_temporal["calibrators_platt"],
            "calibrators_iso": proto_temporal["calibrators_iso"],
            "X_val": Xt_val,
            "y_val": yt_val,
            "X_test": Xt_test,
            "y_test": yt_test,
        },
        "_group": {
            "models": proto_group["fitted_refit"],
            "thresholds": proto_group["thresholds"],
            "X_test": X_g_test,
            "y_test": y_g_test,
        },
        "_ablation": {
            "random_nomacro": {
                "models": proto_random_nomacro["fitted_refit"],
                "thresholds": proto_random_nomacro["thresholds"],
                "X_test": Xnm_test,
                "y_test": ynm_test,
            },
            "temporal_nomacro": {
                "models": proto_temporal_nomacro["fitted_refit"],
                "thresholds": proto_temporal_nomacro["thresholds"],
                "X_test": Xtnm_test,
                "y_test": ytnm_test,
            },
        },
    }
    return results
