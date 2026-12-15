import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.tree import export_text

from src.analysis.statistical_analysis import benjamini_hochberg
from src.models.train_models import MODEL_LABELS_TR, PRIMARY_MODEL_ORDER, TREE_MODELS_AVAILABLE


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with equal-width probability bins."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_t[mask].mean())
            conf = float(y_p[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=float)
    out[j] = t
    return out


def delong_roc_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact two-sided DeLong test (DeLong et al., 1988; Sun & Xu 2014) for correlated ROC-AUCs."""
    y = np.asarray(y_true, dtype=int)
    order = np.argsort(-y)
    y_sorted = y[order]
    m = int(y_sorted.sum())
    n = len(y_sorted) - m
    preds = np.vstack([np.asarray(pred_a, dtype=float)[order], np.asarray(pred_b, dtype=float)[order]])
    k = preds.shape[0]
    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, m + n), dtype=float)
    for r in range(k):
        pos_s = preds[r, :m]
        neg_s = preds[r, m:]
        tx[r, :] = _compute_midrank(pos_s)
        ty[r, :] = _compute_midrank(neg_s)
        tz[r, :] = _compute_midrank(preds[r, :])
    aucs = (tz[:, :m].sum(axis=1) - tx.sum(axis=1)) / (m * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = float(diff / np.sqrt(var))
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "diff_auc": diff,
        "z_stat": z_stat,
        "p_value": p_val,
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact binomial McNemar test on paired test-set classification correctness."""
    y = np.asarray(y_true, dtype=int)
    a_ok = np.asarray(pred_a, dtype=int) == y
    b_ok = np.asarray(pred_b, dtype=int) == y
    n01 = int((~a_ok & b_ok).sum())
    n10 = int((a_ok & ~b_ok).sum())
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
        chi2_cc = 0.0
    else:
        p_val = float(stats.binomtest(min(n01, n10), n_disc, 0.5).pvalue)
        chi2_cc = float((abs(n10 - n01) - 1.0) ** 2 / n_disc) if abs(n10 - n01) > 0 else 0.0
    return {"n10_a_only_correct": n10, "n01_b_only_correct": n01, "chi2_cc": chi2_cc, "p_value": p_val}


def paired_bootstrap_ci(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Paired bootstrap 95% CIs for PR-AUC, ROC-AUC, and their differences (A - B)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(prob_a, dtype=float)
    pb = np.asarray(prob_b, dtype=float)
    n = len(y)
    ap_a, ap_b, ap_diff = [], [], []
    auc_diff = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        a_ap = average_precision_score(yb, pa[idx])
        b_ap = average_precision_score(yb, pb[idx])
        a_auc = roc_auc_score(yb, pa[idx])
        b_auc = roc_auc_score(yb, pb[idx])
        ap_a.append(a_ap)
        ap_b.append(b_ap)
        ap_diff.append(a_ap - b_ap)
        auc_diff.append(a_auc - b_auc)
    return {
        "n_boot": len(ap_diff),
        "pr_auc_a_ci95": [float(np.percentile(ap_a, 2.5)), float(np.percentile(ap_a, 97.5))],
        "pr_auc_b_ci95": [float(np.percentile(ap_b, 2.5)), float(np.percentile(ap_b, 97.5))],
        "pr_auc_diff_mean": float(np.mean(ap_diff)),
        "pr_auc_diff_ci95": [float(np.percentile(ap_diff, 2.5)), float(np.percentile(ap_diff, 97.5))],
        "roc_auc_diff_mean": float(np.mean(auc_diff)),
        "roc_auc_diff_ci95": [float(np.percentile(auc_diff, 2.5)), float(np.percentile(auc_diff, 97.5))],
    }


def _evaluate_suite(
    models_dict: dict,
    baseline,
    thresholds: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    include_baseline: bool = True,
) -> tuple[list, dict, list]:
    entries = []
    if include_baseline and baseline is not None:
        entries.append(("baseline", MODEL_LABELS_TR["baseline"], baseline, 0.5))
    for key in PRIMARY_MODEL_ORDER:
        if key in models_dict:
            entries.append((key, MODEL_LABELS_TR[key], models_dict[key], thresholds[key]))
    rows, preds, matrices = [], {}, []
    y_arr = y_test.to_numpy(dtype=int)
    for key, label, model, thr in entries:
        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_arr, pred, labels=[0, 1]).ravel()
        rows.append({
            "model_key": key,
            "model": label,
            "threshold": float(thr),
            "accuracy": float(accuracy_score(y_arr, pred)),
            "precision_yes": float(precision_score(y_arr, pred, zero_division=0)),
            "recall_yes": float(recall_score(y_arr, pred, zero_division=0)),
            "f1_yes": float(f1_score(y_arr, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_arr, prob)),
            "pr_auc_average_precision": float(average_precision_score(y_arr, prob)),
            "brier_score": float(brier_score_loss(y_arr, prob)),
            "ece": expected_calibration_error(y_arr, prob, n_bins=10),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })
        preds[key] = (prob, pred)
        matrices.append({"model": label, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return rows, preds, matrices


def _profit_per_1000(y_true: np.ndarray, pred: np.ndarray, cost_ratio: float) -> dict:
    """Expected net profit per 1,000 evaluated customers (value=1, call cost=cost_ratio)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    net = tp * (1.0 - cost_ratio) - fp * cost_ratio
    per_1000 = float(net * 1000.0 / len(y))
    call_rate = float((tp + fp) / len(y))
    return {"profit_per_1000": per_1000, "call_rate": call_rate, "tp": int(tp), "fp": int(fp)}


def evaluate(trained: dict, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    X_test, y_test = trained["_X_test"], trained["_y_test"]
    X_val, y_val = trained["_X_val"], trained["_y_val"]
    y_test_arr = y_test.to_numpy(dtype=int)

    # 1. Protocol A: Stratified Random Split test evaluation
    rows_rand, preds_rand, matrices_rand = _evaluate_suite(
        trained["_models"], trained["_baseline"], trained["thresholds_selected_on_validation"], X_test, y_test
    )
    pd.DataFrame(rows_rand).to_csv(out / "model_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(matrices_rand).to_csv(out / "confusion_matrices.csv", index=False, encoding="utf-8-sig")

    selected_key = trained["selected_model_by_validation_pr_auc"]
    chosen_name = MODEL_LABELS_TR[selected_key]
    chosen_prob, chosen_pred = preds_rand[selected_key]

    # Aggregated error profile by age band and contact type
    error_frame = pd.DataFrame({
        "actual": y_test_arr,
        "predicted": chosen_pred,
        "age_band": pd.cut(X_test["age"].to_numpy(), [0, 29, 39, 49, 59, 150], labels=["≤29", "30–39", "40–49", "50–59", "60+"]),
        "contact": X_test["contact"].to_numpy(),
    })
    error_frame["error"] = error_frame.actual != error_frame.predicted
    slices = (
        error_frame.groupby(["age_band", "contact"], observed=False)
        .agg(n=("error", "size"), error_count=("error", "sum"), error_rate=("error", "mean"))
        .reset_index()
    )
    slices.to_csv(out / "error_analysis_by_group.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "actual_yes": y_test_arr,
        "predicted_yes": chosen_pred,
        "probability_yes": chosen_prob,
    }).to_csv(out / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # 2. Protocol B: Chronological Temporal Forward Split test evaluation
    temp = trained["_temporal"]
    Xt_val, yt_val = temp["X_val"], temp["y_val"]
    Xt_test, yt_test = temp["X_test"], temp["y_test"]
    yt_test_arr = yt_test.to_numpy(dtype=int)
    rows_temp, preds_temp, _ = _evaluate_suite(
        temp["models"], temp["baseline"], temp["thresholds"], Xt_test, yt_test
    )
    pd.DataFrame(rows_temp).to_csv(out / "temporal_model_comparison.csv", index=False, encoding="utf-8-sig")

    # 3. Group-Based Robustness Experiment (Zero identical-feature overlap)
    grp = trained["_group"]
    rows_grp, _, _ = _evaluate_suite(
        grp["models"], None, grp["thresholds"], grp["X_test"], grp["y_test"], include_baseline=False
    )
    pd.DataFrame(rows_grp).to_csv(out / "group_robustness_comparison.csv", index=False, encoding="utf-8-sig")

    # 4. Leak-free Post-Hoc Calibration Audit (train-only model + validation-fitted Platt & Isotonic)
    cal_rows = []
    cal_probs_random = {}
    for key in PRIMARY_MODEL_ORDER:
        raw_p = trained["_models_train_only"][key].predict_proba(X_test)[:, 1]
        platt_p = trained["_calibrators_platt"][key].predict(raw_p)
        iso_p = trained["_calibrators_iso"][key].predict(raw_p)
        cal_probs_random[key] = {"raw": raw_p, "platt": platt_p, "isotonic": iso_p}
        cal_rows.append({
            "protocol": "Rastgele Tabakalı",
            "model_key": key,
            "model": MODEL_LABELS_TR[key],
            "raw_brier": float(brier_score_loss(y_test_arr, raw_p)),
            "platt_brier": float(brier_score_loss(y_test_arr, platt_p)),
            "isotonic_brier": float(brier_score_loss(y_test_arr, iso_p)),
            "raw_ece": expected_calibration_error(y_test_arr, raw_p),
            "platt_ece": expected_calibration_error(y_test_arr, platt_p),
            "isotonic_ece": expected_calibration_error(y_test_arr, iso_p),
            "raw_pr_auc": float(average_precision_score(y_test_arr, raw_p)),
            "isotonic_pr_auc": float(average_precision_score(y_test_arr, iso_p)),
        })
    temp_cal_keys = ["logistic_regression", "hist_gradient_boosting", "mlp"]
    if TREE_MODELS_AVAILABLE:
        temp_cal_keys.append("random_forest")
    for key in temp_cal_keys:
        raw_tp = temp["models_train_only"][key].predict_proba(Xt_test)[:, 1]
        platt_tp = temp["calibrators_platt"][key].predict(raw_tp)
        iso_tp = temp["calibrators_iso"][key].predict(raw_tp)
        cal_rows.append({
            "protocol": "Kronolojik İleri",
            "model_key": key,
            "model": MODEL_LABELS_TR[key],
            "raw_brier": float(brier_score_loss(yt_test_arr, raw_tp)),
            "platt_brier": float(brier_score_loss(yt_test_arr, platt_tp)),
            "isotonic_brier": float(brier_score_loss(yt_test_arr, iso_tp)),
            "raw_ece": expected_calibration_error(yt_test_arr, raw_tp),
            "platt_ece": expected_calibration_error(yt_test_arr, platt_tp),
            "isotonic_ece": expected_calibration_error(yt_test_arr, iso_tp),
            "raw_pr_auc": float(average_precision_score(yt_test_arr, raw_tp)),
            "isotonic_pr_auc": float(average_precision_score(yt_test_arr, iso_tp)),
        })
    pd.DataFrame(cal_rows).to_csv(out / "calibration_comparison.csv", index=False, encoding="utf-8-sig")

    # 5. Statistical Model Comparisons (DeLong, Exact McNemar, Paired Bootstrap) + BH-FDR
    stat_comp_rows = []
    candidate_pairs = [
        ("hist_gradient_boosting", "logistic_regression"),
        ("hist_gradient_boosting", "hist_gradient_boosting_unweighted"),
        ("hist_gradient_boosting", "mlp"),
        ("logistic_regression", "naive_bayes"),
    ]
    if TREE_MODELS_AVAILABLE:
        candidate_pairs.extend([
            ("hist_gradient_boosting", "random_forest"),
            ("random_forest", "decision_tree"),
            ("random_forest", "logistic_regression"),
        ])
    seen_pairs = set()
    for a_key, b_key in candidate_pairs:
        if a_key not in preds_rand or b_key not in preds_rand or a_key == b_key or (a_key, b_key) in seen_pairs:
            continue
        seen_pairs.add((a_key, b_key))
        pa, preda = preds_rand[a_key]
        pb, predb = preds_rand[b_key]
        dl = delong_roc_test(y_test_arr, pa, pb)
        mc = mcnemar_test(y_test_arr, preda, predb)
        bs = paired_bootstrap_ci(y_test_arr, pa, pb, n_boot=1000, seed=42)
        stat_comp_rows.append({
            "comparison": f"{MODEL_LABELS_TR[a_key]} vs. {MODEL_LABELS_TR[b_key]}",
            "model_a": a_key,
            "model_b": b_key,
            "delong_diff_auc": dl["diff_auc"],
            "delong_z": dl["z_stat"],
            "delong_p": dl["p_value"],
            "mcnemar_n10": mc["n10_a_only_correct"],
            "mcnemar_n01": mc["n01_b_only_correct"],
            "mcnemar_p": mc["p_value"],
            "boot_pr_auc_diff": bs["pr_auc_diff_mean"],
            "boot_pr_auc_ci_low": bs["pr_auc_diff_ci95"][0],
            "boot_pr_auc_ci_high": bs["pr_auc_diff_ci95"][1],
            "boot_roc_auc_ci_low": bs["roc_auc_diff_ci95"][0],
            "boot_roc_auc_ci_high": bs["roc_auc_diff_ci95"][1],
        })
    dl_q = benjamini_hochberg([r["delong_p"] for r in stat_comp_rows])
    mc_q = benjamini_hochberg([r["mcnemar_p"] for r in stat_comp_rows])
    for r, q1, q2 in zip(stat_comp_rows, dl_q, mc_q):
        r["delong_q_fdr"] = q1
        r["mcnemar_q_fdr"] = q2
    pd.DataFrame(stat_comp_rows).to_csv(out / "statistical_model_tests.csv", index=False, encoding="utf-8-sig")

    # 6. Bayes-Optimal Cost-Sensitive Expected Profit Analysis (Elkan, 2001)
    # Compare balanced selected model (raw, Platt, Isotonic, F1) AND unweighted counterpart!
    profit_key = "hist_gradient_boosting" if "hist_gradient_boosting" in cal_probs_random else selected_key
    unweighted_key = "hist_gradient_boosting_unweighted" if "hist_gradient_boosting_unweighted" in cal_probs_random else "logistic_regression_unweighted"
    sel_raw_p = cal_probs_random[profit_key]["raw"]
    sel_platt_p = cal_probs_random[profit_key]["platt"]
    sel_iso_p = cal_probs_random[profit_key]["isotonic"]
    unw_raw_p = cal_probs_random[unweighted_key]["raw"]
    unw_iso_p = cal_probs_random[unweighted_key]["isotonic"]
    sel_f1_thr = trained["thresholds_selected_on_validation"][profit_key]

    profit_rows = []
    for r in [0.05, 0.10, 0.15, 0.20, 0.25]:
        p_all = _profit_per_1000(y_test_arr, np.ones_like(y_test_arr), r)
        p_f1 = _profit_per_1000(y_test_arr, (sel_raw_p >= sel_f1_thr).astype(int), r)
        p_raw_bayes = _profit_per_1000(y_test_arr, (sel_raw_p >= r).astype(int), r)
        p_unw_raw_bayes = _profit_per_1000(y_test_arr, (unw_raw_p >= r).astype(int), r)
        p_unw_iso_bayes = _profit_per_1000(y_test_arr, (unw_iso_p >= r).astype(int), r)
        p_platt_bayes = _profit_per_1000(y_test_arr, (sel_platt_p >= r).astype(int), r)
        p_iso_bayes = _profit_per_1000(y_test_arr, (sel_iso_p >= r).astype(int), r)
        profit_rows.append({
            "cost_ratio_c_over_v": r,
            "call_all_profit_per_1000": p_all["profit_per_1000"],
            "f1_threshold_profit_per_1000": p_f1["profit_per_1000"],
            "raw_bayes_profit_per_1000": p_raw_bayes["profit_per_1000"],
            "unweighted_raw_bayes_profit_per_1000": p_unw_raw_bayes["profit_per_1000"],
            "unweighted_iso_bayes_profit_per_1000": p_unw_iso_bayes["profit_per_1000"],
            "platt_bayes_profit_per_1000": p_platt_bayes["profit_per_1000"],
            "isotonic_bayes_profit_per_1000": p_iso_bayes["profit_per_1000"],
            "isotonic_call_rate": p_iso_bayes["call_rate"],
            "gain_iso_over_f1": p_iso_bayes["profit_per_1000"] - p_f1["profit_per_1000"],
            "gain_iso_over_raw_bayes": p_iso_bayes["profit_per_1000"] - p_raw_bayes["profit_per_1000"],
            "gain_iso_over_unweighted_raw": p_iso_bayes["profit_per_1000"] - p_unw_raw_bayes["profit_per_1000"],
        })
    pd.DataFrame(profit_rows).to_csv(out / "bayes_profit_analysis.csv", index=False, encoding="utf-8-sig")

    # 7. Macroeconomic Feature Ablation (Random vs. Temporal)
    abl_rows = []
    rand_by_key = {r["model_key"]: r for r in rows_rand}
    temp_by_key = {r["model_key"]: r for r in rows_temp}
    abl_keys = ["logistic_regression", "hist_gradient_boosting", "mlp"]
    if TREE_MODELS_AVAILABLE:
        abl_keys.append("random_forest")
    for key in abl_keys:
        r_nm = trained["_ablation"]["random_nomacro"]
        pr_rnm = r_nm["models"][key].predict_proba(r_nm["X_test"])[:, 1]
        t_nm = trained["_ablation"]["temporal_nomacro"]
        pr_tnm = t_nm["models"][key].predict_proba(t_nm["X_test"])[:, 1]
        abl_rows.append({
            "model_key": key,
            "model": MODEL_LABELS_TR[key],
            "random_all_pr_auc": rand_by_key[key]["pr_auc_average_precision"],
            "random_nomacro_pr_auc": float(average_precision_score(r_nm["y_test"], pr_rnm)),
            "random_all_roc_auc": rand_by_key[key]["roc_auc"],
            "random_nomacro_roc_auc": float(roc_auc_score(r_nm["y_test"], pr_rnm)),
            "temporal_all_pr_auc": temp_by_key[key]["pr_auc_average_precision"],
            "temporal_nomacro_pr_auc": float(average_precision_score(t_nm["y_test"], pr_tnm)),
            "temporal_all_roc_auc": temp_by_key[key]["roc_auc"],
            "temporal_nomacro_roc_auc": float(roc_auc_score(t_nm["y_test"], pr_tnm)),
        })
    pd.DataFrame(abl_rows).to_csv(out / "macro_ablation_comparison.csv", index=False, encoding="utf-8-sig")

    # 8. Leak-Free XAI on VALIDATION Set ONLY (Permutation Importance + Partial Dependence)
    # Use train_only models evaluated on X_val, y_val so test labels are never touched by XAI!
    xai_rand_key = "hist_gradient_boosting" if "hist_gradient_boosting" in trained["_models_train_only"] else selected_key
    temp_sel_key = trained["temporal_selected_model_by_validation_pr_auc"]
    perm_rand = permutation_importance(
        trained["_models_train_only"][xai_rand_key], X_val, y_val, scoring="average_precision", n_repeats=5, random_state=42, n_jobs=-1
    )
    perm_temp = permutation_importance(
        temp["models_train_only"][temp_sel_key], Xt_val, yt_val, scoring="average_precision", n_repeats=5, random_state=42, n_jobs=-1
    )
    perm_df = pd.DataFrame({
        "feature": X_val.columns.tolist(),
        "random_val_perm_mean": perm_rand.importances_mean,
        "random_val_perm_sd": perm_rand.importances_std,
        "temporal_val_perm_mean": perm_temp.importances_mean,
        "temporal_val_perm_sd": perm_temp.importances_std,
    }).sort_values("random_val_perm_mean", ascending=False)
    perm_df.to_csv(out / "permutation_importance_comparison.csv", index=False, encoding="utf-8-sig")

    # Partial Dependence on validation set (Protocol A train_only model) for key numeric features
    X_val_pdp = X_val.copy()
    for c in X_val_pdp.select_dtypes(include=np.number).columns:
        X_val_pdp[c] = X_val_pdp[c].astype(float)
    pdp_rows = []
    for feat in ["nr.employed", "euribor3m", "pdays", "age"]:
        pd_res = partial_dependence(
            trained["_models_train_only"][xai_rand_key], X_val_pdp, features=[feat], grid_resolution=25, kind="average"
        )
        grid_vals = pd_res["grid_values"][0]
        avg_preds = pd_res["average"][0]
        for gv, av in zip(grid_vals, avg_preds):
            pdp_rows.append({"feature": feat, "grid_value": float(gv), "avg_predicted_prob": float(av)})
    pd.DataFrame(pdp_rows).to_csv(out / "pdp_values.csv", index=False, encoding="utf-8-sig")

    # 9. Tree-specific interpretability artifacts (Decision Tree rules + RF Gini vs Validation Permutation)
    tree_summary = {}
    if TREE_MODELS_AVAILABLE and "decision_tree" in trained["_models_train_only"]:
        dt_pipe = trained["_models_train_only"]["decision_tree"]
        dt_est = dt_pipe.named_steps["model"]
        dt_names = dt_pipe.named_steps["prep"].get_feature_names_out().tolist()
        rules_txt = export_text(dt_est, feature_names=dt_names, max_depth=3)
        (out / "decision_tree_rules.txt").write_text(rules_txt, encoding="utf-8")
        tree_summary["decision_tree_depth"] = int(dt_est.get_depth())
        tree_summary["decision_tree_n_leaves"] = int(dt_est.get_n_leaves())

        rf_pipe = trained["_models_train_only"]["random_forest"]
        rf_names = rf_pipe.named_steps["prep"].get_feature_names_out()
        rf_gini = rf_pipe.named_steps["model"].feature_importances_
        top_rf = pd.DataFrame({"feature": rf_names, "gini_importance": rf_gini}).sort_values("gini_importance", ascending=False).head(15)
        top_rf.to_csv(out / "random_forest_feature_importance.csv", index=False, encoding="utf-8-sig")

        rf_perm = permutation_importance(
            rf_pipe, X_val, y_val, scoring="average_precision", n_repeats=5, random_state=42, n_jobs=-1
        )
        rf_perm_df = pd.DataFrame({
            "feature": X_val.columns.tolist(),
            "rf_val_perm_mean": rf_perm.importances_mean,
            "rf_val_perm_sd": rf_perm.importances_std,
        }).sort_values("rf_val_perm_mean", ascending=False)
        rf_perm_df.to_csv(out / "rf_validation_permutation_importance.csv", index=False, encoding="utf-8-sig")

    result = {
        "tree_models_available": TREE_MODELS_AVAILABLE,
        "test_size": len(y_test),
        "temporal_test_size": len(yt_test),
        "group_test_size": len(grp["y_test"]),
        "selected_model_key": selected_key,
        "selected_model_by_validation_pr_auc": chosen_name,
        "temporal_selected_model_key": temp_sel_key,
        "temporal_selected_model_by_validation_pr_auc": MODEL_LABELS_TR[temp_sel_key],
        "test_metrics": rows_rand,
        "temporal_test_metrics": rows_temp,
        "group_robustness_metrics": rows_grp,
        "calibration_comparison": cal_rows,
        "statistical_model_tests": stat_comp_rows,
        "bayes_profit_analysis": profit_rows,
        "bayes_profit_model_key": profit_key,
        "bayes_profit_unweighted_key": unweighted_key,
        "macro_ablation_comparison": abl_rows,
        "xai_split_note": "Permutation importance and partial dependence computed strictly on validation set (X_val) using train_only models.",
        "top_permutation_features": perm_df.head(10).to_dict(orient="records"),
        "tree_summary": tree_summary,
        "error_profile": "Aggregated by age band and contact type; no raw customer identifiers are retained.",
        "_cal_probs_random": cal_probs_random,
    }
    serializable = {k: v for k, v in result.items() if not k.startswith("_")}
    (out / "model_results.json").write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
