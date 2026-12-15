import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    z = stats.norm.ppf(0.5 + confidence / 2)
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(center - half), float(center + half)


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg False Discovery Rate (FDR) adjusted q-values."""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.asarray(p_values, dtype=float)
    order = np.argsort(arr)
    ranked = arr[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q
    return [float(v) for v in out]


def population_stability_index_detail(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> dict:
    """Compute PSI across multiple epsilon floor values and count empty actual bins."""
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        vals = np.union1d(np.unique(expected), np.unique(actual))
        exp_counts = np.array([(expected == v).sum() for v in vals], dtype=float)
        act_counts = np.array([(actual == v).sum() for v in vals], dtype=float)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        exp_counts, _ = np.histogram(expected, bins=edges)
        act_counts, _ = np.histogram(actual, bins=edges)
    n_empty = int((act_counts == 0).sum())
    exp_raw = exp_counts / max(1, exp_counts.sum())
    act_raw = act_counts / max(1, act_counts.sum())
    psi_by_eps = {}
    for label, eps in [("1e6", 1e-6), ("1e4", 1e-4), ("1e3", 1e-3)]:
        ep = np.clip(exp_raw, eps, None)
        ap = np.clip(act_raw, eps, None)
        psi_by_eps[label] = float(np.sum((ap - ep) * np.log(ap / ep)))
    return {
        "psi_eps_1e6": psi_by_eps["1e6"],
        "psi_eps_1e4": psi_by_eps["1e4"],
        "psi_eps_1e3": psi_by_eps["1e3"],
        "n_empty_bins": n_empty,
        "n_bins": int(len(exp_counts)),
    }


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) with default eps=1e-6."""
    return population_stability_index_detail(expected, actual, bins=bins)["psi_eps_1e6"]


def _rank_biserial_from_u(u_stat: float, n1: int, n2: int) -> float:
    """Rank-biserial correlation (equivalent to Cliff's delta) from Mann-Whitney U."""
    return float(2.0 * u_stat / (n1 * n2) - 1.0)


def compute_vif(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    """Compute Variance Inflation Factor (VIF) via OLS R^2 for pre-call numeric predictors."""
    X = df[cols].to_numpy(dtype=float)
    rows = []
    for i, col in enumerate(cols):
        y_col = X[:, i]
        others = np.delete(X, i, axis=1)
        design = np.column_stack([np.ones(len(X)), others])
        beta, _, _, _ = np.linalg.lstsq(design, y_col, rcond=None)
        y_hat = design @ beta
        ss_res = float(np.sum((y_col - y_hat) ** 2))
        ss_tot = float(np.sum((y_col - y_col.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        vif = float(1.0 / max(1e-12, 1.0 - r2))
        rows.append({"variable": col, "r_squared": float(r2), "vif": vif})
    return sorted(rows, key=lambda r: r["vif"], reverse=True)


def compute_logistic_odds_ratios(df: pd.DataFrame, pre_num_cols: list[str]) -> list[dict]:
    """Compute standardized Logistic Regression coefficients, Odds Ratios, and 95% Wald CIs."""
    X_num = StandardScaler().fit_transform(df[pre_num_cols].to_numpy(dtype=float))
    c_cell = df["contact"].eq("cellular").to_numpy(dtype=float).reshape(-1, 1)
    p_succ = df["poutcome"].eq("success").to_numpy(dtype=float).reshape(-1, 1)
    X_mat = np.hstack([X_num, c_cell, p_succ])
    feat_names = list(pre_num_cols) + ["contact_cellular", "poutcome_success"]
    y = df["y"].eq("yes").to_numpy(dtype=int)

    # Unpenalized MLE approximation (C=1e6) for unbiased Wald standard errors
    lr = LogisticRegression(C=1e6, max_iter=2000, solver="lbfgs")
    lr.fit(X_mat, y)
    probs = lr.predict_proba(X_mat)[:, 1]
    w = np.clip(probs * (1.0 - probs), 1e-12, None)
    X_design = np.column_stack([np.ones(len(X_mat)), X_mat])
    fisher = (X_design * w[:, None]).T @ X_design
    cov = np.linalg.pinv(fisher)
    se = np.sqrt(np.clip(np.diag(cov)[1:], 1e-12, None))
    coefs = lr.coef_[0]
    z_crit = float(stats.norm.ppf(0.975))

    rows = []
    for name, b, s in zip(feat_names, coefs, se):
        z_val = float(b / s)
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_val))))
        ci_lo = float(np.exp(b - z_crit * s))
        ci_hi = float(np.exp(b + z_crit * s))
        rows.append({
            "feature": name,
            "beta_std": float(b),
            "se": float(s),
            "z_wald": z_val,
            "p_wald": p_val,
            "odds_ratio": float(np.exp(b)),
            "or_ci95_low": ci_lo,
            "or_ci95_high": ci_hi,
        })
    return rows


def analyze(data: pd.DataFrame, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    numeric = data.select_dtypes(include=np.number)
    categorical = data.select_dtypes(exclude=np.number)
    missing = data.isna().sum().rename("missing_count").to_frame()
    missing["missing_percent"] = (missing["missing_count"] / len(data) * 100).round(4)
    missing.to_csv(out / "missing_values.csv", encoding="utf-8-sig")
    numeric.describe(percentiles=[.25, .5, .75]).T.to_csv(out / "descriptive_statistics.csv", encoding="utf-8-sig")
    data.duplicated().value_counts().rename_axis("is_duplicate").rename("count").to_csv(
        out / "duplicate_summary.csv", encoding="utf-8-sig"
    )
    freq_rows = []
    for col in categorical:
        for val, count in data[col].value_counts(dropna=False).items():
            freq_rows.append({"variable": col, "category": val, "count": int(count), "proportion": count / len(data)})
    pd.DataFrame(freq_rows).to_csv(out / "categorical_frequencies.csv", index=False, encoding="utf-8-sig")

    y_yes = data["y"].eq("yes")
    n = len(data)
    yes_n = int(y_yes.sum())
    p_yes = yes_n / n
    ci = wilson_interval(yes_n, n)
    contact = data["contact"].eq("cellular")
    p_yes_given_cellular = float(y_yes[contact].mean())
    p_cellular_given_yes = float(contact[y_yes].mean())
    p_joint = float((y_yes & contact).mean())
    # Bayes: P(cellular | yes) = P(yes | cellular) P(cellular) / P(yes).
    bayes_rhs = p_yes_given_cellular * float(contact.mean()) / p_yes

    # Core hypothesis tests
    age_yes = data.loc[y_yes, "age"]
    age_no = data.loc[~y_yes, "age"]
    welch = stats.ttest_ind(age_yes, age_no, equal_var=False)
    diff = float(age_yes.mean() - age_no.mean())
    se = np.sqrt(age_yes.var(ddof=1) / len(age_yes) + age_no.var(ddof=1) / len(age_no))
    df_welch = (age_yes.var(ddof=1) / len(age_yes) + age_no.var(ddof=1) / len(age_no)) ** 2 / (
        (age_yes.var(ddof=1) / len(age_yes)) ** 2 / (len(age_yes) - 1)
        + (age_no.var(ddof=1) / len(age_no)) ** 2 / (len(age_no) - 1)
    )
    tcrit = stats.t.ppf(.975, df_welch)
    t_ci = [float(diff - tcrit * se), float(diff + tcrit * se)]
    pooled = np.sqrt(
        ((len(age_yes) - 1) * age_yes.var(ddof=1) + (len(age_no) - 1) * age_no.var(ddof=1))
        / (len(age_yes) + len(age_no) - 2)
    )
    cohen_d = float(diff / pooled)
    job_table = pd.crosstab(data["job"], data["y"])
    chi2, chi_p, chi_df, expected = chi2_contingency(job_table)
    cramers_v = float(np.sqrt(chi2 / (n * min(job_table.shape[0] - 1, job_table.shape[1] - 1))))
    age_duration_r = stats.pearsonr(data["age"], data["duration"])
    reg = stats.linregress(data["age"], data["duration"])
    age_sample = data["age"].sample(n=min(5000, n), random_state=42)
    shapiro = stats.shapiro(age_sample)
    age_q1, age_q3 = data["age"].quantile([.25, .75])
    iqr = age_q3 - age_q1
    outlier_bounds = [float(age_q1 - 1.5 * iqr), float(age_q3 + 1.5 * iqr)]
    outliers = int(((data["age"] < outlier_bounds[0]) | (data["age"] > outlier_bounds[1])).sum())

    # Multi-variable parametric (Welch t + Cohen's d) + non-parametric (Mann-Whitney U + Cliff's delta) + BH-FDR
    num_test_rows = []
    for col in numeric.columns:
        g_yes = data.loc[y_yes, col].to_numpy(dtype=float)
        g_no = data.loc[~y_yes, col].to_numpy(dtype=float)
        w_res = stats.ttest_ind(g_yes, g_no, equal_var=False)
        u_res = stats.mannwhitneyu(g_yes, g_no, alternative="two-sided")
        d_diff = float(np.mean(g_yes) - np.mean(g_no))
        p_sd = float(np.sqrt(((len(g_yes) - 1) * np.var(g_yes, ddof=1) + (len(g_no) - 1) * np.var(g_no, ddof=1)) / (len(g_yes) + len(g_no) - 2)))
        c_d = float(d_diff / p_sd) if p_sd > 0 else 0.0
        rb_corr = _rank_biserial_from_u(float(u_res.statistic), len(g_yes), len(g_no))
        num_test_rows.append({
            "variable": col,
            "role": "post_outcome_descriptive" if col == "duration" else "pre_call",
            "mean_yes": float(np.mean(g_yes)),
            "mean_no": float(np.mean(g_no)),
            "median_yes": float(np.median(g_yes)),
            "median_no": float(np.median(g_no)),
            "diff_mean": d_diff,
            "welch_t": float(w_res.statistic),
            "welch_p": float(w_res.pvalue),
            "cohen_d": c_d,
            "mwu_u": float(u_res.statistic),
            "mwu_p": float(u_res.pvalue),
            "cliffs_delta": rb_corr,
        })
    w_q = benjamini_hochberg([r["welch_p"] for r in num_test_rows])
    u_q = benjamini_hochberg([r["mwu_p"] for r in num_test_rows])
    for r, q1, q2 in zip(num_test_rows, w_q, u_q):
        r["welch_q_fdr"] = q1
        r["mwu_q_fdr"] = q2
    pd.DataFrame(num_test_rows).to_csv(out / "numeric_hypothesis_tests_fdr.csv", index=False, encoding="utf-8-sig")

    # Comprehensive categorical Chi-square + Cramér's V + BH-FDR audit
    cat_test_rows = []
    for col in [c for c in categorical.columns if c != "y"]:
        ct = pd.crosstab(data[col], data["y"])
        c2, cp, cdf, cexp = chi2_contingency(ct)
        cv = float(np.sqrt(c2 / (n * max(1, min(ct.shape[0] - 1, ct.shape[1] - 1)))))
        rates = data.groupby(col, observed=False)["y"].apply(lambda s: s.eq("yes").mean())
        top_cat = str(rates.idxmax())
        bot_cat = str(rates.idxmin())
        cat_test_rows.append({
            "variable": col,
            "n_categories": int(ct.shape[0]),
            "chi2": float(c2),
            "df": int(cdf),
            "p_value": float(cp),
            "cramers_v": cv,
            "min_expected": float(cexp.min()),
            "top_category": top_cat,
            "top_rate": float(rates.max()),
            "bottom_category": bot_cat,
            "bottom_rate": float(rates.min()),
        })
    cat_q = benjamini_hochberg([r["p_value"] for r in cat_test_rows])
    for r, qv in zip(cat_test_rows, cat_q):
        r["q_fdr"] = qv
    pd.DataFrame(cat_test_rows).to_csv(out / "categorical_associations_fdr.csv", index=False, encoding="utf-8-sig")

    # Multicollinearity (VIF) & Logistic Regression Odds Ratios on pre-call predictors
    pre_num_cols = [c for c in numeric.columns if c != "duration"]
    vif_rows = compute_vif(data, pre_num_cols)
    pd.DataFrame(vif_rows).to_csv(out / "vif_analysis.csv", index=False, encoding="utf-8-sig")
    or_rows = compute_logistic_odds_ratios(data, pre_num_cols)
    pd.DataFrame(or_rows).to_csv(out / "logistic_odds_ratios.csv", index=False, encoding="utf-8-sig")

    # Chronological Macroeconomic Regime Shift & Distribution Drift Audit (May 2008 -> Nov 2010)
    n_train_cut = int(round(0.70 * n))
    n_val_cut = int(round(0.85 * n))
    reg_early = data.iloc[:n_train_cut]
    reg_mid = data.iloc[n_train_cut:n_val_cut]
    reg_late = data.iloc[n_val_cut:]

    regime_summary = []
    for label, date_span, sub in [
        ("Dönem 1 (İlk %70: Eğitim)", "Mayıs 2008 – Nisan 2009", reg_early),
        ("Dönem 2 (Orta %15: Doğrulama)", "Nisan 2009 – Mayıs 2009", reg_mid),
        ("Dönem 3 (Son %15: Test)", "Mayıs 2009 – Kasım 2010", reg_late),
    ]:
        k_yes = int(sub["y"].eq("yes").sum())
        lo_r, hi_r = wilson_interval(k_yes, len(sub))
        regime_summary.append({
            "regime": label,
            "date_span": date_span,
            "n": int(len(sub)),
            "yes_count": k_yes,
            "yes_rate": float(k_yes / len(sub)),
            "wilson_low": lo_r,
            "wilson_high": hi_r,
            "euribor3m_mean": float(sub["euribor3m"].mean()),
            "nr_employed_mean": float(sub["nr.employed"].mean()),
            "emp_var_rate_mean": float(sub["emp.var.rate"].mean()),
        })
    k1, n1 = int(reg_early["y"].eq("yes").sum()), len(reg_early)
    k3, n3 = int(reg_late["y"].eq("yes").sum()), len(reg_late)
    p_pool = (k1 + k3) / (n1 + n3)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n3))
    z_prior = float(((k3 / n3) - (k1 / n1)) / se_pool) if se_pool > 0 else 0.0
    p_prior = float(2 * (1 - stats.norm.cdf(abs(z_prior))))

    drift_rows = []
    for col in pre_num_cols:
        x_early = reg_early[col].to_numpy(dtype=float)
        x_late = reg_late[col].to_numpy(dtype=float)
        ks_res = stats.ks_2samp(x_early, x_late)
        w_dist = float(stats.wasserstein_distance(x_early, x_late))
        psi_det = population_stability_index_detail(x_early, x_late, bins=10)
        psi_val = psi_det["psi_eps_1e6"]
        drift_level = "Yüksek (PSI>0,25)" if psi_val > 0.25 else ("Orta (0,10–0,25)" if psi_val >= 0.10 else "Düşük (PSI<0,10)")
        drift_rows.append({
            "variable": col,
            "early_mean": float(np.mean(x_early)),
            "late_mean": float(np.mean(x_late)),
            "ks_stat": float(ks_res.statistic),
            "ks_p": float(ks_res.pvalue),
            "wasserstein": w_dist,
            "psi": psi_val,
            "psi_eps_1e6": psi_det["psi_eps_1e6"],
            "psi_eps_1e4": psi_det["psi_eps_1e4"],
            "psi_eps_1e3": psi_det["psi_eps_1e3"],
            "n_empty_bins": psi_det["n_empty_bins"],
            "n_bins": psi_det["n_bins"],
            "psi_level": drift_level,
        })
    drift_q = benjamini_hochberg([r["ks_p"] for r in drift_rows])
    for r, qv in zip(drift_rows, drift_q):
        r["ks_q_fdr"] = qv
    pd.DataFrame(drift_rows).to_csv(out / "temporal_drift_analysis.csv", index=False, encoding="utf-8-sig")

    decile_idx = np.array_split(np.arange(n), 10)
    decile_rows = []
    for d_i, idxs in enumerate(decile_idx, start=1):
        sub = data.iloc[idxs]
        k_d = int(sub["y"].eq("yes").sum())
        lo_d, hi_d = wilson_interval(k_d, len(sub))
        decile_rows.append({
            "decile": d_i,
            "n": int(len(sub)),
            "yes_rate": float(k_d / len(sub)),
            "wilson_low": lo_d,
            "wilson_high": hi_d,
            "euribor3m_mean": float(sub["euribor3m"].mean()),
            "nr_employed_mean": float(sub["nr.employed"].mean()),
            "emp_var_rate_mean": float(sub["emp.var.rate"].mean()),
        })
    pd.DataFrame(decile_rows).to_csv(out / "temporal_decile_profile.csv", index=False, encoding="utf-8-sig")

    results = {
        "shape": [int(n), int(data.shape[1])],
        "columns": list(data.columns),
        "numeric_columns": list(numeric.columns),
        "categorical_columns": list(categorical.columns),
        "missing_total": int(data.isna().sum().sum()),
        "duplicate_rows": int(data.duplicated().sum()),
        "target_counts": {str(k): int(v) for k, v in data["y"].value_counts().items()},
        "target_rate_yes": p_yes,
        "target_rate_wilson_95": ci,
        "probabilities": {
            "P_yes": p_yes,
            "P_yes_given_cellular": p_yes_given_cellular,
            "P_cellular_given_yes": p_cellular_given_yes,
            "P_yes_and_cellular": p_joint,
            "P_cellular_given_yes_bayes": bayes_rhs,
        },
        "welch_age_by_target": {
            "n_yes": len(age_yes),
            "n_no": len(age_no),
            "mean_yes": float(age_yes.mean()),
            "mean_no": float(age_no.mean()),
            "difference_yes_minus_no": diff,
            "t": float(welch.statistic),
            "df": float(df_welch),
            "p": float(welch.pvalue),
            "ci95": t_ci,
            "cohen_d": cohen_d,
        },
        "chi_square_job_by_target": {
            "chi2": float(chi2),
            "df": int(chi_df),
            "p": float(chi_p),
            "cramers_v": cramers_v,
            "min_expected": float(expected.min()),
        },
        "correlation_age_duration": {"r": float(age_duration_r.statistic), "p": float(age_duration_r.pvalue)},
        "regression_duration_on_age": {
            "slope": float(reg.slope),
            "intercept": float(reg.intercept),
            "r_squared": float(reg.rvalue ** 2),
            "p": float(reg.pvalue),
        },
        "age_distribution": {
            "shapiro_n": int(len(age_sample)),
            "shapiro_w": float(shapiro.statistic),
            "shapiro_p": float(shapiro.pvalue),
            "iqr_bounds": outlier_bounds,
            "iqr_outlier_count": outliers,
        },
        "numeric_tests_fdr": num_test_rows,
        "categorical_tests_fdr": cat_test_rows,
        "vif_analysis": vif_rows,
        "logistic_odds_ratios": or_rows,
        "temporal_drift": {
            "regimes": regime_summary,
            "prior_shift_early_vs_late": {
                "early_rate": float(k1 / n1),
                "late_rate": float(k3 / n3),
                "ratio_late_to_early": float((k3 / n3) / max(1e-12, (k1 / n1))),
                "z_stat": z_prior,
                "p_value": p_prior,
            },
            "feature_drift_early_vs_late": drift_rows,
            "deciles": decile_rows,
        },
        "test_notes": {
            "alpha": .05,
            "fdr_method": "Benjamini-Hochberg (1995)",
            "psi_note": "PSI sensitivity reported at eps in {1e-6, 1e-4, 1e-3} when target bins are empty.",
            "shapiro_sample_seed": 42,
            "shapiro_caveat": "At large n, tiny departures can be statistically significant; inspect plots and practical magnitude.",
        },
    }
    (out / "statistics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([
        {
            "test": "Welch t-test: mean age by subscription",
            "statistic": welch.statistic,
            "df": df_welch,
            "p_value": welch.pvalue,
            "ci95_low": t_ci[0],
            "ci95_high": t_ci[1],
            "effect_size_cohen_d": cohen_d,
        },
        {
            "test": "Chi-square: job x subscription",
            "statistic": chi2,
            "df": chi_df,
            "p_value": chi_p,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "effect_size_cramers_v": cramers_v,
        },
    ]).to_csv(out / "hypothesis_tests.csv", index=False, encoding="utf-8-sig")
    return results
