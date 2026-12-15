from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from src.models.train_models import TREE_MODELS_AVAILABLE

if TREE_MODELS_AVAILABLE:
    from sklearn.tree import plot_tree


def create_figures(data, stats_result, model_result, trained, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
    })
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Age histogram
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(data["age"], bins=30, color="#1f5a91", edgecolor="white", alpha=0.9)
    ax.axvline(data["age"].mean(), color="#c44536", linestyle="--", lw=1.6, label=f"Ortalama ({data['age'].mean():.1f})")
    ax.axvline(data["age"].median(), color="#2e8b57", linestyle=":", lw=1.8, label=f"Medyan ({data['age'].median():.0f})")
    ax.set(title="Müşteri Yaşı Dağılımı (n = 41.188)", xlabel="Yaş (yıl)", ylabel="Müşteri sayısı")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "sekil_1_yas_histogrami.png", dpi=300)
    plt.close(fig)

    # 2. Age boxplot by target
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.boxplot(
        [data.loc[data.y == k, "age"] for k in ["no", "yes"]],
        tick_labels=["Hayır (n=36.548)", "Evet (n=4.640)"],
        patch_artist=True,
        boxprops={"facecolor": "#8FC1A9", "edgecolor": "#2c5f4b"},
        medianprops={"color": "#1b3a2f", "linewidth": 1.8},
    )
    ax.set(title="Abonelik Yanıtına Göre Müşteri Yaşı Dağılımı", xlabel="Vadeli mevduat aboneliği (y)", ylabel="Yaş (yıl)")
    fig.tight_layout()
    fig.savefig(out / "sekil_2_yas_kutu_grafigi.png", dpi=300)
    plt.close(fig)

    # 3. Target class distribution
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    order = ["no", "yes"]
    counts = data["y"].value_counts().reindex(order)
    bars = ax.bar(["Hayır", "Evet"], counts.values, color=["#9FB3C8", "#1f5a91"], width=0.55)
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 700,
            f"{val:,} (%{100*val/len(data):.1f})".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set(title="Hedef Sınıf Dağılımı (Sınıf Dengesizliği ~7,9:1)", xlabel="Abonelik yanıtı", ylabel="Kayıt sayısı", ylim=(0, 42500))
    fig.tight_layout()
    fig.savefig(out / "sekil_3_hedef_dagilimi.png", dpi=300)
    plt.close(fig)

    # 4. Age vs duration scatter + OLS
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    sample = data.sample(min(4000, len(data)), random_state=42)
    ax.scatter(sample.age, sample.duration, alpha=0.18, s=12, color="#2878B5")
    xx = np.linspace(sample.age.min(), sample.age.max(), 100)
    rr = stats_result["regression_duration_on_age"]
    ax.plot(xx, rr["intercept"] + rr["slope"] * xx, color="#C44536", lw=2.0,
            label=f"OLS (r = {stats_result['correlation_age_duration']['r']:.4f}, R² ≈ 0)")
    ax.set(title="Yaş ve Son Görüşme Süresi İlişkisi (Betimsel)", xlabel="Yaş (yıl)", ylabel="Görüşme süresi (saniye)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "sekil_4_yas_sure_regresyonu.png", dpi=300)
    plt.close(fig)

    # 5. Model comparison (Protocol A: Random Stratified Test)
    metrics = pd.DataFrame(model_result["test_metrics"])
    short_map = {
        "baseline": "Baseline\n(prior)",
        "naive_bayes": "Naive\nBayes",
        "logistic_regression_unweighted": "LR\n(ağırlıksız)",
        "logistic_regression": "LR\n(dengeli)",
        "decision_tree": "Karar\nAğacı",
        "random_forest": "Rastgele\nOrman",
        "hist_gradient_boosting_unweighted": "HGB\n(ağırlıksız)",
        "hist_gradient_boosting": "HGB\n(dengeli)",
        "mlp": "MLP",
    }
    labels = [short_map.get(k, k) for k in metrics["model_key"]]
    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    cols = ["precision_yes", "recall_yes", "f1_yes", "roc_auc", "pr_auc_average_precision"]
    tr_names = {
        "precision_yes": "Kesinlik (Evet)",
        "recall_yes": "Duyarlılık (Evet)",
        "f1_yes": "F1 (Evet)",
        "roc_auc": "ROC-AUC",
        "pr_auc_average_precision": "PR-AUC",
    }
    colors = ["#4E79A7", "#59A14F", "#F28E2B", "#B07AA1", "#E15759"]
    width = 0.15
    x = np.arange(len(labels))
    for i, (c, colr) in enumerate(zip(cols, colors)):
        ax.bar(x + (i - 2.0) * width, metrics[c], width, label=tr_names[c], color=colr)
    ax.set_xticks(x, labels)
    ax.set(title="Protokol A (Rastgele Tabakalı Test): Tüm Modellerin Karşılaştırması", xlabel="Model", ylabel="Skor", ylim=(0, 1.0))
    ax.legend(ncol=3, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out / "sekil_5_model_karsilastirma.png", dpi=300)
    plt.close(fig)

    # 6. Confusion matrix of selected model
    selected = model_result["selected_model_by_validation_pr_auc"]
    entry = next(r for r in model_result["test_metrics"] if r["model_key"] == model_result["selected_model_key"])
    cm = np.array([[entry["tn"], entry["fp"]], [entry["fn"], entry["tp"]]])
    row_sums = cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1], ["Tahmin: Hayır", "Tahmin: Evet"])
    ax.set_yticks([0, 1], ["Gerçek: Hayır", "Gerçek: Evet"])
    for (i, j), v in np.ndenumerate(cm):
        pct_str = f"%{100 * v / row_sums[i, 0]:.1f}"
        ax.text(j, i, f"{v:,}\n({pct_str})".replace(",", "."), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontweight="bold")
    ax.set(title=f"Test Karışıklık Matrisi: {selected}", xlabel="Model tahmini", ylabel="Gerçek sınıf")
    fig.tight_layout()
    fig.savefig(out / "sekil_6_karisiklik_matrisi.png", dpi=300)
    plt.close(fig)

    # 7. Validation-set Permutation Feature Importance Comparison (Random vs. Temporal)
    perm_df = pd.read_csv(out.parent / "tables" / "permutation_importance_comparison.csv").head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    y_pos = np.arange(len(perm_df))
    h = 0.36
    ax.barh(y_pos + h / 2, perm_df["random_val_perm_mean"], h, xerr=perm_df["random_val_perm_sd"],
            label="Protokol A (Doğrulama Kümesi)", color="#1f5a91", alpha=0.9)
    ax.barh(y_pos - h / 2, perm_df["temporal_val_perm_mean"], h, xerr=perm_df["temporal_val_perm_sd"],
            label="Protokol B (Kronolojik Doğrulama)", color="#E15759", alpha=0.85)
    ax.set_yticks(y_pos, perm_df["feature"])
    ax.axvline(0, color="black", lw=0.8)
    ax.set(title="Doğrulama Kümesi Permütasyon Önemi (PR-AUC Düşüşü)",
           xlabel="Ortalama PR-AUC düşüşü (± std)", ylabel="Çağrı öncesi özellik")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "sekil_7_ozellik_onemi.png", dpi=300)
    plt.close(fig)

    # 8. Chronological Macroeconomic Regime Shift & Response Drift
    dec = pd.DataFrame(stats_result["temporal_drift"]["deciles"])
    fig, ax1 = plt.subplots(figsize=(8.2, 4.5))
    ax2 = ax1.twinx()
    x_d = dec["decile"].to_numpy()
    y_rate = dec["yes_rate"].to_numpy() * 100
    y_err_lo = (dec["yes_rate"] - dec["wilson_low"]).to_numpy() * 100
    y_err_hi = (dec["wilson_high"] - dec["yes_rate"]).to_numpy() * 100
    l1 = ax1.errorbar(x_d, y_rate, yerr=[y_err_lo, y_err_hi], fmt="-o", color="#1f5a91", lw=2.2, capsize=3,
                      label="Abonelik oranı (%95 Wilson GA)")
    l2 = ax2.plot(x_d, dec["euribor3m_mean"], "--s", color="#C44536", lw=2.2, label="Ortalama 3 Aylık Euribor (%)")
    ax1.axvline(7.5, color="#444444", linestyle=":", lw=1.4)
    ax1.axvline(9.0, color="#444444", linestyle="-.", lw=1.4)
    ax1.text(3.8, 38, "Dönem 1: Eğitim (%70)\nMayıs 2008–Nis 2009", ha="center", fontsize=8, color="#333333")
    ax1.text(8.25, 38, "Dönem 2", ha="center", fontsize=8, color="#333333")
    ax1.text(9.55, 38, "Dönem 3\nMay 09–Kas 10", ha="center", fontsize=7.5, color="#333333")
    ax1.set_xticks(x_d, [f"D{i}" for i in x_d])
    ax1.set(title="2008–2010 Makroekonomik Dağılım Kayması: Euribor ve Abonelik Oranı",
            xlabel="Kronolojik Veri Dilimi (Mayıs 2008 → Kasım 2010)", ylabel="Abonelik Oranı (%)")
    ax2.set_ylabel("3 Aylık Euribor (%)", color="#C44536")
    ax2.grid(False)
    lines = [l1] + l2
    labels_l = ["Abonelik oranı (%95 Wilson GA)", "Ortalama 3 Aylık Euribor (%)"]
    ax1.legend(lines, labels_l, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out / "sekil_8_zamansal_rejim_kaymasi.png", dpi=300)
    plt.close(fig)

    # 9. Reliability (Calibration) Diagram
    cal_key = model_result["bayes_profit_model_key"]
    y_test_arr = trained["_y_test"].to_numpy(dtype=int)
    cal_p = model_result["_cal_probs_random"][cal_key]
    cal_row = next(r for r in model_result["calibration_comparison"] if r["protocol"] == "Rastgele Tabakalı" and r["model_key"] == cal_key)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Mükemmel kalibrasyon")
    for name_tr, probs, colr, mk, brier_k, ece_k in [
        ("Ham model (dengeli)", cal_p["raw"], "#E15759", "o", "raw_brier", "raw_ece"),
        ("Platt (Sigmoid)", cal_p["platt"], "#F28E2B", "s", "platt_brier", "platt_ece"),
        ("İzotonik Regresyon", cal_p["isotonic"], "#1f5a91", "^", "isotonic_brier", "isotonic_ece"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_test_arr, probs, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker=mk, lw=2.0, color=colr,
                label=f"{name_tr} (Brier={cal_row[brier_k]:.3f}, ECE={cal_row[ece_k]:.3f})")
    ax.set(title=f"Olasılık Kalibrasyon Diyagramı: {cal_row['model']}",
           xlabel="Ortalama tahmin edilen olasılık", ylabel="Gözlenen abonelik oranı", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out / "sekil_9_kalibrasyon_guvenilirlik.png", dpi=300)
    plt.close(fig)

    # 10. Bayes-Optimal Expected Net Profit Curves
    prof = pd.DataFrame(model_result["bayes_profit_analysis"])
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    r_vals = prof["cost_ratio_c_over_v"]
    ax.plot(r_vals, prof["isotonic_bayes_profit_per_1000"], "-^", lw=2.3, color="#1f5a91", label="İzotonik Kalibre + Bayes (τ*=c/v)")
    ax.plot(r_vals, prof["platt_bayes_profit_per_1000"], "--s", lw=2.0, color="#59A14F", label="Platt Kalibre + Bayes (τ*=c/v)")
    ax.plot(r_vals, prof["unweighted_raw_bayes_profit_per_1000"], "-P", lw=1.8, color="#B07AA1", label="Ağırlıksız Ham Model + Bayes")
    ax.plot(r_vals, prof["f1_threshold_profit_per_1000"], "-.d", lw=1.8, color="#F28E2B", label="Dengeli Ham Model + F1 Eşiği")
    ax.plot(r_vals, prof["raw_bayes_profit_per_1000"], ":o", lw=1.9, color="#E15759", label="Dengeli Ham Model + Bayes (Kalibresiz)")
    ax.plot(r_vals, prof["call_all_profit_per_1000"], "-", lw=1.3, color="#777777", label="Herkesi Ara (Naif Politika)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set(title="Bayesçi Maliyet-Duyarlı Karar Analizi (1.000 Müşteri Başına Net Kâr)",
           xlabel="Arama Maliyeti / Abonelik Değeri Oranı (c / v)", ylabel="Beklenen Net Kâr (birim / 1.000 müşteri)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "sekil_10_bayes_kar_egrisi.png", dpi=300)
    plt.close(fig)

    # 11. Protocol A (Random) vs Protocol B (Temporal) & Macro Ablation
    abl = pd.DataFrame(model_result["macro_ablation_comparison"])
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    x_a = np.arange(len(abl))
    w = 0.19
    ax.bar(x_a - 1.5 * w, abl["random_all_roc_auc"], w, color="#1f5a91", label="Rastgele — Tüm Özellikler")
    ax.bar(x_a - 0.5 * w, abl["random_nomacro_roc_auc"], w, color="#76B7B2", label="Rastgele — Makro Hariç")
    ax.bar(x_a + 0.5 * w, abl["temporal_all_roc_auc"], w, color="#E15759", label="Kronolojik — Tüm Özellikler")
    ax.bar(x_a + 1.5 * w, abl["temporal_nomacro_roc_auc"], w, color="#F28E2B", label="Kronolojik — Makro Hariç")
    lbls_a = [m.replace("Histogram gradyan artırma (dengeli)", "HGB\n(dengeli)").replace("Lojistik regresyon (dengeli)", "Lojistik\nRegresyon").replace("Çok katmanlı algılayıcı (MLP)", "MLP") for m in abl["model"]]
    ax.set_xticks(x_a, lbls_a)
    ax.set(title="Rastgele vs. Kronolojik Bölme ve Makroekonomik Özellik Ablasyonu",
           xlabel="Model", ylabel="Test ROC-AUC", ylim=(0.5, 0.90))
    ax.legend(ncol=2, loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out / "sekil_11_rastgele_vs_zamansal_ablasyon.png", dpi=300)
    plt.close(fig)

    # 12. Partial Dependence Plots (Validation set)
    pdp_df = pd.read_csv(out.parent / "tables" / "pdp_values.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.4))
    feat_titles = {
        "nr.employed": "Çalışan Sayısı Göstergesi (nr.employed)",
        "euribor3m": "3 Aylık Euribor (euribor3m)",
        "pdays": "Önceki Temastan Geçen Gün (pdays)",
        "age": "Müşteri Yaşı (age)",
    }
    for ax, feat in zip(axes.ravel(), ["nr.employed", "euribor3m", "pdays", "age"]):
        sub = pdp_df[pdp_df["feature"] == feat]
        ax.plot(sub["grid_value"], sub["avg_predicted_prob"], lw=2.0, color="#1f5a91")
        ax.set(title=feat_titles[feat], xlabel=feat, ylabel="Ort. tahmin P(evet)")
    fig.suptitle("Kısmi Bağımlılık Grafikleri (PDP — Doğrulama Kümesi)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "sekil_12_pdp.png", dpi=300)
    plt.close(fig)

    # 13. Decision Tree Interpretability Plot (if available)
    if TREE_MODELS_AVAILABLE and "decision_tree" in trained["_models_train_only"]:
        dt_pipe = trained["_models_train_only"]["decision_tree"]
        dt_est = dt_pipe.named_steps["model"]
        dt_names = dt_pipe.named_steps["prep"].get_feature_names_out().tolist()
        clean_names = [fn.replace("num__", "").replace("cat__", "") for fn in dt_names]
        fig, ax = plt.subplots(figsize=(12.0, 5.4))
        plot_tree(
            dt_est,
            feature_names=clean_names,
            class_names=["Hayır", "Evet"],
            max_depth=2,
            filled=True,
            rounded=True,
            fontsize=8,
            ax=ax,
        )
        ax.set_title("Yorumlanabilir Karar Ağacı (İlk 2 Derinlik Düzeyi — Eğitim Kümesi)")
        fig.tight_layout()
        fig.savefig(out / "sekil_13_karar_agaci.png", dpi=300)
        plt.close(fig)
