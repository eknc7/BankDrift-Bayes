import json
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
from docx import Document
from scipy import stats as scipy_stats
from scipy.stats import chi2_contingency
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.statistical_analysis import analyze, benjamini_hochberg, wilson_interval
from src.data.load_data import load_dataset
from src.models.train_models import TREE_MODELS_AVAILABLE


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dataset()

    def test_data_load_schema_and_target(self):
        self.assertEqual(self.data.shape, (41188, 21))
        self.assertEqual(set(self.data.y.unique()), {"yes", "no"})
        self.assertGreaterEqual(len(self.data.select_dtypes(include="number").columns), 2)
        self.assertEqual(int(self.data.isna().sum().sum()), 0)

    def test_duplicate_review_keeps_source_rows(self):
        self.assertEqual(int(self.data.duplicated().sum()), 12)
        self.assertEqual(len(self.data), 41188)

    def test_wilson_fdr_vif_or_and_psi_sensitivity(self):
        lo, hi = wilson_interval(50, 100)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        qs = benjamini_hochberg([0.001, 0.04, 0.50])
        self.assertTrue(qs[0] <= qs[1] <= qs[2] <= 1.0)
        with TemporaryDirectory(dir=ROOT / "tests") as d:
            r = analyze(self.data.sample(1200, random_state=42), Path(d))
            self.assertIn("vif_analysis", r)
            self.assertIn("logistic_odds_ratios", r)
            self.assertTrue((Path(d) / "vif_analysis.csv").exists())
            self.assertTrue((Path(d) / "logistic_odds_ratios.csv").exists())
            self.assertTrue((Path(d) / "temporal_drift_analysis.csv").exists())

    def test_full_dataset_statistics_and_drift_recomputed(self):
        saved = json.loads((ROOT / "reports" / "tables" / "statistics.json").read_text(encoding="utf-8"))
        data = self.data
        n = len(data)
        yes = data.y.eq("yes")
        cellular = data.contact.eq("cellular")
        self.assertEqual(saved["shape"], [n, data.shape[1]])
        self.assertEqual(saved["target_counts"], data.y.value_counts().to_dict())
        p_yes = float(yes.mean())
        p_cell = float(cellular.mean())
        p_yes_cell = float(yes[cellular].mean())
        self.assertTrue(math.isclose(saved["probabilities"]["P_yes"], p_yes, abs_tol=1e-12))
        self.assertTrue(math.isclose(saved["probabilities"]["P_cellular_given_yes_bayes"], p_yes_cell * p_cell / p_yes, abs_tol=1e-12))
        age_yes = data.loc[yes, "age"]
        age_no = data.loc[~yes, "age"]
        welch = scipy_stats.ttest_ind(age_yes, age_no, equal_var=False)
        self.assertTrue(math.isclose(saved["welch_age_by_target"]["t"], welch.statistic, abs_tol=1e-12))
        ct = pd.crosstab(data.job, data.y)
        chi, _, _, _ = chi2_contingency(ct)
        self.assertTrue(math.isclose(saved["chi_square_job_by_target"]["chi2"], chi, abs_tol=1e-9))

        # Verify VIF multicollinearity & PSI epsilon sensitivity
        vif_map = {r["variable"]: r["vif"] for r in saved["vif_analysis"]}
        self.assertGreater(vif_map["euribor3m"], 50.0)
        eur = next(r for r in saved["temporal_drift"]["feature_drift_early_vs_late"] if r["variable"] == "euribor3m")
        self.assertGreater(eur["ks_stat"], 0.99)
        self.assertGreater(eur["psi_eps_1e6"], eur["psi_eps_1e4"])
        self.assertGreater(eur["psi_eps_1e4"], eur["psi_eps_1e3"])
        self.assertEqual(eur["n_empty_bins"], 9)

    def test_preprocessing_model_artifacts_and_genuine_trees(self):
        self.assertTrue(TREE_MODELS_AVAILABLE)
        saved = joblib.load(ROOT / "models" / "trained_models.joblib")
        expected_models = {
            "naive_bayes",
            "logistic_regression_unweighted",
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "hist_gradient_boosting_unweighted",
            "hist_gradient_boosting",
            "mlp",
        }
        self.assertEqual(set(saved["models"]), expected_models)
        for m in saved["models"].values():
            self.assertNotIn("duration", m.feature_names_in_)
        sample = self.data.drop(columns=["y", "duration"]).head(10)
        self.assertEqual(saved["models"]["decision_tree"].predict_proba(sample).shape, (10, 2))
        self.assertEqual(saved["models"]["random_forest"].predict_proba(sample).shape, (10, 2))

    def test_dual_protocol_group_calibration_bayes_and_xai(self):
        result = json.loads((ROOT / "reports" / "tables" / "model_results.json").read_text(encoding="utf-8"))
        profile = json.loads((ROOT / "reports" / "analysis_results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(result["test_metrics"]), 9)
        self.assertEqual(len(result["temporal_test_metrics"]), 9)
        self.assertEqual(profile["model_selection"]["feature_identical_test_overlap"]["group_split_overlap_rows"], 0)
        self.assertGreater(profile["model_selection"]["feature_identical_test_overlap"]["random_split_overlap_rows"], 400)

        # Recompute selected model metrics from test_predictions.csv
        sel_key = result["selected_model_key"]
        sel_row = next(r for r in result["test_metrics"] if r["model_key"] == sel_key)
        pred_frame = pd.read_csv(ROOT / "reports" / "tables" / "test_predictions.csv")
        actual = pred_frame["actual_yes"].to_numpy()
        predicted = pred_frame["predicted_yes"].to_numpy()
        probability = pred_frame["probability_yes"].to_numpy()
        self.assertTrue(math.isclose(sel_row["accuracy"], accuracy_score(actual, predicted), abs_tol=1e-12))
        self.assertTrue(math.isclose(sel_row["f1_yes"], f1_score(actual, predicted), abs_tol=1e-12))
        self.assertTrue(math.isclose(sel_row["roc_auc"], roc_auc_score(actual, probability), abs_tol=1e-12))
        self.assertTrue(math.isclose(sel_row["pr_auc_average_precision"], average_precision_score(actual, probability), abs_tol=1e-12))

        # Calibration & Bayes profit (including unweighted comparison)
        cal_hgb = next(
            r for r in result["calibration_comparison"]
            if r["protocol"] == "Rastgele Tabakalı" and r["model_key"] == "hist_gradient_boosting"
        )
        self.assertLess(cal_hgb["isotonic_ece"], cal_hgb["raw_ece"] * 0.25)
        p015 = next(r for r in result["bayes_profit_analysis"] if abs(r["cost_ratio_c_over_v"] - 0.15) < 1e-6)
        self.assertGreater(p015["isotonic_bayes_profit_per_1000"], p015["raw_bayes_profit_per_1000"])
        self.assertGreater(p015["unweighted_raw_bayes_profit_per_1000"], 40.0)

        # BH-FDR on statistical model tests & validation-only XAI files
        stat_df = pd.read_csv(ROOT / "reports" / "tables" / "statistical_model_tests.csv")
        self.assertIn("delong_q_fdr", stat_df.columns)
        self.assertTrue((ROOT / "reports" / "tables" / "pdp_values.csv").exists())
        self.assertTrue((ROOT / "reports" / "tables" / "decision_tree_rules.txt").exists())
        self.assertTrue((ROOT / "reports" / "tables" / "overfitting_audit.csv").exists())

    def test_word_report_layout_captions_and_exact_consistency(self):
        figs = list((ROOT / "reports" / "figures").glob("*.png"))
        self.assertEqual(len(figs), 13)
        report = ROOT / "deliverables" / "nihai_rapor.docx"
        doc = Document(report)

        # Margins 2.5 cm, body text 11 pt, table text >= 9 pt Times New Roman
        self.assertAlmostEqual(doc.sections[0].top_margin.cm, 2.5, places=2)
        self.assertAlmostEqual(doc.sections[0].left_margin.cm, 2.5, places=2)
        body_p = next(p for p in doc.paragraphs if p.text.startswith("Banka telepazarlama kampanyalarında"))
        self.assertTrue(all(r.font.name == "Times New Roman" and r.font.size.pt == 11 for r in body_p.runs))
        for tbl in doc.tables:
            if len(tbl.rows) > 1:
                for run in tbl.rows[0].cells[0].paragraphs[0].runs:
                    self.assertGreaterEqual(run.font.size.pt, 9.0)

        # Genuine Word PAGE field in footer (no static "Sayfa 1" text)
        ftr = doc.sections[0].footer
        ftr_xml = ftr.paragraphs[0]._p.xml
        self.assertIn("w:instrText", ftr_xml)
        self.assertIn("PAGE", ftr_xml)
        self.assertNotIn("Sayfa 1", "".join(p.text for p in ftr.paragraphs))

        # Month-block robustness CSV exists and is valid
        mb_df = pd.read_csv(ROOT / "reports" / "tables" / "month_block_robustness.csv")
        self.assertGreaterEqual(len(mb_df), 5)

        # 150-200 word abstract and 13 inline images
        summary = next(p.text for p in doc.paragraphs if p.text.startswith("Bu çalışma, Portekiz"))
        self.assertGreaterEqual(len(summary.split()), 150)
        self.assertLessEqual(len(summary.split()), 200)
        self.assertEqual(len(doc.inline_shapes), 13)

        # Strict ascending Tablo 1..5, 6a, 6b, 7..9 and Şekil 1..7 captions
        tab_labels = [
            p.text.split(".")[0].split()[1]
            for p in doc.paragraphs
            if p.text.strip().startswith("Tablo ") and "." in p.text[:12]
        ]
        fig_nums = [
            int(p.text.split(".")[0].split()[1])
            for p in doc.paragraphs
            if p.text.strip().startswith("Şekil ") and "." in p.text[:10]
        ]
        self.assertEqual(tab_labels, ["1", "2", "3", "4", "5", "6a", "6b", "7", "8", "9"])
        self.assertEqual(fig_nums, [1, 2, 3, 4, 5, 6, 7])

        # Kaynaklar heading must have keep_with_next=True so it never orphans at page bottom
        kaynak_p = next(p for p in doc.paragraphs if p.text.strip() == "Kaynaklar")
        self.assertTrue(kaynak_p.paragraph_format.keep_with_next)

        # 16 verified references, [7] has pages, zero placeholders, no Q1/published self-claim, no 0,263 ECE mismatch
        ref_paras = [p.text for p in doc.paragraphs if p.text.strip().startswith("[") and "]" in p.text[:5]]
        self.assertEqual(len(ref_paras), 16)
        self.assertTrue(any("67806–67824" in r for r in ref_paras))
        for p in doc.paragraphs:
            self.assertNotIn("[Konu]", p.text)
            self.assertNotIn("Q1 standartlarında", p.text)
            self.assertNotIn("tamamen eşdeğer", p.text)
            self.assertNotIn("Hakemli standart hedefli", p.text)
            self.assertNotIn("boşlukları kapatmak", p.text)
            self.assertNotIn("zamansal rejim sızıntısına açık kalmıştır", p.text)
            self.assertNotIn("öncü sonuçlar", p.text)
            self.assertNotIn("0,263", p.text)
        tbl1 = next(t for t in doc.tables if len(t.rows) == 7 and "Çalışma" in t.rows[0].cells[0].text)
        tbl1_text = "\n".join(c.text for r in tbl1.rows for c in r.cells)
        self.assertIn("RF ve SVM", tbl1_text)
        self.assertNotIn("RF/GBDT", tbl1_text)
        self.assertTrue(any("Article 44" in r for r in ref_paras))

        # Verify DOCX Tablo 6a & Tablo 6b match CSV & calibration_comparison.csv raw_ece
        mc_df = pd.read_csv(ROOT / "reports" / "tables" / "model_comparison.csv").set_index("model")
        cal_df = pd.read_csv(ROOT / "reports" / "tables" / "calibration_comparison.csv")
        cal_rand = cal_df[cal_df["protocol"] == "Rastgele Tabakalı"].set_index("model")
        def parse_tr(v):
            return float(v.replace(".", "").replace(",", "."))
        tbl6a = next(t for t in doc.tables if len(t.rows) == 10 and "Doğruluk" in t.rows[0].cells[1].text)
        tbl6b = next(t for t in doc.tables if len(t.rows) == 10 and "ROC-AUC" in t.rows[0].cells[1].text)
        for row in tbl6a.rows[1:]:
            mname = row.cells[0].text.strip()
            src = mc_df.loc[mname]
            self.assertTrue(math.isclose(parse_tr(row.cells[1].text.lstrip("%")) / 100.0, src["accuracy"], abs_tol=0.001))
            self.assertTrue(math.isclose(parse_tr(row.cells[2].text.lstrip("%")) / 100.0, src["precision_yes"], abs_tol=0.001))
            self.assertTrue(math.isclose(parse_tr(row.cells[3].text.lstrip("%")) / 100.0, src["recall_yes"], abs_tol=0.001))
            self.assertTrue(math.isclose(parse_tr(row.cells[4].text), src["f1_yes"], abs_tol=0.001))
        for row in tbl6b.rows[1:]:
            mname = row.cells[0].text.strip()
            src = mc_df.loc[mname]
            self.assertTrue(math.isclose(parse_tr(row.cells[1].text), src["roc_auc"], abs_tol=0.001))
            self.assertTrue(math.isclose(parse_tr(row.cells[2].text), src["pr_auc_average_precision"], abs_tol=0.001))
            exp_ece = src["ece"] if mname.startswith("Baseline") else cal_rand.loc[mname, "raw_ece"]
            self.assertTrue(math.isclose(parse_tr(row.cells[3].text), exp_ece, abs_tol=0.001))

        # Tablo 5 OR p-value separation (contact_cellular vs euribor3m) & Tablo 7 4-model ablation/group clarity
        tbl5 = next(t for t in doc.tables if len(t.rows) == 6 and "VIF & OR" in t.rows[3].cells[0].text)
        or_p_cell = tbl5.rows[3].cells[3].text
        self.assertIn("p_cell<0,001", or_p_cell)
        self.assertIn("p_eur=0,713", or_p_cell)
        or_df = pd.read_csv(ROOT / "reports" / "tables" / "logistic_odds_ratios.csv").set_index("feature")
        self.assertLess(or_df.loc["contact_cellular", "p_wald"], 0.001)
        self.assertAlmostEqual(float(or_df.loc["euribor3m", "p_wald"]), 0.71252959, places=3)

        cap7_p = next(p.text for p in doc.paragraphs if p.text.startswith("Tablo 7."))
        for label in ("LR (dengeli)", "Rastgele Orman", "HGB (dengeli)", "MLP"):
            self.assertIn(label, cap7_p)
        abl_df = pd.read_csv(ROOT / "reports" / "tables" / "macro_ablation_comparison.csv")
        self.assertEqual(
            set(abl_df["model_key"]),
            {"logistic_regression", "hist_gradient_boosting", "mlp", "random_forest"},
        )


if __name__ == "__main__":
    unittest.main()
