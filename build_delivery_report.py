"""Build the final academic article inside OIST_Rapor_Sablonu.docx dynamically from verified outputs."""
import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "references" / "OIST_Rapor_Sablonu.docx"
OUT = ROOT / "deliverables" / "nihai_rapor.docx"
REPORTS_OUT = ROOT / "reports" / "nihai_rapor.docx"

R = json.loads((ROOT / "reports" / "analysis_results.json").read_text(encoding="utf-8"))
MB = json.loads((ROOT / "reports" / "tables" / "month_block_robustness.json").read_text(encoding="utf-8"))
S = R["statistics"]
M = R["model_evaluation"]
MS = R["model_selection"]
SEL_KEY = M["selected_model_key"]
SEL_NAME = M["selected_model_by_validation_pr_auc"]
BEST = next(x for x in M["test_metrics"] if x["model_key"] == SEL_KEY)
TEMP_SEL_KEY = M["temporal_selected_model_key"]
TEMP_SEL_NAME = M["temporal_selected_model_by_validation_pr_auc"]
TEMP_BEST = next(x for x in M["temporal_test_metrics"] if x["model_key"] == TEMP_SEL_KEY)

TITLE_TEXT = (
    "Makroekonomik Rejim Kayması Altında Banka Telepazarlama Yanıt Tahmini: "
    "İstatistiksel Dağılım Kayması, Olasılık Kalibrasyonu ve Bayesçi Karar Analizi"
)


def n(x, d=2):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, d=1):
    return "%" + n(100 * x, d)


def sci(x, d=2):
    if x == 0:
        return "<1,00e-300"
    return f"{x:.{d}e}".replace(".", ",")


def setp(p, text):
    p.text = text


def setcell(t, r, c, v):
    t.cell(r, c).text = str(v)


def add_page_field_footer(sec):
    """Replace static footer text with dynamic text + genuine OOXML Word PAGE field."""
    for p in sec.footer.paragraphs:
        p.clear()
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r1 = p.add_run("Uygulama Projesi: Banka Telepazarlama — İstatistik & Makine Öğrenmesi  |  Sayfa ")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(9)

        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = " PAGE "
        fld_sep = OxmlElement("w:fldChar")
        fld_sep.set(qn("w:fldCharType"), "separate")
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")

        r_fld = p.add_run()
        r_fld.font.name = "Times New Roman"
        r_fld.font.size = Pt(9)
        r_fld._r.append(fld_begin)
        r_fld._r.append(instr)
        r_fld._r.append(fld_sep)
        r_fld._r.append(fld_end)
        break


def insert_image(table, path, width=4.3):
    p = table.cell(0, 0).paragraphs[0]
    p.clear()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width))


def insert_image_pair(table, path1, path2, w1=2.95, w2=2.95):
    cell = table.cell(0, 0)
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path1), width=Inches(w1))
    p.add_run("  ")
    p.add_run().add_picture(str(path2), width=Inches(w2))


def add_compact_table(doc, headers, rows, style, anchor_elem):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.style = style
    for j, h in enumerate(headers):
        setcell(tbl, 0, j, h)
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            setcell(tbl, i, j, v)
    anchor_elem.addnext(tbl._tbl)
    return tbl


def set_compact_cell_margins(cell, top_dxa=25, bottom_dxa=25, left_dxa=55, right_dxa=55):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = tcPr.find(qn("w:tcMar"))
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for side, val in [("top", top_dxa), ("bottom", bottom_dxa), ("left", left_dxa), ("right", right_dxa)]:
        el = tcMar.find(qn(f"w:{side}"))
        if el is None:
            el = OxmlElement(f"w:{side}")
            tcMar.append(el)
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")


def style_data_table(tbl, col_widths_cm, numeric_from=1, header_fill="E8EEF5"):
    """Apply fixed 16cm column widths, cantSplit rows, repeating header, subtle borders, and >=9pt typography."""
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblLayout = tblPr.find(qn("w:tblLayout"))
    if tblLayout is None:
        tblLayout = OxmlElement("w:tblLayout")
        tblPr.append(tblLayout)
    tblLayout.set(qn("w:type"), "fixed")

    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    total_dxa = int(round(sum(col_widths_cm) * 567))
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")

    borders = tblPr.find(qn("w:tblBorders"))
    if borders is not None:
        tblPr.remove(borders)
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "bottom", "insideH"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:color"), "BFBFBF")
        borders.append(b)
    for side in ("left", "right", "insideV"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "none")
        borders.append(b)
    tblPr.append(borders)

    # Set tblGrid widths cleanly
    tblGrid = tbl._tbl.tblGrid
    if tblGrid is not None:
        for child in list(tblGrid):
            tblGrid.remove(child)
        for w_cm in col_widths_cm:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(int(round(w_cm * 567))))
            tblGrid.append(gc)

    for r_idx, row in enumerate(tbl.rows):
        trPr = row._tr.get_or_add_trPr()
        if trPr.find(qn("w:cantSplit")) is None:
            trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0 and trPr.find(qn("w:tblHeader")) is None:
            trPr.append(OxmlElement("w:tblHeader"))
        for c_idx, w_cm in enumerate(col_widths_cm):
            cell = row.cells[c_idx]
            tcPr = cell._tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = OxmlElement("w:tcW")
                tcPr.append(tcW)
            tcW.set(qn("w:w"), str(int(round(w_cm * 567))))
            tcW.set(qn("w:type"), "dxa")
            set_compact_cell_margins(cell, top_dxa=25, bottom_dxa=25, left_dxa=55, right_dxa=55)
            if r_idx == 0:
                shd = tcPr.find(qn("w:shd"))
                if shd is None:
                    shd = OxmlElement("w:shd")
                    tcPr.append(shd)
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"), header_fill)
            for p in cell.paragraphs:
                p.paragraph_format.line_spacing = 1.05
                p.paragraph_format.space_after = Pt(1)
                if numeric_from is not None and c_idx >= numeric_from:
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                else:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(9.0)
                    if r_idx == 0:
                        run.bold = True


def trim_to_blank_skeleton(doc):
    body = doc._element.body
    children = list(body.iterchildren())
    start = next(
        i for i, ch in enumerate(children)
        if ch.tag == qn("w:p") and Paragraph(ch, doc).text.strip().startswith("C1.")
    )
    end = next(
        i for i, ch in enumerate(children[start + 1:], start + 1)
        if ch.tag == qn("w:p") and Paragraph(ch, doc).text.strip().startswith("C2.")
    )
    keep = children[start:end]
    for ch in children:
        if ch not in keep and ch.tag != qn("w:sectPr"):
            body.remove(ch)
    for ch in list(body.iterchildren()):
        if ch.tag == qn("w:p") and (
            Paragraph(ch, doc).text.strip().startswith("C1.")
            or Paragraph(ch, doc).text.strip().startswith("Makalenizi aşağıdaki şablondan")
        ):
            body.remove(ch)


def main():
    if not TEMPLATE.exists():
        raise FileNotFoundError(TEMPLATE)
    doc = Document(TEMPLATE)
    trim_to_blank_skeleton(doc)
    tables = list(doc.tables)
    if len(tables) != 11:
        raise RuntimeError(f"Expected 11 blank-skeleton tables, got {len(tables)}")

    # Dynamic lookups strictly from verified JSON/CSV outputs
    td = S["temporal_drift"]
    ps = td["prior_shift_early_vs_late"]
    eur_drift = next(r for r in td["feature_drift_early_vs_late"] if r["variable"] == "euribor3m")

    num_fdr = {r["variable"]: r for r in S["numeric_tests_fdr"]}
    cat_fdr = {r["variable"]: r for r in S["categorical_tests_fdr"]}
    vif_map = {r["variable"]: r for r in S["vif_analysis"]}
    or_map = {r["feature"]: r for r in S["logistic_odds_ratios"]}

    by_rand = {x["model_key"]: x for x in M["test_metrics"]}
    by_temp = {x["model_key"]: x for x in M["temporal_test_metrics"]}
    by_grp = {x["model_key"]: x for x in M["group_robustness_metrics"]}
    by_abl = {x["model_key"]: x for x in M["macro_ablation_comparison"]}
    by_cal_rand = {r["model_key"]: r for r in M["calibration_comparison"] if r["protocol"] == "Rastgele Tabakalı"}
    by_stat = {(r["model_a"], r["model_b"]): r for r in M["statistical_model_tests"]}
    by_overfit_b = {r["model_key"]: r for r in MS["overfitting_audit"] if r["protocol"] == "Protokol B (Kronolojik)"}

    mb_ov = MB["protocol_b_month_boundary_overlap"]
    mb_split = MB["month_block_split"]
    mb_metrics = {r["model_key"]: r for r in MB["metrics"]}

    desc_rows = list(csv.DictReader((ROOT / "reports/tables/descriptive_statistics.csv").open(encoding="utf-8-sig")))
    desc_map = {r.get("", list(r.values())[0]): r for r in desc_rows}

    profit_key = M["bayes_profit_model_key"]
    unw_key = M["bayes_profit_unweighted_key"]
    hgb_cal = by_cal_rand[profit_key]
    unw_cal = by_cal_rand[unw_key]
    prof_015 = next(x for x in M["bayes_profit_analysis"] if abs(x["cost_ratio_c_over_v"] - 0.15) < 1e-6)
    prof_005 = next(x for x in M["bayes_profit_analysis"] if abs(x["cost_ratio_c_over_v"] - 0.05) < 1e-6)

    dl_hgb_lr = by_stat[("hist_gradient_boosting", "logistic_regression")]
    dl_hgb_rf = by_stat[("hist_gradient_boosting", "random_forest")]
    dl_hgb_unw = by_stat[("hist_gradient_boosting", "hist_gradient_boosting_unweighted")]
    dl_rf_lr = by_stat[("random_forest", "logistic_regression")]
    overlap = MS["feature_identical_test_overlap"]
    tree_sum = M["tree_summary"]

    # Unified ECE/Brier source: calibration_comparison.csv (train_only + leak-free val calibration)
    # HGB balanced: raw_ece=0.264632 (0,265), isotonic_ece=0.015064 (0,015), raw_brier=0.150537 (0,151), isotonic_brier=0.074055 (0,074)
    # 150–200 word Turkish abstract
    summary_text = (
        f"Bu çalışma, Portekiz’deki bir bankanın Mayıs 2008–Kasım 2010 dönemine ait {n(R['data_profile']['rows'],0)} çağrı kaydını içeren "
        f"UCI Bank Marketing (bank-additional-full.csv) verisinde olasılık-istatistik analizi ile çağrı öncesi vadeli mevduat "
        f"yanıt tahminini bütünleştirmektedir. Birinci aşamada Benjamini–Hochberg FDR düzeltmeli testler, çoklu doğrusal "
        f"bağlantı (VIF) ve kronolojik dağılım kayması incelenmiş; 3 aylık Euribor’un {pct(eur_drift['early_mean']/100,2)}’dan "
        f"{pct(eur_drift['late_mean']/100,2)}’e gerilemesiyle (KS={n(eur_drift['ks_stat'],3)}) abonelik oranının "
        f"{pct(ps['early_rate'])}’dan {pct(ps['late_rate'])}’e ({n(ps['ratio_late_to_early'],2)} kat; p<0,001) yükseldiği gözlenmiştir. "
        f"İkinci aşamada beş model ailesi (Lojistik Regresyon, CART Karar Ağacı, Rastgele Orman, Histogram Gradyan Artırma [HGB] ve MLP) "
        f"ile iki referans model (GaussianNB, Dummy) Rastgele Tabakalı (Protokol A), Kronolojik İleri (Protokol B) ve Grup Bazlı "
        f"Sağlamlık bölmelerinde sınanmıştır. Protokol A’da (prevalans {pct(MS['split_target_rates']['test'])}) {SEL_NAME} "
        f"PR-AUC={n(BEST['pr_auc_average_precision'],3)} ve ROC-AUC={n(BEST['roc_auc'],3)} elde ederken, Protokol B’de (prevalans "
        f"{pct(MS['temporal_split_target_rates']['test'])}) {TEMP_SEL_NAME} ROC-AUC={n(TEMP_BEST['roc_auc'],3)} ile en dayanıklı model olmuştur. "
        f"Sızıntısız izotonik kalibrasyon sınıf ağırlıklı HGB’nin ECE’sini {n(hgb_cal['raw_ece'],3)}’ten {n(hgb_cal['isotonic_ece'],3)}’e "
        f"düşürmüş, ay-bloğu ve grup sağlamlık deneyleri temel yönelimin korunduğunu göstermiş ve Bayes eşiğiyle (c/v=0,15) 1.000 müşteri "
        f"başına beklenen net kârı kalibresiz dengeli HGB’ye göre +{n(prof_015['gain_iso_over_raw_bayes'],2)} birim artırmıştır."
    )
    wc = len(summary_text.split())
    if not 150 <= wc <= 200:
        raise ValueError(f"Özet 150–200 kelime olmalı; geçerli uzunluk: {wc}")

    heading_map = {
        "[Makale Başlığı]": TITLE_TEXT,
        "[Ad Soyad (öğrenci no)], [Ad Soyad (öğrenci no)]": "Muhammed Ekinci (250103034)",
        "Yapay Zekâ ve Makine Öğrenmesi Bölümü, [Üniversite adı]": "Konya Teknik Üniversitesi, Bilgisayar ve Bilişim Fakültesi, Yapay Zekâ ve Makine Öğrenmesi Bölümü",
        "1. Giriş": "1. Giriş ve Yapılandırılmış Literatür İncelemesi",
        "2. Veri Seti": "2. Veri Seti ve Ön İşleme",
        "3.3 Proje 2: [Gerçek hayat problemi] için makine öğrenmesi": "3.3 Proje 2: ML modelleri, kalibrasyon, açıklanabilirlik (XAI) ve Bayesçi karar",
        "Anahtar kelimeler: [kelime 1]; [kelime 2]; [kelime 3]; [kelime 4]": (
            "Anahtar kelimeler: banka telepazarlaması; dağılım kayması; olasılık kalibrasyonu; Bayes karar teorisi; dengesiz sınıflandırma"
        ),
    }

    anchor_intro_lit = None
    anchor_fig4_cap = None

    for p in list(doc.paragraphs):
        s = p.text.strip()
        if s in heading_map:
            setp(p, heading_map[s])
        elif s.startswith("[Konu], [neden önemli olduğu]"):
            setp(p, summary_text)
        elif s.startswith("[Konu], [alan] için önemli"):
            setp(
                p,
                f"Banka telepazarlama kampanyalarında vadeli mevduat aboneliğini çağrı öncesinde öngörmek, arama maliyetlerini "
                f"düşürmek ve müşteri memnuniyetsizliğini azaltmak açısından önemli bir karar problemidir [1,2]. Veri setindeki "
                f"yaklaşık {n((1-S['target_rate_yes'])/S['target_rate_yes'],1)}:1 oranındaki sınıf dengesizliği nedeniyle yalnızca doğruluğa "
                f"(accuracy) bakmak yanıltıcı olmakta; kesinlik-duyarlılık eğrisi altındaki alan (PR-AUC) daha bilgilendirici bir "
                f"ölçüt sunmaktadır [9]. Ancak PR-AUC pozitif sınıf prevalansına duyarlı olduğundan farklı test kümeleri mutlaka kendi "
                f"başlangıç prevalanslarına göre değerlendirilmelidir. Ayrıca Mayıs 2008–Kasım 2010 Avrupa finans krizi boyunca yaşanan "
                f"sert faiz düşüşü, girdi ve hedef dağılımlarında belirgin zamansal kaymalar oluşturmaktadır [10].",
            )
        elif s.startswith("Literatürde [problem]"):
            setp(
                p,
                "Bu çalışma bir PRISMA sistematik derlemesi değil, araştırma sorusu odaklı yapılandırılmış bir literatür incelemesi "
                "sunar (Tablo 1). Moro vd. (2014, 2015) çağrı öncesi tahminde yapay sinir ağları ve yuvarlanan pencereyle ilk dönem "
                "çalışmalarını sunmuş ancak olasılık kalibrasyonu ve istatistiksel model testlerini ele almamıştır [2,3]. Lahmiri (2017) iki aşamalı "
                "sınıflandırma [4], Ghatasheh vd. (2020, 2023) maliyet-duyarlı YSA ve GA-XGBoost [5,7], Feng vd. (2022) dinamik topluluk "
                "seçimi [6] ve Tang ile Zhu (2024) RF/SVM karşılaştırması [8] ise ağırlıklı olarak rastgele bölme veya çapraz doğrulama "
                "yaklaşımlarına odaklandığından, zamansal dağılım kayması altındaki ileriye dönük genelleme başarımı ayrıca incelenmemiştir. "
                "Ayrıca sınıf ağırlıklandırmasının olasılık kalibrasyonunu bozduğu [11,12] ve Bayesçi karar eşiğiyle [13] birleştirilmediği görülmektedir.",
            )
        elif s.startswith("Bu çalışmada [veri seti adı] üzerinde iki proje"):
            setp(
                p,
                "Bu çalışmada, önceki araştırmalarda birlikte ele alınması sınırlı kalan boyutlar aynı veri kümesi üzerinde bütüncül "
                "olarak incelenmiştir: (i) Benjamini–Hochberg FDR [16], VIF çoklu doğrusal bağlantı, lojistik odds oranları, KS, "
                "Wasserstein ve epsilon-duyarlı PSI kayma analizi; (ii) beş model ailesi ve iki referans modelin Rastgele Tabakalı "
                "(Protokol A), Kronolojik İleri (Protokol B), Grup Bazlı Sağlamlık ve Makroekonomik Ablasyon deneyleri; (iii) DeLong [14], "
                "kesin McNemar [15] ve eşleştirilmiş bootstrap testleri ile sızıntısız kalibrasyon ve Bayesçi kâr analizi [13].",
            )
            anchor_intro_lit = p
        elif s.startswith("Makalenin geri kalanı"):
            setp(
                p,
                "Çalışmanın geri kalanında 2. bölümde veri seti, 3. bölümde yöntemler, 4. bölümde deneysel düzen, 5. bölümde "
                "istatistiksel/ML/ekonomik bulgular, 6. bölümde tartışma ve sınırlılıklar, 7. bölümde sonuç ve kaynakça yer almaktadır.",
            )
        elif s.startswith("Çalışmada [veri seti adı] kullanılmıştır"):
            setp(
                p,
                f"Çalışmada UCI Machine Learning Repository’de CC BY 4.0 lisansıyla yayımlanan Bank Marketing veri setinin "
                f"bank-additional-full.csv sürümü kullanılmıştır [1,2]. Veri kronolojik sıralı {n(R['data_profile']['rows'],0)} gözlem, "
                f"20 girdi değişkeni ve ikili hedef y (evet/hayır) içerir (Tablo 2). Müşteri kimliği yoktur; {S['duplicate_rows']} tam "
                f"yinelenen satır raporlanmış, otomatik silinmemiştir.",
            )
        elif s.startswith("Tablo 1. Veri setinin özellikleri"):
            setp(p, "Tablo 2. UCI Bank Marketing veri setinin özellikleri ve çalışma protokolü.")
        elif s.startswith("Şekil 1’de görüldüğü gibi"):
            setp(
                p,
                f"Şekil 1’de görüldüğü gibi hedef sınıf dengesizdir: hayır {n(S['target_counts']['no'],0)} ({pct(1-S['target_rate_yes'])}), "
                f"evet {n(S['target_counts']['yes'],0)} ({pct(S['target_rate_yes'])}; %95 Wilson GA: "
                f"{pct(S['target_rate_wilson_95'][0])}–{pct(S['target_rate_wilson_95'][1])}).",
            )
        elif s.startswith("[Sütun adı] sütununda"):
            setp(
                p,
                "Veride boş (NaN) hücre yoktur; kategorik alanlardaki 'unknown' düzeyleri ayrı sınıf olarak korunmuştur. Görüşme süresi "
                "(duration) çağrı sonrası ölçüldüğü için tüm ML modellerinden çıkarılmıştır [2]. Sayısal girdiler medyan + StandardScaler, "
                "kategorikler en sık değer + OneHotEncoder ile yalnızca eğitim/CV katları içinde Pipeline olarak dönüştürülmüştür.",
            )
        elif s.startswith("Proje 1’de [değişkenler]"):
            setp(
                p,
                "Proje 1’de 10 sayısal değişken için betimsel istatistikler, yaş histogramı/kutu grafiği ve Shapiro–Wilk testi (n=5.000) "
                "uygulanmıştır. Wilson GA, koşullu olasılıklar ve Bayes teoremi (contact=cellular) hesaplanmıştır. Tüm sayısal değişkenlerde "
                "Welch t (Cohen d) ve Mann–Whitney U (Cliff’s delta), tüm kategoriklerde ki-kare (Cramér V) uygulanmış ve çoklu testler "
                "BH-FDR ile kontrol edilmiştir [16]. Çoklu doğrusal bağlantı için VIF ve standartlaştırılmış lojistik odds oranları (%95 Wald GA) "
                "hesaplanmıştır. Gama vd. (2014) [10] çerçevesinde Dönem 1 (Mayıs 2008–Nisan 2009) ile Dönem 3 (Mayıs 2009–Kasım 2010) "
                "arasında covariate shift P(X) (KS, Wasserstein ve eps∈{1e-6,1e-4,1e-3} duyarlıklı PSI) ile prior probability shift P(Y) "
                "(iki oran z-testi) doğrudan ölçülmüş; gerçek kavram kayması P(Y|X) ise model bozulması üzerinden dolaylı irdelenmiştir.",
            )
        elif s.startswith("Proje 2’de amaç"):
            setp(
                p,
                "Proje 2’de beş ana model ailesi —Lojistik Regresyon (ağırlıklı ve ağırlıksız), gerçek DecisionTreeClassifier (CART), "
                "gerçek RandomForestClassifier, HistGradientBoostingClassifier (ağırlıklı ve ağırlıksız) ve MLPClassifier— ile iki referans "
                "model (GaussianNB, DummyClassifier) değerlendirilmiştir. Sınıf dengesizliği için standart eğitim, class_weight='balanced' "
                "ve doğrulama F1 eşiği karşılaştırılmış; yeni bağımlılık gerektiren SMOTE yerine kalibrasyon + maliyet-duyarlı eşikleme "
                "tercih edilmiştir. Sızıntısız Platt/İzotonik kalibrasyon doğrulama skorlarıyla öğrenilmiş [11,12], Brier ve 10-dilimli ECE "
                "ölçülmüştür. Açıklanabilirlik (XAI) yalnızca doğrulama kümesinde (X_val) permütasyon önemi, PDP ve CART ağaç kurallarıyla "
                "yürütülmüştür. Bayes optimal eşiği (τ*=c/v) ile 1.000 müşteri başına beklenen net kâr hesaplanmıştır [13].",
            )
        elif s.startswith("Proje 1’de tüm hipotez"):
            setp(
                p,
                "Proje 1’de α=0,05 sabitlenmiş, çoklu testlerde BH q-değerleri raporlanmış ve büyük örneklem nedeniyle istatistiksel "
                "anlamlılık pratik etki büyüklüklerinden (Cohen d, Cliff’s delta, Cramér V, VIF, PSI) ayrı yorumlanmıştır.",
            )
        elif s.startswith("Proje 2’de veri"):
            setp(
                p,
                f"Protokol A’da tabakalı %70/%15/%15 ({MS['split_sizes']['train']}/{MS['split_sizes']['validation']}/{MS['split_sizes']['test']}; "
                f"tohum=42), 5-katlı CV ve 5×5 tekrarlı CV (sabitlenmiş hiperparametrelerle betimsel değişkenlik özeti) uygulanmıştır. "
                f"Protokol B’de kronolojik sıra korunarak ilk %70 ({MS['temporal_split_sizes']['train']}), orta %15 "
                f"({MS['temporal_split_sizes']['validation']}) ve son %15 ({MS['temporal_split_sizes']['test']}) alınmış, 5-katlı TimeSeriesSplit "
                f"kullanılmıştır. Sabit satır kesimleri Nisan 2009’u ({mb_ov['apr_2009_in_train']} eğitim / {mb_ov['apr_2009_in_val']} doğrulama) "
                f"ve Mayıs 2009’u ({mb_ov['may_2009_in_val']} doğrulama / {mb_ov['may_2009_in_test']} test) böldüğünden, ek olarak 26 ardışık ay "
                f"bloğunu bölmeden ayıran ayrı bir sağlamlık deneyi (Haziran 2009–Kasım 2010 test, n={mb_split['sizes']['test']}) yapılmıştır. "
                f"Ayrıca 4 temsilci modelde (LR dengeli, Rastgele Orman, HGB dengeli ve MLP) özdeş 19-özellik profil karması (hash) kullanan "
                f"GroupShuffleSplit (n_test={MS['group_split_sizes']['test']}; 0 örtüşme) ve 5 makro göstergenin çıkarıldığı ceteris-paribus ablasyon deneyi yürütülmüştür.",
            )
        elif s.startswith("Sınıflandırma için [ölçütler]"):
            setp(
                p,
                "Ölçüt olarak doğruluk, kesinlik, duyarlılık, F1, ROC-AUC, PR-AUC, Brier ve ECE kullanılmıştır. İkili model farkları "
                "DeLong testi [14], kesin McNemar testi [15] ve 1.000 tekrarlı eşleştirilmiş bootstrap (%95 GA) + BH-FDR ile sınanmıştır. "
                "Deneyler Python 3.13, scikit-learn 1.9, SciPy 1.18, pandas 3.0 ve matplotlib 3.11 ile yürütülmüştür (Tablo 3).",
            )
        elif s.startswith("Tablo 2. Modellerin ayarları"):
            setp(p, "Tablo 3. Değerlendirilen modellerin seçilen hiperparametre ayarları.")
        elif s.startswith("Tablo 3’e göre"):
            setp(
                p,
                f"Tablo 4 sayısal değişkenleri özetler. Yaş ortalaması {n(float(desc_map['age']['mean']))}±{n(float(desc_map['age']['std']))} yıl "
                f"(medyan {n(float(desc_map['age']['50%']),0)}; Shapiro–Wilk W={n(S['age_distribution']['shapiro_w'],3)}, p<0,001; "
                f"{S['age_distribution']['iqr_outlier_count']} IQR aykırı gözlem; Şekil 2). P(evet)={pct(S['probabilities']['P_yes'])}, "
                f"P(evet|hücresel)={pct(S['probabilities']['P_yes_given_cellular'])}, P(evet∩hücresel)={pct(S['probabilities']['P_yes_and_cellular'])} "
                f"ve Bayes ile P(hücresel|evet)={pct(S['probabilities']['P_cellular_given_yes_bayes'])} bulunmuştur.",
            )
        elif s.startswith("Tablo 3. Değişkenlerin tanımlayıcı"):
            setp(p, "Tablo 4. Sayısal değişkenlerin tanımlayıcı istatistikleri (n = 41.188).")
        elif s.startswith("Şekil 2."):
            setp(p, "Şekil 2. Müşteri yaşı histogramı ve abonelik yanıtına göre kutu grafiği.")
        elif s.startswith("Tablo 4’e göre"):
            setp(
                p,
                f"Tablo 5 temel istatistiksel testleri ve kayma ölçütlerini özetler. Yaş farkı istatistiksel olarak anlamlı "
                f"(t={n(S['welch_age_by_target']['t'],3)}, p={sci(S['welch_age_by_target']['p'])}, %95 GA "
                f"[{n(S['welch_age_by_target']['ci95'][0])}; {n(S['welch_age_by_target']['ci95'][1])}] yıl) ancak pratik etki çok küçüktür "
                f"(d={n(S['welch_age_by_target']['cohen_d'],3)}). Büyük etkiler nr.employed (d={n(num_fdr['nr.employed']['cohen_d'],3)}, "
                f"Cliff’s delta={n(num_fdr['nr.employed']['cliffs_delta'],3)}) ve euribor3m (d={n(num_fdr['euribor3m']['cohen_d'],3)}, "
                f"delta={n(num_fdr['euribor3m']['cliffs_delta'],3)}) değişkenlerindedir (tüm q_FDR<0,001). Kategoriklerde poutcome "
                f"(V={n(cat_fdr['poutcome']['cramers_v'],3)}, başarıda {pct(cat_fdr['poutcome']['top_rate'])}), month (V={n(cat_fdr['month']['cramers_v'],3)}) "
                f"ve job (V={n(cat_fdr['job']['cramers_v'],3)}) öne çıkarken (tümünde en küçük beklenen hücre ≥37,2) education "
                f"(min beklenen={n(cat_fdr['education']['min_expected'])}) ve default ({n(cat_fdr['default']['min_expected'])}) değişkenlerinde "
                f"5’ten küçük beklenen hücreler bulunduğundan dikkatle yorumlanmalıdır; loan (q_FDR={n(cat_fdr['loan']['q_fdr'],3)}) ve housing "
                f"(q_FDR={n(cat_fdr['housing']['q_fdr'],3)}) anlamlı değildir. Çoklu doğrusal bağlantı (VIF) euribor3m ({n(vif_map['euribor3m']['vif'],1)}), "
                f"emp.var.rate ({n(vif_map['emp.var.rate']['vif'],1)}) ve nr.employed ({n(vif_map['nr.employed']['vif'],1)}) için çok yüksektir; "
                f"bu nedenle tam veri kümesinde (n=41.188) kurulan açıklayıcı lojistik modelde (sayısal değişkenler +1 SS standartlaştırılmış, "
                f"göstergeler 0/1) standart hatalar şişmekte, contact_cellular (OR={n(or_map['contact_cellular']['odds_ratio'])}, "
                f"%95 GA [{n(or_map['contact_cellular']['or_ci95_low'])}; {n(or_map['contact_cellular']['or_ci95_high'])}]) ve "
                f"poutcome_success (OR={n(or_map['poutcome_success']['odds_ratio'])}) anlamlı kalırken euribor3m (p={n(or_map['euribor3m']['p_wald'],3)}) "
                f"kararsızlaşmaktadır. Kronolojik kaymada (Şekil 3b) euribor3m KS={n(eur_drift['ks_stat'],3)} (PSI: eps=1e-6 için {n(eur_drift['psi_eps_1e6'],2)}, "
                f"1e-4 için {n(eur_drift['psi_eps_1e4'],2)}, 1e-3 için {n(eur_drift['psi_eps_1e3'],2)}; {eur_drift['n_empty_bins']}/{eur_drift['n_bins']} "
                f"boş dilim) ve prior shift {n(ps['ratio_late_to_early'],2)}× ({pct(ps['early_rate'])}→{pct(ps['late_rate'])}, z={n(ps['z_stat'],2)}) bulunmuştur.",
            )
        elif s.startswith("Tablo 4. Hipotez testleri"):
            setp(p, "Tablo 5. Hipotez testleri (BH-FDR), VIF, lojistik odds oranları ve kronolojik dağılım kayması.")
        elif s.startswith("[Değişken 1] ile [Değişken 2] arasındaki korelasyon"):
            setp(
                p,
                f"Yaş–görüşme süresi Pearson korelasyonu r={n(S['correlation_age_duration']['r'],4)} (p={n(S['correlation_age_duration']['p'],3)}) "
                f"ve OLS R²={n(S['regression_duration_on_age']['r_squared'],6)} olup betimsel olarak doğrusal ilişki gözlenmemiştir (Şekil 3a).",
            )
        elif s.startswith("Şekil 3."):
            setp(p, "Şekil 3. (a) Yaş–süre betimsel regresyonu ve (b) 2008–2010 Euribor düşüşü ile abonelik oranı kayması.")
        elif s.startswith("Tablo 5’e göre"):
            base_rand_pr = by_rand["baseline"]["pr_auc_average_precision"]
            base_temp_pr = by_temp["baseline"]["pr_auc_average_precision"]
            base_mb_pr = mb_metrics["baseline"]["pr_auc_average_precision"]
            lr_unw_mb = mb_metrics["logistic_regression_unweighted"]
            rf_mb = mb_metrics["random_forest"]
            hgb_mb = mb_metrics["hist_gradient_boosting"]
            setp(
                p,
                f"Tablo 6a ve Tablo 6b Protokol A sonuçlarını (n={M['test_size']}; pozitif prevalans {pct(base_rand_pr)}), Tablo 7 ise Protokol B "
                f"(n={M['temporal_test_size']}; prevalans {pct(base_temp_pr)}), Grup Bazlı Sağlamlık ve Ablasyon sonuçlarını sunar. "
                f"PR-AUC pozitif sınıf prevalansına duyarlı olduğundan Protokol A ve B’nin ham PR-AUC değerleri doğrudan kıyaslanmamış, "
                f"her protokol kendi başlangıç prevalansına göre artışı (lift) ve ROC-AUC ile birlikte yorumlanmıştır. Protokol A’da "
                f"{SEL_NAME} PR-AUC={n(BEST['pr_auc_average_precision'],3)} (baseline üzeri +{n(BEST['pr_auc_average_precision']-base_rand_pr,3)}, "
                f"ROC-AUC={n(BEST['roc_auc'],3)}, F1={n(BEST['f1_yes'],3)}), dengeli HGB ise PR-AUC={n(by_rand['hist_gradient_boosting']['pr_auc_average_precision'],3)} "
                f"(ROC-AUC={n(by_rand['hist_gradient_boosting']['roc_auc'],3)}) elde etmiştir. DeLong ve BH-FDR testleri (Tablo 8) HGB ile Rastgele "
                f"Orman farkının anlamlı olmadığını (p={n(dl_hgb_rf['delong_p'],3)}, q_FDR={n(dl_hgb_rf['delong_q_fdr'],3)}), her ikisinin de "
                f"Lojistik Regresyonu geçtiğini (q_FDR={n(dl_hgb_lr['delong_q_fdr'],5)} ve {n(dl_rf_lr['delong_q_fdr'],4)}) göstermiştir. CART "
                f"Karar Ağacı (derinlik={tree_sum['decision_tree_depth']}, {tree_sum['decision_tree_n_leaves']} yaprak; kök nr.employed≤−1,10) "
                f"PR-AUC={n(by_rand['decision_tree']['pr_auc_average_precision'],3)} almıştır. Protokol A’da {overlap['random_split_overlap_rows']} test "
                f"satırı eğitim+doğrulama ile özdeş profile sahipken GroupShuffleSplit (n_test={MS['group_split_sizes']['test']}, 0 örtüşme) altında "
                f"Rastgele Orman PR-AUC={n(by_grp['random_forest']['pr_auc_average_precision'],3)}’ya düşmüştür. Protokol B’de tüm modellerin "
                f"ROC-AUC’si 11–24 puan düşmüş; {TEMP_SEL_NAME} ROC-AUC={n(TEMP_BEST['roc_auc'],3)} (baseline {pct(base_temp_pr)} üzeri "
                f"PR-AUC={n(TEMP_BEST['pr_auc_average_precision'],3)}, +{n(TEMP_BEST['pr_auc_average_precision']-base_temp_pr,3)} artış) ile en dayanıklı "
                f"model olurken Rastgele Orman eğitim-doğrulama ROC-AUC açığı {n(by_overfit_b['random_forest']['roc_auc_gap'],3)} ile aşırı uyum göstermiştir. "
                f"Makro ablasyonu Protokol B’de HGB’nin ROC-AUC’sini {n(by_abl['hist_gradient_boosting']['temporal_all_roc_auc'],3)}’dan "
                f"{n(by_abl['hist_gradient_boosting']['temporal_nomacro_roc_auc'],3)}’e yükseltmiştir (Şekil 6a). Ay bloklarının bölünmediği ayrı "
                f"sağlamlık deneyinde (Haziran 2009–Kasım 2010, n={mb_split['sizes']['test']}, baseline PR-AUC={n(base_mb_pr,3)}) de sıralama korunmuş: "
                f"ağırlıksız LR ROC-AUC={n(lr_unw_mb['roc_auc'],3)} (PR-AUC={n(lr_unw_mb['pr_auc_average_precision'],3)}), dengeli HGB "
                f"ROC-AUC={n(hgb_mb['roc_auc'],3)} ve Rastgele Orman ROC-AUC={n(rf_mb['roc_auc'],3)} (PR-AUC={n(rf_mb['pr_auc_average_precision'],3)}) elde etmiştir.",
            )
        elif s.startswith("Tablo 5. [Proje 2]"):
            setp(p, "Tablo 6a. Protokol A (n=6.179) sınıflandırma performansı: doğruluk, kesinlik, duyarlılık ve F1.")
        elif s.startswith("Şekil 4’te [Model]"):
            setp(
                p,
                f"Şekil 4 tüm modellerin test başarısını ve {SEL_NAME} karışıklık matrisini (TP={BEST['tp']}, FN={BEST['fn']}, FP={BEST['fp']}, "
                f"TN={BEST['tn']}) gösterir. Sınıf ağırlıklandırması ayrım gücünü artırmazken (HGB dengeli vs. ağırlıksız DeLong p={n(dl_hgb_unw['delong_p'],3)}) "
                f"kalibrasyonu bozmuştur (HGB dengeli ham ECE={n(hgb_cal['raw_ece'],3)}, Brier={n(hgb_cal['raw_brier'],3)} vs. ağırlıksız ham "
                f"ECE={n(unw_cal['raw_ece'],3)}, Brier={n(unw_cal['raw_brier'],3)}). Sızıntısız İzotonik kalibrasyon dengeli HGB’nin ECE’sini "
                f"{n(hgb_cal['isotonic_ece'],3)}’e ve Brier skorunu {n(hgb_cal['isotonic_brier'],3)}’e düşürmüştür (Şekil 5a). Bayes optimal "
                f"eşiğinde (Tablo 9, Şekil 5b; birim değer v=1, sabit c/v, organik abonelik=0, rahatsızlık maliyeti c içinde varsayımları) "
                f"c/v=0,15 oranında kalibresiz dengeli HGB {n(prof_015['raw_bayes_profit_per_1000'],2)} zarar ederken İzotonik kalibrasyon "
                f"+{n(prof_015['isotonic_bayes_profit_per_1000'],2)} kâr (+{n(prof_015['gain_iso_over_raw_bayes'],2)} fark) sağlamış; zaten "
                f"kalibre ağırlıksız HGB ham halde +{n(prof_015['unweighted_raw_bayes_profit_per_1000'],2)} kâr üretmiştir (c/v=0,05’te İzotonik "
                f"F1 eşiğine göre +{n(prof_005['gain_iso_over_f1'],2)} ek kâr sağlamıştır). Doğrulama kümesi XAI analizinde (Şekil 6b–7) "
                f"rastgele bölmede nr.employed (0,225) baskınken kronolojik bölmede pdays (0,044) ve month (0,037) öne çıkmıştır.",
            )
        elif s.startswith("Şekil 4. [Model]"):
            setp(p, f"Şekil 4. (a) Protokol A model karşılaştırması ve (b) {SEL_NAME} test karışıklık matrisi.")
            anchor_fig4_cap = p
        elif s.startswith("Beklentimizin [doğrultusunda"):
            setp(
                p,
                "Bulgular üç temel yöntemsel sonuca işaret etmektedir. İlk olarak, VIF>30 çoklu doğrusal bağlantı ve 2008–2010 "
                "covariate/prior shift birleştiğinde ağaç ve gradyan artırma modelleri tarihsel makro eşiklere (nr.employed) bağımlı hale "
                "gelmekte, yeni dönemde Lojistik Regresyon ve makro-ablate modeller daha dayanıklı genelleme sunmaktadır. İkinci olarak, "
                "GroupShuffleSplit (n_test=6.189; %0 profil örtüşmesi) altındaki PR-AUC düşüşü, rastgele bölmedeki 508 özdeş profil "
                "örtüşmesinin performansı iyimser yönde şişirebileceğine işaret etmektedir; ancak iki bölme arasında küme bileşimi ve "
                "sınıf dağılımı da değiştiğinden bu fark tek başına nedensellik kanıtı olarak yorumlanmamalıdır. Üçüncü olarak, dengesiz "
                "sınıflarda class_weight='balanced' kalibrasyon sonrası kullanılmazsa Bayes kâr politikalarını zarara sokmakta; buna karşılık "
                "ağırlıksız modeller doğal olarak iyi kalibre kalmaktadır. MLP 13–17 iterasyonda yakınsamış, CART karar ağacı ise derinlik=8 ile yorumlanabilir kurallar üretmiştir.",
            )
        elif s.startswith("Bu çalışmanın başlıca sınırlılıkları"):
            setp(
                p,
                "Başlıca sınırlılıklar: (i) veri Mayıs 2008–Kasım 2010 dönemine ve tek bir Portekiz bankasına aittir; (ii) müşteri kimliği "
                "olmadığından tekrarlı çağrılar ve 12 kopya satır kesin ayrıştırılamamıştır; (iii) Protokol B’nin sabit satır kesimleri "
                "Nisan 2009 ve Mayıs 2009 aylarını komşu kümelere bölmüştür (ancak ay bloklarını bölmeden yapılan ayrı deney temel bulguyu "
                "doğrulamıştır); (iv) kronolojik testteki 6,90× öncül kayması altında statik doğrulama kalibratörleri ECE’yi tam sıfırlayamamıştır; "
                "(v) gerçek kavram kayması P(Y|X) doğrudan etkileşim testiyle değil model bozulmasıyla dolaylı gözlenmiştir.",
            )
        elif s.startswith("Bu çalışmada [veri seti] üzerinde"):
            setp(
                p,
                "Bu çalışmada UCI Bank Marketing verisi üzerinde istatistiksel kayma analizi, beş ML model ailesi, çift bölme + grup/ay-bloğu "
                "sağlamlığı, sızıntısız kalibrasyon, doğrulama kümesi XAI ve Bayesçi kâr analizi bütünleştirilmiştir. Sonuçlar, dağılım "
                "kayması denetimi, prevalans-bilinçli ölçüm, olasılık kalibrasyonu ve maliyet-duyarlı eşiklemenin bu veri kümesinde "
                "tek başına algoritma seçiminden daha etkili olduğunu göstermektedir.",
            )
        elif s.startswith("[1] A. Soyadı") or s.startswith("[2] Kurum veya Yazar") or s.startswith("[3] [Kullandığınız"):
            p._element.getparent().remove(p._element)

    # ---- Tablo 1: Literature Comparison ("Bu çalışma") ----
    cap_lit = doc.add_paragraph("Tablo 1. Banka telepazarlama literatüründen seçilmiş çalışmaların yöntemsel karşılaştırması (SJR çeyreklikleri bilgilendirme amaçlıdır).")
    anchor_intro_lit._p.addnext(cap_lit._p)
    lit_rows = [
        ["Moro vd. (2014) [2]", "Decision Support Systems (Q1)", "LR, DT, NN, SVM", "Kısmi (kayan)", "Hayır", "Hayır"],
        ["Ghatasheh vd. (2020) [5]", "Applied Sciences (Q2, SJR)", "Maliyet-duyarlı YSA", "Hayır (rastgele)", "Hayır", "Maliyet matrisi"],
        ["Feng vd. (2022) [6]", "Journal of Business Research (Q1)", "Dinamik topluluk (DES)", "Hayır (rastgele)", "Hayır", "Kısmi"],
        ["Ghatasheh vd. (2023) [7]", "IEEE Access (Q1, SJR)", "GA + XGBoost", "Hayır (rastgele)", "Hayır", "Hayır"],
        ["Tang & Zhu (2024) [8]", "PLOS ONE (Q1, SJR)", "RF ve SVM", "Hayır (rastgele)", "Hayır", "Hayır"],
        ["Bu çalışma (2026)", "Bu çalışma", "NB, LR, CART, RF, HGB, MLP", "A, B, Grup ve Ay-bloğu", "Platt ve İzotonik", "Bayes (τ*=c/v)"],
    ]
    tbl1 = add_compact_table(
        doc,
        ["Çalışma", "Yayın / Kapsam", "Modeller", "Bölme / Kayma", "Kalibrasyon", "Ekonomik Karar"],
        lit_rows,
        tables[0].style,
        cap_lit._p,
    )
    style_data_table(tbl1, [2.7, 3.2, 2.7, 2.9, 2.2, 2.3], numeric_from=None)

    # ---- Skeleton Tables ----
    ds = [
        ("Veri seti / Dönem", "UCI Bank Marketing (bank-additional-full.csv); Mayıs 2008–Kasım 2010 [1,2]"),
        ("Boyut / Kalite", f"{n(R['data_profile']['rows'],0)} satır; 20 girdi + y; 0 eksik; {S['duplicate_rows']} tam kopya satır"),
        ("Sayısal (10) / Kat. (10)", "age, duration (çıkarıldı), campaign, pdays, previous, 5 makro + 10 kategorik"),
        ("Hedef / Sızıntı", f"y (Evet: {n(S['target_counts']['yes'],0)} [{pct(S['target_rate_yes'])}]); duration çağrı sonrası çıkarıldı"),
        ("Değerlendirme tasarımı", "Protokol A (Rastgele), Protokol B (Kronolojik), Ay-bloğu sağlamlık, Grup (0 örtüşme), Ablasyon"),
    ]
    while len(tables[0].rows) > len(ds) + 1:
        tables[0]._tbl.remove(tables[0].rows[-1]._tr)
    for i, (a, b) in enumerate(ds, 1):
        setcell(tables[0], i, 0, a)
        setcell(tables[0], i, 1, b)

    insert_image(tables[1], ROOT / "reports/figures/sekil_3_hedef_dagilimi.png", 4.1)

    t2 = tables[2]
    bp = MS["best_params"]
    m_rows = [
        ("Baseline / Naive Bayes", f"Dummy(prior); GaussianNB(var_smooth={bp['naive_bayes']['model__var_smoothing']})", "Referans / 5-kat CV"),
        ("Lojistik reg. (ağırlıksız / dengeli)", f"C={bp['logistic_regression_unweighted']['model__C']} / C={bp['logistic_regression']['model__C']}; StandardScaler", "5-kat CV (PR-AUC)"),
        ("Karar ağacı (CART)", f"depth={bp['decision_tree']['model__max_depth']}; leaf={bp['decision_tree']['model__min_samples_leaf']}; weight={bp['decision_tree']['model__class_weight']}", "5-kat CV (PR-AUC)"),
        ("Rastgele orman", f"250 ağaç; feat={bp['random_forest']['model__max_features']}; leaf={bp['random_forest']['model__min_samples_leaf']}; w={bp['random_forest']['model__class_weight']}", "5-kat CV (PR-AUC)"),
        ("HistGradientBoosting (ağ./deng.)", f"iter={bp['hist_gradient_boosting']['model__max_iter']}; lr={bp['hist_gradient_boosting']['model__learning_rate']}; leaves={bp['hist_gradient_boosting']['model__max_leaf_nodes']}", "5-kat CV (PR-AUC)"),
        ("MLP (Sinir Ağı)", f"hidden={tuple(bp['mlp']['model__hidden_layer_sizes'])}; alpha={bp['mlp']['model__alpha']}; early_stop", "5-kat CV (PR-AUC)"),
    ]
    while len(t2.rows) < len(m_rows) + 1:
        t2.add_row()
    for i, row in enumerate(m_rows, 1):
        for j, v in enumerate(row):
            setcell(t2, i, j, v)

    numeric_fields = ["age", "duration", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
    while len(tables[3].rows) < len(numeric_fields) + 1:
        tables[3].add_row()
    for i, var in enumerate(numeric_fields, 1):
        row = desc_map[var]
        setcell(tables[3], i, 0, var)
        setcell(tables[3], i, 1, n(float(row["mean"])))
        setcell(tables[3], i, 2, n(float(row["50%"])))
        setcell(tables[3], i, 3, n(float(row["std"])))
        setcell(tables[3], i, 4, n(float(row["min"])))
        setcell(tables[3], i, 5, n(float(row["max"])))

    insert_image_pair(tables[4], ROOT / "reports/figures/sekil_1_yas_histogrami.png", ROOT / "reports/figures/sekil_2_yas_kutu_grafigi.png", 2.9, 2.8)

    t5 = tables[5]
    setcell(t5, 0, 4, "Etki büyüklüğü / %95 GA")
    hyp_rows = [
        ("Welch t (age × y)", "H0: μ_evet = μ_hayır", "t=" + n(S["welch_age_by_target"]["t"], 3), sci(S["welch_age_by_target"]["p"]),
         f"0,59–1,41 yıl; d={n(S['welch_age_by_target']['cohen_d'],3)}", "H0 red; etki küçük"),
        ("Ki-kare (poutcome × y)", "H0: bağımsız", f"χ²(2)={n(cat_fdr['poutcome']['chi2'],1)}", "<0,001",
         f"V={n(cat_fdr['poutcome']['cramers_v'],3)} (q_FDR<0,001)", "En güçlü kategorik"),
        ("VIF & OR (makro/kanal)", "Çoklu bağlantı / OR", f"VIF_eur={n(vif_map['euribor3m']['vif'],1)}",
         f"p_cell<0,001\np_eur={n(or_map['euribor3m']['p_wald'],3)}",
         f"OR_cell={n(or_map['contact_cellular']['odds_ratio'])} [{n(or_map['contact_cellular']['or_ci95_low'])};{n(or_map['contact_cellular']['or_ci95_high'])}]", "Makroda yüksek VIF"),
        ("KS / PSI (euribor3m)", "Dönem 1 vs. Dönem 3", f"KS={n(eur_drift['ks_stat'],3)}", "<0,001",
         f"PSI={n(eur_drift['psi_eps_1e6'],2)} (1e-3: {n(eur_drift['psi_eps_1e3'],2)})", "Güçlü covariate shift"),
        ("Oran z (P(y) kayması)", "Dönem 1 vs. Dönem 3", f"z={n(ps['z_stat'],2)}", "<0,001",
         f"{n(ps['ratio_late_to_early'],2)}× ({pct(ps['early_rate'])}→{pct(ps['late_rate'])})", "Güçlü prior shift"),
    ]
    while len(t5.rows) < len(hyp_rows) + 1:
        t5.add_row()
    for i, row in enumerate(hyp_rows, 1):
        for j, v in enumerate(row):
            setcell(t5, i, j, v)

    insert_image_pair(tables[6], ROOT / "reports/figures/sekil_4_yas_sure_regresyonu.png", ROOT / "reports/figures/sekil_8_zamansal_rejim_kaymasi.png", 2.75, 3.05)

    # Tablo 6a & Tablo 6b: Split Protocol A into two clean, wide 5-column tables (no split metrics, >=9pt)
    t7 = tables[7]
    while len(t7.columns) < 5:
        t7.add_column(Inches(1.0))
    headers6a = ["Model (Protokol A)", "Doğruluk", "Kesinlik (Evet)", "Duyarlılık (Evet)", "F1 (Evet)"]
    for j, h in enumerate(headers6a):
        setcell(t7, 0, j, h)
    while len(t7.rows) < len(M["test_metrics"]) + 1:
        t7.add_row()
    for i, row in enumerate(M["test_metrics"], 1):
        setcell(t7, i, 0, row["model"])
        setcell(t7, i, 1, pct(row["accuracy"]))
        setcell(t7, i, 2, pct(row["precision_yes"]))
        setcell(t7, i, 3, pct(row["recall_yes"]))
        setcell(t7, i, 4, n(row["f1_yes"], 3))
    style_data_table(t7, [6.2, 2.2, 2.5, 2.8, 2.3], numeric_from=1)

    cap6b = doc.add_paragraph("Tablo 6b. Protokol A (n=6.179) sıralama, kalibrasyon (ECE*: train_only) ve betimsel 5×5 CV sonuçları.")
    t7._tbl.addnext(cap6b._p)
    cv_map = MS["repeated_cv_train_mean_sd"]
    t6b_rows = []
    for row in M["test_metrics"]:
        k = row["model_key"]
        cv_str = "—" if k not in cv_map else f"{n(cv_map[k]['average_precision_mean'],3)}±{n(cv_map[k]['average_precision_sd'],3)}"
        ece_val = row["ece"] if k == "baseline" else by_cal_rand[k]["raw_ece"]
        t6b_rows.append([
            row["model"],
            n(row["roc_auc"], 3),
            n(row["pr_auc_average_precision"], 3),
            n(ece_val, 3),
            cv_str,
        ])
    tbl6b = add_compact_table(
        doc,
        ["Model (Protokol A)", "ROC-AUC", "PR-AUC", "ECE*", "5×5 CV PR-AUC"],
        t6b_rows,
        t7.style,
        cap6b._p,
    )
    style_data_table(tbl6b, [6.0, 2.2, 2.2, 1.9, 3.7], numeric_from=1)

    # Tablo 7, Tablo 8, Tablo 9
    cap7 = doc.add_paragraph(
        "Tablo 7. Protokol B (Kronolojik, n=6.178), Makroekonomik Ablasyon ve Grup Sağlamlık (n=6.189; 0 örtüşme) "
        "[Ablasyon ve Grup 4 temsilci modelde: LR (dengeli), Rastgele Orman, HGB (dengeli), MLP; '—' kapsam dışı]."
    )
    tbl6b._tbl.addnext(cap7._p)
    t7_rows = []
    for k in ["logistic_regression_unweighted", "logistic_regression", "decision_tree", "random_forest", "hist_gradient_boosting", "mlp"]:
        tr = by_temp[k]
        gr_pr = n(by_grp[k]["pr_auc_average_precision"], 3) if k in by_grp else "—"
        ab_roc = n(by_abl[k]["temporal_nomacro_roc_auc"], 3) if k in by_abl else "—"
        ab_pr = n(by_abl[k]["temporal_nomacro_pr_auc"], 3) if k in by_abl else "—"
        t7_rows.append([tr["model"], n(tr["roc_auc"], 3), n(tr["pr_auc_average_precision"], 3), n(tr["f1_yes"], 3), ab_roc, ab_pr, gr_pr])
    tbl7 = add_compact_table(
        doc,
        ["Model", "Kron. ROC", "Kron. PR", "Kron. F1", "Makrosuz ROC", "Makrosuz PR", "Grup PR-AUC"],
        t7_rows,
        t7.style,
        cap7._p,
    )
    style_data_table(tbl7, [4.0, 1.85, 1.8, 1.75, 2.2, 2.1, 2.3], numeric_from=1)

    cap8 = doc.add_paragraph("Tablo 8. Protokol A ikili model karşılaştırmaları: DeLong, kesin McNemar, Bootstrap (%95 GA) ve BH-FDR.")
    tbl7._tbl.addnext(cap8._p)
    t8_rows = [
        [
            r["comparison"].replace("Histogram gradyan artırma", "HGB").replace("Lojistik regresyon", "LR").replace("Çok katmanlı algılayıcı (MLP)", "MLP"),
            f"{n(r['delong_diff_auc'],4)} ({n(r['delong_z'],2)})",
            sci(r["delong_q_fdr"], 2) if r["delong_q_fdr"] < 0.001 else n(r["delong_q_fdr"], 4),
            sci(r["mcnemar_q_fdr"], 2) if r["mcnemar_q_fdr"] < 0.001 else n(r["mcnemar_q_fdr"], 4),
            f"{n(r['boot_pr_auc_diff'],3)} [{n(r['boot_pr_auc_ci_low'],3)};{n(r['boot_pr_auc_ci_high'],3)}]",
        ]
        for r in M["statistical_model_tests"]
    ]
    tbl8 = add_compact_table(
        doc,
        ["Karşılaştırma", "ΔAUC (z)", "DeLong q_FDR", "McNemar q_FDR", "ΔPR-AUC [%95 GA]"],
        t8_rows,
        t7.style,
        cap8._p,
    )
    style_data_table(tbl8, [5.4, 2.4, 2.3, 2.3, 3.6], numeric_from=1)

    # Tablo 9: 2-decimal precision so arithmetic (e.g. 47,36 - (-35,06) = +82,42) is exact!
    cap9 = doc.add_paragraph("Tablo 9. HGB Bayesçi beklenen net kâr (birim / 1.000 müşteri; v=1, organik abonelik=0 varsayımıyla).")
    tbl8._tbl.addnext(cap9._p)
    t9_rows = [
        [
            n(r["cost_ratio_c_over_v"], 2),
            n(r["call_all_profit_per_1000"], 2),
            n(r["f1_threshold_profit_per_1000"], 2),
            n(r["raw_bayes_profit_per_1000"], 2),
            n(r["unweighted_raw_bayes_profit_per_1000"], 2),
            n(r["platt_bayes_profit_per_1000"], 2),
            n(r["isotonic_bayes_profit_per_1000"], 2),
        ]
        for r in M["bayes_profit_analysis"]
    ]
    tbl9 = add_compact_table(
        doc,
        ["c/v", "Herkesi Ara", "Dengeli F1", "Dengeli Ham", "Ağırlıksız Ham", "Platt Bayes", "İzotonik Bayes"],
        t9_rows,
        t7.style,
        cap9._p,
    )
    style_data_table(tbl9, [1.4, 2.3, 2.3, 2.4, 2.6, 2.4, 2.6], numeric_from=1)

    # Şekil 4..7 strictly ascending AFTER anchor_fig4_cap
    insert_image_pair(tables[8], ROOT / "reports/figures/sekil_5_model_karsilastirma.png", ROOT / "reports/figures/sekil_6_karisiklik_matrisi.png", 3.35, 2.4)

    cap_f5 = doc.add_paragraph("Şekil 5. (a) Sızıntısız olasılık kalibrasyonu ve (b) Bayesçi beklenen net kâr eğrileri (HGB dengeli vs. ağırlıksız).")
    img_f5 = doc.add_paragraph()
    img_f5.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img_f5.add_run().add_picture(str(ROOT / "reports/figures/sekil_9_kalibrasyon_guvenilirlik.png"), width=Inches(2.8))
    img_f5.add_run("  ")
    img_f5.add_run().add_picture(str(ROOT / "reports/figures/sekil_10_bayes_kar_egrisi.png"), width=Inches(3.0))

    cap_f6 = doc.add_paragraph("Şekil 6. (a) Rastgele vs. kronolojik makro ablasyonu ve (b) doğrulama kümesi permütasyon önem kayması.")
    img_f6 = doc.add_paragraph()
    img_f6.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img_f6.add_run().add_picture(str(ROOT / "reports/figures/sekil_11_rastgele_vs_zamansal_ablasyon.png"), width=Inches(2.9))
    img_f6.add_run("  ")
    img_f6.add_run().add_picture(str(ROOT / "reports/figures/sekil_7_ozellik_onemi.png"), width=Inches(2.9))

    cap_f7 = doc.add_paragraph("Şekil 7. (a) Doğrulama kümesi kısmi bağımlılık grafikleri (PDP) ve (b) yorumlanabilir CART karar ağacı (ilk 2 düzey).")
    img_f7 = doc.add_paragraph()
    img_f7.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img_f7.add_run().add_picture(str(ROOT / "reports/figures/sekil_12_pdp.png"), width=Inches(2.85))
    img_f7.add_run("  ")
    img_f7.add_run().add_picture(str(ROOT / "reports/figures/sekil_13_karar_agaci.png"), width=Inches(3.0))

    anchor_fig4_cap._p.addnext(img_f5._p)
    img_f5._p.addnext(cap_f5._p)
    cap_f5._p.addnext(img_f6._p)
    img_f6._p.addnext(cap_f6._p)
    cap_f6._p.addnext(img_f7._p)
    img_f7._p.addnext(cap_f7._p)

    setcell(tables[9], 1, 0, "Muhammed Ekinci")
    setcell(tables[9], 1, 1, "250103034")
    setcell(tables[9], 1, 2, "Literatür incelemesi, istatistiksel kayma/VIF/OR analizi, çift protokollü ML, kalibrasyon, XAI ve Bayes kâr analizi")
    setcell(tables[9], 1, 3, "100")
    for j in range(4):
        setcell(tables[9], 2, j, "—")

    setcell(tables[10], 1, 0, "Antigravity (Google DeepMind)")
    setcell(tables[10], 1, 1, "Literatür sentezi, Python deney/istatistik/kalibrasyon/XAI kodlama, görselleştirme ve akademik denetim.")
    setcell(tables[10], 1, 2, "Tüm deneyler yerel veride çalıştırılmış; istatistik, model metrikleri, kalibrasyon, kâr ve Word düzeni birim testlerle doğrulanmıştır.")

    refs = [
        "[1] Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0).",
        "[2] Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems, 62, 22–31. https://doi.org/10.1016/j.dss.2014.03.001.",
        "[3] Moro, S., Cortez, P., & Rita, P. (2015). Using customer lifetime value and neural networks to improve the prediction of bank deposit subscription in telemarketing campaigns. Neural Computing and Applications, 26(1), 131–139. https://doi.org/10.1007/s00521-014-1703-0.",
        "[4] Lahmiri, S. (2017). A two-step system for direct bank telemarketing outcome classification. Intelligent Systems in Accounting, Finance and Management, 24(1), 49–55. https://doi.org/10.1002/isaf.1403.",
        "[5] Ghatasheh, N., Faris, H., AlTaharwa, I., Harb, Y., & Harb, A. (2020). Business Analytics in Telemarketing: Cost-Sensitive Analysis of Bank Campaigns Using Artificial Neural Networks. Applied Sciences, 10(7), 2581. https://doi.org/10.3390/app10072581.",
        "[6] Feng, Y., Yin, Y., Wang, D., & Dhamotharan, L. (2022). A dynamic ensemble selection method for bank telemarketing sales prediction. Journal of Business Research, 139, 368–382. https://doi.org/10.1016/j.jbusres.2021.09.067.",
        "[7] Ghatasheh, N., Altaharwa, I., & Aldebei, K. (2023). Modeling the Telemarketing Process Using Genetic Algorithms and Extreme Boosting. IEEE Access, 11, 67806–67824. https://doi.org/10.1109/ACCESS.2023.3292840.",
        "[8] Tang, X., & Zhu, Y. (2024). Enhancing bank marketing strategies with ensemble learning: Empirical analysis. PLOS ONE, 19(1), e0294759. https://doi.org/10.1371/journal.pone.0294759.",
        "[9] Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432.",
        "[10] Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. ACM Computing Surveys, 46(4), Article 44, 1–37. https://doi.org/10.1145/2523813.",
        "[11] Niculescu-Mizil, A., & Caruana, R. (2005). Predicting Good Probabilities with Supervised Learning. Proc. 22nd Int. Conf. Machine Learning (ICML), 625–632. https://doi.org/10.1145/1102351.1102430.",
        "[12] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. Proc. 34th Int. Conf. Machine Learning (ICML), PMLR 70, 1321–1330. https://doi.org/10.48550/arXiv.1706.04599.",
        "[13] Elkan, C. (2001). The Foundations of Cost-Sensitive Learning. Proc. 17th Int. Joint Conf. Artificial Intelligence (IJCAI), 973–978.",
        "[14] DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach. Biometrics, 44(3), 837–845. https://doi.org/10.2307/2531595.",
        "[15] Dietterich, T. G. (1998). Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms. Neural Computation, 10(7), 1895–1923. https://doi.org/10.1162/089976698300017197.",
        "[16] Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. Journal of the Royal Statistical Society: Series B, 57(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x.",
    ]
    appendix = next(p for p in doc.paragraphs if p.text.strip().startswith("Ek A:"))
    for ref in refs:
        pp = doc.add_paragraph(ref)
        appendix._p.addprevious(pp._p)

    doc.settings.odd_and_even_pages_header_footer = False
    for sec in doc.sections:
        sec.different_first_page_header_footer = False
        sec.top_margin = Cm(2.5)
        sec.bottom_margin = Cm(2.5)
        sec.left_margin = Cm(2.5)
        sec.right_margin = Cm(2.5)
        add_page_field_footer(sec)

    section_headings = {
        "Özet", "1. Giriş ve Yapılandırılmış Literatür İncelemesi", "2. Veri Seti ve Ön İşleme",
        "3. Yöntem", "3.1 Veri ön işleme", "3.2 Proje 1: Olasılık ve istatistik analizi",
        "3.3 Proje 2: ML modelleri, kalibrasyon, açıklanabilirlik (XAI) ve Bayesçi karar",
        "4. Deneysel Düzen", "5. Bulgular",
        "5.1 Proje 1 sonuçları (olasılık ve istatistik)", "5.2 Proje 2 sonuçları (makine öğrenmesi)",
        "6. Tartışma", "Sınırlılıklar", "7. Sonuç", "Kaynaklar",
        "Ek A: Görev dağılımı", "Ek B: Yapay zekâ ve yardımcı araç beyanı",
    }
    # Style remaining skeleton tables cleanly (Tablo 2, 3, 4, 5, Ek A, Ek B)
    style_data_table(tables[0], [4.2, 11.8], numeric_from=None)
    style_data_table(tables[2], [4.2, 8.2, 3.6], numeric_from=None)
    style_data_table(tables[3], [3.5, 2.5, 2.5, 2.5, 2.5, 2.5], numeric_from=1)
    style_data_table(tables[5], [2.8, 2.4, 2.3, 2.3, 3.4, 2.8], numeric_from=None)
    style_data_table(tables[9], [3.2, 2.4, 8.0, 2.4], numeric_from=None)
    style_data_table(tables[10], [3.6, 5.8, 6.6], numeric_from=None)

    for p in doc.paragraphs:
        p.paragraph_format.line_spacing = 1.12
        p.paragraph_format.space_after = Pt(3)
        t = p.text.strip()
        if t in section_headings or t.startswith("Tablo "):
            p.paragraph_format.keep_with_next = True
        for run in p.runs:
            run.font.name = "Times New Roman"
            if p.style.name == "Normal":
                run.font.size = Pt(11)
            if t in section_headings:
                run.bold = True
                run.font.size = Pt(11)
            if t == TITLE_TEXT:
                run.bold = True
                run.font.size = Pt(15)
            if t.startswith("Şekil ") or t.startswith("Tablo "):
                run.italic = True
                run.font.size = Pt(9.5)
            if t.startswith("[") and "]" in t[:5]:
                run.font.size = Pt(9.5)

    # Ensure >= 9 pt Times New Roman inside every table cell (including figure containers)
    for table in doc.tables:
        for r_idx, row in enumerate(table.rows):
            for cell in row.cells:
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.font.name = "Times New Roman"
                        if run.font.size is None or run.font.size < Pt(9.0):
                            run.font.size = Pt(9.0)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    doc.save(REPORTS_OUT)
    print(f"Saved final report ({wc} word abstract): {OUT}")


if __name__ == "__main__":
    main()
