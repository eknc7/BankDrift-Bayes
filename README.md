# Makroekonomik Rejim Kayması Altında Banka Telepazarlama Yanıt Tahmini

**İstatistiksel Dağılım Kayması, Olasılık Kalibrasyonu ve Bayesçi Karar Analizi**

**Yazar:** Muhammed Ekinci — Konya Teknik Üniversitesi, Yapay Zekâ ve Makine Öğrenmesi Bölümü  
**Raporlar:** [Nihai Rapor (PDF)](deliverables/nihai_rapor.pdf) · [Nihai Rapor (DOCX)](deliverables/nihai_rapor.docx) · [Literatür Taraması](reports/literatur_taramasi.md)

---

## Temel Bulgular

1. **Makroekonomik Dağılım Kayması (Drift):** Mayıs 2008 – Kasım 2010 dönemindeki makro kırılma (`euribor3m`: `%4,69 → %0,95`, KS = `1,000`, PSI = `12,67`; `nr.employed`: `5208,9 → 5039,8`, KS = `0,960`) ile abonelik öncül oranı ilk %70 dönemden son %15 döneme **6,90×** artmıştır (`%5,57 → %38,46`, *z* = `73,87`, *p* < 10⁻³⁰⁰). Rastgele tabakalı testte lider olan dengeli Histogram Gradyan Artırma (HGB) modelinin ROC-AUC skoru `0,819`'dan kronolojik ileri testte `0,579`'a düşerken, Lojistik Regresyon (`0,693`–`0,696` ROC-AUC; `0,562`–`0,569` PR-AUC) zamansal rejim değişimine belirgin biçimde daha dayanıklı kalmıştır. Makro değişkenlerin çıkarılması (ablasyon) HGB'nin kronolojik ROC-AUC'sini `0,579`'dan `0,654`'e yükseltmiştir.
2. **Olasılık Kalibrasyonu:** Sınıf ağırlıklı (`balanced`) modeller yüksek ayrıştırma gücüne rağmen ham olasılıkları ciddi biçimde şişirmektedir (rastgele testte dengeli HGB ham ECE = `0,265`, Brier = `0,151`; dengeli LR ham ECE = `0,275`, Brier = `0,160`). Sızıntısız doğrulama bölümü üzerinde uygulanan Platt ve İzotonik kalibrasyon, dengeli HGB'nin ECE değerini `0,265 → 0,015` (Brier `0,151 → 0,074`) seviyesine indirerek kalibrasyon hatasını **%94'ten fazla** azaltmıştır. Kronolojik testte ise 6,90× öncül kayması nedeniyle statik kalibratörler hatayı kısmen düşürse de (LR ECE `0,332 → 0,203`) tamamen giderememekte; üretimde periyodik yeniden kalibrasyon gerektiğini göstermektedir.
3. **Bayesçi Maliyet-Duyarlı Kâr Analizi:** Çağrı maliyeti / dönüşüm getirisi oranı ($c/v \in [0{,}05,\ 0{,}25]$) altında optimal Bayes karar eşiği ($p^* = c/v$) kalibreli olasılık gerektirir. Örneğin $c/v = 0{,}15$ senaryosunda kalibresiz dengeli HGB olasılıkları 1.000 müşteri başına **`-35,06` birim zarar** üretirken, izotonik kalibreli olasılıklarla yalnızca **%14,1** çağrı hacmiyle **`+47,36` birim net kâr** elde edilmektedir (ham Bayes kuralına göre **`+82,42`**, herkesi arama stratejisine göre **`+84,72` birim** iyileşme).

---

## Öne Çıkan Grafikler

### 1. 2008–2010 Makroekonomik Dağılım Kayması (Euribor ve Abonelik Oranı)
![Makroekonomik Dağılım Kayması](reports/figures/sekil_8_zamansal_rejim_kaymasi.png)

### 2. Olasılık Kalibrasyonu ve Güvenilirlik Diyagramı (Dengeli HGB)
![Olasılık Kalibrasyonu](reports/figures/sekil_9_kalibrasyon_guvenilirlik.png)

### 3. Bayesçi Maliyet-Duyarlı Kâr Eğrisi (1.000 Müşteri Başına Net Kâr)
![Bayesçi Kâr Eğrisi](reports/figures/sekil_10_bayes_kar_egrisi.png)

---

## Veri Seti

- **Kaynak:** [UCI Bank Marketing Dataset](https://doi.org/10.24432/C5K306) (`data/raw/bank-additional-full.csv`, CC BY 4.0)
- **Boyut:** `41.188` gözlem × `21` sütun (hedef `y`: `%11,27` `yes`, `%88,73` `no`; `0` eksik hücre)
- **Veri Sızıntısı Politikası:** Görüşme süresi (`duration`) yalnızca çağrı tamamlandıktan sonra bilindiği için tüm makine öğrenmesi modellerinden çıkarılır. Tüm ön işleme adımları (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) yalnızca eğitim katları içinde `Pipeline` ile öğrenilir.
- *(İsteğe bağlı olarak ham veriyi UCI üzerinden yeniden indirmek için: `python src/data/download_data.py`)*

---

## Kurulum ve Çalıştırma

Doğrulanan ortam: **Python 3.13** (`pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `joblib`, `python-docx`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Analiz, Rapor ve Testleri Çalıştırma

```powershell
# 1. Veri profilleme, istatistiksel testler, drift/VIF/OR, model eğitimi, kalibrasyon, Bayes kârı, XAI ve 13 grafik
python run_project.py

# 2. Ay bloklarını bölmeden ek kronolojik sağlamlık deneyi
python src/evaluation/month_block_robustness.py

# 3. Nihai akademik raporun (DOCX) yeniden oluşturulması
python build_delivery_report.py

# 4. Otomatik birim ve sayısal tutarlılık testleri (7 test)
python -m unittest discover -s tests -v
```

*(Windows PowerShell 5.1'de tüm adımları tek satırda çalıştırmak için: `python run_project.py; if ($LASTEXITCODE -eq 0) { python src/evaluation/month_block_robustness.py }; if ($LASTEXITCODE -eq 0) { python build_delivery_report.py }; if ($LASTEXITCODE -eq 0) { python -m unittest discover -s tests -v }`)*

---

## Proje Yapısı

```text
├── data/raw/                   # UCI Bank Marketing ham veri ve veri sözlüğü
├── deliverables/               # Nihai rapor (PDF ve DOCX)
├── reports/
│   ├── literatur_taramasi.md   # Literatür incelemesi
│   ├── veri_seti_inceleme.md   # Veri seti inceleme notları
│   ├── figures/                # 13 yüksek çözünürlüklü (300 DPI) analiz grafiği
│   └── tables/                 # İstatistik, drift, model, kalibrasyon, Bayes kârı ve XAI tabloları
├── src/
│   ├── data/                   # Veri indirme ve yükleme
│   ├── analysis/               # Hipotez testleri (BH-FDR), Wilson CI, VIF, OR, KS/PSI drift
│   ├── models/                 # Protokol A/B, grup bölünmesi, makro ablasyonu ve kalibrasyon
│   ├── evaluation/             # DeLong, McNemar, bootstrap, Bayes kârı, XAI ve ay-bloğu sağlamlık
│   └── visualization/          # Grafik üretim modülü
├── tests/                      # Otomatik birim ve rapor tutarlılık testleri
├── run_project.py              # Ana uçtan uca analiz boru hattı
├── build_delivery_report.py    # Rapor oluşturma betiği
└── requirements.txt            # Python bağımlılıkları
```
