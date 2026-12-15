# Yapılandırılmış Literatür İncelemesi ve Araştırma Kapsamı

Bu belge, UCI Bank Marketing (`bank-additional-full.csv`) veri seti ekseninde banka telepazarlama yanıt tahmini, sınıf dengesizliği, zamansal dağılım/kavram kayması, olasılık kalibrasyonu, istatistiksel model karşılaştırması ve maliyet-duyarlı Bayes karar teorisi alanlarındaki hakemli literatürü yapılandırılmış biçimde inceler ve çalışmanın araştırma odağını tanımlar.

## 1. İnceleme Kapsamı ve Doğrulama İlkesi

- **Kapsam:** (i) Banka telepazarlama tahmin modelleri (2014–2024), (ii) Dengesiz sınıflandırma ölçütleri ve PR-AUC, (iii) Dağılım kayması (covariate shift, prior shift) ve kavram kayması (concept drift), (iv) Olasılık kalibrasyonu, (v) İstatistiksel model karşılaştırması ve çoklu test kontrolü, (vi) Maliyet-duyarlı Bayes karar kuralları.
- **Yöntemsel şeffaflık notu:** Bu çalışma bir PRISMA sistematik derlemesi (veri tabanı tarama akış şeması ve eleme sayıları içeren tam tarama) değil, araştırma sorusu odaklı **yapılandırılmış bir literatür incelemesidir**. Yalnızca doğrulanmış hakemli dergi/konferans yayınları ve DOI kayıtları dahil edilmiştir. Dergi çeyreklikleri (Q1/Q2) SCImago Journal Rank (SJR) kaynaklı genel alan konumunu yansıtır ve yıl/kategori bazlı değişebilir.

## 2. Literatür Karşılaştırma Matrisi

| Çalışma | Dergi / Konferans (SJR) | Modeller / Yöntem | `duration` Sızıntı Kontrolü | Kronolojik Bölme / Kayma Denetimi | Olasılık Kalibrasyonu | İstatistiksel Model Testi | Maliyet-Duyarlı Bayes Kararı |
|---|---|---|---|---|---|---|---|
| Moro vd. (2014) [2] | *Decision Support Systems* (Q1) | LR, DT, NN, SVM | Evet (çağrı öncesi) | Kısmi (yuvarlanan pencere) | Hayır | Hayır | Hayır (ALIFT) |
| Moro vd. (2015) [3] | *Neural Computing & Applications* (Q1) | YSA + CLV | Evet | Evet | Hayır | Hayır | Kısmi (CLV) |
| Lahmiri (2017) [4] | *Intell. Syst. Account. Finance Manag.* | İki aşamalı SVM/MLP | Kısmi | Hayır (rastgele) | Hayır | Hayır | Hayır |
| Ghatasheh vd. (2020) [5] | *Applied Sciences* (Q2, SJR) | Maliyet-duyarlı YSA | Evet | Hayır (rastgele CV) | Hayır | Hayır | Evet (maliyet matrisi) |
| Feng vd. (2022) [6] | *Journal of Business Research* (Q1) | Dinamik topluluk (DES) | Evet | Hayır (rastgele CV) | Hayır | Friedman/Nemenyi | Kısmi |
| Ghatasheh vd. (2023) [7] | *IEEE Access* (Q1, SJR) | GA + XGBoost | Evet | Hayır (rastgele CV) | Hayır | Hayır | Hayır |
| Tang & Zhu (2024) [8] | *PLOS ONE* (Q1, SJR) | RF ve SVM | Evet | Hayır (rastgele bölme) | Hayır | Hayır | Hayır |
| **Bu Çalışma (2026)** | **Bu çalışma** | **NB, LR, DT, RF, HGB, MLP + İstatistiksel Kayma** | **Evet (katı çağrı öncesi)** | **Evet (Çift Protokol + Grup Sağlamlık + KS/PSI/Wasserstein)** | **Evet (Brier, ECE, Platt & İzotonik)** | **Evet (DeLong, McNemar, Bootstrap, BH-FDR)** | **Evet (Bayes optimal $\tau^* = c/v$ & kâr eğrileri)** |

## 3. Önceki Çalışmalarla Karşılaştırmalı Araştırma Odağı

1. **Rastgele Bölme Kaynaklı Zamansal Örtüşme ve Rejim Kayması:** Veri seti Mayıs 2008 – Kasım 2010 arasındaki küresel finans krizi dönemini kapsar (Dönem 1: Mayıs 2008–Nisan 2009; Dönem 2: Nisan–Mayıs 2009; Dönem 3: Mayıs 2009–Kasım 2010). Literatürdeki çalışmaların çoğu [4–8] rastgele bölme kullandığından hem makroekonomik rejim bilgisi eğitim-test arasında paylaşılır hem de çağrı öncesi özdeş profil satırları test kümesiyle örtüşür. Bu çalışma, **Rastgele Tabakalı (Protokol A)**, **Kronolojik İleri (Protokol B)** ve **Grup Bazlı Sağlamlık** bölmelerini birlikte değerlendirir; Gama vd. (2014) [10] taksonomisine uygun olarak $P(X)$ değişimini (**covariate shift**) ve $P(Y)$ değişimini (**prior probability shift**) doğrudan, $P(Y \mid X)$ değişimini (**kavram kayması**) ise model performansındaki bozulma üzerinden dolaylı olarak analiz eder.
2. **Sınıf Ağırlıklandırması, Olasılık Kalibrasyonu ve İstatistiksel Model Testleri:** Dengesiz sınıflarda `class_weight="balanced"` kullanımı ayrım gücünü veya recall'u artırabilir ancak tahmin edilen olasılıkları sistematik olarak bozar [11, 12]. Bu çalışma ağırlıksız ve sınıf ağırlıklı modelleri doğrudan karşılaştırır, sızıntısız Platt/İzotonik kalibrasyonu sınar ve modeller arası farkları DeLong [14], kesin McNemar [15] ve eşleştirilmiş bootstrap + Benjamini–Hochberg FDR [16] ile test eder.
3. **Bayesçi Maliyet-Duyarlı Karar ve Makroekonomik Ablasyon:** Kalibre edilmiş soncul olasılıklar üzerine kurulan Bayes optimal eşik ($\tau^* = c/v$) [13] ile kalibrasyonsuz (dengeli ve ağırlıksız) kararların beklenen net kârı ve makroekonomik değişkenlerin zamansal genelleme üzerindeki etkisi birlikte incelenmektedir.

## 4. Doğrulanmış Kaynakça

- [1] Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0).
- [2] Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31. https://doi.org/10.1016/j.dss.2014.03.001.
- [3] Moro, S., Cortez, P., & Rita, P. (2015). Using customer lifetime value and neural networks to improve the prediction of bank deposit subscription in telemarketing campaigns. *Neural Computing and Applications*, 26(1), 131–139. https://doi.org/10.1007/s00521-014-1703-0.
- [4] Lahmiri, S. (2017). A two-step system for direct bank telemarketing outcome classification. *Intelligent Systems in Accounting, Finance and Management*, 24(1), 49–55. https://doi.org/10.1002/isaf.1403.
- [5] Ghatasheh, N., Faris, H., AlTaharwa, I., Harb, Y., & Harb, A. (2020). Business Analytics in Telemarketing: Cost-Sensitive Analysis of Bank Campaigns Using Artificial Neural Networks. *Applied Sciences*, 10(7), 2581. https://doi.org/10.3390/app10072581.
- [6] Feng, Y., Yin, Y., Wang, D., & Dhamotharan, L. (2022). A dynamic ensemble selection method for bank telemarketing sales prediction. *Journal of Business Research*, 139, 368–382. https://doi.org/10.1016/j.jbusres.2021.09.067.
- [7] Ghatasheh, N., Altaharwa, I., & Aldebei, K. (2023). Modeling the Telemarketing Process Using Genetic Algorithms and Extreme Boosting. *IEEE Access*, 11, 67806–67824. https://doi.org/10.1109/ACCESS.2023.3292840.
- [8] Tang, X., & Zhu, Y. (2024). Enhancing bank marketing strategies with ensemble learning: Empirical analysis. *PLOS ONE*, 19(1), e0294759. https://doi.org/10.1371/journal.pone.0294759.
- [9] Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432.
- [10] Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), Article 44, 1–37. https://doi.org/10.1145/2523813.
- [11] Niculescu-Mizil, A., & Caruana, R. (2005). Predicting Good Probabilities with Supervised Learning. *Proc. 22nd Int. Conf. Machine Learning (ICML)*, 625–632. https://doi.org/10.1145/1102351.1102430.
- [12] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proc. 34th Int. Conf. Machine Learning (ICML)*, PMLR 70, 1321–1330. https://doi.org/10.48550/arXiv.1706.04599.
- [13] Elkan, C. (2001). The Foundations of Cost-Sensitive Learning. *Proc. 17th Int. Joint Conf. Artificial Intelligence (IJCAI)*, 973–978.
- [14] DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach. *Biometrics*, 44(3), 837–845. https://doi.org/10.2307/2531595.
- [15] Dietterich, T. G. (1998). Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms. *Neural Computation*, 10(7), 1895–1923. https://doi.org/10.1162/089976698300017197.
- [16] Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x.
