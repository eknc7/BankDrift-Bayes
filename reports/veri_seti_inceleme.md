# Veri Seti İnceleme Notu — UCI Bank Marketing

## Kaynak ve kullanım

- Veri seti: **Bank Marketing**, özellikle tam ve ek girdili `bank-additional-full.csv`.
- Kaynak: [UCI Machine Learning Repository, Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), DOI [10.24432/C5K306](https://doi.org/10.24432/C5K306).
- UCI sayfasında bildirilen lisans: **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Paylaşım ve uyarlamaya atıf koşuluyla izin verir; bu projede kaynak ve eser sahipleri rapor/README içinde belirtilmiştir.
- İndirme: UCI resmi arşivinden `bank+marketing.zip`; kullanılan alt arşiv `bank-additional.zip`; içindeki `bank-additional-full.csv` ve veri sözlüğü `bank-additional-names.txt`.
- Kaynak UCI sayfası 4 varyant bildirir. Bu çalışmanın seçtiği tam `bank-additional-full.csv`, **41.188 satır ve 20 girdi özelliği** içerir. Yüklenen tablo, hedef `y` ile birlikte **21 sütundur**.

## Kayıt ve alanlar

Her kayıt, Portekiz bankasının telefonla doğrudan pazarlama kampanyası kapsamında bir müşteri/iletişim kaydını temsil eder. Müşteri kimliği sağlanmadığından aynı kişinin tekrar eden satırları kesin olarak ayıklanamaz. Değişkenler yaş, meslek, medeni durum, eğitim, temerrüt/kredi bilgileri, iletişim zamanı ve türü, kampanya teması sayıları, önceki kampanya sonucu, makroekonomik göstergeler ve hedef abonelik yanıtıdır.

Sayısal alanlar: `age`, `duration`, `campaign`, `pdays`, `previous`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`.

Kategorik alanlar: `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `day_of_week`, `poutcome`; hedef: `y` (`yes`/`no`). `y=yes`, müşterinin vadeli mevduat aboneliğini kabul ettiği anlamına gelir.

## Proje uygunluğu

UCI ürün sayfası sınıflandırma hedefini `y` olarak tanımlar. Veri, 500 kayıt ve 8 özellik asgari koşullarını, çoklu sayısal ve kategorik alan şartını açık biçimde karşılar. Aynı kayıtlar hem istatistik hem sınıflandırma analizinde kullanılır.

- İstatistik: sınıf oranı ve güven aralığı; `contact` ile yanıt için koşullu, birleşik ve Bayes olasılıkları; `age` dağılımı ve normallik; yaşın `y` gruplarına göre Welch testi; `job × y` ki-kare testi; yaş ile görüşme süresi (`duration`) korelasyon ve basit regresyonu.
- Makine öğrenmesi: pazarlama yanıtını çağrı öncesinde tahmin etme (`y`). Test öncesi bilgi sızıntısını önlemek amacıyla `duration` model özelliklerinden çıkarılır: bu alan görüşme sona erdikten sonra oluşur ve UCI’nin açıklayıcı makalesi bu alanın yanıtla güçlü ilişkisini not eder.

## İlk kalite incelemesi

Analiz betiği tabloyu temizlemeden önce 41.188 × 21 şemasını kaydetti. Yüklenen CSV’de gerçek boş değer yoktur; `unknown` metinleri veri sözlüğündeki kategorik kodlardır ve boş değer diye yeniden yorumlanmaz. 12 tam yinelenen satır bulundu; müşteri kimliği olmadığı için bunların tekrarlı kampanya gözlemi mi yoksa veri çoğaltımı mı olduğu belirlenemediğinden ana analizden otomatik çıkarılmadı. Yaş aykırı değerleri IQR kuralıyla yalnızca inceleme amacıyla sayılır; ham kayıtlar değiştirilmez.

## Bilinen sınırlamalar ve onay

Veri 2008–2010 dönemine ve Portekiz'deki tek bir kuruma aittir. Sınıflar dengesizdir (yanıt oranı yaklaşık %11,3); ölçüt seçimi bu nedenle PR-AUC, F1, duyarlılık ve kesinliği içerir. Kimlik alanı yoktur; tekrarlı kişi/iletişim kayıtları ve bağımsızlık varsayımı denetlenemez. Rastgele tabakalı bölme aynı kampanya dönemine ait satırları eğitim ve testte bulundurabilir; farklı dönem/kurum genellenmesi bu sonuçlarla kanıtlanmaz. `duration` sonrası edinildiğinden tahminde kullanılmamıştır. Öğretim elemanının veri kaynağı ön onayı istenirse bu not ve UCI sayfası incelemeye sunulabilir; yönergede açık bir ön onay zorunluluğu belirtilmiyorsa bunu varmış gibi ileri sürmüyoruz.
