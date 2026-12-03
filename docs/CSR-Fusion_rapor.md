# Çocuklarda Aritmetik Başarının Bilişsel ve Yapısal MRI Özellikleriyle Tahmini: Veri Setleri Arası Kararlılığa Göre Kalibre Edilmiş Artık Füzyonu (CSR-Fusion)

**Yazarlar:** Fatih Çatalçam, Emirhan Selçen, İrem Kılıçtaş
**Tarih:** Aralık 2026
**Kod:** https://github.com/EmirhanSelcen/child-brain-hybrid
**Veri seti:** https://doi.org/10.5281/zenodo.7866555

---

## Özet

**Amaç.** Yapısal MRI'dan elde edilen bölgesel gri madde hacimlerinin, çocuklarda aritmetik başarının tahminine bilişsel testlerin ötesinde katkı sağlayıp sağlamadığını, daha önce görülmemiş veri setlerinde değerlendirmek.

**Yöntem.** Altı bağımsız araştırmadan birleştirilmiş, 7.5–15 yaş arası 536 çocuğun açık verisi kullanılmıştır. CSR-Fusion (Veri Setleri Arası Kararlılığa Göre Kalibre Edilmiş Artık Füzyonu) adını verdiğimiz çerçevede önce bilişsel ve demografik özelliklerle tahmin yapılmıştır. Ardından yedi a priori bölgenin yaş, cinsiyet ve intrakraniyal hacimden arındırılmış gri madde hacimleri bu tahminin artığını öğrenmiştir. MRI düzeltmesi, iç döngüde zarar-duyarlı bir amaç fonksiyonuyla seçilen tek bir katsayı (α) ile tahmine eklenmiştir. Değerlendirme tam iç içe leave-one-set-out ile yapılmış; MRI'ın katkısı permütasyon testi, set-küme bootstrap, rastgele etkiler meta-analizi ve eşdeğerlik testiyle sınanmıştır.

**Bulgular.**
- Yalnızca-biliş modeli ortalama R² = 0.335'e ulaşmış, en kötü sette R² = 0.215 vermiştir. Yalnızca-MRI modeli R² = 0.093'te kalmıştır.
- MRI düzeltmesinin tamamının eklenmesi tahmini anlamlı biçimde değiştirmemiştir (ortalama ΔR² = −0.001; permütasyon p = 0.116; meta-analitik ΔR² = 0.007, %95 GA −0.017 ile 0.031).
- CSR-Fusion yalnızca-biliş modelini geçememiştir (R² = 0.330). Nedeni, en genç çocuklardan oluşan set dışarıda tutulduğunda diğer setlerin MRI'ı desteklemesi ve yöntemin hatalı biçimde yüksek bir α seçmesidir.
- α'nın yaşa bağlı olmasına izin veren keşifsel uzantı bu kaybı azaltmıştır (R² = 0.342), ancak fark istatistiksel olarak anlamlı değildir.

**Sonuç.** Bu veride yedi bölgesel gri madde hacmi, bilişsel testlerin ötesinde görülmemiş setlere genellenen güvenilir bir tahmin katkısı sağlamamaktadır. MRI'ın ek değerine ilişkin iddiaların setler arası doğrulama ve en kötü durum performansıyla desteklenmesi gerekmektedir.

**Anahtar kelimeler:** aritmetik başarı, yapısal MRI, gri madde hacmi, artık öğrenme, stacking, leave-one-site-out doğrulama, çok merkezli veri

## Abstract

**Objective.** To test whether regional grey-matter volumes from structural MRI improve the prediction of children's arithmetic achievement beyond cognitive measures when models are applied to unseen cohorts.

**Methods.** We analysed open data from 536 children aged 7.5–15 years pooled from six independent studies. In the proposed framework, Cross-Set Stability-Calibrated Residual Fusion (CSR-Fusion), a cognitive model first predicts standardized arithmetic scores. Seven a priori regional grey-matter volumes, residualized for age, sex and intracranial volume, then predict the out-of-fold residuals of the cognitive model. The MRI correction is added with a single weight α selected by a harm-averse inner leave-one-set-out objective. Evaluation used fully nested leave-one-set-out validation. The incremental value of MRI was tested with conditional permutation, set-cluster bootstrap, random-effects meta-analysis and equivalence testing.

**Results.** The cognition-only model reached a mean R² of 0.335 (worst set 0.215), whereas MRI alone reached 0.093. Adding the full MRI correction did not change performance reliably (mean ΔR² = −0.001; permutation p = 0.116; meta-analytic ΔR² = 0.007, 95% CI −0.017 to 0.031). CSR-Fusion did not outperform the cognition-only model (R² = 0.330): when the youngest cohort was held out, the remaining cohorts favoured the MRI correction, which then harmed prediction in the held-out cohort. An exploratory age-dependent weight reduced this loss (R² = 0.342) without a statistically reliable gain.

**Conclusion.** In these data, seven regional grey-matter volumes did not provide a reliable predictive increment over cognition that generalized to unseen cohorts. Claims about the added value of MRI should be supported by cross-cohort validation and worst-case performance.

**Keywords:** arithmetic achievement, structural MRI, grey-matter volume, residual learning, stacking, leave-one-site-out validation, multi-cohort data

---

## 1. Giriş

### 1.1 Problem

Aritmetik beceri, okul başarısının ve sonraki yaşamdaki akademik ve mesleki başarının önemli bir belirleyicisidir. Bireysel farkların kaynağını anlamak için bilişsel testler (okuma, sözcük bilgisi, sözel olmayan akıl yürütme, sayı karşılaştırma) ve beyin görüntüleme birlikte kullanılmaktadır. Eğitim nörobilimindeki temel sorulardan biri şudur: beyin görüntülemesi, kolayca ölçülebilen bilişsel testlerin **ötesinde** tahmin gücü sağlar mı?

Makine öğrenmesi ile nörogörüntülemeden okuma-yazma ve sayısal becerilerin tahminine dair derleme çalışmaları, algoritmalar ve öne çıkan beyin bölgeleri açısından çalışmalar arasında büyük farklılıklar bulunduğunu bildirmektedir [9]. Bu farklılığın bir nedeni, çoğu çalışmanın tek bir örneklemde rastgele çapraz doğrulama kullanması ve bu nedenle modelin **farklı bir veri setine** genellenip genellenmediğinin test edilmemesidir.

### 1.2 Referans çalışma

Ders kapsamında referans alınan Ataş (2023) [1], MRI görüntülerinden görüntü işleme ile özellik çıkarmış, makine öğrenmesi ile özellik seçimi yapmış ve çocukların akademik başarısını sınıflandırmak için kümeleme, Random Forest, Logistic Regression ve ensemble öğrenmeyi birleştiren hibrit bir sınıflandırıcı önermiştir. Makalenin tam metnine bu raporun yazıldığı tarihte erişilemediğinden, yöntemin ayrıntıları (bileşenlerin nasıl birleştirildiği, doğrulama tasarımı, örneklem büyüklüğü, başarı oranları) özet düzeyinde bilinmektedir. Bu raporda referans çalışmanın yöntemi **kopyalanmamış**; hibrit ve ensemble mantığı korunarak farklı bir soruya yönelik yeni bir çerçeve geliştirilmiştir.

### 1.3 Bu çalışmanın amacı ve katkısı

Bu çalışmada şu soruyu soruyoruz: **Yapısal MRI'dan elde edilen bölgesel gri madde hacimleri, bilişsel testlerin açıklayamadığı aritmetik başarı bileşenini, daha önce görülmemiş bir veri setinde ne ölçüde ve ne kadar tutarlı biçimde tahmin edebilir?**

Bu amaçla **CSR-Fusion** (*Cross-Set Stability-Calibrated Residual Fusion*, Veri Setleri Arası Kararlılığa Göre Kalibre Edilmiş Artık Füzyonu) çerçevesini öneriyoruz. Çerçevenin işleyişi şöyledir:

1. Önce yalnızca bilişsel ve demografik özelliklerle bir tahmin yapılır.
2. MRI, bu tahminin **artığını** (açıklanamayan kısmını) öğrenir.
3. MRI düzeltmesi, bağımsız eğitim setleri arasında **zarar vermeden** ne kadar tutarlı çalıştığına göre seçilen tek bir katsayı (α) ile tahmine eklenir.

**Yenilik iddiasının sınırı:** Stacking [2, 3], artık üzerinde öğrenme [4], ikinci aşama düzeltmesinin büzülmesi [5] ve leave-one-site-out doğrulama ayrı ayrı bilinen tekniklerdir; bunların yeni olduğunu iddia etmiyoruz. Katkımız bu bileşenleri tek bir kalibre edilmiş kestiricide birleştirmektir. Bu kestirici, MRI'ın bilişin ötesindeki **artımlı** katkısını, görülmemiş bir veri setine genelleme koşulunda ölçer. MRI katkısı genellenmediğinde de çerçeve kendiliğinden yalnızca-biliş modeline geri döner. Sınırlı literatür taramamızda bu çerçevenin çok setli pediatrik aritmetik verisinde uygulandığı bir çalışmaya rastlanmamıştır. Bu ifade kapsamlı bir sistematik tarama ile yeniden değerlendirilmelidir.

---

## 2. Yöntem

### 2.1 Veri seti

Veri, Viesel-Nordmeyer ve Prado (2023) [6] tarafından Zenodo'da yayımlanan açık veri setidir (https://doi.org/10.5281/zenodo.7866555, CC BY 4.0). Dört setin ham görüntüleri OpenNeuro'da da bulunmaktadır (ds001486, ds001894, ds002886, ds002424).

- **Örneklem:** 7.5–15 yaş arası **536 çocuk ve ergen**.
- **Kaynak:** Altı bağımsız araştırmadan birleştirilmiştir; bunlardan dördünün ham görüntüleri OpenNeuro'dadır.

| Set | n | Ülke | Aritmetik testi | Ort. yaş | ADHD = "yes" oranı |
|---|---|---|---|---|---|
| 1 | 53 | Fransa | WJ-III | 8.5 | 1.00 |
| 2 | 42 | Fransa | WJ-III | 11.1 | 1.00 |
| 3 | 132 | ABD | CMAT | 11.3 | 0.82 |
| 4 | 185 | ABD | WJ-III | 10.5 | 0.77 |
| 5 | 56 | ABD | CMAT | 11.2 | 0.84 |
| 6 | 68 | ABD | WJ-III | 10.3 | 0.40 |

- **Hedef değişken:** `ZArithmetic`, yani standart aritmetik puanı. Veri sağlayıcı tarafından **her set içinde** z-skoruna dönüştürülmüştür (her setin ortalaması 0, standart sapması 1). Bu nedenle modeller setler arası düzey farklarını değil, set içi bireysel farkları öğrenebilir.
- **Bilişsel ve demografik özellikler:** yaş, cinsiyet ve dört standart bilişsel puan: okuma (`Zreading`), sembolik sayı karşılaştırma (`Zcomparison`), sözel olmayan akıl yürütme (`ZMatrix`) ve sözcük bilgisi (`ZVocabulary`).
- **ADHD değişkeni birincil analize alınmamıştır.** Set 1 ve 2'de tüm katılımcılar "yes" olarak kodlanmıştır; bu nedenle değişken set ve ülke bilgisini kısmen taşımaktadır ve anlamı belirsizdir. ADHD'nin eklendiği model bir ablasyon olarak raporlanmıştır.
- **MRI özellikleri:** Gri madde segmentasyonu ve MNI normalizasyonu yapılmış görüntülerden yedi a priori ilgi bölgesi (ROI) kullanılmıştır: sol angular girus (AG), sol hipokampus, sol inferior frontal girus (IFG), sol intraparietal sulkus (IPS), sol orta temporal girus (MTG), sağ hipokampus ve sağ IPS. Ayrıca toplam intrakraniyal hacim (TIV) kullanılmıştır.

### 2.2 Görüntü kalite kontrolü ve özellik çıkarımı

- **Kalite kontrolü:** 536 görüntünün tamamı geometri (113×137×113 voxel, 1.5 mm, aynı afin/MNI uzayı), sonlu yoğunluk değerleri, katılımcı kimliği eşleşmesi, eksik ve tekrarlanan kayıt açısından kontrol edilmiş ve tamamı geçmiştir.
- **Özellik çıkarımı:** Yedi ROI maskesi kullanılarak her görüntüden bölgesel ortalama gri madde değeri yeniden çıkarılmıştır.
- **Doğrulama:** Bu değerler yayımlanmış değerlerle karşılaştırılmıştır (Tablo 2'deki korelasyonlar). **Tüm modellerde kendi çıkardığımız değerler kullanılmıştır.**

### 2.3 Önerilen yöntem: CSR-Fusion

Bir çocuk için tahmin şu şekilde oluşturulur:

```
ŷ = f_c(x_biliş) + α · f_m(x_MRI)
```

**Aşama 1: Bilişsel model (f_c).**
- **Girdiler:** yaş, cinsiyet ve dört bilişsel z-puanı. Hedef değişken (`Arithmetic` veya `ZArithmetic`) hiçbir zaman girdi olarak kullanılmaz.
- **Model:** Ridge regresyonu (α=1) ile Random Forest'ın (300 ağaç, yaprak başına en az 4 örnek) tahminlerinin ortalaması. Random Forest, bilişsel değişkenlerin doğrusal olmayan etkilerini yakalayarak bu etkilerin artığa sızmasını ve MRI tarafından "açıklanmış" gibi görünmesini azaltmak için eklenmiştir.

**Aşama 2: Artık hesaplama.**
- Her çocuk için `r = y − f_c^OOF(x_biliş)` hesaplanır.
- `f_c^OOF`, o çocuğun **setini hiç görmemiş** bir bilişsel modelin tahminidir (set bazında out-of-fold). Örnek içi (in-sample) tahmin kullanılmaz.

**Aşama 3: MRI artık modeli (f_m).**
- Yedi ROI hacmi, yalnızca eğitim verisiyle tahmin edilen doğrusal bir model ile yaş, cinsiyet ve TIV'den arındırılır. Bu adım, MRI'ın yaş ve kafa büyüklüğü üzerinden bilişsel modelin hatasını taklit etmesini önler.
- Arındırılmış hacimler standartlaştırılır.
- Artık, Ridge regresyonu (α=10) ile tahmin edilir. İkinci aşamada Ridge, katsayıların yorumlanabilir olması ve küçük sinyalde aşırı öğrenmenin sınırlanması için seçilmiştir.

**Aşama 4: Kararlılığa göre kalibrasyon (α).**
- α ∈ [0, 1] aralığında, 0.01 adımlı bir ızgarada aranır.
- Eğitim setleri içinde iç leave-one-set-out ile her iç set *j* için MRI düzeltmesinin hatada yol açtığı **göreli değişim** hesaplanır:

```
D_j(α) = MSE_j(α) / MSE_j(0) − 1        (D < 0: MRI hatayı azaltıyor)
```

- α, önceden belirlenmiş **zarar-duyarlı** amaç fonksiyonunu en küçükleyen değer olarak seçilir:

```
J(α) = ortalama_j D_j(α) + λ · ortalama_j max(D_j(α), 0),     λ = 1
```

- İlk terim ortalama kazancı ödüllendirir; ikinci terim yalnızca MRI'ın **zarar verdiği** setleri ek olarak cezalandırır.
- J(0) = 0 olduğundan, hiçbir α tutarlı bir kazanç sağlamıyorsa yöntem α = 0'ı, yani yalnızca-biliş modelini seçer.
- Eşitlik durumunda en küçük α seçilir.
- Göreli değişim kullanıldığı için setlerin doğal zorluk farkı (bazı setlerin genel olarak daha zor tahmin edilmesi) α seçimini etkilemez.

### 2.4 Doğrulama tasarımı: tam iç içe leave-one-set-out

Random train/test bölmesi kullanılmamıştır. `Set` değişkeni modele hiçbir zaman girdi olarak verilmemiş, yalnızca katmanları tanımlamak için kullanılmıştır.

1. **Dış döngü (değerlendirme):** Altı setten biri test seti olarak tamamen dışarıda bırakılır; kalan beş set eğitim setidir. Bu işlem altı kez tekrarlanır.
2. **İç döngü (α seçimi):** Beş eğitim setinin her biri sırayla iç test seti *j* olur. Kalan dört set üzerinde f_c ve f_m eğitilir ve *j* üzerinde D_j(α) hesaplanır.
3. **İç-iç döngü (artık hedefleri):** İç döngüde f_m'yi eğitmek için gereken artıklar, dört setlik eğitim kümesi içinde yine leave-one-set-out ile üretilir. Böylece iç test seti *j*'nin etiketleri, *j* üzerinde değerlendirilen artıklara hiçbir yoldan karışmaz.
4. **Nihai model:** Dış eğitim setlerinin tamamında f_c eğitilir, set bazında OOF artıklar üretilir, f_m bu artıklarla eğitilir ve seçilen α ile dış test seti tahmin edilir.

Ölçekleyiciler, MRI arındırma katsayıları, α seçimi ve tüm model parametreleri yalnızca ilgili döngünün eğitim verisiyle hesaplanmıştır. **Dış test seti hiçbir ön işleme, artık üretimi veya parametre seçimi adımında kullanılmamıştır.**

### 2.5 Karşılaştırılan modeller

| # | Model | Açıklama |
|---|---|---|
| 1 | Dummy | Her çocuk için 0 tahmin eder (hedef set içinde z-skorlu olduğundan set ortalamasıdır) |
| 2 | Sadece biliş | f_c (CSR-Fusion'ın ilk aşamasının aynısı) |
| 3 | Sadece MRI | Ridge + RF ortalaması; 7 ROI + TIV |
| 4 | Early fusion | Ridge + RF ortalaması; tüm bilişsel ve MRI özellikleri tek modelde |
| 5 | Stacking (projenin önceki baseline'ı) | Ridge, RBF-SVR ve RF'nin RidgeCV meta-öğrenicisiyle birleşimi (`src/train_models.py`; ADHD dahil) |
| 6 | Artık füzyonu, α = 1 | MRI düzeltmesinin tamamı eklenir |
| 7 | **CSR-Fusion** | Önerilen yöntem (zarar-duyarlı amaç, λ = 1) |
| 8 | CSR, yalnız ortalama | λ = 0: kararlılık terimi yok |
| 9 | CSR, V-REx tipi amaç | ortalama D + λ·SD(D) [8] |
| 10 | CSR, ilk önerilen amaç | ortalama RMSE + λ·SD(RMSE) |
| 11 | CSR + α(yaş) | α = clip(a + b·(yaş−11)/2, 0, 1); (a, b) aynı amaçla iç döngüde seçilir |
| 12 | Oracle α | α'nın dış test setinde sonradan seçilmesi; **yalnızca üst sınır teşhisi**, sonuç olarak yorumlanmaz |

### 2.6 Değerlendirme ölçütleri ve istatistiksel analiz

**Ölçütler:** Her dış test seti için MAE, RMSE ve R². Özet olarak altı setin ortalaması, setler arası standart sapma ve **en kötü set R²'si** raporlanmıştır.

**MRI'ın ek bilgi sağlayıp sağlamadığı** dört tamamlayıcı yöntemle sınanmıştır:

1. **Koşullu permütasyon testi.** MRI satırları (ROI hacimleri ve arındırma kovaryatları birlikte) **set içinde** karıştırılmış; bilişsel özellikler ve etiketler sabit tutularak tüm iç içe hat yeniden çalıştırılmıştır. Bu işlem 1000 kez tekrarlanmış ve test istatistiği olarak ortalama ΔR² (model − sadece biliş) kullanılmıştır. Tek yönlü p-değeri (1 + #{null ≥ gözlenen}) / (B + 1) ile hesaplanmıştır.
2. **Set-küme bootstrap.** Önce setler, sonra set içindeki çocuklar yerine koyarak örneklenmiş (2000 tekrar); ortalama ΔR² ve çocuk düzeyinde ortalama MSE azalması için %95 güven aralıkları hesaplanmıştır.
3. **Rastgele etkiler meta-analizi.** Her setin ΔR² değeri, set içi bootstrap varyansı (500 tekrar) ile DerSimonian–Laird yöntemiyle havuzlanmış; heterojenlik τ² ve I² ile raporlanmıştır.
4. **Eşdeğerlik testi (TOST).** Önceden belirlenen ±0.01 ΔR² marjı için %90 bootstrap güven aralığının marj içinde kalıp kalmadığı incelenmiştir.

Altı set üzerinde Wilcoxon işaretli sıralar testi de raporlanmıştır. Ancak altı gözlemle bu testin ulaşabileceği en küçük iki yönlü p-değeri 0.031'dir; bu nedenle tek başına yorumlanmamıştır.

**Negatif kontroller:**
- (i) Hedef değişken set içinde karıştırılarak tüm analiz tekrarlanmıştır (sızıntı kontrolü).
- (ii) Yedi ROI hacmi, aynı boyutta Gauss gürültüsüyle değiştirilerek CSR-Fusion 100 kez çalıştırılmıştır.

**Ablasyonlar:**
- ikinci aşamada Ridge yerine Random Forest,
- MRI'ın arındırılmaması (TIV doğrudan özellik olarak),
- ADHD'nin bilişsel modele eklenmesi,
- `Zcomparison`'ın çıkarılması (aritmetikle yapısal örtüşme olasılığı nedeniyle),
- λ = 0.5 ve λ = 2.

### 2.7 Analiz planının durumu

- Birincil model, amaç fonksiyonu, λ, ızgaralar, karşılaştırmalar ve ablasyonlar kod çalıştırılmadan önce `src/csr_fusion.py` içinde sabitlenmiştir.
- Ancak aynı veri seti, daha önceki keşifsel bir pilot çalışmada (`src/page_pilot.py`) incelenmiştir. Bu nedenle bu rapordaki bulgular **keşifsel** niteliktedir; doğrulayıcı bir test için bağımsız bir veri seti gerekir.
- Tüm rastgelelik sabit bir tohumla (42) kontrol edilmiştir.

---

## 3. Bulgular

### 3.1 Özellik çıkarımının doğrulanması ve sızıntı kontrolü

**Tablo 2.** Kendi çıkardığımız ROI ortalamaları ile yayımlanmış GMV değerleri arasındaki Pearson korelasyonu

| Sol AG | Sol hipokampus | Sol IFG | Sol IPS | Sol MTG | Sağ hipokampus | Sağ IPS |
|---|---|---|---|---|---|---|
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- **Özellik çıkarımı:** Yedi bölgenin tamamında korelasyon 1.000'dir (altı ondalık basamakta). Görüntü işleme hattımız yayımlanmış özellikleri birebir yeniden üretmiştir.
- **Sızıntı kontrolü:** Hedef değişken set içinde rastgele karıştırıldığında tüm modellerin ortalama R² değeri −0.027 ile +0.015 arasında, yani sıfıra yakın kalmıştır. CSR-Fusion altı dış katmanın tamamında α = 0 seçmiştir. Hattın etiket bilgisini dış test setine sızdırdığına dair bir belirti bulunmamıştır.

### 3.2 Ana karşılaştırma

**Tablo 3.** Dış leave-one-set-out sonuçları. Değerler altı dış test setinin ortalamasıdır; "En kötü set" en düşük R²'nin görüldüğü settir.

| Model | MAE | RMSE | Ort. R² | R² SS | En kötü set R² |
|---|---|---|---|---|---|
| Dummy (0) | 0.803 | 0.993 | 0.000 | 0.000 | 0.000 |
| Sadece MRI | 0.760 | 0.939 | 0.093 | 0.218 | −0.196 |
| Sadece biliş | 0.662 | 0.807 | 0.335 | 0.104 | **0.215** |
| Early fusion | 0.659 | 0.804 | 0.337 | 0.142 | 0.134 |
| Stacking (önceki baseline) | **0.648** | **0.790** | **0.354** | 0.188 | 0.128 |
| Artık füzyonu (α = 1) | 0.664 | 0.807 | 0.334 | 0.130 | 0.144 |
| **CSR-Fusion** | 0.665 | 0.810 | 0.330 | 0.116 | 0.171 |
| CSR, yalnız ortalama (λ = 0) | 0.664 | 0.808 | 0.333 | 0.120 | 0.165 |
| CSR, V-REx tipi amaç | 0.664 | 0.809 | 0.331 | 0.110 | 0.193 |
| CSR, ilk önerilen amaç | 0.665 | 0.810 | 0.329 | 0.113 | 0.180 |
| CSR + α(yaş) | 0.659 | 0.803 | 0.342 | 0.112 | 0.201 |
| *Oracle α (üst sınır)* | *0.657* | *0.799* | *0.348* | *0.110* | *0.215* |

**Tablo 4.** Dış test setine göre R²

| Model | Set 1 | Set 2 | Set 3 | Set 4 | Set 5 | Set 6 |
|---|---|---|---|---|---|---|
| Sadece biliş | 0.215 | 0.244 | 0.495 | 0.294 | 0.390 | 0.372 |
| Sadece MRI | −0.196 | 0.047 | 0.230 | −0.013 | 0.440 | 0.049 |
| Early fusion | 0.134 | 0.262 | 0.515 | 0.284 | 0.477 | 0.351 |
| Stacking | 0.128 | 0.173 | 0.549 | 0.299 | 0.578 | 0.398 |
| Artık füzyonu (α = 1) | 0.144 | 0.262 | 0.507 | 0.284 | 0.431 | 0.375 |
| **CSR-Fusion** | 0.171 | 0.247 | 0.498 | 0.296 | 0.390 | 0.377 |
| CSR + α(yaş) | 0.201 | 0.268 | 0.509 | 0.288 | 0.414 | 0.372 |

![Şekil 1](../reports/csr_fusion/figures/fig1_per_set_r2.png)

**Bulgular:**

- **Bilişsel değişkenler tahmin gücünün neredeyse tamamını taşıyor.** Yalnızca bilişsel model ortalama R² = 0.335'e ulaşırken, yalnızca MRI kullanan model R² = 0.093'te kaldı. MRI modelinin başarısı setler arasında çok değişkendir: Set 5'te R² = 0.440 iken Set 1'de R² = −0.196, yani bu sette hiç tahmin yapmamaktan daha kötü.
- **Ortalama R²'si en yüksek model, projenin önceki baseline'ı olan stacking (0.354).** Ancak bu modelin setler arası SS'si en yüksek olan modeldir (0.188) ve en kötü set R²'si (0.128) yalnızca-biliş modelinin (0.215) belirgin biçimde altındadır. Stacking'in kazancı Set 3 ve Set 5'te yoğunlaşmaktadır. Stacking ayrıca ADHD değişkenini de kullanmaktadır; ADHD'nin bilişsel modele eklendiği ablasyonda bilişsel modelin ortalama R²'si 0.346'ya yükselmiştir (Tablo 7).
- **Önceden belirlenmiş CSR-Fusion yalnızca-biliş modelini geçemedi:** ortalama R² 0.330'a karşı 0.335. Fark, neredeyse tamamen Set 1'den kaynaklanmaktadır (ΔR² = −0.043). Diğer beş sette CSR-Fusion yalnızca-biliş modeline eşit ya da çok az üstündür (ΔR² 0 ile +0.005 arası).

### 3.3 α seçimi

**Tablo 5.** Her dış katmanda iç döngüde seçilen α (CSR + α(yaş) için: a ; b)

| Dışarıda tutulan set | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| CSR-Fusion | 0.69 | 0.08 | 0.12 | 0.24 | 0.00 | 0.34 |
| CSR, yalnız ortalama | 0.77 | 0.32 | 0.35 | 0.40 | 0.23 | 0.56 |
| CSR, V-REx tipi | 0.39 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| CSR, ilk önerilen amaç | 0.57 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 |
| CSR + α(yaş) (a ; b) | 0.70 ; 0.30 | 0.45 ; 0.30 | 0.70 ; 0.50 | 0.70 ; 0.50 | 0.60 ; 0.45 | 0.70 ; 0.50 |
| *Oracle α* | *0.00* | *1.00* | *0.85* | *0.28* | *1.00* | *0.57* |

![Şekil 2](../reports/csr_fusion/figures/fig2_alpha_objective.png)

**Bulgular:**

- **Setler arası transfer başarısız.** Set 1 dışarıda tutulduğunda kalan beş setin iç amaç fonksiyonu MRI düzeltmesini açıkça desteklemiştir: J(α)'nın en küçük değeri α = 0.69'da ve yaklaşık −0.024 olarak bulunmuştur (Şekil 2). Oysa Set 1 için sonradan bakılan en iyi α (oracle) **0**'dır; yani MRI bu sette yalnızca zarar vermektedir.
- **Tersi de görülmüştür.** Oracle α'nın 1 olduğu Set 2 ve Set 5'te, CSR-Fusion temkinli davranarak sırasıyla 0.08 ve 0 seçmiştir.
- **Kararlılık terimi α'yı küçültmektedir.** Kararlılık terimi eklendiğinde (CSR-Fusion, V-REx tipi ve ilk önerilen amaç) seçilen α değerleri yalnız ortalama kullanılan versiyona göre sistematik olarak küçülmüştür. Ancak bu küçülme, Set 1'deki hatalı yüksek α'yı engelleyecek kadar güçlü olmamıştır.
- **α(yaş) uzantısında yaş eğimi her katmanda pozitif seçilmiştir** (b = 0.30–0.50). Yani iç döngü, büyük çocuklarda MRI düzeltmesine daha fazla, küçük çocuklarda daha az ağırlık vermeyi sürekli olarak tercih etmiştir.

### 3.4 MRI'ın artımlı katkısına ilişkin çıkarım

**Tablo 6.** Eşleştirilmiş karşılaştırmalar. ΔR² = aday − referans. GA = güven aralığı.

| Kıyas | Ort. ΔR² | İyileşen set | Bootstrap %95 GA | RE meta ΔR² [%95 GA] | I² | Eşdeğer (±0.01) |
|---|---|---|---|---|---|---|
| Artık füzyonu (α=1) − biliş | −0.001 | 4/6 | [−0.043, 0.031] | 0.007 [−0.017, 0.031] | 0.36 | hayır |
| CSR-Fusion − biliş | −0.005 | 4/6 | [−0.027, 0.006] | 0.003 [−0.000, 0.006]ᵃ | 0.00 | hayır |
| CSR + α(yaş) − biliş | +0.007 | 3/6 | [−0.010, 0.025] | 0.008 [−0.005, 0.021] | 0.24 | hayır |
| CSR + α(yaş) − CSR-Fusion | +0.012 | 4/6 | [−0.003, 0.029] | 0.009 [−0.003, 0.022] | 0.41 | hayır |
| CSR-Fusion − CSR, yalnız ortalama | −0.003 | 2/6 | [−0.009, 0.003] | −0.002 [−0.008, 0.003] | 0.56 | **evet** |
| CSR-Fusion − early fusion | −0.007 | 3/6 | [−0.049, 0.028] | −0.008 [−0.039, 0.023] | 0.72 | hayır |
| CSR-Fusion − stacking | −0.024 | 2/6 | [−0.104, 0.057] | −0.038 [−0.100, 0.024] | 0.78 | hayır |

ᵃ Set 5'te seçilen α = 0 olduğundan iki modelin tahminleri birebir aynıdır. Varyansı sıfır olan bu set meta-analizden çıkarılmıştır. Meta-analiz ters varyansla ağırlıklandırdığı için, örneklemi küçük ve tahmini belirsiz olan Set 1'in (ΔR² = −0.043) ağırlığı düşüktür. Bu nedenle havuzlanmış değer, ağırlıksız ortalamadan (−0.005) daha yüksektir.

![Şekil 3](../reports/csr_fusion/figures/fig3_permutation_null.png)

**Permütasyon testi** (1000 permütasyon):
- **Artık füzyonu (α = 1):** Gözlenen ortalama ΔR² −0.0013. MRI satırları karıştırıldığında beklenen değer −0.0105, yani anlamsız bir düzeltme eklemenin ortalama maliyeti. Gözlenen değer bu null dağılımın üst kısmında yer almakla birlikte istatistiksel olarak anlamlı değildir (tek yönlü p = 0.116).
- **CSR-Fusion:** Gözlenen ΔR² −0.005, null ortalaması −0.0006 (p = 0.981). CSR-Fusion'ın bu veri setinde MRI'dan anlamlı bir kazanç sağladığına dair kanıt yoktur.

**Gürültü kontrolü:** ROI hacimleri Gauss gürültüsüyle değiştirildiğinde CSR-Fusion'ın ortalama ΔR²'si −0.0008 olmuştur (100 tekrarda aralık −0.008 ile +0.006). Dış katmanların %67'sinde α = 0 seçilmiştir. Yöntem, bilgi taşımayan özelliklerde büyük ölçüde "MRI kullanma" kararına geri dönmektedir.

![Şekil 4](../reports/csr_fusion/figures/fig4_delta_r2_forest.png)

### 3.5 Ablasyonlar

**Tablo 7.** Ablasyonlar. Her satırda CSR-Fusion ve yalnızca-biliş modeli aynı ayarla yeniden çalıştırılmıştır.

| Ablasyon | Biliş R² | Artık (α=1) R² | CSR R² | CSR en kötü set | ΔR² (CSR − biliş) | Seçilen α (Set 1…6) |
|---|---|---|---|---|---|---|
| Birincil model | 0.335 | 0.334 | 0.330 | 0.171 | −0.005 | 0.69, 0.08, 0.12, 0.24, 0.00, 0.34 |
| İkinci aşama RF | 0.335 | 0.353 | 0.317 | 0.139 | −0.018 | 1.00, 0.72, 0.00, 0.25, 0.00, 0.49 |
| MRI arındırılmamış | 0.335 | 0.331 | 0.326 | 0.156 | −0.010 | 0.71, 0.00, 0.00, 0.01, 0.00, 0.13 |
| ADHD eklenmiş | 0.346 | 0.348 | 0.344 | 0.181 | −0.002 | 0.71, 0.23, 0.20, 0.28, 0.12, 0.37 |
| Zcomparison çıkarılmış | 0.323 | 0.321 | 0.318 | 0.160 | −0.005 | 0.67, 0.12, 0.10, 0.16, 0.00, 0.33 |
| λ = 0.5 | 0.335 | 0.334 | 0.331 | 0.168 | −0.004 | 0.73, 0.19, 0.22, 0.31, 0.10, 0.43 |
| λ = 2 | 0.335 | 0.334 | 0.329 | 0.176 | −0.006 | 0.63, 0.00, 0.00, 0.12, 0.00, 0.19 |

**Bulgular:**
- Hiçbir ablasyonda CSR-Fusion yalnızca-biliş modelini geçmemiştir.
- **En dikkat çekici ablasyon, ikinci aşamada Random Forest kullanılması.** Bu ayarda α = 1 ile artık füzyonu ortalama R² = 0.353'e ulaşmıştır. Ancak CSR-Fusion, Set 1 dışarıdayken α = 1 seçtiği için en kötü performansı göstermiştir (0.317).
- **Diğer ablasyonlar:** MRI'ın arındırılmaması sonucu kötüleştirmiştir. `Zcomparison`'ın çıkarılması tüm modelleri yaklaşık 0.012 R² düşürmüş, ancak MRI'ın göreli katkısını değiştirmemiştir.
- **Sonuçlar λ'ya duyarlı değildir.** λ = 0.5, 1 ve 2 arasında R² farkı 0.002'nin altındadır.

---

## 4. Tartışma

### 4.1 Ana bulgu: yapısal ROI'ler bilişin ötesinde güvenilir bir katkı sağlamadı

Bu çalışmanın temel sorusu, yedi bölgesel gri madde hacminin bilişsel testlerin açıklayamadığı aritmetik başarı bileşenini görülmemiş veri setlerinde tahmin edip edemeyeceğiydi.

**Cevap, bu veri ve bu özellikler için büyük ölçüde hayırdır.** MRI düzeltmesinin tamamı eklendiğinde (α = 1) ortalama ΔR² −0.001 bulunmuştur. Permütasyon null dağılımına göre bu değer şans düzeyinin biraz üzerindedir (p = 0.116). Rastgele etkiler meta-analizi küçük pozitif bir etki göstermiş (+0.007), ancak güven aralığı sıfırı içermektedir (−0.017 ile +0.031).

Bu sonuç, veri setinin kendi makalesindeki bulguyla çelişmemektedir. Viesel-Nordmeyer ve Prado (2023) [6], aynı örneklemde sol IFG ve MTG hacminin aritmetikle **istatistiksel olarak ilişkili** olduğunu göstermiştir. Bizim sorumuz ise farklıdır: bu ilişkinin bilişin ötesinde **tahmine** dönüşüp dönüşmediği ve farklı bir sete **genellenip genellenmediği**.

Keşifsel bir hesaplama, katkının üst sınırının küçük olması gerektiğini göstermektedir. Örneklem içi kısmi korelasyonlar yaklaşık 0.11'dir; bu değerden elde edilebilecek artımlı R² en fazla yaklaşık 0.11² × (1 − 0.35) ≈ 0.008 olabilir. Altı setlik bir dış doğrulamada bu büyüklükte bir etkiyi sıfırdan ayırt etmek zordur.

### 4.2 CSR-Fusion neden yalnızca-biliş modelini geçemedi?

CSR-Fusion'ın temel varsayımı, MRI düzeltmesinin **eğitim setleri arasında** kararlı olmasının **yeni bir sette** de işe yarayacağının iyi bir göstergesi olduğudur. Sonuçlar bu varsayımın bu veride geçerli olmadığını göstermektedir:

- **Set 1 dışarıda tutulduğunda yöntem yanıldı.** Kalan beş setin hepsi MRI'ı desteklediği için yöntem yüksek bir α (0.69) seçmiştir. Oysa Set 1'de MRI yalnızca zarar vermektedir (oracle α = 0).
- **Set 1 diğer setlerden birçok açıdan ayrılıyor.** En genç (ortalama 8.5 yaş) ve Fransız olan bu sette tüm katılımcılar ADHD = "yes" olarak kodlanmıştır. Tek bir set üzerinden bu etkenleri birbirinden ayırmak mümkün değildir.
- **Daha genel sorun:** Etiketsiz bir test setinde, global ve tek bir α'nın o sete özgü bir zararı önceden bilmesi mümkün değildir.

Kararlılık terimi, beklendiği yönde çalışmıştır: seçilen α'ları küçültmüştür. Ancak yalnız-ortalama sürümüyle CSR-Fusion arasındaki fark ±0.01 eşdeğerlik marjının içindedir (Tablo 6). Bu nedenle **bu veri setinde zarar-duyarlı kararlılık teriminin ek bir yarar sağladığı gösterilememiştir**.

Bu bulgu, yöntemin yapısını değil, bu verideki **setler arası değiştirilebilirlik (exchangeability)** varsayımının ihlalini yansıtmaktadır. Grup bazlı sağlam optimizasyon yöntemleri [8, 10] de aynı sınırlamaya tabidir: yalnızca eğitimde görülen grupların karışımına karşı sağlamlık sağlayabilirler.

### 4.3 Yaşa bağlı ağırlık: keşifsel bir ipucu

α'nın yaşa bağlı olmasına izin verildiğinde, iç döngü her katmanda pozitif bir yaş eğimi seçmiştir: büyük çocuklarda MRI'a daha fazla güvenilmiştir. Bu uzantı:
- CSR-Fusion'a göre ortalama +0.012 ΔR² sağlamış ve 6 setin 4'ünde iyileşme göstermiştir,
- Set 1'deki kaybı −0.043'ten −0.013'e indirmiştir,
- yalnızca-biliş modeline göre ortalama +0.007 ΔR² sağlamıştır.

Ancak güven aralıklarının tamamı sıfırı içermektedir. Ayrıca yaş fikri, aynı veri üzerindeki keşifsel pilottan (`src/page_pilot.py`) türetilmiştir. Bu nedenle bulgu bir **sonuç değil, bağımsız veride sınanması gereken bir hipotezdir**. Yaş, bu veride set, ülke ve test türüyle karışık olduğundan, gözlenen örüntü gelişimsel bir etki kadar site farkı da olabilir. Bu ikisini ayırmak için yaş etkisinin set içinde de (örneğin setlerin medyan yaşa göre bölünmesiyle) gösterilmesi gerekir.

### 4.4 Stacking baseline'ı hakkında

Ortalama R² açısından en iyi model, projenin önceki stacking baseline'ı olmuştur (0.354). Bu sonuç iki nedenle dikkatli yorumlanmalıdır:

1. **Kazanç birkaç sette yoğunlaşıyor ve kararsız.** Kazancın büyük kısmı Set 3 ve Set 5'ten gelmekte, en kötü set R²'si ise (0.128) yalnızca-biliş modelinin (0.215) çok altında kalmaktadır. Bir modelin yeni bir veri setinde nasıl davranacağı önceden bilinmediğinde, ortalama başarı kadar en kötü durum da önemlidir.
2. **ADHD değişkenini kullanıyor.** Bu değişken Set 1–2'de sabittir ve kısmen set bilgisi taşımaktadır. Bilişsel modele ADHD eklendiğinde ortalama R² 0.335'ten 0.346'ya yükselmiştir; bu artış, stacking'in kazancının bir bölümünü açıklamaktadır.

### 4.5 Referans çalışmayla ilişkisi

Ataş (2023) [1] ile sayısal bir karşılaştırma yapılamamıştır. Bunun üç nedeni vardır:
- hedef değişken farklıdır (referans çalışmada akademik başarı sınıfları, bizde sürekli aritmetik puanı),
- veri seti tam olarak bilinmemektedir,
- referans çalışmanın doğrulama tasarımı makalenin tam metni olmadan değerlendirilememiştir.

Bu çalışmanın referans çalışmadan yöntemsel olarak ayrıldığı iki nokta vardır:
1. MRI'ı bilişsel modelin artığına uygulanan bir düzeltme olarak ele almak ve bu düzeltmenin ağırlığını açıkça kalibre etmek,
2. değerlendirmeyi rastgele bölme yerine tam iç içe leave-one-set-out ile yapmak.

### 4.6 Sınırlılıklar

1. **İstatistiksel güç düşük.** Yalnızca altı bağımsız set vardır. Hem α seçimi (beş iç set) hem de setler arası çıkarım bu nedenle sınırlıdır.
2. **Hedef değişken set içinde z-skorlanmıştır.** Bu dönüşüm her setin tamamı kullanılarak veri sağlayıcı tarafından yapılmıştır. Test setinin etiket ortalaması ve SS'si dolaylı olarak bilinmektedir. Bu durum tüm modelleri eşit etkiler, ancak mutlak R² değerlerinin yorumunu sınırlar.
3. **Set, yaş, ülke, aritmetik testi ve ADHD kodlaması birbirine karışıktır.** Setler arası farkların nedeni belirlenemez.
4. **MRI özellikleri yalnızca yedi a priori ROI'den oluşmaktadır.** Voxel düzeyinde veya ağ tabanlı özellikler incelenmemiştir. Aynı verinin bir kısmı üzerinde voxel tabanlı tahmin çalışmaları zaten yayımlanmıştır.
5. **Veri kesitseldir.** "Gelecekteki başarının tahmini" iddiası yapılamaz.
6. **Bulgular keşifseldir.** Analiz planı kod çalıştırılmadan önce sabitlenmiş olsa da, veri seti daha önce bir pilot çalışmada incelenmiştir. Ayrıca bir istatistiksel hata düzeltmesi yapılmıştır: varyansı sıfır olan setin meta-analizden çıkarılması (bkz. Tablo 6 notu).
7. **Görüntü düzeyinde tekrar katılımcı kontrolü yapılmamıştır.** Aynı çocuğun iki farklı sette yer almadığı görüntü benzerliğiyle kontrol edilmemiştir; MRI arşivleri bu analizin yapıldığı bilgisayarda bulunmamaktadır.
8. **Referans çalışma tam olarak değerlendirilmemiştir.** Ataş (2023) çalışmasının tam metni okunmamıştır.

### 4.7 Gelecek çalışmalar

1. **α(yaş) uzantısını bağımsız bir pediatrik kohortta test etmek.** Hipotez ve analiz planı önceden kaydedilmelidir (preregistration).
2. **Yaş etkisini set içinde sınayarak gelişimsel etkiyi site etkisinden ayırmak.**
3. **ComBat [13] gibi uyumlaştırma yöntemlerini katman içinde uygulayıp setler arası değiştirilebilirliğin artıp artmadığını incelemek.**

---

## 5. Sonuç

Bu çalışmada, yapısal MRI'ın aritmetik başarı tahminine bilişsel testlerin ötesinde yaptığı katkıyı ölçmek için CSR-Fusion çerçevesi önerilmiş ve 536 çocuktan oluşan altı bağımsız veri setinde tam iç içe leave-one-set-out ile değerlendirilmiştir. Bulgular dört noktada özetlenebilir:

1. **Bilişsel testler aritmetik başarının açıklanabilen varyansının neredeyse tamamını taşımaktadır.** Yalnızca-biliş modeli ortalama R² = 0.34'e ulaşmış ve setler arasında en kararlı model olmuştur.
2. **Yedi bölgesel gri madde hacmi bilişin ötesinde güvenilir bir tahmin katkısı sağlamamıştır.** Permütasyon testinde p = 0.12, meta-analitik ΔR² = 0.007 bulunmuş ve güven aralığı sıfırı içermiştir.
3. **Önceden belirlenen CSR-Fusion yalnızca-biliş modelini geçememiştir.** Bunun nedeni, eğitim setlerinde gözlenen MRI kararlılığının en genç çocuklardan oluşan Set 1'e aktarılamamasıdır.
4. **α'nın yaşa bağlı olmasına izin vermek bu kaybı büyük ölçüde azaltmıştır.** Bu uzantı, bağımsız veride test edilmesi gereken keşifsel bir hipotez olarak önerilmektedir.

**Yöntemsel ders:** Çok merkezli nörogörüntüleme çalışmalarında bir modalitenin "ek değerini" iddia etmek için rastgele çapraz doğrulama yeterli değildir. Ortalama başarının yanında setler arası en kötü durum performansı ve görülmemiş bir sete genelleme de raporlanmalıdır.

---

## Kaynaklar

1. Ataş, P. K. (2023). Evaluate student achievement by classifying brain structure and its functionality with novel hybrid method. *Neural Computing and Applications*, 36, 3357–3368. https://doi.org/10.1007/s00521-023-09031-9
2. Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259.
3. Breiman, L. (1996). Stacked regressions. *Machine Learning*, 24(1), 49–64.
4. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
5. Copas, J. B. (1983). Regression, prediction and shrinkage. *Journal of the Royal Statistical Society: Series B*, 45(3), 311–335.
6. Viesel-Nordmeyer, N., & Prado, J. (2023). Arithmetic skills are associated with left fronto-temporal gray matter volume in 536 children and adolescents. *npj Science of Learning*, 8. https://doi.org/10.1038/s41539-023-00201-x
7. Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68.
8. Krueger, D., Caballero, E., Jacobsen, J.-H., Zhang, A., Binas, J., Zhang, D., Le Priol, R., & Courville, A. (2021). Out-of-distribution generalization via risk extrapolation (REx). *Proceedings of the 38th International Conference on Machine Learning (ICML)*.
9. Nakai, T., Tirou, C., & Prado, J. (2024). From brain to education through machine learning: Predicting literacy and numeracy skills from neuroimaging data. *Imaging Neuroscience*, 2, 1–24. https://doi.org/10.1162/imag_a_00219
10. Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). Distributionally robust neural networks for group shifts. *International Conference on Learning Representations (ICLR)*.
11. Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107.
12. DerSimonian, R., & Laird, N. (1986). Meta-analysis in clinical trials. *Controlled Clinical Trials*, 7(3), 177–188.
13. Fortin, J.-P., Cullen, N., Sheline, Y. I., Taylor, W. D., Aselcioglu, I., Cook, P. A., … Shinohara, R. T. (2018). Harmonization of cortical thickness measurements across scanners and sites. *NeuroImage*, 167, 104–120.


## Ek A. Yeniden üretilebilirlik

Kod ve sonuçlar https://github.com/EmirhanSelcen/child-brain-hybrid adresindedir. Tüm sonuçlar sabit bir tohumla (42) aşağıdaki komutlarla yeniden üretilebilir. Python 3.12, sürümler `requirements.txt` dosyasındadır.

1. Sızıntı kontrolü (yaklaşık 1 dakika):

```powershell
.\.venv\Scripts\python.exe src\csr_fusion.py --shuffle-target
```

2. Ana analiz, testler ve ablasyonlar (yaklaşık 4 dakika):

```powershell
.\.venv\Scripts\python.exe src\csr_fusion.py
```

3. Şekiller:

```powershell
.\.venv\Scripts\python.exe src\plot_csr.py
```

Çıktı dosyaları (`reports/csr_fusion/`):
- `csr_report.json`: özet, seçilen α'lar, karşılaştırmalar, permütasyon, ablasyonlar
- `per_set_metrics.csv`: model × set metrikleri
- `predictions.csv`: her çocuk için tüm modellerin dış katman tahminleri
- `figures/`: Şekil 1–4
