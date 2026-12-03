# Novel yöntem beyin fırtınası (oturum kaydı)

- **Tarih:** 2026-10-22
- **Yöntem:** `scientific-brainstorming` (K-Dense) iş akışı ve `novelty-assessment` (lingzhi227) kuralları.
- **Karar:** Ekim'deki karar PAGE idi (bkz. §8). Ekip Aralık 2026'da **CSR-Fusion**'ı seçti; güncel yöntem ve sonuçlar için `docs/CSR-Fusion_rapor.md`. Bu doküman ve PAGE pilotu (§10) keşifsel geçmiş olarak tutuluyor.
- **Durum:** Keşif aşaması. Aşağıdaki veri bulguları fikirler üretilmeden *önce* görüldü. Bu yüzden aynı veri üzerinde yapılacak testler **keşifsel (exploratory)** sayılmalıdır. Doğrulayıcı (confirmatory) bir test için hipotezler önceden yazılmalıdır.

## 1. Odak soru ve kapsam

**Odak soru:** Ataş (2023) çalışmasına *ruh olarak benzeyen* ama onu kopyalamayan, savunulabilir ve yeni bir hibrit ML yöntemi ne olabilir? Hibritten kastımız kümeleme + RF + LR + ensemble gibi bir birleşim.

Yöntem şu koşulları sağlamalı:
- 536 çocuklu, 6 setlik yapısal MRI + bilişsel veri üzerinde uygulanabilir olmalı.
- Leave-one-set-out (LOSO) ile doğrulanabilir olmalı.
- İki öğrenci tarafından birkaç haftada, laptop CPU'su ile yapılabilir olmalı.

**Kapsam dışı:** fMRI (elimizde yok), yeni veri toplama, GPU gerektiren derin öğrenme, bireysel çocuk için tanı/tarama aracı.

## 2. Veri bulguları (keşifsel)

Ham hesaplama `participants.csv` üzerinde yapıldı; script `scratchpad/grounding.py`, repoya eklenmedi.

| Özellik seti (LOSO, 6 katman ortalaması) | Ridge R² | RF R² |
|---|---|---|
| Sadece demografi (yaş, cinsiyet, ADHD) | 0.016 | 0.002 |
| Sadece MRI (7 GMV + TIV + demografi) | 0.023 | 0.138 |
| Sadece biliş (4 Z skor + demografi) | 0.317 | 0.349 |
| Hepsi (mevcut baseline özellikleri) | 0.315 | 0.355 |

- **MRI'ın bilişin üzerine katkısı neredeyse sıfır.** Ridge'de ΔR², tutulan sete göre −0.098 (Set 1) ile +0.040 (Set 5) arasında değişiyor. Mevcut "hybrid stacking" sonucu esas olarak bilişsel değişkenlerden geliyor.
- **Kısmi korelasyonlar** (yaş, TIV, cinsiyet ve biliş kontrol edildiğinde): sol IFG +0.106, sol MTG +0.106, diğer ROI'ler yaklaşık 0. Bu, veri setinin kendi makalesindeki "sol fronto-temporal" bulgusuyla tutarlı.
- **Setler arası heterojenlik güçlü.** Sol IFG ile aritmetik arasındaki korelasyon Set 1'de −0.10 (en genç set, ort. 8.5 yaş, Fransa), Set 5'te +0.48 (ort. 11.2 yaş, ABD, CMAT testi).
- **Hedef değişken her set içinde z-skorlanmış** (her setin ortalaması 0, SS 1). Model setler arası düzey farkını öğrenemez, sadece set içi sıralamayı öğrenir.
- **Veri uyarıları:**
  - `ADHD` değişkeni Set 1–2'de %100 "yes". Bu değişken set ve ülke ile karışık (aliased); anlamı da belirsiz.
  - Yaş, set, ülke ve test türü birbirine karışık (confounded).
  - `Zcomparison` aritmetikle yapısal olarak örtüşebilir; modeller onunla ve onsuz raporlanmalı.

## 3. Bağımsız fikir turu

Birbirini görmeyen üç bakış açısıyla, literatüre bakmadan önce üretildi.

**Köken:** Hepsi "AI-assisted, independent round". Katılımcılar insan değil, farklı uzman rolündeki AI ajanlarıdır. Bu yüzden fikirlerin birbirine benzemesi (homojenleşme) riski vardır.

| ID | Fikir | Küme |
|---|---|---|
| P01-1 | Yumuşak alt tip karışımı-uzmanları (GMM → küme-özel ridge/L1-LR, posterior ağırlıklı) | C1 |
| P02-3 | Sözel ve nicel "rota" kümeleri (bilişsel profil) → rotaya özel ROI modelleri | C1 |
| P02-1 | Yaşa göre kapılanan beyin–davranış bağı (yaş spline × ROI, ya da yaş kapılı 2 uzman) | C2 |
| P01-2 | Yaş moderatörlü lineer model ağacı / forest | C2 |
| P01-3 | Artımlı geçerlilik: biliş modeli → MRI residual öğrenici + permütasyon/TOST/meta-analitik τ² | C3 |
| P02-4 | Residual üzerinde voxelwise yapısal CPM | C3 / C6 |
| P03-1 | Group-DRO stacking (en kötü sete göre meta-ağırlık) | C4 |
| P01-5 | Set-değişmez özellik öğrenme (anchor regression / ICP) | C4 |
| P03-3 | Etiketsiz domain-shift skoruyla MRI uzmanını aç/kapa | C4 |
| P03-5 | Set içi ordinal/sıralama + değişmezlik cezası | C4 |
| P03-2 | Rastgele eğimli hiyerarşik model + set düzeyi tahmin aralığı | C5 |
| P03-4 | Grup-konformal seçici "düşük başarı" bayrağı (çekimser kalabilen) | C5 |
| P02-2 | Normatif sapma / beyin-yaşı farkı özellikleri | C6 |
| P01-4 | Voxel haritalarından veri güdümlü parselasyon + stabilite seçimi | C6 |
| P02-5 | Bireysel morfometrik benzerlik ağları | C6 |

**Kümeler:**
- **C1:** alt tip ile kapılanan uzmanlar
- **C2:** yaşa bağlı MRI etkisi
- **C3:** MRI'ın artımlı değeri
- **C4:** setler arası sağlamlık
- **C5:** belirsizlik ve heterojenlik
- **C6:** zengin MRI temsilleri

## 4. Puanlama kriterleri

Kriterler adaylar görülmeden önce sabitlendi.

| Kriter | Ağırlık | 1 = | 5 = |
|---|---|---|---|
| Yenilik (belgelenmiş aramaya göre) | 3 | aynı yöntem bu alanda yayımlanmış | ≥3 turda orta üstü çakışma yok |
| Bilgi değeri (sonuç null olsa bile) | 3 | sadece bir skor | mekanizmaları ayırt eder, null'u da yayımlanabilir |
| Fizibilite | 2 | yeni veri / GPU / aylar | mevcut sklearn hattının uzantısı |
| Titizlik (sızıntı, karıştırıcı, 6 set istatistiği) | 2 | sızıntıya açık | dürüst test planı var |
| Referansa benzerlik (hoca şartı) | 2 | ilgisiz | küme + ensemble hibrit fikrinin üzerine kurulu |
| Beklenen tahmin kazancı | 1 | yok / kötü | büyük |

**Kapılar** (formülün dışında tutulur, düşük puanla telafi edilemez):
- **G1 – Veri:** Sadece yapısal MRI ve tablo verisi kullanılabilir.
- **G2 – Sızıntı:** Her öğrenilen adım her LOSO katmanında sadece eğitim setlerinde fit edilmeli.
- **G3 – Bütünlük:** Ataş'ın yöntemi kendi yöntemimiz gibi sunulamaz; "ilk" iddiası arama yapılmadan kullanılamaz.
- **G4 – Etik:** Çalışma bireysel tarama aracı olarak değil, grup düzeyi araştırma olarak çerçevelenmeli.

## 5. Literatür taraması

**Arama kaydı:**
- 3 tur, yaklaşık 27 sorgu.
- OpenAlex üzerinden; Semantic Scholar API anahtar olmadığı için 429 hatası verdi.
- Veri seti makalesine (Viesel-Nordmeyer & Prado 2023) atıf yapan 9 çalışma tek tek kontrol edildi.
- **Sınırlar:** Sadece başlık ve özetlere bakıldı, tam metin okunmadı. Google Scholar ve PubMed taranmadı. Ataş (2023) paywall'lı olduğu için tam metnine ulaşılamadı.
- **Not:** Bu aramada bulunamamak, bir fikrin daha önce hiç çalışılmadığı anlamına gelmez.

| Küme | En yakın bulunan çalışmalar | Çakışma | Durum |
|---|---|---|---|
| C6 voxel/benzerlik | (1) "Structural and transcriptional signatures of arithmetic abilities in children", *npj Sci Learn* 2024 ([doi](https://doi.org/10.1038/s41539-024-00270-6)): GMV'den CV'li tahmin, CMAT. (2) "Brain markers of subtraction and multiplication skills in childhood… individualized structural similarity", *Cereb Cortex* 2024 ([doi](https://doi.org/10.1093/cercor/bhae374)): 132 çocuk, 8–15 yaş. Bu büyük ihtimalle bizim Set 3 (ds001486). | **Yüksek** | **Elendi**: aynı veri, aynı fikir |
| C2 yaş moderatörü | "The role of age in the relationship between brain structure and cognition: moderator or confound?", *Cereb Cortex* 2026 ([doi](https://doi.org/10.1093/cercor/bhag024)). Yaş gruplarına göre ayrı modeller; ama yetişkinlerde, UK Biobank, genel biliş üzerine. | Orta | Fikir benzer; alan, popülasyon ve hedef farklı |
| C1 profil kümeleme | Astle ve ark., "Remapping the cognitive and neural profiles of children who struggle at school", *Dev Sci* 2018 ([doi](https://doi.org/10.1111/desc.12747)). Bilişsel profil kümeleri ile beyin yapısı ilişkisi; ama kümeler tahmin uzmanlarını kapılamak için kullanılmıyor. | Orta | Kümeleyip sonra kapılı uzman kullanma fikrine rastlanmadı |
| C3 artımlı değer | "Is there any incremental benefit to conducting neuroimaging… ADHD… machine learning", *Dev Cogn Neurosci* 2021 ([doi](https://doi.org/10.1016/j.dcn.2021.100966)). Benzer çerçeve; ama ADHD tanısı üzerine. | Orta | Aritmetik ve çok setli LOSO için bulunamadı; çerçeve ise yaygın |
| C4 sağlamlık | Çok merkezli ComBat ve OOD derin öğrenme çalışmaları var. Group-DRO stacking ya da anchor regression ile beyin–davranış tahmini bulunamadı. | Düşük–orta | ML'de bilinen yöntem, bu alanda uygulaması bulunamadı |
| C5 konformal | Alzheimer alanında konformal çalışmalar var; çocuklarda akademik başarı için bulunamadı. | Düşük | Uygulama yeniliği |
| Genel çerçeve | "From brain to education through machine learning", *Imaging Neurosci* 2024 ([doi](https://doi.org/10.1162/imag_a_00219)). Okuma-yazma ve sayısal beceri tahmini üzerine bir derleme; algoritmalar ve beyin devreleri çalışmalar arasında çok değişken. | — | Related Work için temel kaynak |

## 6. Puanlar

Puanlar tek bir değerlendirici (AI) tarafından verildi. Skor 0–100 arası; formül: Σ ağırlık × (puan−1)/4.

| Aday | Yen. | Bilgi | Fiz. | Titiz. | Ref. | Kazanç | Skor | Not |
|---|---|---|---|---|---|---|---|---|
| **A. Profil kümeli kapılı uzmanlar (C1)** | 3 | 4 | 5 | 3 | 5 | 2 | **69** | Hocanın şartına en uygun aday |
| D. Group-DRO / değişmez stacking (C4) | 4 | 3 | 4 | 4 | 4 | 2 | 65 | |
| B. Yaşa kapılı MRI etkisi (C2) | 3 | 4 | 5 | 3 | 3 | 3 | 63 | Yaş ve set karışık |
| C. Artımlı geçerlilik (C3) | 2 | 5 | 5 | 5 | 2 | 1 | 63 | Tek başına yeni değil; en iyi **doğrulama çerçevesi** |
| E. Grup-konformal seçici (C5) | 4 | 3 | 5 | 4 | 2 | 1 | 60 | |
| G. Normatif sapma (P02-2) | 3 | 4 | 3 | 2 | 2 | 2 | 46 | Site etkisi deviasyonları şişirir |
| F. Voxel / benzerlik (C6) | 1 | 3 | 3 | 3 | 3 | 2 | 37 | **G3 yenilik kapısından geçemedi** |

Skorlar bir karar aracıdır, sonucu belirlemez.

## 7. Eleştirel inceleme (kısa liste)

**A. Profil kümeli kapılı uzmanlar**
- **Bu fikri yanlış gösterecek gözlem:**
  - Kümeler katmandan katmana kararsız çıkarsa (ARI < 0.5),
  - ya da kümeler aslında seti, yaşı veya genel zekâyı (g) yeniden üretiyorsa,
  - ya da küme-özel MRI eğimleri birbirinden farklı çıkmazsa.
- **Alternatif açıklama:** Kümeler arasındaki farklar gerçek alt tiplerden değil, test türünden (WJ-III / CMAT) kaynaklanabilir.
- **Önlemler:**
  - Kümeleme sadece **arithmetic hariç** ve yaşa göre residualize edilmiş bilişsel profil üzerinde yapılmalı.
  - Uzmanlar global modele doğru güçlü biçimde küçültülmeli (shrinkage).
  - Küme–set çapraz tablosu raporlanmalı.

**B. Yaşa kapılı etki**
- **Ana risk:** Set 1 hem en genç, hem Fransız, hem de WJ testi kullanan set. Gözlenen etki yaştan değil set farkından gelebilir.
- **Zorunlu kontrol:** Yaş etkisi **set içinde** de görülmeli (her seti medyan yaştan ikiye bölerek).

**D. Group-DRO**
- **Risk:** İç döngüde sadece 5 grup var; minimax ağırlıklar gürültülü çıkar.
- **Önlem:** Ağırlıklar eşit ağırlığa doğru düzenlileştirilmeli.
- **Null senaryosu:** Ağırlıklar tamamen bilişe çökebilir. Bu da kendi başına bilgilendirici bir sonuç.

## 8. Karar: PAGE

**Çalışma adı:** *Phenotype- and Age-Gated Hybrid Ensemble* (PAGE). Aday A ile B'nin birleşimi, doğrulaması C ve D'nin ölçütleriyle yapılıyor.

1. **Biliş uzmanı:** Bilişsel değişkenler ve demografi üzerinde RF ve LR/Ridge modelleri.
2. **MRI residual uzmanları:** Biliş uzmanının katman-dışı (out-of-fold) residualleri üzerinde 7 ROI ile kurulan küçük Ridge ve RF modelleri.
3. **Kapı (gate):**
   - Bilişsel profil üzerinde GMM ile yumuşak kümeleme (arithmetic hariç).
   - Bu küme olasılıkları ve yaş, MRI uzmanının *hangi çocukta ne kadar* kullanılacağını belirleyen lojistik bir kapıya girdi olur.
   - Tüm kapı parametreleri iç LOSO ile öğrenilir.
4. **Doğrulama:**
   - Dış LOSO.
   - Birincil ölçütler: set başına R² ortalaması ve **en kötü set R²'si**.
   - Çıkarım: çocuk düzeyinde eşleştirilmiş kayıp farkı ile mixed model ve küme bootstrap.
   - MRI'ın katkısı için set içinde permütasyon testi.
   - Karşılaştırma tabanları: sadece-biliş, sadece-MRI, düz stacking ve kapısız MoE.

**Referansla ilişkisi:** Ataş'taki "kümeleme + RF + LR + ensemble" öğelerini koruyor. Fark şurada: kümeleme bir sınıflandırıcı üyesi değil, **beyin bilgisinin nerede işe yaradığını seçen bir kapı** olarak kullanılıyor.

**Yenilik iddiası (temkinli):** Sınırlı aramamızda bu birleşime orta üstü çakışan bir çalışma bulunamadı. Ama bu bir **uygulama + kombinasyon yeniliğidir**, yeni bir algoritma değildir. "Dünyada ilk" denmemeli.

**Bilgi değeri null sonuçta da var:** Kapı MRI'ı hep kapatırsa, bu "yapısal ROI'ler bu yaş aralığında bilişin ötesinde aritmetiği açıklamıyor" sonucunu titiz bir biçimde gösterir.

## 9. Sonraki adımlar

1. **Ataş (2023) tam metnini alın.** E bölümündeki "yazarın iddia ettiği yenilik" yazılmadan bizim yeniliğimiz kesinleşemez. Ataş da kümeleme ile kapılama yapıyorsa A/PAGE'in yenilik puanı düşer.
2. **PAGE'i dondurun.** Pilotta üç sürüm denendi (§10). Bundan sonra ayar yapılmayacak; rapor bu sürümle yazılacak. Aksi halde sonuç "en iyisi seçildi" eleştirisine açık olur.
3. **Literatür taramasını genişletin.** En az 3 tur daha, Google Scholar ve PubMed üzerinde, tam metinlerle.

## 10. Pilot sonuçları (keşifsel)

Kod: `src/page_pilot.py`. Çıktılar: `reports/page_pilot/`. Doğrulama: dış LOSO, 6 set.

**Sızıntı kontrolü** (`--shuffle-target`, hedef set içinde karıştırıldı): Bütün modellerde R² ≈ 0 çıktı (−0.02 ile +0.004 arası). Bu koşulda kapı MRI'ı kapalı tutuyor. Pipeline'da sızıntı görünmüyor.

| Model | Ort. R² | SS | En kötü set R² | BA (eşiklenmiş) |
|---|---|---|---|---|
| Baseline hybrid stacking | 0.354 | 0.189 | 0.127 | 0.517 |
| Residual, kapısız (g=1) | 0.354 | 0.173 | 0.115 | 0.518 |
| Early fusion | 0.350 | 0.146 | 0.142 | 0.511 |
| Sadece biliş | 0.346 | 0.110 | **0.224** | 0.502 |
| **PAGE** | 0.345 | 0.113 | **0.206** | 0.506 |
| Sadece yaş kapısı | 0.341 | 0.117 | 0.198 | 0.503 |
| Sabit kapı | 0.334 | 0.128 | 0.151 | 0.499 |
| Sadece küme kapısı | 0.332 | 0.133 | 0.136 | 0.499 |

**Bulgular:**
1. **Ortalama doğrulukta fark yok.** PAGE − biliş: ΔR² = −0.001, set-bootstrap %95 GA [−0.017, 0.009]. PAGE − stacking: ΔR² = −0.009, GA [−0.072, 0.042]. Hiçbir karşılaştırma anlamlı değil.
2. **PAGE'in katkısı sağlamlıkta.** MRI kullanan modeller arasında en kötü sette en iyi sonucu PAGE veriyor (stacking 0.127'ye karşı 0.206) ve setler arası SS'si daha düşük. Sabit kapı Set 1 tutulduğunda MRI'ı %70 açıyor ve o sette zarar görüyor. PAGE ise yaş terimi sayesinde Set 1'de kapıyı 0.13'e indiriyor. Bu, en genç çocuklarda MRI'ın daha az kullanılması gerektiği hipoteziyle aynı yönde (PAGE'e karşı sabit kapı: 6 setin 5'inde iyileşme, ΔR² +0.011, ama GA 0'ı içeriyor).
3. **Kümeler kararlı ama tek başına işe yaramıyor.** Her katmanda K=2 seçildi, ARI ort. 0.84. Muhtemelen genel yetenek düzeyini ayırıyor. Sadece küme kapısı sabit kapıdan iyi değil; işi yaş terimi yapıyor.
4. **Yapısal ROI'ler bilişin üzerine güvenilir bir katkı yapmıyor.** Doğrudan eğitilmiş stacking sınıflandırıcısının BA'sı 0.553; eşiklenmiş regresyon BA'ları bunun altında kalıyor.

**Pilotta denenen sürümler:**
1. Ceza 0.01 ve kapı önceliği 0.5: sızıntı kontrolünde kapı 0.45'te kaldı. Hatalı bulundu.
2. Kapı önceliği "MRI %5 açık" olarak değiştirildi; gerçek veride kapı hiç açılmadı.
3. Ceza katsayısı iç LOSO ile seçildi. **Rapordaki sürüm budur.**

**Sonuç:** PAGE doğruluğu artırmıyor. Ama MRI'ı bu verinin desteklediği ölçüde, yani yaşa bağlı ve temkinli kullanıyor; görülmemiş bir sette MRI'ın zarar vermesini büyük ölçüde engelliyor. Raporun ana iddiası bu olmalı.

## Kullanılan araçlar

- Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents.* arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065. (Künye skill dosyasından alındı; arXiv kaydı bu oturumda doğrulanamadı.)
- lingzhi227/agent-research-skills: `novelty-assessment`, `idea-generation` (değerlendirme kuralları).
