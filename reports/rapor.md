# Sosyal Medyada Duygu ve Gündem Analizi: Klasik Modeller, BERTurk ve LLM'lerin Gürültüye Dayanıklılık Karşılaştırması

**Proje 5.5 — Metin Sınıflandırma**

| Ad Soyad | Öğrenci No | Rol |
|---|---|---|
| Sude Erol | 2309111107 | Ekip lideri |

> **Taslak notu.** Yöntem bölümleri koddaki ayarlarla birebir uyumludur. `[DOLDURULACAK]` ile işaretli yerler, deneyler tam veriyle çalıştırıldıktan sonra `reports/sonuclar.md` dosyasındaki sayılarla doldurulmalıdır. Bütün sayılar o dosyadan alınır, elle hesaplanmaz.

---

## Özet

Bu çalışmada kısa, gürültülü ve gayriresmî Türkçe sosyal medya metinleri **olumlu / olumsuz / nötr** olarak sınıflandırılmıştır. Üç model ailesi aynı sabit veri bölünmesi üzerinde karşılaştırılmıştır:

1. TF-IDF tabanlı klasik modeller (Multinomial NB, Bernoulli NB, LinearSVC),
2. ince ayarlı BERTurk,
3. ince ayar yapılmadan zero-shot ve few-shot kullanılan bir büyük dil modeli (Claude).

Modellerin dayanıklılığı beş tür kontrollü gürültüye karşı ölçülmüştür: yazım hatası, Türkçe karakter kaybı, argo/kısaltma, harf uzatma ve emoji silme. Aileler doğruluğun yanında eğitim süresi, çıkarım hızı ve API maliyetiyle de karşılaştırılmış, hatalı örnekler metin özelliklerine göre incelenmiştir. Ayrıca eşleştirilmiş bir ironi test setiyle modellerin yüzeydeki kelimelere ne kadar dayandığı incelenmiştir. Modeller arasındaki farkların anlamlılığı McNemar testi (Holm düzeltmesiyle) ve eşleştirilmiş bootstrap güven aralıklarıyla sınanmıştır. Ek görev olarak klasik modeller TTC-3600 haber konu sınıflandırma veri setinde de karşılaştırılmıştır. Bu görevde en iyi sonuç LinearSVC ile elde edilmiştir (test Macro-F1 = 0,938).

`[DOLDURULACAK: duygu analizinde en iyi model ve Macro-F1; gürültüye en dayanıklı aile; ironi testinin ana bulgusu — 2-3 cümle]`

## 1. Giriş

Sosyal medya metinleri kısa, gayriresmî ve gürültülüdür. Yazım hataları sık görülür. Klavye kısıtları ya da alışkanlık nedeniyle Türkçe karakterler düşürülür ("güzel" yerine "guzel"). Vurgu için harfler uzatılır ("çooook"), emoji kullanılır, ironi yapılır. Temiz veride iyi sonuç veren bir modelin bu koşullarda ne kadar bozulduğu, gerçek kullanım açısından en az ilk başarı kadar önemlidir.

Bu proje üç soruya yanıt arar:

- **S1.** Klasik modeller, ince ayarlı bir Türkçe dil modeli (BERTurk) ve ince ayarsız bir büyük dil modeli aynı test kümesinde nasıl karşılaştırılır? Farklar istatistiksel olarak anlamlı mı?
- **S2.** Her model ailesi hangi gürültü türüne karşı kırılgandır?
- **S3.** Modeller, olumlu kelimelerle kurulmuş ironik cümleleri doğru sınıflandırabiliyor mu? Yanıldıklarında hata türleri aileler arasında farklı mı?
- **S4.** İnce ayarlı model (BERTurk) ile ince ayarsız LLM arasında doğruluk, hız ve maliyet dengesi nasıldır?

## 2. Veri

### 2.1 Duygu analizi

- **Kaynak:** Hugging Face'teki `winvoker/turkish-sentiment-analysis-dataset` veri seti, üç sınıf.
- **Bölünme:**
  - Her sınıftan en fazla 10.000 örnek dengeli olarak seçilir.
  - Örnekler katmanlı olarak %80 eğitim ve %20 test şeklinde ayrılır (tohum 42).
  - Eğitim kümesi ayrıca 5 katmana bölünür. Bütün modellerin çapraz doğrulaması bu aynı katmanlarda yapılır.
- **Doğrulama:** Test kümesinin MD5 parmak izi `results/data/veri_ozeti.json` dosyasına yazılır. Böylece GPU'da (Kaggle) ve yerelde aynı bölünmenin kullanıldığı doğrulanabilir.

`[DOLDURULACAK: ham veri boyutu, sınıf başına ortalama kelime sayısı ve emoji oranı — sonuclar.md §1]`

**Bilinen sınırlılık:** Bu veri setinde nötr sınıfın metinleri büyük ölçüde Vikipedi cümlelerinden oluşur. Bu yüzden nötr sınıf, duygudan çok **alan ve üslup farkıyla** ayrılıyor olabilir. Nötr sınıftaki yüksek başarı bu açıdan temkinli yorumlanmalıdır (bkz. §7).

### 2.2 Gürültülü test kümeleri

Test kümesinin her metnine `src/trsent/noise.py` içindeki dönüşümler, sabit tohumla ve kelime başına belirli bir olasılıkla uygulanır:

| Tür | Açıklama | Oranlar |
|---|---|---|
| `typo` | Harf yer değiştirme, silme, Türkçe Q klavyede komşu tuş ekleme veya değiştirme | 0,1 · 0,2 · 0,3 |
| `asciify` | Türkçe karakter kaybı (ç→c, ğ→g, ı→i, ö→o, ş→s, ü→u) | 0,5 · 1,0 |
| `elongate` | Bir ünlünün 2-5 kez tekrarlanması ("güzeeeel") | 0,2 · 0,4 |
| `slang` | Argo / kısaltma: sözlükten kısaltma (teşekkürler→tşk, tamam→tmm, değil→diil, bir→bi), "-yorum"→"-yom" (biliyorum→biliyom), soru ekinin bitişik yazılması (geldin mi→geldinmi). Kurala uymayan kelime değişmez; gerçek bozulma oranı verilen orandan düşüktür. | 0,5 · 1,0 |
| `drop_emoji` | Bütün emojilerin silinmesi (yalnızca emoji içeren metinlerde) | — |

`drop_emoji`, yalnızca emoji içeren alt kümenin **temiz** sonucuyla karşılaştırılır. Aksi hâlde emoji içermeyen metinler farkı yapay olarak küçültür.

### 2.3 İroni test seti

`resources/ironi_test.csv` dosyası, ekip tarafından hazırlanmış **30 eşleştirilmiş cümle çiftinden** (60 cümle) oluşur. Her çiftte aynı olumlu açılış iki kez kullanılır:

- **İronik cümle (gerçek duygu olumsuz):** "Harika, kargo yine üç hafta gecikti 👏"
- **Samimi cümle (gerçek duygu olumlu):** "Harika, kargo ertesi gün geldi 👏"

Olumlu kelimelere dayanan bir model samimi cümleleri doğru, ironik cümleleri yanlış sınıflandırır. İki doğruluk arasındaki fark (`fark_samimi_eksi_ironik`) bu bağımlılığın ölçüsüdür. Set küçüktür ve tek bir yazar grubunca hazırlanmıştır. Bu yüzden genel bir ironi başarısı değil, **kontrollü bir tanı testi** olarak yorumlanmalıdır.

### 2.4 TTC-3600 (ek görev)

TTC-3600 (Kılınç ve ark., 2017), altı kategoride (ekonomi, kültür-sanat, sağlık, siyaset, spor, teknoloji) 600'er haber içerir. Veri setinin yazarlarının SourceForge sayfasındaki "Original" sürümü kullanılmıştır. Bu sürüm ham metin değil, önceden hesaplanmış 7.507 kelimelik bir ağırlık matrisidir. Bu nedenle bu görevde yalnızca klasik modeller karşılaştırılmıştır. Değerlendirme şöyle yapılmıştır: %80 eğitim kümesinde 5-katlı çapraz doğrulama, %20 test kümesinde son değerlendirme.

## 3. Yöntem

### 3.1 Ön işleme

`src/trsent/preprocess.py` içindeki hattın her adımı ayrı bir bayrakla açılıp kapatılabilir:

1. URL'ler `<url>`, kullanıcı adları `<user>` ile maskelenir.
2. Hashtag'ler büyük harf sınırlarından bölünür (`#HarikaBirGün` → "Harika Bir Gün").
3. Üç ve daha fazla tekrarlanan harf ikiye indirilir ("çoooook" → "çook"). Böylece vurgu bilgisi korunur ama kelime dağarcığı şişmez.
4. **Klasik modellerde:** emojiler metne dönüştürülür (`:face_with_tears_of_joy:`), metin Türkçe kurallarına uygun küçük harfe çevrilir (I→ı, İ→i).
5. **BERTurk ve LLM'de:** emoji ve büyük-küçük harf korunur, çünkü bu modeller ham metne yakın girdiyle daha iyi çalışır.

Her adımın katkısı, LinearSVC ile bir **ablasyon deneyinde** ölçülmüştür: her seferinde bir adım kapatılır ve 5-katlı çapraz doğrulama tekrarlanır.

**Not:** 3. adım, `elongate` gürültüsünü kısmen geri alır. Bu yüzden harf uzatmaya karşı görülen dayanıklılığın bir kısmı modelden değil, ön işlemeden gelir.

### 3.2 Klasik modeller

- **Özellikler:**
  - Kelime 1-2 gram TF-IDF (alt-doğrusal tf, en az 2 belge),
  - karakter 2-5 gram TF-IDF (kelime sınırları içinde, en az 3 belge),
  - ikisinin birleşimi.
  - Bernoulli NB için aynı sözlükte ikili (var/yok) özellikler kullanılır.
- **Özellik seçimi:** χ² ve karşılıklı bilgi (MI), k ∈ {5.000, 20.000, 50.000}. MI, seyrek matris üzerinde kapalı formdan hesaplanır.
- **Sınıflandırıcılar:** Multinomial NB (α = 0,1), Bernoulli NB (α = 0,1), LinearSVC (C = 0,5).

Bütün kombinasyonlar aynı 5 katmanda değerlendirilmiştir. Test kümesinde beş son yapılandırma raporlanmıştır: `MNB_word`, `BNB_word`, `SVC_word`, `SVC_char`, `SVC_wordchar`.

### 3.3 BERTurk

`dbmdz/bert-base-turkish-cased` modelinin üzerine üç sınıflı bir sınıflandırma katmanı eklenmiş ve eğitim döngüsü PyTorch ile açıkça yazılmıştır.

- **Eğitim ayarları:**
  - AdamW, öğrenme oranı 2·10⁻⁵, ağırlık azaltma 0,01,
  - ilk %10 adımda doğrusal ısınma, ardından doğrusal azalma,
  - gradyan kırpma 1,0,
  - yığın boyutu 32, en fazla 128 alt sözcük, dinamik dolgu (padding),
  - GPU'da karışık hassasiyet (fp16).
- **Epoch seçimi:** 3 epoch eğitilir. Eğitim kümesinin 0. katmanı doğrulama olarak ayrılır; doğrulama Macro-F1'i en yüksek epoch'un ağırlıkları seçilir.
- **Çapraz doğrulama:** Klasik modellerle aynı 5 katmanda, her katmanda sıfırdan ince ayar yapılır.
- **Ortam:** Eğitim Kaggle'ın ücretsiz T4 GPU'sunda, repodaki aynı `python main.py berturk --cv` komutuyla yapılmıştır (`notebooks/02_berturk_gpu.ipynb`).

### 3.4 Büyük dil modeli (zero-shot ve few-shot)

Claude modeli (`claude-opus-5-5`) API üzerinden, ince ayar yapılmadan kullanılmıştır.

- **Talimat (Türkçe):**
  - Üç sınıfı tanımlar.
  - Yazım hatası, Türkçe karakter kaybı, harf uzatma ve emojinin kastedilen anlama göre yorumlanmasını ister.
  - İroni varsa yüzeydeki kelimelere değil kastedilen duyguya göre karar verilmesini ister.
- **Few-shot:** Talimata, eğitim kümesinden sabit tohumla seçilmiş sınıf başına 3 kısa örnek eklenir (`results/llm/few_shot_ornekleri.json`).
- **Yanıt biçimi:** Yapılandırılmış çıktıyla (JSON şeması) yalnızca üç etiketten biri olabilir. Böylece serbest metin ayrıştırma hatası oluşmaz.
- **Maliyet kontrolü:**
  - Test kümesinin sınıf-dengeli bir alt örneklemi (sınıf başına 200 metin) kullanılır.
  - Gürültü deneyi yalnızca few-shot ayarıyla yapılır.
  - Bütün yanıtlar önbelleklenir.
  - Kullanılan token sayıları ve bunlardan hesaplanan tahmini USD maliyet `results/llm/test_ozet.csv` dosyasına yazılır (§3.6).

**Not:** Talimat ironiye açıkça dikkat çekmektedir. İroni testinde LLM'in bu açıdan diğer modellere göre ek bir yönlendirme aldığı göz önünde bulundurulmalıdır.

### 3.5 Değerlendirme ve istatistiksel testler

- **Metrikler:** Macro-F1 (ana metrik), Micro-F1, sınıf bazında kesinlik, duyarlılık ve F1; satıra göre normalize edilmiş karmaşıklık matrisi.
- **McNemar testi:** İki modelin aynı örneklerdeki hataları, kesin (binom) McNemar testiyle karşılaştırılır. Bütün model çiftleri birlikte test edildiği için p-değerlerine Holm düzeltmesi uygulanır (α = 0,05).
- **Bootstrap:** Her ailenin en iyi modelleri arasındaki Macro-F1 farkı için 2.000 tekrarlı eşleştirilmiş bootstrap ile %95 güven aralığı hesaplanır.
- **LLM alt kümesi:** LLM test kümesinin bir alt örnekleminde değerlendirildiği için karşılaştırmalar iki kümede ayrı ayrı yapılır: tam test kümesi (klasik + BERTurk) ve LLM'in değerlendirildiği alt küme (bütün modeller).

### 3.6 Doğruluk – hız – maliyet

Her aile için `results/karsilastirma/verimlilik.csv` tablosunda şunlar yan yana verilir:

- **Macro-F1:** ailenin kendi test kümesinde ve ortak karşılaştırma için LLM alt kümesinde.
- **Eğitim süresi (s):** klasik modellerde ve BERTurk'te tam eğitim kümesinde ölçülür; LLM'de eğitim yoktur (0).
- **Çıkarım süresi (ms/örnek):** klasik modeller ve BERTurk için toplu tahmin süresi / örnek sayısı. LLM için iki ölçü verilir: paralel isteklerle duvar saati (`cikarim_ms_ornek`) ve tek bir isteğin ortalama yanıt süresi (`gecikme_ms_ornek`).
- **Maliyet (USD / 1.000 örnek):** LLM için API'nin bildirdiği girdi, çıktı ve önbellek token sayılarından, `llm_exp.py` içindeki fiyat tablosuyla hesaplanır. Önbellekten okunan yanıtlar da sayılır, böylece sonuç komutun kaç kez çalıştırıldığına bağlı değildir. Yerel modellerin API maliyeti yoktur; kullanılan donanım (CPU, Kaggle T4 GPU) ayrıca belirtilir.

### 3.7 Hata analizi

Karşılaştırma adımı (`python main.py compare`) her kümede şu çıktıları üretir:

- **Sınıf bazında F1 grafiği** (`sinif_f1_*.png`) ve model × gerçek × tahmin **hata matrisi**.
- **Hatalı örnekler:** her ailenin en iyi modeli için, her (gerçek, tahmin) karışıklık çiftinden en fazla 10 metin; aynı metne diğer ailelerin verdiği tahminlerle birlikte.
- **Örtüşme:** ailelerin en iyi modellerinin hangi örneklerde birlikte doğru / yanlış olduğu ("BERTurk doğru, SVC yanlış" gibi desenlerin sayısı) ve hepsinin yanıldığı ortak hatalar.
- **Metin özelliğine göre hata oranı:** emoji, harf uzatma, Türkçe karakter yokluğu, olumsuzluk ("değil", "yok", "hiç"), zıtlık bağlacı ("ama", "fakat", "rağmen"), argo/kısaltma, soru, çok kısa (≤ 5 kelime) ve uzun (≥ 30 kelime) metinlerde hata oranı, özelliğin olmadığı metinlerle karşılaştırılır.
- **İroni hata türleri:** `yuzey_olumlu` (ironik cümleye olumlu: övgü kelimelerine kanma), `notr_kacis` (nötr deme) ve `asiri_olumsuz` (samimi cümleye olumsuz: ironi yokken ironi görme). Her cümle için kaç modelin yanıldığı da kaydedilir.

## 4. Deney düzeni ve yeniden üretilebilirlik

Bütün adımlar repo kökünden tek bir komut satırı arayüzüyle çalışır ve bütün yollar görelidir:

```bash
python main.py all          # veri + bölünme + klasik modeller + gürültü
python main.py berturk --cv # GPU
python main.py llm          # Claude API (.env içinde ANTHROPIC_API_KEY)
python main.py compare      # aileler arası testler
python main.py ironi --llm  # ironi testi
python main.py ttc          # ek görev
python main.py report       # reports/sonuclar.md
```

Tohum 42'dir. Bölünme, gürültü ve few-shot seçimi deterministiktir. LLM yanıtları önbellekten okunduğunda sonuçlar birebir aynıdır. API'ye yeniden sorulduğunda küçük farklar görülebilir.

## 5. Sonuçlar

Bütün tablolar `reports/sonuclar.md` dosyasındadır. Bu bölüm o tablolardaki ana bulguları özetler.

### 5.1 Ön işleme ablasyonu

`[DOLDURULACAK: sonuclar.md §2 — en çok katkı veren adım (fark en negatif olan), etkisiz veya zararlı adımlar]`

### 5.2 Model aileleri (S1)

`[DOLDURULACAK: sonuclar.md §3-5 — en iyi klasik yapılandırma ve CV Macro-F1; BERTurk CV ve test; LLM zero ve few-shot; anlamlı / anlamsız farklar (McNemar + Holm); bootstrap güven aralıkları]`

`[DOLDURULACAK: sınıf bazında en çok karışan sınıf çifti — karmaşıklık matrisleri ve sinif_f1 grafiği]`

**Doğruluk – hız – maliyet (S4).** `[DOLDURULACAK: sonuclar.md §5b — BERTurk ve LLM_few Macro-F1 farkı; ms/örnek; LLM'in 1.000 örnek maliyeti; klasik modellerin bu tablodaki yeri]`

**Hata analizi.** `[DOLDURULACAK: sonuclar.md §5c — hangi metin özelliğinde (olumsuzluk, zıtlık bağlacı, emoji…) hangi ailenin hata oranı belirgin biçimde artıyor; bütün ailelerin yanıldığı örneklerden 2-3 tanesi ve olası nedeni (etiket gürültüsü, ironi, karışık duygu)]`

### 5.3 Gürültü dayanıklılığı (S2)

`[DOLDURULACAK: sonuclar.md §6 — her gürültü türünde en çok ve en az düşen aile; Türkçe karakter kaybının kelime ve karakter n-gram modellerine etkisi; yazım hatası oranı arttıkça düşüşün biçimi; argo/kısaltmada (slang) kelime modellerinin sözlük dışı kalan kelimelerden ne kadar etkilendiği]`

Yorumlarken dikkat edilecek noktalar:
- Karakter n-gram özellikleri, kelime bütünüyle değiştiğinde bile ortak alt dizileri yakalayabilir.
- `elongate` gürültüsünün etkisi ön işlemeyle kısmen silinir (§3.1).

### 5.4 İroni testi (S3)

`[DOLDURULACAK: sonuclar.md §7 — her modelin samimi ve ironik doğruluğu; en büyük fark; ironik cümlelerde "olumlu" tahmin oranı; LLM'in talimat avantajı]`

`[DOLDURULACAK: hata türleri tablosu — klasik modellerde yuzey_olumlu baskın mı; BERTurk ve LLM'de hangi tür öne çıkıyor; bütün modellerin yanıldığı cümleler]`

### 5.5 Ek görev: TTC-3600

| Model | Özellik seçimi | CV Macro-F1 | Test Macro-F1 |
|---|---|---|---|
| LinearSVC | yok (7.507 kelime) | 0,920 ± 0,006 | **0,938** |
| Multinomial NB | yok | 0,919 ± 0,008 | 0,922 |
| Bernoulli NB | χ², k = 1.000 | 0,879 ± 0,012 | 0,867 |

- **En iyi model:** LinearSVC, ardından Multinomial NB.
- **Özellik seçimi:** χ² ve MI ile özellik sayısını azaltmak bu iki modelde sonucu iyileştirmemiştir (en iyi seçimli ayarlar k = 3.000 ile 0,919 ve 0,915). Yalnızca kelimenin geçip geçmediğine bakan Bernoulli NB'de seçim belirgin biçimde yardımcı olmuştur (0,847 → 0,879). Bunun olası nedeni şudur: ikili özellikler, seyrek ve bilgisiz kelimelerin gürültüsünden daha çok etkilenir.
- **Kategoriler:** En çok karışan kategoriler ekonomi ve teknolojidir (LinearSVC duyarlılığı 0,91 ve 0,90). En kolay ayrılan kategori siyasettir (0,97).
- **Literatürle karşılaştırma:** Orijinal çalışmada en iyi doğruluk %91,03 olarak raporlanmıştır (Random Forest + öznitelik sıralamaya dayalı seçim). Bizim LinearSVC'nin test doğruluğu %93,75'tir. Ancak değerlendirme protokolleri ve kullanılan veri sürümü farklı olduğundan bu iki sayı doğrudan karşılaştırılamaz.
- **Ayırt edici kelimeler:** Konuyla doğrudan ilişkilidir (spor: futbol, transfer, lig, taraftar; teknoloji: telefon, apple, mobil, bilgisayar). Bu, modellerin anlamlı sinyaller öğrendiğini gösterir (`results/ttc/ayirt_edici_ozellikler.json`).

## 6. Demo

`python main.py demo` komutu tarayıcıda bir arayüz açar:
- Girilen metni bütün kayıtlı modellerle sınıflandırır.
- Seçilen gürültü türünü ve oranını metne uygulayıp temiz ve gürültülü tahminleri yan yana gösterir.
- Tahmini değişen modeller işaretlenir.

## 7. Sınırlılıklar

- **Nötr sınıfın kaynağı:** Nötr metinler Vikipedi kaynaklıdır; model duygu yerine üslubu öğrenmiş olabilir.
- **LLM alt örneklemi:** LLM yalnızca 600 metinlik bir alt örneklemde değerlendirilmiştir. Güven aralıkları tam test kümesine göre daha geniştir.
- **İroni seti:** Küçüktür (30 çift) ve ekip tarafından hazırlanmıştır. Tek bir kalıbı ölçer: olumlu açılış + olumsuz içerik.
- **LLM talimatı:** İroniye ve gürültüye açıkça dikkat çekmektedir. Bu, LLM'e diğer ailelerin almadığı bir ön bilgi verir.
- **TTC-3600:** Hazır ağırlık matrisi kullanıldığı için bu görevde karakter n-gram, BERTurk ve LLM denenememiştir.
- **Gürültünün yapaylığı:** Gürültü kurala dayalı olarak üretilmiştir. Gerçek kullanıcı hatalarının dağılımı farklı olabilir.

## 8. Sonuç

`[DOLDURULACAK: S1-S3'e kısa yanıtlar; hangi durumda hangi model ailesi önerilir (doğruluk, dayanıklılık, maliyet ve hız dengesi)]`

## Kaynaklar

- Kılınç, D., Özçift, A., Bozyiğit, F., Yıldırım, P., Yücalar, F., Borandağ, E. (2017). TTC-3600: A new benchmark dataset for Turkish text categorization. *Journal of Information Science*, 43(2), 174–185. https://doi.org/10.1177/0165551515620551
- Schweter, S. (2020). BERTurk — BERT models for Turkish. Zenodo. `dbmdz/bert-base-turkish-cased`.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- `winvoker/turkish-sentiment-analysis-dataset`, Hugging Face.
