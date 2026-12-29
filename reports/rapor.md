# Sosyal Medyada Duygu ve Gündem Analizi: Klasik Modeller, BERTurk ve LLM'lerin Gürültüye Dayanıklılık Karşılaştırması

**Proje 5.5 — Metin Sınıflandırma**

| Ad Soyad | Öğrenci No | Rol |
|---|---|---|
| Sude Erol | 2309111107 | Ekip lideri |

**GitHub:** https://github.com/sudeerrol/turkce-duygu-gurultu

> Bu rapordaki bütün sayılar, deneylerin ürettiği `reports/sonuclar.md` dosyasından ve `results/` klasöründeki tablolardan alınmıştır.

---

## Özet

Bu çalışmada kısa, gürültülü ve gayriresmî Türkçe sosyal medya metinleri **olumlu / olumsuz / nötr** olarak sınıflandırılmıştır. Üç model ailesi aynı sabit veri bölünmesi üzerinde karşılaştırılmıştır:

1. TF-IDF tabanlı klasik modeller (Multinomial NB, Bernoulli NB, LinearSVC),
2. ince ayarlı BERTurk,
3. ince ayar yapılmadan zero-shot ve few-shot kullanılan bir büyük dil modeli (Claude).

Modellerin dayanıklılığı beş tür kontrollü gürültüye karşı ölçülmüştür: yazım hatası, Türkçe karakter kaybı, argo/kısaltma, harf uzatma ve emoji silme. Aileler doğruluğun yanında eğitim süresi, çıkarım hızı ve API maliyetiyle de karşılaştırılmış, hatalı örnekler metin özelliklerine göre incelenmiştir. Ayrıca eşleştirilmiş bir ironi test setiyle modellerin yüzeydeki kelimelere ne kadar dayandığı incelenmiştir. Modeller arasındaki farkların anlamlılığı McNemar testi (Holm düzeltmesiyle) ve eşleştirilmiş bootstrap güven aralıklarıyla sınanmıştır. Ek görev olarak klasik modeller TTC-3600 haber konu sınıflandırma veri setinde de karşılaştırılmıştır. Bu görevde en iyi sonuç LinearSVC ile elde edilmiştir (test Macro-F1 = 0,938).

Duygu analizinde en iyi model ince ayarlı BERTurk olmuştur (test Macro-F1 = 0,946). BERTurk, en iyi klasik model olan kelime + karakter n-gram LinearSVC'yi (0,926) ve ince ayarsız LLM'i (few-shot 0,903) istatistiksel olarak anlamlı biçimde geçmiştir. Gürültüye karşı en kırılgan modeller kelime tabanlı klasik modellerdir: Türkçe karakter kaybı Multinomial NB'yi 0,124 puan düşürmüştür. Karakter n-gram modelleri ve BERTurk en ağır gürültüde bile en fazla 0,025 puan kaybetmiş, LLM'in başarısı ise hiç değişmemiştir. İroni testinde klasik modeller ironik cümlelerin yalnızca %0-33'ünü doğru sınıflandırmış, çoğunu yüzeydeki olumlu kelimelere bakarak "olumlu" saymıştır. LLM ise 30 ironik cümlenin tamamını doğru bilmiştir.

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

- **Ham veri:** 488.169 metin; 261.029 olumlu, 170.916 nötr, 56.224 olumsuz. Ham veri dengesizdir. Bu yüzden her sınıftan 10.000 örnek seçilmiş, 24.000 eğitim ve 6.000 test metni elde edilmiştir.
- **Metin uzunluğu (ortalama kelime):** olumsuz 36,9; olumlu 23,3; nötr 8,7. Nötr metinlerin belirgin biçimde kısa olması, aşağıdaki sınırlılığı destekler.
- **Emoji:** Test kümesindeki metinlerin yalnızca %0,1'inde (6 metin) emoji vardır. Bu yüzden emoji silme gürültüsünün sonuçları yorumlanamaz (§5.3).
- **Parmak izi:** Test kümesinin MD5 değeri (`4c498352…1f28`) Kaggle'da ve yerelde birebir aynıdır. Yani bütün aileler aynı 6.000 metinde değerlendirilmiştir.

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

Claude Haiku 5.5 modeli (`claude-haiku-5-5`, çaba `low`) API üzerinden, ince ayar yapılmadan kullanılmıştır. Ailenin en düşük maliyetli modeli bilinçli olarak seçilmiştir: amaç, ince ayarsız bir LLM'in en ucuz yapılandırmada ne kadar başarılı olduğunu görmektir. Kod, `--model` seçeneğiyle daha büyük modellerin de denenmesine izin verir.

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

Ön işleme adımlarının hiçbiri ölçülebilir bir katkı sağlamamıştır. Tam hatla Macro-F1 0,8934'tür. Herhangi bir adım kapatıldığında en fazla 0,0005 puan (küçük harfe çevirme), bütün ön işleme kapatıldığında da yalnızca 0,0006 puan düşmektedir. Bu farklar katmanlar arasındaki standart sapmanın (0,0057) onda biri kadardır, yani anlamlı değildir. Hashtag bölmenin hiçbir etkisi yoktur. Bunun olası nedeni, veri setinin büyük ölçüde ürün yorumlarından ve Vikipedi cümlelerinden oluşmasıdır: metinlerde neredeyse hiç hashtag, kullanıcı adı ya da emoji yoktur. Ön işleme hattı yine de korunmuştur, çünkü gürültülü test kümelerinde ve gerçek sosyal medya metinlerinde işe yarayabilir.

### 5.2 Model aileleri (S1)

| Model | Aile | CV Macro-F1 | Test Macro-F1 | LLM alt kümesi (600) |
|---|---|---|---|---|
| BERTurk | transformer | 0,946 ± 0,003 | **0,946** | **0,942** |
| LinearSVC, kelime + karakter | klasik | 0,919 ± 0,003 | 0,926 | 0,908 |
| LinearSVC, karakter | klasik | 0,916 ± 0,004 | 0,922 | 0,925 |
| LinearSVC, kelime | klasik | 0,893 ± 0,006 | 0,902 | 0,884 |
| Multinomial NB, kelime | klasik | — | 0,879 | 0,884 |
| Bernoulli NB, kelime | klasik | — | 0,814 | 0,789 |
| LLM few-shot (Haiku 5.5) | llm | — | — | 0,903 |
| LLM zero-shot (Haiku 5.5) | llm | — | — | 0,892 |

- **Klasik modeller:** En iyi yapılandırma, kelime ve karakter n-gram özelliklerini birleştiren LinearSVC'dir. Karakter n-gramları tek başına da kelimelerden belirgin biçimde iyidir (CV 0,916 ve 0,893). χ² ve MI ile özellik seçimi kelime modelinde sonucu yalnızca 0,001 puan değiştirmiştir.
- **BERTurk:** Beş katmanda da 0,943-0,952 arasında, çok kararlı sonuç vermiştir. Test sonucu CV ile aynıdır (0,946); aşırı öğrenme görülmemiştir.
- **LLM:** Few-shot örnekler zero-shot sonucunu 0,011 puan artırmıştır, ama bu fark anlamlı değildir (McNemar, Holm düzeltmeli p = 1,0).
- **Anlamlılık, tam test kümesi (6.000 metin):** Karakter ve kelime + karakter LinearSVC dışındaki bütün model çiftleri arasındaki fark anlamlıdır (Holm düzeltmeli p < 0,05). BERTurk, en iyi klasik modelin yanıldığı 259 metni doğru bilmiş, tersi ise 140 metinde olmuştur. Bootstrap'a göre BERTurk'ün üstünlüğü +0,020 puandır (%95 GA: 0,013 – 0,027).
- **Anlamlılık, LLM alt kümesi (600 metin):** BERTurk hem few-shot (p = 0,028) hem zero-shot LLM'den (p = 0,002) anlamlı biçimde iyidir. BERTurk ile few-shot LLM arasındaki fark +0,039 puandır (%95 GA: 0,016 – 0,062). LLM ile klasik LinearSVC modelleri arasındaki farklar anlamlı değildir. Bu kümede BERTurk ile karakter LinearSVC arasındaki fark da anlamlı çıkmamıştır (GA: −0,005 – 0,036), oysa tam test kümesinde anlamlıdır. Bu, 600 metnin küçük farkları ayırt etmeye yetmediğini gösterir.

**Sınıflar arası karışma.** İnce ayarlı modellerde (BERTurk ve klasik modeller) nötr sınıf neredeyse hatasızdır (F1: BERTurk 0,997; kelime + karakter LinearSVC 0,993). Hataların çoğu olumlu ile olumsuz arasındadır: BERTurk'ün 323 hatasının 312'si bu iki sınıf arasındadır (163 olumsuz → olumlu, 149 olumlu → olumsuz). Yalnızca kelime kullanan modeller ayrıca nötre de kaçar: Bernoulli NB 315 olumsuz metni nötr olarak etiketlemiştir. LLM'de durum farklıdır. LLM'in nötr F1'i 0,918'dir ve olumlu ya da olumsuz metinleri sık sık nötr sayar (few-shot'ta 24 metin). Bunun olası nedeni şudur: ince ayarlı modeller nötr sınıfı Vikipedi üslubundan tanımayı öğrenir. LLM ise yalnızca talimattaki tanıma dayanır ve duygusu zayıf bir yorumu nötr sayabilir (`results/karsilastirma/sinif_f1_*.png`).

![Sınıf bazında F1 (tam test kümesi)](../results/karsilastirma/sinif_f1_tum_test.png)

**Doğruluk – hız – maliyet (S4).**

| Model | Macro-F1 | Eğitim süresi | Çıkarım | 1.000 örnek maliyeti | Donanım |
|---|---|---|---|---|---|
| LinearSVC, kelime + karakter | 0,926 | 5 s | 0,14 ms/örnek | — | CPU |
| BERTurk | 0,946 | 396 s (~6,6 dk) | 1,9 ms/örnek | — | T4 GPU |
| LLM few-shot (Haiku 5.5) | 0,903* | yok | 709 ms/istek (8 paralel: 81 ms/örnek) | 0,030 $ | API |

\* LLM alt kümesinde; aynı kümede BERTurk 0,942.

- **BERTurk – LLM:** BERTurk aynı 600 metinde 0,039 puan daha başarılıdır ve örnek başına yaklaşık 40 kat daha hızlıdır (paralel LLM isteklerine göre). Buna karşılık bir kez eğitilmesi ve GPU gerektirir. LLM'in eğitim maliyeti yoktur, etiketli veri gerektirmez ve 1.000 metni yaklaşık 3 sentte sınıflandırır. Bu düşük maliyet, en ucuz modelin seçilmesinden ve talimatın istem önbelleğinden (prompt caching) okunmasından kaynaklanır. Daha büyük bir Claude modeli girdi başına yaklaşık 40 kat daha pahalıdır.
- **Klasik modeller:** Kelime + karakter LinearSVC, BERTurk'ün 0,020 puan gerisinde kalırken birkaç saniyede CPU'da eğitilir ve BERTurk'ten yaklaşık 14 kat hızlı çalışır. Doğruluk başına maliyette açık ara en verimli seçenektir.

**Hata analizi.** BERTurk ile en iyi klasik model 6.000 test metninin %90,3'ünü birlikte doğru, %3,0'ını (183 metin) birlikte yanlış sınıflandırmıştır. Hata oranını en çok artıran metin özellikleri şunlardır (tam test kümesi; özellik var / yok):

| Özellik | Metin sayısı | BERTurk hata oranı | LinearSVC (kelime + karakter) hata oranı |
|---|---|---|---|
| Soru içeren | 115 | %13,0 / %5,2 | %13,0 / %7,3 |
| Zıtlık bağlacı (ama, fakat, ancak…) | 1.230 | %9,4 / %4,3 | %11,0 / %6,4 |
| Türkçe karakter içermeyen | 240 | %9,6 / %5,2 | %11,2 / %7,2 |
| Olumsuzluk (değil, -me/-ma…) | 1.095 | %7,1 / %5,0 | %11,0 / %6,6 |

- Zıtlık bağlacı içeren metinler genellikle hem olumlu hem olumsuz yargı taşır ("güzel ama pahalı"); iki aile de bu metinlerde yaklaşık iki kat daha sık yanılır.
- Olumsuzlukta aileler ayrışır: hata oranı BERTurk'te 2,1 puan, klasik modelde 4,4 puan artar. BERTurk'ün bağlamı okuyabilmesi, "iyi değil" gibi yapıları kelime torbası modellerinden daha iyi çözmesini sağlar.
- LLM'de (600 metin) en belirgin artış Türkçe karakter içermeyen metinlerde (%24 / %9) ve kısa metinlerdedir (%16 / %9). Ancak bu alt gruplar küçüktür (25 ve 68 metin).

İki ailenin birlikte yanıldığı metinlerin önemli bir kısmında sorun modelde değil, veridedir:
- *"hızlı teslimat için teşekkürler hepsiburadaya."* metni **olumsuz** etiketlidir. Açıkça olumlu bir ifade olduğu için bu büyük olasılıkla etiket hatasıdır.
- *"cihaz çok çok küçük, ama emiş gücü fena değil, toz torbası çabuk doluyor ve çekim gücü azalıyor…"* metni **olumlu** etiketlidir. Metin çoğunlukla olumsuz yargı içerir; karışık duygu ya da etiket hatasıdır.
- *"banka kampanyası olduğu müddetçe çok iyi onun dışında yararlı değil…"* metni **olumlu** etiketlidir. Koşullu bir övgü ile bir eleştiriyi birlikte taşır; karışık duygu örneğidir.

Bu tür örnekler, %95'in üzerindeki başarının etiket kalitesiyle sınırlı olduğunu düşündürür (`results/karsilastirma/ortak_hatalar_tum_test.csv`).

### 5.3 Gürültü dayanıklılığı (S2)

Temiz test kümesine göre Macro-F1 düşüşü (pozitif = kötüleşme). Klasik modeller ve BERTurk tam test kümesinde, LLM 600 metinlik alt kümede ölçülmüştür.

| Model | typo 0,1 | typo 0,2 | typo 0,3 | asciify 0,5 | asciify 1,0 | elongate 0,2 | elongate 0,4 | slang 0,5 | slang 1,0 |
|---|---|---|---|---|---|---|---|---|---|
| Multinomial NB | 0,008 | 0,018 | 0,025 | 0,042 | **0,124** | 0,016 | 0,034 | 0,009 | 0,014 |
| Bernoulli NB | 0,013 | 0,032 | **0,059** | 0,006 | 0,015 | 0,034 | **0,083** | 0,005 | 0,008 |
| LinearSVC, kelime | 0,011 | 0,028 | 0,035 | 0,014 | 0,029 | 0,022 | 0,053 | 0,012 | **0,026** |
| LinearSVC, karakter | 0,003 | 0,007 | 0,011 | 0,006 | 0,012 | 0,004 | 0,006 | 0,003 | 0,006 |
| LinearSVC, kelime + karakter | 0,005 | 0,012 | 0,013 | 0,005 | 0,009 | 0,008 | 0,012 | 0,004 | 0,010 |
| BERTurk | 0,003 | 0,011 | 0,025 | 0,006 | 0,017 | 0,007 | 0,022 | 0,000 | 0,004 |
| LLM few-shot | 0,000 | −0,003 | 0,006 | 0,000 | 0,000 | −0,007 | 0,006 | −0,008 | −0,008 |

![Gürültü türüne göre Macro-F1](../results/karsilastirma/gurultu_karsilastirma.png)

- **Türkçe karakter kaybı:** En büyük tek düşüş burada görülür. Multinomial NB bütün karakterler düşürüldüğünde 0,124 puan kaybeder, çünkü "güzel" ile "guzel" onun için iki ayrı kelimedir ve "guzel" eğitimde hiç görülmemiştir. Karakter n-gram modelleri yalnızca 0,009-0,012 puan kaybeder: "uzel", "gü/gu" dışındaki ortak alt diziler korunur. BERTurk'ün kaybı da küçüktür (0,017), çünkü alt-kelime parçalayıcısı bilinmeyen kelimeyi tanıdık parçalara böler.
- **Yazım hatası:** Oran arttıkça bütün eğitilmiş modellerde düşüş hızlanır (BERTurk: 0,003 → 0,011 → 0,025). Kelime modellerinde düşüş en büyüktür (Bernoulli NB 0,059); karakter n-gram modelleri en dayanıklı eğitilmiş modellerdir (0,011-0,013).
- **Harf uzatma:** Klasik ön işleme uzatmayı iki harfe indirse de ("güzeeel" → "güzeel") kelime yine sözlük dışı kalır. Bu yüzden kelime modelleri belirgin biçimde etkilenir (Bernoulli NB 0,083). BERTurk'e ham metin verildiği için onun da kaybı fark edilir düzeydedir (0,022).
- **Argo/kısaltma:** Etkisi bütün ailelerde küçüktür (en fazla 0,026). Sözlükteki kelimelerin çoğu işlev kelimeleridir (bir, çok, ben, gibi) ve duygu taşımaz; ayrıca kurala uyan kelime sayısı sınırlı olduğu için gerçek bozulma oranı düşüktür. En çok kelime LinearSVC etkilenir; "değil → diil" gibi değişiklikler olumsuzluk sinyalini sözlük dışına çıkarır.
- **LLM:** Bütün gürültü türlerinde değişim ±0,008 içinde kalmıştır. 600 metinde bu, yaklaşık ±5 metne karşılık gelir ve rastlantısal oynamayla açıklanabilir. LLM bu gürültü türlerinden pratikte etkilenmemiştir. Ancak talimatın gürültüyü açıkça anması LLM'e diğer ailelerin almadığı bir yönlendirme vermektedir.
- **Mutlak başarı:** En gürültülü koşullarda bile BERTurk en iyi model olarak kalır (typo 0,3: BERTurk 0,921; kelime + karakter LinearSVC 0,914; LLM 0,897).
- **Emoji silme:** Test kümesinde emoji içeren yalnızca 6 metin olduğu için bu sonuç yorumlanmamıştır.

Yorumlarken dikkat edilecek noktalar:
- Karakter n-gram özellikleri, kelime bütünüyle değiştiğinde bile ortak alt dizileri yakalayabilir.
- `elongate` gürültüsünün etkisi ön işlemeyle kısmen silinir (§3.1).

### 5.4 İroni testi (S3)

| Model | Samimi doğruluk | İronik doğruluk | Fark | İronikte "olumlu" tahmini | İkisi de doğru çift |
|---|---|---|---|---|---|
| Bernoulli NB | 0,47 | 0,00 | 0,47 | %43 | 0 / 30 |
| Multinomial NB | 0,83 | 0,33 | 0,50 | %60 | 6 / 30 |
| LinearSVC, kelime | 0,70 | 0,23 | 0,47 | %43 | 5 / 30 |
| LinearSVC, karakter | 0,93 | 0,23 | **0,70** | **%77** | 5 / 30 |
| LinearSVC, kelime + karakter | 0,90 | 0,30 | 0,60 | %70 | 7 / 30 |
| LLM zero-shot | 0,97 | 1,00 | −0,03 | %0 | 29 / 30 |
| LLM few-shot | 1,00 | 1,00 | 0,00 | %0 | 30 / 30 |

![İroni testi: samimi ve ironik cümlelerde doğruluk](../results/ironi/ironi.png)

- **Klasik modeller:** İronik cümlelerin en fazla üçte birini doğru sınıflandırmıştır. Samimi ve ironik doğruluk arasındaki fark 0,47-0,70 puandır. En büyük fark, temiz veride en iyi klasik modellerden biri olan karakter LinearSVC'dedir: bu model ironik cümlelerin %77'sini "olumlu" saymıştır. Temiz veride daha başarılı olmak, olumlu kelimelere daha güçlü tepki vermek anlamına gelebilir.
- **LLM:** Zero-shot ve few-shot LLM 30 ironik cümlenin tamamını doğru sınıflandırmıştır. Ancak talimat ironiye açıkça dikkat çektiği için bu sonuç kısmen bu ek yönlendirmeden kaynaklanır.
- **BERTurk:** Bu testte değerlendirilememiştir. BERTurk Kaggle'da eğitilmiş, model ağırlıkları test setinin çalıştırıldığı bilgisayara aktarılmamıştır (§7).

**Hata türleri** (30 ironik + 30 samimi cümlede toplam hata sayısı):

| Model | Yüzey olumlu | Nötre kaçış | Aşırı olumsuz | Toplam |
|---|---|---|---|---|
| Bernoulli NB | 13 | **33** | 0 | 46 |
| Multinomial NB | **18** | 3 | 4 | 25 |
| LinearSVC, kelime | 13 | **17** | 2 | 32 |
| LinearSVC, karakter | **23** | 0 | 2 | 25 |
| LinearSVC, kelime + karakter | **21** | 0 | 3 | 24 |
| LLM zero-shot | 0 | 0 | 1 | 1 |
| LLM few-shot | 0 | 0 | 0 | 0 |

- **Yüzey olumlu** (ironik cümleye "olumlu" deme) Multinomial NB'de ve karakter n-gram LinearSVC'lerde baskın hata türüdür. Bu modeller "harika", "süper", "teşekkürler" gibi kelimelere bakar, cümlenin geri kalanındaki olumsuz durumu tartamaz.
- **Nötre kaçış** yalnızca kelime kullanan modellerde görülür. Bernoulli NB samimi cümlelerin de yarısını (16 / 30) nötr saymıştır. Bu modeller olumlu kelimelerle olumsuz içerik arasında karar veremeyince en sık görülen sınıfa yönelmektedir.
- **Aşırı olumsuz** (samimi cümleye "olumsuz" deme) LLM'in tek hatasıdır: zero-shot LLM *"Aferin size, tam istediğim bedeni göndermişsiniz"* cümlesini ironik sanmıştır. Talimattaki ironi uyarısı, modeli samimi övgüden şüphelenmeye itmiş olabilir.
- 30 ironik cümlenin 15'inde beş klasik modelin hepsi yanılmıştır. Örnekler: *"Harika, kargo yine üç hafta gecikti, teşekkürler 👏"*, *"Ne güzel, telefon iki günde bozuldu 🙃"*, *"Çok teşekkürler, şarj aleti ilk gün yandı"*.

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
- **BERTurk ve ironi testi:** BERTurk Kaggle'da eğitildiği ve model ağırlıkları yerel bilgisayara aktarılmadığı için ironi testinde değerlendirilememiştir. Hata türleri karşılaştırması bu yüzden klasik modeller ve LLM ile sınırlıdır.
- **Tek LLM modeli:** Yalnızca en düşük maliyetli model (Claude Haiku 5.5, çaba `low`) denenmiştir. Daha büyük modeller ya da daha yüksek çaba farklı sonuç verebilir.
- **LLM gürültü ölçümü:** LLM'in gürültü düşüşleri 600 metinlik alt kümede ölçülmüştür. ±0,01 civarındaki değişimler rastlantısal oynama sınırları içindedir.
- **Emoji:** Test kümesinde emoji içeren yalnızca 6 metin vardır. Emoji silme gürültüsünün etkisi bu veriyle ölçülememiştir.
- **TTC-3600:** Hazır ağırlık matrisi kullanıldığı için bu görevde karakter n-gram, BERTurk ve LLM denenememiştir.
- **Gürültünün yapaylığı:** Gürültü kurala dayalı olarak üretilmiştir. Gerçek kullanıcı hatalarının dağılımı farklı olabilir.

## 8. Sonuç

- **S1 (karşılaştırma):** İnce ayarlı BERTurk açık ara en başarılı modeldir (Macro-F1 = 0,946) ve hem en iyi klasik modelden (+0,020) hem ince ayarsız LLM'den (+0,039) anlamlı biçimde iyidir. Kelime + karakter n-gram LinearSVC (0,926) BERTurk'e çok yaklaşır. İnce ayarsız LLM (0,903) klasik LinearSVC modelleriyle aynı düzeydedir; aralarındaki fark anlamlı değildir.
- **S2 (gürültü):** Kelime tabanlı klasik modeller en kırılgan modellerdir. Özellikle Türkçe karakter kaybı (Multinomial NB: −0,124) ve harf uzatma (Bernoulli NB: −0,083) bu modelleri sözlük dışı kelimelerle karşı karşıya bırakır. Karakter n-gram modelleri ve BERTurk bütün gürültü türlerinde en fazla 0,025 puan kaybeder. LLM ise bu gürültü türlerinden pratikte etkilenmez.
- **S3 (ironi):** Klasik modeller yüzeydeki olumlu kelimelere dayanır ve ironik cümlelerin en fazla üçte birini doğru bilir. LLM ironik cümlelerin tamamını yakalamıştır; ancak talimatın ironiye dikkat çektiği göz önünde tutulmalıdır.
- **S4 (doğruluk – hız – maliyet):** BERTurk LLM'den hem daha doğru hem örnek başına yaklaşık 40 kat daha hızlıdır, ama GPU ve etiketli veri gerektirir. LLM'in eğitim maliyeti yoktur ve en ucuz modelle 1.000 metin yaklaşık 3 sent tutar.

**Öneri:**
- **Yüksek hacim, düşük kaynak:** Kelime + karakter n-gram LinearSVC. Saniyeler içinde CPU'da eğitilir, gürültüye dayanıklıdır ve BERTurk'ün yalnızca 0,020 puan gerisindedir.
- **En yüksek doğruluk, etiketli veri ve GPU varsa:** BERTurk.
- **Etiketli veri yoksa, metinler çok gürültülüyse ya da ironi sıksa:** Az sayıda metin için ince ayarsız LLM. Doğruluğu klasik modellerle aynı düzeydedir, ancak gürültüye ve ironiye karşı en sağlam aile odur.

## Kaynaklar

- Kılınç, D., Özçift, A., Bozyiğit, F., Yıldırım, P., Yücalar, F., Borandağ, E. (2017). TTC-3600: A new benchmark dataset for Turkish text categorization. *Journal of Information Science*, 43(2), 174–185. https://doi.org/10.1177/0165551515620551
- Schweter, S. (2020). BERTurk — BERT models for Turkish. Zenodo. `dbmdz/bert-base-turkish-cased`.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- `winvoker/turkish-sentiment-analysis-dataset`, Hugging Face.
