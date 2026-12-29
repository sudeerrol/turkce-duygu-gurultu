# Sosyal Medyada Duygu ve Gündem Analizi: Klasik Modeller, BERTurk ve LLM'lerin Gürültüye Dayanıklılık Karşılaştırması

Kısa, gürültülü ve gayriresmî Türkçe sosyal medya metinlerini **olumlu / olumsuz / nötr** olarak sınıflandıran uçtan uca bir sistem. Üç model ailesi aynı veri bölünmesinde karşılaştırılır: TF-IDF tabanlı klasik modeller (Multinomial NB, Bernoulli NB, LinearSVC; χ² / MI özellik seçimi), ince ayarlı **BERTurk** ve ince ayarsız zero / few-shot **büyük dil modeli** (Claude API). Modellerin yazım hatası, Türkçe karakter kaybı, argo/kısaltma, harf uzatma, emoji silme ve ironi karşısındaki dayanıklılığı kontrollü deneylerle ölçülür; doğruluk, hız ve maliyet birlikte raporlanır. Ek görev olarak klasik modeller TTC-3600 haber konu (gündem) sınıflandırmasında da denenir.

**Kategori:** Metin Sınıflandırma (Proje 5.5) · **Teknik rapor:** [`reports/rapor.md`](reports/rapor.md) ([PDF](reports/rapor.pdf))

## Ekip

| Ad Soyad | Öğrenci No | Rol |
|---|---|---|
| Sude Erol | 2309111107 | Ekip lideri |

## Ön Koşullar

- **Python:** `3.10` veya üzeri (3.10 – 3.14 ile test edildi)
- **Git:** Depoyu klonlamak için kurulu olmalıdır
- **Ek Sistem Bağımlılıkları:** Yok. Bütün bağımlılıklar `pip` ile kurulur.
- **İnternet bağlantısı:** Veri seti ilk çalıştırmada Hugging Face'ten indirilir.
- **İsteğe bağlı:**
  - BERTurk adımı için NVIDIA GPU önerilir (Kaggle notebook'u hazır: `notebooks/02_berturk_gpu.ipynb`). GPU olmadan `--quick` modunda CPU'da da çalışır. `torch`'un CPU sürümü `requirements.txt` ile kurulur; CUDA'lı sürüm için: https://pytorch.org/get-started/locally/
  - LLM adımı için bir Anthropic API anahtarı gerekir (ücretlidir). Diğer bütün adımlar anahtarsız çalışır.

## Kurulum

1. Depoyu klonlayın ve proje dizinine girin:
   ```bash
   git clone https://github.com/sudeerrol/turkce-duygu-gurultu.git
   cd turkce-duygu-gurultu
   ```

2. Sanal ortam oluşturun ve aktifleştirin:
   ```bash
   python -m venv .venv
   ```
   - **Linux / macOS:**
     ```bash
     source .venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```bash
     .venv\Scripts\Activate.ps1
     ```

3. Gerekli Python paketlerini yükleyin:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Ortam değişkenlerini ayarlayın (yalnızca LLM adımı için gerekir):
   ```bash
   cp .env.example .env
   ```
   Oluşan `.env` dosyasındaki `ANTHROPIC_API_KEY=` satırına Claude Console'dan alınan API anahtarını yazın. `.env` dosyası `.gitignore` içindedir; repoya yüklenmez.

## Veri ve Model Hazırlığı

Veri ve model dosyaları boyutları nedeniyle repoda bulunmaz (`.gitignore`); aşağıdaki komutla otomatik indirilir ve deterministik olarak (tohum 42) yeniden üretilir. Elle bir dosya indirmeye gerek yoktur.

```bash
python main.py prepare
```

`python main.py all` bu adımı kendisi de çalıştırır; ayrıca çalıştırmak gerekmez.

- Veri `data/` klasörüne indirilir; sabit train/test bölünmesi ve gürültülü test setleri `data/splits/` klasörüne yazılır.
- Eğitilen modeller `models/` klasörüne kaydedilir (`classical`, `berturk` adımları).
- İnternet erişimi yoksa veri seti `text,label` kolonlu bir CSV olarak verilebilir: `python main.py all --data-file veri.csv`

Veri kaynakları:

- **Duygu analizi:** [`winvoker/turkish-sentiment-analysis-dataset`](https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset), `prepare` adımında otomatik indirilir. Sınıf başına 10.000 örnek dengeli seçilir, %80 eğitim (5 katman) / %20 test olarak bölünür (seed = 42).
  - **Bilinen sınırlılık:** bu sette nötr cümleler Vikipedi'den alınmıştır. Bunun yarattığı alan farkı raporda tartışılmaktadır.
- **Konu sınıflandırma (ek görev):** TTC-3600 (Kılınç ve ark., 2017; 6 kategori × 600 haber, CC BY 4.0). `ttc` adımı, veri setinin yazarlarının [SourceForge sayfasından](https://sourceforge.net/projects/ttc-3600/) "Original" sürümünü indirir. Bu sürüm ham metin değil, önceden hesaplanmış 7.507 kelimelik bir ağırlık matrisidir (ARFF). Bu yüzden bu görevde yalnızca klasik modeller karşılaştırılır. İnternet yoksa: `python main.py ttc --ttc-file Original.arff`.
- **İroni test seti:** `resources/ironi_test.csv` (60 cümle, repoda).
## Çalıştırma

Ana giriş noktası `main.py` dosyasıdır. Bütün komutlar **repo kök dizininden** çalıştırılır; bütün yollar göreli tanımlıdır.

Hızlı uçtan uca çalıştırma (~5 dk; veri indirme + bölünme + klasik modeller + gürültü deneyleri):

```bash
python main.py all --quick
```

Beklenen çıktı:
- Konsolda her klasik modelin sınıf bazında precision / recall / F1 raporu ve gürültü türlerine göre Macro-F1 tablosu, en sonda `Bitti (… dk). Sonuçlar: results` satırı.
- `results/classical/` altında `test_ozet.csv`, `gurultu.csv`, `confusion.png`; `models/classical/` altında eğitilmiş modeller.
- Doğrulama: eğitilen modelle tek cümle tahmini

  ```bash
  python main.py predict "kargo yine gecikti, berbat bir firma 😡"
  ```

Raporlanan tam deney (sınıf başına 10.000 örnek; ~20-30 dk):

```bash
python main.py all
```

Demo arayüzü (önce `python main.py all --quick` çalıştırılmış olmalıdır):

```bash
python main.py demo
```

Arayüz http://127.0.0.1:7860 adresinde açılır.

### Adımlar ve ayrıntılar

| Komut | Ne yapar | Çıktı |
|---|---|---|
| `python main.py prepare` | Veriyi indirir, sabit train/test (5-fold) bölünmesini ve gürültülü test setlerini üretir | `data/splits/` |
| `python main.py classical` | Ön işleme ablasyonu, 5-katlı CV (χ²/MI dahil), test değerlendirmesi, gürültü dayanıklılığı | `results/classical/`, `results/predictions/`, `models/classical/` |
| `python main.py llm` | Claude API ile zero-shot ve few-shot sınıflandırma, gürültü dayanıklılığı | `results/llm/`, `results/predictions/` |
| `python main.py berturk` | BERTurk ince ayarı (3 epoch, en iyi epoch doğrulama Macro-F1'ine göre), test, gürültü dayanıklılığı. `--cv` ile 5-katlı CV | `results/berturk/`, `results/predictions/`, `models/berturk/` |
| `python main.py compare` | Klasik / BERTurk / LLM tahminlerini aynı örneklerde karşılaştırır: McNemar + Holm, bootstrap güven aralığı, gürültü düşüşü grafiği | `results/karsilastirma/` |
| `python main.py ironi` | Eşleştirilmiş ironik/samimi cümle setinde kayıtlı bütün modeller (`--llm` ile Claude da) | `results/ironi/` |
| `python main.py report` | `results/` altındaki çıktılardan bütün sonuç tablolarını üretir | `reports/sonuclar.md` |
| `python main.py demo` | Tarayıcıda demo arayüzü (Gradio): metni bütün modellerle sınıflandırır, gürültü ekleyip karşılaştırır | http://127.0.0.1:7860 |
| `python main.py ttc` | Ek görev: TTC-3600 haber konu sınıflandırma (MNB / BNB / LinearSVC, χ² / MI) | `results/ttc/` |

BERTurk adımı:

```bash
python main.py berturk --quick        # CPU'da hızlı deneme (~5 dk; 600 eğitim örneği, 1 epoch)
python main.py berturk --cv           # Raporlanan deney (GPU; T4'te ~1 saat)
```

LLM adımı:

```bash
python main.py llm --quick            # Deneme: sınıf başına 20 test metni, gürültüsüz (~120 istek)
python main.py llm                    # Raporlanan deney: sınıf başına 200 metin + gürültülü kopyalar
python main.py llm --model claude-opus-5-6    # Daha büyük (ve ~40 kat pahalı) bir model ile
```

- Varsayılan model `claude-haiku-5-5` (raporlanan sonuçlar bununla üretildi; tam deney yaklaşık 0,1 $ tutar), çaba (`--effort`) `low`. Yanıt, JSON şemasıyla üç etiketten birine sınırlandırılır.
- Few-shot örnekleri eğitim kümesinden sabit tohumla seçilir (sınıf başına 3, `--k-shot`) ve `results/llm/few_shot_ornekleri.json` dosyasına yazılır.
- API ücretli olduğu için test kümesinin sınıf-dengeli bir alt örneklemi kullanılır (`--n-test`, sınıf başına). Gürültü deneyi yalnızca few-shot ayarıyla yapılır; `--no-noise` ile atlanabilir. Komut başlarken planlanan istek sayısını yazar.
- Yanıtlar `data/llm_cache.jsonl` dosyasında önbelleklenir: komut yarıda kalırsa ya da yeniden çalıştırılırsa aynı metinler için tekrar ücret ödenmez.
- Kullanılan token sayıları, tahmini USD maliyet (`maliyet_1000_ornek_usd`), örnek başına süre ve tek isteğin ortalama gecikmesi `results/llm/test_ozet.csv` içine yazılır. Maliyet, önbellekten gelen yanıtlar da sayılarak hesaplanır; yani komutu yeniden çalıştırmak tabloyu değiştirmez. Fiyatlar `src/trsent/experiments/llm_exp.py` içindeki `PRICES` tablosundadır.

Karşılaştırma ve ironi adımları, önceki adımların kaydettiği tahminleri ve modelleri kullanır. Bu yüzden en sona çalıştırılır:

```bash
python main.py compare
python main.py ironi                  # klasik modeller + (varsa) BERTurk
python main.py ironi --llm            # Claude da dahil (120 API isteği)
python main.py ironi --kayitli        # model çalıştırmadan, kayıtlı tahminlerden tabloları yeniden üret
```

- **compare:** LLM test kümesinin alt örnekleminde değerlendirildiği için iki tablo üretilir: tam test kümesi (klasik + BERTurk) ve LLM'in değerlendirildiği id'ler (bütün modeller). Bütün model çiftleri için kesin McNemar testi ve Holm düzeltmesi; her ailenin en iyi modelleri arasında Macro-F1 farkı için eşleştirilmiş bootstrap %95 güven aralığı. Ayrıca (`results/karsilastirma/`):
  - `verimlilik.csv`: doğruluk – hız – maliyet tablosu (Macro-F1, eğitim süresi, ms/örnek, 1.000 örnek başına USD, cihaz)
  - `sinif_f1_*.png`: sınıf bazında F1 grafiği; `hata_matrisi_*.csv`: model × gerçek × tahmin sayıları
  - `hata_ornekleri_*.csv`: her ailenin en iyi modeli için karışıklık çifti başına hatalı örnek metinler
  - `ortak_hatalar_*.csv` ve `hata_ortusme_*.csv`: bütün ailelerin yanıldığı metinler ve "hangi model doğru, hangisi yanlış" desenleri
  - `hata_ozellik_*.csv`: emoji, harf uzatma, Türkçe karakter yokluğu, olumsuzluk, zıtlık bağlacı, argo, soru ve uzunluğa göre hata oranı farkı
- **ironi:** `resources/ironi_test.csv`, ekip tarafından hazırlanan 30 cümle çiftidir. Her çiftte aynı olumlu açılış ("Harika, …", "Süper hizmet, …") bir kez ironik (gerçek duygu olumsuz), bir kez samimi (gerçek duygu olumlu) bir cümlede geçer. Yüzeydeki olumlu kelimelere dayanan bir model samimi cümleleri bilir, ironik olanlarda yanılır; `fark_samimi_eksi_ironik` sütunu bu bağımlılığı ölçer. LLM talimatı ironiye dikkat etmesini açıkça söyler; bu, sonuçlar yorumlanırken göz önünde bulundurulmalıdır. Hatalar üç türe ayrılır (`ironi_hata_turleri.csv`): `yuzey_olumlu` (ironik cümleye olumlu: övgü kelimelerine kanma), `notr_kacis` (nötr deme) ve `asiri_olumsuz` (samimi cümleye olumsuz). `ironi_hatalar.csv` her hatalı cümle için hangi modellerin yanıldığını listeler.

> Raporlanan BERTurk sonuçları Kaggle'ın ücretsiz T4 GPU'sunda `notebooks/02_berturk_gpu.ipynb` ile, bu repodaki aynı `python main.py berturk --cv` komutu çalıştırılarak üretilmiştir. Bölünmenin aynı olduğu `results/data/veri_ozeti.json` içindeki `test_md5` değeriyle doğrulanabilir.

### Demo

```bash
python main.py demo                   # http://127.0.0.1:7860
python main.py demo --llm             # "Claude'a da sor" seçeneğiyle (her tıklama 1-2 API isteği)
```

Arayüz, kayıtlı bütün modelleri yükler (klasik modeller, varsa BERTurk). Girilen metne seçilen gürültü türünü ve oranını uygular, temiz ve gürültülü tahminleri yan yana gösterir; tahmini değişen modeller ⚠️ ile işaretlenir. Önce en az `python main.py all --quick` çalıştırılmış olmalıdır.

### Raporlanan sonuçları baştan üretmek

```bash
python main.py all            # klasik modeller + gürültü (~20-30 dk)
python main.py berturk --cv   # GPU (Kaggle notebook'u ile)
python main.py llm            # Claude API
python main.py compare
python main.py ironi --llm
python main.py ttc
python main.py report         # reports/sonuclar.md
```

İnternet erişimi yoksa veri seti `text,label` kolonlu bir CSV olarak verilebilir:

```bash
python main.py all --data-file veri.csv
```

### Testler

```bash
pip install pytest
pytest -q
```

Testler internet ve API anahtarı gerektirmez: LLM için sahte bir istemci, TTC-3600 için sentetik bir ARFF kullanılır. `tests/test_teslim.py` teslim koşullarını da otomatik denetler (aşağıya bakın).


## Proje Yapısı

```text
turkce-duygu-gurultu/
├── README.md
├── requirements.txt          Bağımlılıklar
├── pyproject.toml            Paket tanımı (pip install -e . ile de kurulabilir)
├── .gitignore
├── .env.example              API anahtarı şablonu (.env olarak kopyalanır, git'e eklenmez)
├── main.py                   Ana giriş noktası (komut satırı arayüzü)
├── data/                     İndirilen veri ve bölünmeler (repoda yok, prepare ile oluşur)
├── models/                   Eğitilmiş modeller (repoda yok, classical / berturk ile oluşur)
├── src/
│   └── trsent/
│       ├── preprocess.py     Ön işleme: mention/URL maskeleme, harf uzatma, hashtag, emoji, Türkçe I/İ
│       ├── noise.py          Kontrollü gürültü: typo, asciify, slang, elongate, drop_emoji
│       ├── data.py           Veri yükleme, sabit bölünme
│       ├── classical.py      TF-IDF (kelime/karakter), χ² / MI seçimi, MNB / BNB / LinearSVC
│       ├── evaluate.py       Macro/Micro-F1, McNemar + Holm, bootstrap GA, karmaşıklık matrisi
│       ├── config.py         Göreli yollar ve deney ayarları
│       ├── cli.py            main.py komutları
│       ├── demo.py           Gradio demo arayüzü
│       └── experiments/      Deney adımları (prepare, classical, berturk, llm, compare, irony, ttc, report)
├── resources/
│   └── ironi_test.csv        İroni test seti (30 çift, 60 cümle)
├── notebooks/
│   └── 02_berturk_gpu.ipynb  BERTurk için Kaggle GPU notebook'u (yalnızca main.py'yi çağırır)
├── results/                  Deney çıktıları (CSV, PNG): raporlanan sayılar buradadır
├── reports/
│   ├── rapor.md              Teknik proje raporu
│   ├── rapor.pdf             Teknik proje raporu (PDF)
│   └── sonuclar.md           Otomatik üretilen sonuç tabloları (python main.py report)
└── tests/                    Birim testleri (pytest)
```

## Sonuçlar

Bütün sonuç tabloları [`reports/sonuclar.md`](reports/sonuclar.md), yöntem ve tartışma [`reports/rapor.md`](reports/rapor.md) dosyasındadır.

### Duygu analizi

| Model | Test Macro-F1 | LLM alt kümesi (600 metin) | Gürültüde en büyük düşüş | İroni: ironik cümle doğruluğu |
|---|---|---|---|---|
| BERTurk | **0.946** | **0.942** | 0.025 (typo 0.3) | — |
| LinearSVC, kelime + karakter | 0.926 | 0.908 | 0.013 (typo 0.3) | 0.30 |
| LinearSVC, karakter | 0.922 | 0.925 | 0.012 (asciify 1.0) | 0.23 |
| LinearSVC, kelime | 0.902 | 0.884 | 0.053 (elongate 0.4) | 0.23 |
| Multinomial NB | 0.879 | 0.884 | 0.124 (asciify 1.0) | 0.33 |
| Bernoulli NB | 0.814 | 0.789 | 0.083 (elongate 0.4) | 0.00 |
| LLM few-shot (Claude Haiku 5.5) | — | 0.903 | 0.006 | 1.00 |
| LLM zero-shot (Claude Haiku 5.5) | — | 0.892 | — | 1.00 |

- BERTurk, en iyi klasik modelden (+0.020, %95 GA 0.013 – 0.027) ve few-shot LLM'den (+0.039, %95 GA 0.016 – 0.062) anlamlı biçimde iyidir (McNemar + Holm).
- Kelime tabanlı modeller Türkçe karakter kaybına ve harf uzatmaya karşı kırılgandır; karakter n-gram modelleri, BERTurk ve LLM dayanıklıdır.
- Klasik modeller ironik cümlelerin çoğunu yüzeydeki olumlu kelimeler yüzünden "olumlu" sayar. BERTurk Kaggle'da eğitildiği için ironi testine alınamamıştır.
- Doğruluk – hız – maliyet: LinearSVC 5 s eğitim, 0.14 ms/örnek (CPU); BERTurk 6.6 dk eğitim, 1.9 ms/örnek (T4 GPU); LLM eğitimsiz, ~0.7 s/istek, 1.000 örnek ≈ 0.03 $.

### TTC-3600 konu sınıflandırma (ek görev)

Her model için 5-katlı CV'de en iyi ayar seçildi, %20'lik test kümesinde değerlendirildi (`results/ttc/`).

| Model | Özellik seçimi | CV Macro-F1 | Test Macro-F1 |
|---|---|---|---|
| LinearSVC | yok (7.507 kelime) | 0.920 ± 0.006 | **0.938** |
| Multinomial NB | yok (7.507 kelime) | 0.919 ± 0.008 | 0.922 |
| Bernoulli NB | χ², k = 1.000 | 0.879 ± 0.012 | 0.867 |

- En zor ayrılan kategoriler ekonomi ve teknolojidir (LinearSVC duyarlılığı 0.91 ve 0.90); en kolayı siyasettir (0.97). Bkz. `results/ttc/confusion.png`.
- χ² ve MI ile özellik sayısını azaltmak MNB ve LinearSVC'de sonucu iyileştirmedi. Yalnızca, kelimenin geçip geçmediğine bakan Bernoulli NB'de yardımcı oldu (k = 1.000).
- Kategorilerin ayırt edici kelimeleri `results/ttc/ayirt_edici_ozellikler.json` dosyasındadır (örneğin spor: futbol, transfer, lig, taraftar).


## Teslim kontrol listesi

| Koşul | Nerede | Otomatik denetim |
|---|---|---|
| Tek giriş noktası, komut satırı arayüzü | `main.py` (`python main.py --help`) | `test_main_help_runs`, `test_every_command_documented` |
| Bütün yollar göreli | `src/trsent/config.py` (`Paths`), `--root` | `test_no_absolute_paths` |
| Veri, model ve gizli bilgiler repoda yok | `.gitignore` (`data/`, `models/`, `.env`) | `test_env_files` |
| API anahtarı şablonu | `.env.example` (boş değerle) | `test_env_files` |
| Bağımlılıklar tam | `requirements.txt`, `pyproject.toml` | `test_imports_are_in_requirements`, `test_requirements_match_pyproject` |
| Sonuçlar repoda | `results/`, `reports/sonuclar.md` | — |
| Rapor | `reports/rapor.md`, `reports/rapor.pdf` | — |

