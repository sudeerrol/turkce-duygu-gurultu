# Türkçe Sosyal Medyada Duygu Analizi: Klasik Modeller, BERTurk ve Büyük Dil Modellerinin Gürültüye Dayanıklılık Karşılaştırması

**Kategori:** Metin Sınıflandırma (Proje 5.5)

## Ekip

| Ad Soyad | Öğrenci No | Rol |
|---|---|---|
| Sude Erol | 2309111107 | Ekip lideri |
| _(ekip üyesi)_ | _(no)_ | _(rol)_ |

## Proje özeti

Kısa, gürültülü ve gayriresmî Türkçe sosyal medya metinlerini **olumlu / olumsuz / nötr** olarak sınıflandıran uçtan uca bir sistem. Üç model ailesi aynı veri bölünmesi üzerinde karşılaştırılıyor:

1. **Klasik modeller:** kelime ve karakter n-gram TF-IDF, χ² / Mutual Information özellik seçimi, Multinomial NB, Bernoulli NB, LinearSVC
2. **İnce ayarlı BERTurk** (`dbmdz/bert-base-turkish-cased`)
3. **Zero / few-shot büyük dil modeli** (Claude API, ince ayar olmadan)

Ardından her modelin yazım hatası, Türkçe karakter kaybı (ş→s, ğ→g…), harf uzatma, emoji silme ve ironi karşısındaki dayanıklılığı kontrollü deneylerle ölçülüyor.

---

## 1. Gereksinimler

- **Python 3.10 veya üzeri** (3.10 – 3.13 ile test edildi)
- İnternet bağlantısı (veri seti Hugging Face'ten indirilir)
- Ek bir sistem kütüphanesi gerekmez. Klasik model deneyleri yalnızca CPU ile çalışır.
- BERTurk ve LLM adımları için **NVIDIA GPU önerilir**. Bu adımların raporlanan sonuçları `results/` klasöründe hazır bulunur; GPU olmadan `--quick` modunda CPU'da da çalışır.
- LLM adımı için bir **Anthropic API anahtarı** gerekir (ücretlidir; diğer adımlar anahtarsız çalışır).
- `torch` CPU sürümü `requirements.txt` ile kurulur. GPU kullanılacaksa CUDA'lı sürüm için: https://pytorch.org/get-started/locally/

## 2. Kurulum

```bash
git clone <REPO_URL>
cd turkce-duygu-gurultu

# Sanal ortam
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt

# Yalnızca LLM adımı için: API anahtarını .env dosyasına yazın
cp .env.example .env
```

## 3. Çalıştırma

Bütün komutlar **repo kök dizininden** çalıştırılır. Bütün yollar göreli tanımlıdır.

```bash
# Hızlı uçtan uca çalıştırma (~5 dk): veri indirme + bölünme + klasik modeller + gürültü deneyleri
python main.py all --quick

# Tam deney (sınıf başına 10.000 örnek, raporlanan sonuçlar bununla üretildi; ~20-30 dk)
python main.py all

# Eğitilmiş modelle tek cümle tahmini
python main.py predict "kargo yine gecikti, berbat bir firma 😡"
```

Adımlar ayrı ayrı da çalıştırılabilir:

| Komut | Ne yapar | Çıktı |
|---|---|---|
| `python main.py prepare` | Veriyi indirir, sabit train/test (5-fold) bölünmesini ve gürültülü test setlerini üretir | `data/splits/` |
| `python main.py classical` | Ön işleme ablasyonu, 5-katlı CV (χ²/MI dahil), test değerlendirmesi, gürültü dayanıklılığı | `results/classical/`, `results/predictions/`, `models/classical/` |
| `python main.py llm` | Claude API ile zero-shot ve few-shot sınıflandırma, gürültü dayanıklılığı | `results/llm/`, `results/predictions/` |
| `python main.py berturk` | BERTurk ince ayarı (3 epoch, en iyi epoch doğrulama Macro-F1'ine göre), test, gürültü dayanıklılığı. `--cv` ile 5-katlı CV | `results/berturk/`, `results/predictions/`, `models/berturk/` |

BERTurk adımı:

```bash
python main.py berturk --quick        # CPU'da hızlı deneme (~5 dk; 600 eğitim örneği, 1 epoch)
python main.py berturk --cv           # Raporlanan deney (GPU; T4'te ~1 saat)
```

LLM adımı:

```bash
python main.py llm --quick            # Deneme: sınıf başına 20 test metni, gürültüsüz (~120 istek)
python main.py llm                    # Raporlanan deney: sınıf başına 200 metin + gürültülü kopyalar
python main.py llm --model claude-haiku-5-5   # Daha ucuz model ile
```

- Varsayılan model `claude-opus-5-5`, çaba (`--effort`) `low`. Yanıt, JSON şemasıyla üç etiketten birine sınırlandırılır.
- Few-shot örnekleri eğitim kümesinden sabit tohumla seçilir (sınıf başına 3, `--k-shot`) ve `results/llm/few_shot_ornekleri.json` dosyasına yazılır.
- API ücretli olduğu için test kümesinin sınıf-dengeli bir alt örneklemi kullanılır (`--n-test`, sınıf başına). Gürültü deneyi yalnızca few-shot ayarıyla yapılır; `--no-noise` ile atlanabilir. Komut başlarken planlanan istek sayısını yazar.
- Yanıtlar `data/llm_cache.jsonl` dosyasında önbelleklenir: komut yarıda kalırsa ya da yeniden çalıştırılırsa aynı metinler için tekrar ücret ödenmez.
- Kullanılan token sayıları `results/llm/test_ozet.csv` içine yazılır.

> Raporlanan BERTurk sonuçları Kaggle'ın ücretsiz T4 GPU'sunda `notebooks/02_berturk_gpu.ipynb` ile, bu repodaki aynı `python main.py berturk --cv` komutu çalıştırılarak üretilmiştir. Bölünmenin aynı olduğu `results/data/veri_ozeti.json` içindeki `test_md5` değeriyle doğrulanabilir.

İnternet erişimi yoksa veri seti `text,label` kolonlu bir CSV olarak verilebilir:

```bash
python main.py all --data-file veri.csv
```

### Testler

```bash
pip install pytest
pytest -q
```

## 4. Veri

- **Duygu analizi:** [`winvoker/turkish-sentiment-analysis-dataset`](https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset), `prepare` adımında otomatik indirilir. Sınıf başına 10.000 örnek dengeli seçilir, %80 eğitim (5 katman) / %20 test olarak bölünür (seed = 42).
  - **Bilinen sınırlılık:** bu sette nötr cümleler Vikipedi'den alınmıştır. Bunun yarattığı alan farkı raporda tartışılmaktadır.
- **Konu sınıflandırma (ek görev):** TTC-3600 (6 kategori × 600 haber).

Veri ve model dosyaları boyutları nedeniyle repoya eklenmez (`.gitignore`). Yukarıdaki komutlarla deterministik olarak yeniden üretilir.

## 5. Repo yapısı

```
main.py                    Ana giriş noktası (komut satırı arayüzü)
requirements.txt           Bağımlılıklar
.env.example               API anahtarı şablonu (.env olarak kopyalanır, git'e eklenmez)
pyproject.toml             Paket tanımı (pip install -e . ile kurulabilir)
src/trsent/
  preprocess.py            Ön işleme hattı: mention/URL maskeleme, harf uzatma, hashtag, emoji, Türkçe I/İ
  noise.py                 Kontrollü gürültü enjeksiyonu: typo, asciify, elongate, drop_emoji
  data.py                  Veri yükleme, sabit bölünme
  classical.py             TF-IDF (kelime/karakter), χ² / MI seçimi, MNB / BNB / LinearSVC
  evaluate.py              Macro/Micro-F1, sınıf bazlı metrikler, McNemar + Holm, bootstrap GA, confusion matrix
  config.py                Göreli yollar ve deney ayarları
  cli.py                   main.py komutları
  experiments/             Deney adımları (prepare, classical_exp, berturk_exp, llm_exp)
notebooks/                 GPU gerektiren adımlar için Kaggle notebook'ları (yalnızca main.py'yi çağırır)
results/                   Deney çıktıları (CSV, PNG): raporlanan sayılar buradadır
reports/                   Teknik proje raporu
tests/                     Birim testleri
```

## 6. Sonuçlar

_(Deneyler tamamlandıkça güncellenecek.)_
