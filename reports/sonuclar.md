# Sonuç tabloları

_Bu dosya `python main.py report` ile `results/` klasöründen otomatik üretilir; elle düzenlemeyin._

## 8. Ek görev: TTC-3600 konu sınıflandırma

5-katlı CV (her modelin en iyi 3 ayarı):

| model | selector | k | macro_f1 | macro_std |
|---|---|---|---|---|
| LinearSVC | - | 0 | 0.9196 | 0.0060 |
| LinearSVC | chi2 | 3000 | 0.9189 | 0.0069 |
| MultinomialNB | - | 0 | 0.9185 | 0.0079 |
| LinearSVC | mi | 3000 | 0.9165 | 0.0102 |
| MultinomialNB | mi | 3000 | 0.9154 | 0.0027 |
| MultinomialNB | chi2 | 3000 | 0.9151 | 0.0059 |
| BernoulliNB | chi2 | 1000 | 0.8787 | 0.0116 |
| BernoulliNB | chi2 | 500 | 0.8728 | 0.0051 |
| BernoulliNB | chi2 | 3000 | 0.8696 | 0.0090 |

Test (%20):

| model | selector | k | macro_f1 | micro_f1 |
|---|---|---|---|---|
| LinearSVC | - | 0 | 0.9375 | 0.9375 |
| MultinomialNB | - | 0 | 0.9220 | 0.9222 |
| BernoulliNB | chi2 | 1000 | 0.8670 | 0.8667 |

![TTC-3600 karmaşıklık matrisi](../results/ttc/confusion.png)
