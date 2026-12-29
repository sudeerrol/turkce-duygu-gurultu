# Sonuç tabloları

_Bu dosya `python main.py report` ile `results/` klasöründen otomatik üretilir; elle düzenlemeyin._

## 1. Veri

- Veri seti: `winvoker/turkish-sentiment-analysis-dataset`, ham boyut 488.169 satır
- Sınıf başına en fazla 10.000 örnek; eğitim 24.000, test 6.000
- Test kümesinde emoji içeren metin oranı: 0.001
- Test kümesi parmak izi (`test_md5`): `4c498352664e2df435aa36a1510a1f28`

| label | adet | ort_kelime | emoji_orani | mention_url_orani |
|---|---|---|---|---|
| olumsuz | 56224 | 36.9274 | 0.0010 | 0.0013 |
| notr | 170916 | 8.6545 | 0.0000 | 0.0000 |
| olumlu | 261029 | 23.2807 | 0.0007 | 0.0003 |

![Sınıf dağılımı](../results/data/sinif_dagilimi.png)

## 2. Ön işleme ablasyonu (LinearSVC, kelime TF-IDF, 5-katlı CV)

`fark`: tam hatta göre Macro-F1 değişimi (negatif = o adım faydalı).

| ablasyon | macro_f1 | macro_std | fark |
|---|---|---|---|
| tam_hat | 0.8934 | 0.0057 | 0.0000 |
| hashtag_bolme_yok | 0.8934 | 0.0057 | 0.0000 |
| maskeleme_yok | 0.8933 | 0.0056 | -0.0001 |
| emoji_silinir | 0.8933 | 0.0055 | -0.0002 |
| uzatma_norm_yok | 0.8931 | 0.0056 | -0.0003 |
| kucuk_harf_yok | 0.8930 | 0.0056 | -0.0005 |
| hic_onisleme_yok | 0.8929 | 0.0052 | -0.0006 |

## 3. Klasik modeller: 5-katlı CV (en iyi 10)

| model | feat | selector | k | macro_f1 | macro_std | micro_f1 |
|---|---|---|---|---|---|---|
| LinearSVC | word+char | - | 0 | 0.9191 | 0.0029 | 0.9192 |
| LinearSVC | char | - | 0 | 0.9159 | 0.0036 | 0.9160 |
| LinearSVC | word | mi | 50000 | 0.8944 | 0.0056 | 0.8953 |
| LinearSVC | word | chi2 | 50000 | 0.8938 | 0.0062 | 0.8947 |
| LinearSVC | word | - | 0 | 0.8934 | 0.0057 | 0.8943 |
| LinearSVC | word | chi2 | 20000 | 0.8934 | 0.0071 | 0.8943 |
| LinearSVC | word | mi | 20000 | 0.8922 | 0.0058 | 0.8932 |
| LinearSVC | word | chi2 | 5000 | 0.8866 | 0.0048 | 0.8875 |
| LinearSVC | word | mi | 5000 | 0.8831 | 0.0054 | 0.8843 |
| MultinomialNB | word+char | - | 0 | 0.8772 | 0.0033 | 0.8768 |

BERTurk 5-katlı CV: Macro-F1 = 0.9463 ± 0.0031

## 4. Test sonuçları

LLM satırları test kümesinin sınıf-dengeli alt örneklemindedir (`n_test`); aynı örneklerde karşılaştırma için 5. bölüme bakın.

| model | aile | macro_f1 | micro_f1 | F1_olumsuz | F1_notr | F1_olumlu | n_test |
|---|---|---|---|---|---|---|---|
| BERTurk | transformer | 0.9462 | 0.9462 | 0.9202 | 0.9973 | 0.9210 | nan |
| SVC_wordchar | klasik | 0.9262 | 0.9263 | 0.8934 | 0.9928 | 0.8924 | nan |
| SVC_char | klasik | 0.9224 | 0.9225 | 0.8882 | 0.9918 | 0.8872 | nan |
| LLM_few | llm | 0.9030 | 0.9033 | 0.9045 | 0.9179 | 0.8866 | 600.0000 |
| SVC_word | klasik | 0.9020 | 0.9028 | 0.8772 | 0.9491 | 0.8797 | nan |
| LLM_zero | llm | 0.8915 | 0.8917 | 0.8943 | 0.8976 | 0.8825 | 600.0000 |
| MNB_word | klasik | 0.8789 | 0.8782 | 0.8357 | 0.9579 | 0.8431 | nan |
| BNB_word | klasik | 0.8135 | 0.8203 | 0.7382 | 0.8881 | 0.8141 | nan |

![Klasik karmaşıklık matrisi](../results/classical/confusion.png)

![BERTurk karmaşıklık matrisi](../results/berturk/confusion.png)

![LLM karmaşıklık matrisi](../results/llm/confusion.png)

## 5. Aileler arası karşılaştırma: tam test kümesi (n = 6000)

| model | aile | macro_f1 | micro_f1 |
|---|---|---|---|
| BERTurk | transformer | 0.9462 | 0.9462 |
| SVC_wordchar | klasik | 0.9262 | 0.9263 |
| SVC_char | klasik | 0.9224 | 0.9225 |
| SVC_word | klasik | 0.9020 | 0.9028 |
| MNB_word | klasik | 0.8789 | 0.8782 |
| BNB_word | klasik | 0.8135 | 0.8203 |

McNemar (kesin) + Holm düzeltmesi:

| A | B | a_right_b_wrong | a_wrong_b_right | p_value | p_holm | anlamli_0.05 |
|---|---|---|---|---|---|---|
| BNB_word | BERTurk | 121 | 876 | 0.0000 | 0.0000 | True |
| BNB_word | SVC_wordchar | 124 | 760 | 0.0000 | 0.0000 | True |
| BNB_word | SVC_char | 139 | 752 | 0.0000 | 0.0000 | True |
| BNB_word | SVC_word | 154 | 649 | 0.0000 | 0.0000 | True |
| MNB_word | BERTurk | 136 | 544 | 0.0000 | 0.0000 | True |
| MNB_word | BNB_word | 531 | 184 | 0.0000 | 0.0000 | True |
| MNB_word | SVC_wordchar | 140 | 429 | 0.0000 | 0.0000 | True |
| SVC_word | BERTurk | 117 | 377 | 0.0000 | 0.0000 | True |
| MNB_word | SVC_char | 174 | 440 | 0.0000 | 0.0000 | True |
| SVC_word | SVC_wordchar | 85 | 226 | 0.0000 | 0.0000 | True |
| SVC_char | BERTurk | 137 | 279 | 0.0000 | 0.0000 | True |
| MNB_word | SVC_word | 201 | 349 | 0.0000 | 0.0000 | True |
| SVC_wordchar | BERTurk | 140 | 259 | 0.0000 | 0.0000 | True |
| SVC_word | SVC_char | 157 | 275 | 0.0000 | 0.0000 | True |
| SVC_char | SVC_wordchar | 75 | 98 | 0.0941 | 0.0941 | False |

Ailelerin en iyileri arasında Macro-F1 farkı (A − B), eşleştirilmiş bootstrap %95 GA:

| A | B | diff | ci_low | ci_high |
|---|---|---|---|---|
| BERTurk | SVC_wordchar | 0.0200 | 0.0133 | 0.0267 |

## 5. Aileler arası karşılaştırma: LLM'in değerlendirildiği alt küme (n = 600)

| model | aile | macro_f1 | micro_f1 |
|---|---|---|---|
| BERTurk | transformer | 0.9417 | 0.9417 |
| SVC_char | klasik | 0.9252 | 0.9250 |
| SVC_wordchar | klasik | 0.9082 | 0.9083 |
| LLM_few | llm | 0.9030 | 0.9033 |
| LLM_zero | llm | 0.8915 | 0.8917 |
| SVC_word | klasik | 0.8838 | 0.8850 |
| MNB_word | klasik | 0.8835 | 0.8833 |
| BNB_word | klasik | 0.7890 | 0.7967 |

McNemar (kesin) + Holm düzeltmesi:

| A | B | a_right_b_wrong | a_wrong_b_right | p_value | p_holm | anlamli_0.05 |
|---|---|---|---|---|---|---|
| BNB_word | BERTurk | 14 | 101 | 0.0000 | 0.0000 | True |
| BNB_word | SVC_char | 14 | 91 | 0.0000 | 0.0000 | True |
| BNB_word | SVC_wordchar | 15 | 82 | 0.0000 | 0.0000 | True |
| MNB_word | BNB_word | 65 | 13 | 0.0000 | 0.0000 | True |
| BNB_word | LLM_few | 27 | 91 | 0.0000 | 0.0000 | True |
| BNB_word | SVC_word | 15 | 68 | 0.0000 | 0.0000 | True |
| BNB_word | LLM_zero | 33 | 90 | 0.0000 | 0.0000 | True |
| SVC_word | BERTurk | 8 | 42 | 0.0000 | 0.0000 | True |
| MNB_word | BERTurk | 12 | 47 | 0.0000 | 0.0001 | True |
| BERTurk | LLM_zero | 44 | 14 | 0.0001 | 0.0019 | True |
| MNB_word | SVC_char | 15 | 40 | 0.0010 | 0.0183 | True |
| SVC_word | SVC_char | 14 | 38 | 0.0012 | 0.0203 | True |
| BERTurk | LLM_few | 37 | 14 | 0.0018 | 0.0283 | True |
| SVC_wordchar | BERTurk | 13 | 33 | 0.0045 | 0.0680 | False |
| SVC_char | LLM_zero | 44 | 24 | 0.0205 | 0.2874 | False |
| SVC_word | SVC_wordchar | 12 | 26 | 0.0336 | 0.4362 | False |
| MNB_word | SVC_wordchar | 22 | 37 | 0.0674 | 0.8093 | False |
| SVC_char | SVC_wordchar | 19 | 9 | 0.0872 | 0.9587 | False |
| SVC_char | LLM_few | 36 | 23 | 0.1175 | 1.0000 | False |
| SVC_char | BERTurk | 14 | 24 | 0.1433 | 1.0000 | False |
| MNB_word | LLM_few | 31 | 43 | 0.2007 | 1.0000 | False |
| SVC_word | LLM_few | 26 | 37 | 0.2074 | 1.0000 | False |
| LLM_zero | LLM_few | 9 | 16 | 0.2295 | 1.0000 | False |
| SVC_wordchar | LLM_zero | 40 | 30 | 0.2820 | 1.0000 | False |
| MNB_word | LLM_zero | 37 | 42 | 0.6530 | 1.0000 | False |
| SVC_word | LLM_zero | 31 | 35 | 0.7122 | 1.0000 | False |
| SVC_wordchar | LLM_few | 33 | 30 | 0.8013 | 1.0000 | False |
| MNB_word | SVC_word | 23 | 24 | 1.0000 | 1.0000 | False |

Ailelerin en iyileri arasında Macro-F1 farkı (A − B), eşleştirilmiş bootstrap %95 GA:

| A | B | diff | ci_low | ci_high |
|---|---|---|---|---|
| BERTurk | SVC_char | 0.0166 | -0.0049 | 0.0359 |
| BERTurk | LLM_few | 0.0387 | 0.0156 | 0.0624 |
| SVC_char | LLM_few | 0.0222 | -0.0020 | 0.0477 |

## 5b. Doğruluk – hız – maliyet

`cikarim_ms_ornek`: toplam çıkarım süresi / örnek sayısı (LLM'de paralel istekler ve önbellek isabetleri dahil duvar saati). `gecikme_ms_ornek`: LLM'de tek bir API isteğinin ortalama yanıt süresi. `maliyet_1000_ornek_usd`: LLM için token sayılarından hesaplanan tahmini API ücreti (önbellekten gelen yanıtlar da sayılır); yerel modellerde 0, donanım `cihaz` sütununda.

| model | aile | macro_f1 | macro_f1_llm_alt | egitim_s | cikarim_ms_ornek | gecikme_ms_ornek | maliyet_1000_ornek_usd | cihaz |
|---|---|---|---|---|---|---|---|---|
| MNB_word | klasik | 0.8789 | 0.8835 | 0.9251 | 0.0148 | 0.0148 | 0.0000 | cpu |
| BNB_word | klasik | 0.8135 | 0.7890 | 0.9476 | 0.0166 | 0.0166 | 0.0000 | cpu |
| SVC_word | klasik | 0.9020 | 0.8838 | 1.2090 | 0.0150 | 0.0150 | 0.0000 | cpu |
| SVC_char | klasik | 0.9224 | 0.9252 | 3.8235 | 0.1171 | 0.1171 | 0.0000 | cpu |
| SVC_wordchar | klasik | 0.9262 | 0.9082 | 5.0769 | 0.1375 | 0.1375 | 0.0000 | cpu |
| BERTurk | transformer | 0.9462 | 0.9417 | 395.5000 | 1.9360 | 1.9360 | 0.0000 | cuda |
| LLM_zero | llm | 0.8915 | 0.8915 | 0.0000 | 83.7816 | 758.2342 | 0.0241 | API (claude-haiku-5-5, 8 paralel) |
| LLM_few | llm | 0.9030 | 0.9030 | 0.0000 | 80.6660 | 708.7945 | 0.0298 | API (claude-haiku-5-5, 8 paralel) |

## 5c. Hata analizi: tam test kümesi

![Sınıf bazında F1](../results/karsilastirma/sinif_f1_tum_test.png)

Ailelerin en iyi modelleri hangi örneklerde birlikte doğru / yanlış (D = doğru, Y = yanlış):

| desen | n | oran |
|---|---|---|
| BERTurk:D, SVC_wordchar:D | 5418 | 0.903 |
| BERTurk:D, SVC_wordchar:Y | 259 | 0.043 |
| BERTurk:Y, SVC_wordchar:Y | 183 | 0.030 |
| BERTurk:Y, SVC_wordchar:D | 140 | 0.023 |

Hatalı örnekler (her karışıklık çiftinden 2; tamamı `results/karsilastirma/hata_ornekleri_tum_test.csv`):

| model | gercek | tahmin | text |
|---|---|---|---|
| BERTurk | notr | olumlu | nan |
| BERTurk | notr | olumlu | nan |
| BERTurk | notr | olumsuz | nan |
| BERTurk | notr | olumsuz | nan |
| BERTurk | olumlu | notr | nan |
| BERTurk | olumlu | notr | nan |
| BERTurk | olumlu | olumsuz | nan |
| BERTurk | olumlu | olumsuz | nan |
| BERTurk | olumsuz | notr | nan |
| BERTurk | olumsuz | notr | nan |
| BERTurk | olumsuz | olumlu | nan |
| BERTurk | olumsuz | olumlu | nan |
| SVC_wordchar | notr | olumlu | nan |
| SVC_wordchar | notr | olumsuz | nan |
| SVC_wordchar | notr | olumsuz | nan |
| SVC_wordchar | olumlu | notr | nan |
| SVC_wordchar | olumlu | notr | nan |
| SVC_wordchar | olumlu | olumsuz | nan |
| SVC_wordchar | olumlu | olumsuz | nan |
| SVC_wordchar | olumsuz | notr | nan |
| SVC_wordchar | olumsuz | notr | nan |
| SVC_wordchar | olumsuz | olumlu | nan |
| SVC_wordchar | olumsuz | olumlu | nan |

## 5c. Hata analizi: LLM alt kümesi

![Sınıf bazında F1](../results/karsilastirma/sinif_f1_llm_alt.png)

Ailelerin en iyi modelleri hangi örneklerde birlikte doğru / yanlış (D = doğru, Y = yanlış):

| desen | n | oran |
|---|---|---|
| BERTurk:D, SVC_char:D, LLM_few:D | 511 | 0.852 |
| BERTurk:D, SVC_char:D, LLM_few:Y | 30 | 0.050 |
| BERTurk:D, SVC_char:Y, LLM_few:D | 17 | 0.028 |
| BERTurk:Y, SVC_char:Y, LLM_few:Y | 15 | 0.025 |
| BERTurk:Y, SVC_char:D, LLM_few:D | 8 | 0.013 |
| BERTurk:D, SVC_char:Y, LLM_few:Y | 7 | 0.012 |
| BERTurk:Y, SVC_char:Y, LLM_few:D | 6 | 0.010 |
| BERTurk:Y, SVC_char:D, LLM_few:Y | 6 | 0.010 |

Hatalı örnekler (her karışıklık çiftinden 2; tamamı `results/karsilastirma/hata_ornekleri_llm_alt.csv`):

| model | gercek | tahmin | text |
|---|---|---|---|
| BERTurk | notr | olumsuz | nan |
| BERTurk | notr | olumsuz | nan |
| BERTurk | olumlu | notr | nan |
| BERTurk | olumlu | olumsuz | nan |
| BERTurk | olumlu | olumsuz | nan |
| BERTurk | olumsuz | olumlu | nan |
| BERTurk | olumsuz | olumlu | nan |
| SVC_char | notr | olumsuz | nan |
| SVC_char | notr | olumsuz | nan |
| SVC_char | olumlu | olumsuz | nan |
| SVC_char | olumlu | olumsuz | nan |
| SVC_char | olumsuz | notr | nan |
| SVC_char | olumsuz | olumlu | nan |
| SVC_char | olumsuz | olumlu | nan |
| LLM_few | notr | olumlu | nan |
| LLM_few | notr | olumlu | nan |
| LLM_few | notr | olumsuz | nan |
| LLM_few | notr | olumsuz | nan |
| LLM_few | olumlu | notr | nan |
| LLM_few | olumlu | notr | nan |
| LLM_few | olumlu | olumsuz | nan |
| LLM_few | olumlu | olumsuz | nan |
| LLM_few | olumsuz | notr | nan |
| LLM_few | olumsuz | notr | nan |
| LLM_few | olumsuz | olumlu | nan |
| LLM_few | olumsuz | olumlu | nan |

## 6. Gürültü dayanıklılığı

Temiz sonuca göre Macro-F1 düşüşü (pozitif = kötüleşme). `drop_emoji`, emoji içeren alt kümenin temiz sonucuyla karşılaştırılır.

| model | asciify 0.5 | asciify 1 | drop_emoji 1 | elongate 0.2 | elongate 0.4 | slang 0.5 | slang 1 | typo 0.1 | typo 0.2 | typo 0.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| MNB_word | 0.042 | 0.124 | 0.000 | 0.016 | 0.034 | 0.009 | 0.014 | 0.008 | 0.018 | 0.025 |
| BNB_word | 0.006 | 0.015 | 0.000 | 0.034 | 0.083 | 0.005 | 0.008 | 0.013 | 0.032 | 0.059 |
| SVC_word | 0.014 | 0.029 | 0.000 | 0.022 | 0.053 | 0.012 | 0.026 | 0.011 | 0.028 | 0.035 |
| SVC_char | 0.006 | 0.012 | 0.000 | 0.004 | 0.006 | 0.003 | 0.006 | 0.003 | 0.007 | 0.011 |
| SVC_wordchar | 0.005 | 0.009 | 0.102 | 0.008 | 0.012 | 0.004 | 0.010 | 0.005 | 0.012 | 0.013 |
| BERTurk | 0.006 | 0.017 | 0.000 | 0.007 | 0.022 | 0.000 | 0.004 | 0.003 | 0.011 | 0.025 |
| LLM_few | -0.000 | -0.000 | nan | -0.007 | 0.006 | -0.008 | -0.008 | -0.000 | -0.003 | 0.006 |

![Gürültü karşılaştırması](../results/karsilastirma/gurultu_karsilastirma.png)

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
