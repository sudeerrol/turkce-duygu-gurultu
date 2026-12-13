"""Klasik modeller: TF-IDF (kelime / karakter n-gram) + NB / LinearSVC, χ² ve MI özellik seçimi."""
from __future__ import annotations

import time
from functools import partial

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.metrics import f1_score
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

SEED = 42


def _word(binary=False):
    kw = dict(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=200_000,
              token_pattern=r"(?u)<\w+>|:[\w\-]+:|\b\w+\b")  # <url>, :emoji_adi: tek token
    return CountVectorizer(binary=True, **kw) if binary else TfidfVectorizer(sublinear_tf=True, **kw)


def _char(binary=False):
    kw = dict(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000)
    return CountVectorizer(binary=True, **kw) if binary else TfidfVectorizer(sublinear_tf=True, **kw)


def vectorizer(feat: str, binary: bool = False):
    if feat == "word":
        return _word(binary)
    if feat == "char":
        return _char(binary)
    if feat == "word+char":
        return FeatureUnion([("w", _word(binary)), ("c", _char(binary))])
    raise ValueError(feat)


def _mi(X, y):
    """Özelliğin varlığı (x>0) ile sınıf arasındaki karşılıklı bilgi, seyrek matris üzerinde
    kapalı formdan. sklearn.mutual_info_classif ile aynı tanım, yüzlerce kat hızlı."""
    from scipy import sparse
    Xb = (sparse.csr_matrix(X) > 0).astype(np.float64)
    classes, y_idx = np.unique(np.asarray(y), return_inverse=True)
    Y = sparse.csr_matrix((np.ones(len(y_idx)), (y_idx, np.arange(len(y_idx)))),
                          shape=(len(classes), len(y_idx)))
    n = Xb.shape[0]
    n11 = np.asarray((Y @ Xb).todense())             # sınıf c & özellik var
    n_c = np.asarray(Y.sum(axis=1)).reshape(-1, 1)   # sınıf sayıları
    n_f = np.asarray(Xb.sum(axis=0)).reshape(1, -1)  # özellik var sayıları
    n10 = n_c - n11                                   # sınıf c & özellik yok
    mi = np.zeros(Xb.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        for joint, marg_f in ((n11, n_f), (n10, n - n_f)):
            term = (joint / n) * np.log((joint * n) / (n_c * marg_f))
            mi += np.nansum(np.where(joint > 0, term, 0.0), axis=0)
    return mi


MODELS = {
    "MultinomialNB": lambda: MultinomialNB(alpha=0.1),
    "BernoulliNB": lambda: BernoulliNB(alpha=0.1),
    "LinearSVC": lambda: LinearSVC(C=0.5, random_state=SEED),
}


def make_pipeline(feat: str, model: str, k: int | None = None, selector: str = "chi2") -> Pipeline:
    steps = [("vec", vectorizer(feat, binary=(model == "BernoulliNB")))]
    if k:
        steps.append(("sel", SelectKBest(chi2 if selector == "chi2" else _mi, k=k)))
    steps.append(("clf", MODELS[model]()))
    return Pipeline(steps)


def run_cv(train_df, feat, model, k=None, selector="chi2", text_col="clean") -> dict:
    """train_df'teki 'fold' kolonunu kullanır → bütün modeller aynı katmanlarda değerlendirilir."""
    X, y = train_df[text_col].values, train_df["label"].values
    macro, micro, fit_t = [], [], []
    for f in sorted(train_df["fold"].unique()):
        tr, va = (train_df["fold"] != f).values, (train_df["fold"] == f).values
        pipe = make_pipeline(feat, model, k, selector)
        t0 = time.perf_counter(); pipe.fit(X[tr], y[tr]); fit_t.append(time.perf_counter() - t0)
        p = pipe.predict(X[va])
        macro.append(f1_score(y[va], p, average="macro"))
        micro.append(f1_score(y[va], p, average="micro"))
    return dict(model=model, feat=feat, selector=selector if k else "-", k=k or 0,
                macro_f1=float(np.mean(macro)), macro_std=float(np.std(macro)),
                micro_f1=float(np.mean(micro)), fit_s=float(np.mean(fit_t)),
                fold_macro=[round(m, 4) for m in macro])


def fit_predict(train_df, test_texts, feat, model, k=None, selector="chi2", text_col="clean"):
    pipe = make_pipeline(feat, model, k, selector)
    t0 = time.perf_counter(); pipe.fit(train_df[text_col].values, train_df["label"].values)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter(); pred = pipe.predict(list(test_texts))
    infer_ms = (time.perf_counter() - t0) / max(len(test_texts), 1) * 1000
    return pipe, pred, dict(fit_s=fit_s, infer_ms_per_ex=infer_ms)


def top_features(pipe: Pipeline, n: int = 20) -> dict[str, list[str]]:
    """Her sınıf için en ayırt edici özellikler (rapor için yorumlanabilirlik)."""
    vec, clf = pipe.named_steps["vec"], pipe.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())
    if "sel" in pipe.named_steps:
        names = names[pipe.named_steps["sel"].get_support()]
    W = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_
    return {c: names[np.argsort(W[i])[::-1][:n]].tolist() for i, c in enumerate(clf.classes_)}
