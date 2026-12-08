import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline, make_union


def make_model(C=4.0):
    """Word + character TF-IDF -> one logistic regression per label."""
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),                      # words & word pairs
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),  # robust to typos
    )
    clf = OneVsRestClassifier(
        LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    )
    return make_pipeline(features, clf)


def decode(proba, classes, threshold):
    """Turn a probability matrix into label lists; every post gets at least one label."""
    preds = []
    for row in proba:
        idx = np.where(row >= threshold)[0]
        if len(idx) == 0:
            idx = [row.argmax()]
        preds.append([classes[i] for i in idx])
    return preds