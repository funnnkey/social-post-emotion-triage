"""Supervised reference model: TF-IDF (word + character n-grams) + logistic regression.

This is the strongest cheap baseline: it needs a labelled training set, but once
it has one it is fast and accurate. Reported as the "what labels buy you" line.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

LABELS = ["anger", "joy", "optimism", "sadness"]


def build_model() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])
    return Pipeline([
        ("features", features),
        ("clf", LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced")),
    ])
