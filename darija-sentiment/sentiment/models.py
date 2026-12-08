from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


def word_tfidf():
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"\S+")


def char_tfidf():
    # char n-grams inside word boundaries: robust to Darija's free spelling and to clitics
    # glued to words (و, ال, ب, ف, ما...ش)
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000)


def both():
    return FeatureUnion([("w", word_tfidf()), ("c", char_tfidf())])


def make(name, C=None):
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "word_nb":
        return Pipeline([("x", word_tfidf()), ("m", ComplementNB(alpha=0.3))])
    if name == "word_lr":
        return Pipeline([("x", word_tfidf()), ("m", LogisticRegression(C=C or 4, max_iter=3000, class_weight="balanced"))])
    if name == "char_lr":
        return Pipeline([("x", char_tfidf()), ("m", LogisticRegression(C=C or 4, max_iter=3000, class_weight="balanced"))])
    if name == "word_char_lr":
        return Pipeline([("x", both()), ("m", LogisticRegression(C=C or 4, max_iter=3000, class_weight="balanced"))])
    if name == "word_char_svm":
        return Pipeline([("x", both()), ("m", LinearSVC(C=C or 0.3, class_weight="balanced"))])
    raise ValueError(name)


NAMES = ["majority", "word_nb", "word_lr", "char_lr", "word_char_lr", "word_char_svm"]
