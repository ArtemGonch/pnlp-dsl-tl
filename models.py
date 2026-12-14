"""Text-only baseline, hierarchical heads and cross-fitted regional evidence."""
from dataclasses import dataclass
import re
import warnings

import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion

from data import key

SEED = 17
SHIFTS = (-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1)
WEIGHTS = (0, 0.25, 0.5, 0.75, 1)
TOKEN = re.compile(r"(?u)\b\w+\b")


def logistic():
    return LogisticRegression(C=1, max_iter=500, tol=1e-5, random_state=SEED)


def common_shift(p, shift):
    """Add the same log-odds shift to common vs. regional in each language."""
    if shift == 0:
        return p.copy()
    rows = p.reshape(-1, 3, 3)
    weights = np.array([np.exp(shift), 1.0, 1.0])
    weighted = rows * weights
    total = weighted.sum(axis=2, keepdims=True)
    scale = np.divide(rows.sum(axis=2, keepdims=True), total,
                      out=np.zeros_like(total), where=total > 0)
    return (weighted * scale).reshape(-1, 9)


@dataclass
class Head:
    router: object
    common: list
    regional: list

    @classmethod
    def train(cls, text_features, dialect_features, labels):
        lang = labels // 3
        router = logistic().fit(text_features, lang)
        common, regional = [], []
        for i in range(3):
            subset = lang == i
            varieties = subset & (labels % 3 != 0)
            common.append(logistic().fit(dialect_features[subset], (labels[subset] % 3 == 0)))
            regional.append(logistic().fit(dialect_features[varieties], labels[varieties] % 3))
        return cls(router, common, regional)

    def predict(self, text_features, dialect_features):
        route = self.router.predict_proba(text_features)
        columns = []
        for i, (gate, expert) in enumerate(zip(self.common, self.regional, strict=True)):
            gate_probs = gate.predict_proba(dialect_features)
            columns.append(np.column_stack([
                gate_probs[:, 1], gate_probs[:, :1] * expert.predict_proba(dialect_features)
            ]) * route[:, i, None])
        return np.hstack(columns)


class Evidence:
    def __init__(self):
        self.banks = [
            CountVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, binary=True),
            CountVectorizer(token_pattern=TOKEN.pattern, ngram_range=(1, 2), min_df=3, binary=True),
        ]

    def fit(self, texts, labels):
        self.weights = []
        for bank in self.banks:
            counts = bank.fit_transform(texts)
            weights = []
            for label in (1, 2, 4, 5, 7, 8):
                own = labels == label
                peer = (labels // 3 == label // 3) & ~own
                hits = np.asarray(counts[own].sum(axis=0)).ravel()
                others = np.asarray(counts[peer].sum(axis=0)).ravel()
                odds = np.log((hits + 1) / (own.sum() - hits + 1))
                odds -= np.log((others + 1) / (peer.sum() - others + 1))
                odds[(hits + others < 3) | (np.abs(odds) < np.log(2))] = 0
                weights.append(odds)
            self.weights.append(np.stack(weights, axis=1))
        return self

    def transform(self, texts):
        blocks = []
        for bank, weights in zip(self.banks, self.weights, strict=True):
            counts = bank.transform(texts)
            denominator = np.maximum(1, counts.getnnz(axis=1))[:, None]
            pos = np.maximum(weights, 0)
            neg = np.maximum(-weights, 0)
            blocks.append(np.hstack([
                counts @ pos / denominator, counts @ neg / denominator,
                counts @ (pos > 0) / denominator, counts @ (neg > 0) / denominator,
            ]))
        return np.hstack(blocks)


@dataclass
class Linear:
    vectorizer: object
    words: object
    flat: object
    bayes: object
    hierarchy: Head
    regional: Head
    evidence: Evidence
    scale: np.ndarray

    @classmethod
    def train(cls, texts, labels):
        features = FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2)),
            ("word", TfidfVectorizer(token_pattern=TOKEN.pattern, ngram_range=(1, 2), min_df=2)),
        ])
        x = features.fit_transform(texts)
        words = CountVectorizer(token_pattern=TOKEN.pattern, ngram_range=(1, 2), min_df=2)
        bayes = MultinomialNB(alpha=1).fit(words.fit_transform(texts), labels)
        texts = np.array(texts)
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        grouped = [key(text) for text in texts]
        oof = np.zeros((len(texts), 48))
        for train, held in folds.split(texts, labels, grouped):
            bank = Evidence().fit(texts[train], labels[train])
            oof[held] = bank.transform(texts[held])
        scale = np.maximum(oof.std(axis=0), 0.01)
        augmented = sparse.hstack([x, oof / scale], format="csr")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            flat = logistic().fit(x, labels)
            h1 = Head.train(x, x, labels)
            h2 = Head.train(x, augmented, labels)
        return cls(features, words, flat, bayes, h1, h2, Evidence().fit(texts, labels), scale)

    def predict(self, texts, base=None):
        if base == "NB":
            return self.bayes.predict_proba(self.words.transform(texts))
        x = self.vectorizer.transform(texts)
        if base == "B0":
            return self.flat.predict_proba(x)
        if base == "H1":
            return self.hierarchy.predict(x, x)
        evidence = self.evidence.transform(texts)
        if base in ("H2-no-char", "H2-no-word"):
            bank = slice(0,24) if base == "H2-no-char" else slice(24,48)
            evidence[:,bank] = 0
        augmented = sparse.hstack([x, evidence / self.scale], format="csr")
        h2 = self.regional.predict(x, augmented)
        if base is not None:
            return h2
        return dict(NB=self.bayes.predict_proba(self.words.transform(texts)),
                    B0=self.flat.predict_proba(x), H1=self.hierarchy.predict(x, x), H2=h2)


def evidence_slices(evidence):
    # Positive support for each region. Pos coverage occupies columns 12..17 in each bank.
    supports = evidence[:, 12:18] + evidence[:, 36:42]
    return {"no regional cues": supports.max(axis=1) == 0,
            "bilateral cues": ((supports.reshape(-1, 3, 2) > 0).all(axis=2)).any(axis=1)}
