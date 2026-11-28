"""Retrieval: BM25 relevance times a decay term, kept strictly separate.

score(q, f) = relevance(q, f) * exp(-lambda * (t_now - t_f) / tau)

The two factors are multiplied, never folded together. If decay were baked into
the relevance model there would be no way to attribute a change in accuracy to
the decay rate rather than to a differently shaped scorer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy import sparse

TOKEN = re.compile(r"[a-z0-9]+")

# One month, so that the lambda grid spans "forget within a season" at 0.01 to
# "forget within a week" at 2. With tau fixed at a single day the whole grid
# degenerates: every fact older than a fortnight gets a weight of zero and the
# ranking becomes noise.
TAU_DAYS = 30.0


def tokenise(text: str) -> list[str]:
    return TOKEN.findall(str(text).lower())


def token_count(text: str) -> int:
    """Word tokens, the unit the budget control is expressed in."""
    return len(tokenise(text))


class Bm25Index:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        docs = [tokenise(t) for t in texts]
        vocab: dict[str, int] = {}
        rows, cols, counts = [], [], []
        for i, tokens in enumerate(docs):
            for token in tokens:
                if token not in vocab:
                    vocab[token] = -1
                rows.append(i)
                cols.append(token)
                counts.append(1.0)
        self.vocab = {}
        for i, token in enumerate(sorted({c for c in cols})):
            self.vocab[token] = i
        n_docs = len(docs)
        col_idx = [self.vocab[c] for c in cols]
        self.tf = sparse.csr_matrix((counts, (rows, col_idx)),
                                    shape=(n_docs, max(1, len(self.vocab))))
        df = np.asarray((self.tf > 0).sum(axis=0)).ravel()
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        self.doc_len = np.asarray(self.tf.sum(axis=1)).ravel()
        self.avg_len = float(self.doc_len.mean()) if n_docs else 1.0
        self.n_docs = n_docs
        # BM25 term saturation, precomputed once because it never depends on the query
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avg_len, 1e-9))
        row_idx = np.repeat(np.arange(n_docs), np.diff(self.tf.indptr))
        data = self.tf.data * (self.k1 + 1.0) / (self.tf.data + norm[row_idx])
        self._weighted = sparse.csr_matrix((data, self.tf.indices, self.tf.indptr),
                                           shape=self.tf.shape)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for one query."""
        tokens = tokenise(query)
        if not tokens:
            return np.zeros(self.n_docs)
        q_idx = np.array([self.vocab[t] for t in tokens if t in self.vocab], dtype=int)
        if q_idx.size == 0:
            return np.zeros(self.n_docs)
        q_tf = np.bincount(q_idx, minlength=len(self.vocab)).astype(float)
        return np.asarray(self._weighted @ (q_tf * self.idf)).ravel()

    def score_matrix(self, queries: list[str]) -> np.ndarray:
        """(Q, N) matrix of BM25 scores."""
        return np.vstack([self.scores(q) for q in queries]) if queries else np.zeros((0, self.n_docs))


def decay_weights(t_valid_from: np.ndarray, t_now: float, lam: float) -> np.ndarray:
    age = np.clip(t_now - t_valid_from, 0.0, None)
    return np.exp(-lam * age / TAU_DAYS)


@dataclass
class Retrieved:
    indices: np.ndarray      # positions into the store arrays
    scores: np.ndarray
    weights: np.ndarray
    tokens: int


def score_vector(relevance: np.ndarray, weights: np.ndarray, lam: float,
                 weight_floor: float = 0.0, recency_first: bool = False,
                 t_valid_from: np.ndarray | None = None) -> np.ndarray:
    """The single place where a ranking score is defined.

    ``weight_floor`` prunes facts whose decay weight has fallen below the floor,
    which is what makes decay shrink the retrieved token count. That pruning is
    the token-budget confound this project has to control, so it is a switch
    rather than a hidden default.
    """
    if recency_first:
        if t_valid_from is None:
            raise ValueError("recency_first needs the facts' valid-from times")
        score = -np.asarray(t_valid_from, dtype=float)
    else:
        score = relevance * weights
    if lam > 0 and weight_floor > 0:
        score = np.where(weights < weight_floor, -np.inf, score)
    return score


def top_k(score: np.ndarray, k: int, texts: list[str],
          rng: np.random.Generator | None = None, random_ties: bool = False) -> Retrieved:
    if score.size == 0:
        return Retrieved(np.array([], int), np.array([]), np.array([]), 0)
    if random_ties and rng is not None:
        score = score + rng.normal(0, 1e-9, size=score.shape)
    k = min(k, score.size)
    idx = np.argpartition(-score, k - 1)[:k]
    idx = idx[np.argsort(-score[idx])]
    tokens = sum(token_count(texts[i]) for i in idx)
    return Retrieved(idx, score[idx], np.ones(idx.size), tokens)


def retrieve(relevance: np.ndarray, weights: np.ndarray, texts: list[str], k: int,
             lam: float, weight_floor: float = 0.0, rng: np.random.Generator | None = None,
             random_ties: bool = False, recency_first: bool = False,
             t_valid_from: np.ndarray | None = None) -> Retrieved:
    score = score_vector(relevance, weights, lam, weight_floor, recency_first, t_valid_from)
    return top_k(score, k, texts, rng=rng, random_ties=random_ties)
