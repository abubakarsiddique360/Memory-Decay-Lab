"""Queries with exact ground truth, and the scoring harness.

The answer is a lookup, so no language model is involved: an LLM would add
variance and tell us nothing about whether the right fact survived retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .churn import ATTRIBUTES, World
from .retrieve import Bm25Index, decay_weights, score_vector, top_k


@dataclass(frozen=True)
class Query:
    query_id: int
    entity_id: int
    attribute: str
    t_now: float
    text: str
    truth_value: str
    truth_fact_id: int


def make_queries(world: World, n: int, seed: int, horizon_days: float | None = None) -> list[Query]:
    """Queries that name the entity fully, so the task always has one answer."""
    rng = np.random.default_rng(seed)
    horizon = horizon_days or world.horizon_days
    attributes = list(ATTRIBUTES)
    queries: list[Query] = []
    attempts = 0
    while len(queries) < n and attempts < n * 20:
        attempts += 1
        t_now = float(rng.uniform(horizon * 0.25, horizon))
        entity_id = int(rng.integers(world.n_entities))
        attribute = attributes[int(rng.integers(len(attributes)))]
        truth = world.truth_at(t_now, entity_id, attribute)
        if truth is None:
            continue
        queries.append(Query(
            query_id=len(queries), entity_id=entity_id, attribute=attribute, t_now=t_now,
            text=f"what is the {attribute.replace('_', ' ')} of {world.names[entity_id]}",
            truth_value=truth.value, truth_fact_id=truth.fact_id,
        ))
    return queries


@dataclass
class Outcome:
    correct: bool
    contaminated: bool
    tokens: int
    rank_of_correct: int
    top1_fact_id: int
    n_candidates: int
    answer: str


def answer(index: Bm25Index, relevance_row: np.ndarray, arrays: dict, query: Query,
           lam: float, k: int, *, weight_floor: float = 0.0, store_superseded: set[int] | None = None,
           valid_only: bool = False, rng: np.random.Generator | None = None,
           random_ties: bool = False, recency_first: bool = False) -> Outcome:
    """Retrieve, answer, and record whether a stale fact won."""
    weights = decay_weights(arrays["t_valid_from"], query.t_now, lam)
    texts = arrays["text"].tolist()

    # A store at time t contains only facts written by t. Without this mask a
    # query can retrieve a fact from the future, which makes every later
    # comparison meaningless.
    written = arrays["t_valid_from"] <= query.t_now
    relevance_row = np.where(written, relevance_row, 0.0)

    if valid_only:
        # oracle control: only facts whose interval contains t_now are eligible
        t_to = arrays["t_valid_to"]
        mask = written & (np.isnan(t_to) | (t_to > query.t_now))
        relevance_row = np.where(mask, relevance_row, 0.0)

    score = score_vector(relevance_row, weights, lam, weight_floor, recency_first,
                         arrays["t_valid_from"])
    got = top_k(score, k, texts, rng=rng, random_ties=random_ties)

    if got.indices.size == 0:
        return Outcome(False, False, 0, -1, -1, 0, "")

    top = int(got.indices[0])
    top_fact = int(arrays["fact_id"][top])
    answer_value = str(arrays["value"][top])
    correct = top_fact == query.truth_fact_id

    superseded = store_superseded or set()
    contaminated = (not correct) and (top_fact in superseded) and \
                   (arrays["entity_id"][top] == query.entity_id) and \
                   (arrays["attribute"][top] == query.attribute)

    truth_mask = arrays["fact_id"] == query.truth_fact_id
    if truth_mask.any():
        truth_score = float(score[truth_mask][0])
        rank = int((score > truth_score).sum()) if np.isfinite(truth_score) else -1
    else:
        rank = -1

    return Outcome(correct, bool(contaminated), got.tokens, rank, top_fact,
                   int(np.isfinite(score).sum()), answer_value)
