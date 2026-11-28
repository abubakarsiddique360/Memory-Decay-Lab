"""Policies: what a memory layer can do about staleness.

Four families, compared on the same queries and the same store:

- time decay, which demotes everything old without knowing why;
- interference eviction, which drops a fact when a near-identical entity
  contradicts it;
- consolidation, which deletes superseded rows outright (the thing this project
  argues against, included so the argument can be measured);
- baselines that can lose: recency-first, random tie-breaking, the oracle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .churn import World
from .retrieve import Bm25Index, decay_weights, score_vector, top_k
from .store import Store
from .tasks import Outcome, Query

LAMBDAS = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.2, 1.0)
DEFAULT_K = 5
PRUNE_FLOOR = 0.02


@dataclass(frozen=True)
class PolicySpec:
    name: str
    kind: str                 # decay | eviction | consolidation | recency | random | oracle
    lam: float = 0.0
    prune: bool = False
    k: int = DEFAULT_K
    threshold: float = 0.90   # name similarity required before merging two records

    def label(self) -> str:
        if self.kind == "decay":
            return f"decay-{self.lam:g}" + ("-pruned" if self.prune else "")
        if self.kind == "eviction":
            return f"eviction-{self.threshold:g}" + ("+decay" if self.lam > 0 else "")
        return self.name


def make_store(world: World, kind: str, threshold: float = 0.90) -> Store:
    """Stores that differ by what was *written*, not by how a query is scored."""
    store = Store.from_world(world)
    if kind == "eviction":
        store.evict_interference(threshold=threshold)
    return store


def run_query(index: Bm25Index, relevance: np.ndarray, arrays: dict, query: Query,
              spec: PolicySpec, superseded: set[int],
              rng: np.random.Generator | None = None) -> Outcome:
    """One query under one policy. Kept branch-light so the sweep stays cheap."""
    weights = decay_weights(arrays["t_valid_from"], query.t_now, spec.lam)
    texts = arrays["text"].tolist()
    written = arrays["t_valid_from"] <= query.t_now
    rel = np.where(written, relevance, 0.0)

    if spec.kind == "oracle":
        t_to = arrays["t_valid_to"]
        rel = np.where(written & (np.isnan(t_to) | (t_to > query.t_now)), rel, 0.0)
    elif spec.kind == "consolidation":
        # delete rows as soon as they go stale: the "database, not a memory
        # policy" control, which cannot fail at this task by construction
        t_to = arrays["t_valid_to"]
        rel = np.where(written & (np.isnan(t_to) | (t_to > query.t_now)), rel, 0.0)

    if spec.kind == "recency":
        # most-recent-first within the set of near-equal relevance scores, which
        # is the blunt baseline the plan asks for: it solves the tie whenever the
        # group can be isolated, and fails when a near-duplicate entity is in it
        cutoff = 0.9 * float(rel.max()) if rel.size else 0.0
        score = np.where(rel >= cutoff, -arrays["t_valid_from"], -np.inf)
        got = top_k(score, spec.k, texts)
        return _outcome_from(got, score, arrays, query, superseded)

    score = score_vector(rel, weights, spec.lam,
                         weight_floor=PRUNE_FLOOR if spec.prune else 0.0,
                         recency_first=False,
                         t_valid_from=arrays["t_valid_from"])
    got = top_k(score, spec.k, texts, rng=rng, random_ties=(spec.kind == "random"))
    return _outcome_from(got, score, arrays, query, superseded)


def _outcome_from(got, score: np.ndarray, arrays: dict, query: Query,
                  superseded: set[int]) -> Outcome:
    if got.indices.size == 0:
        return Outcome(False, False, 0, -1, -1, 0, "")
    top = int(got.indices[0])
    top_fact = int(arrays["fact_id"][top])
    correct = top_fact == query.truth_fact_id
    contaminated = ((not correct) and top_fact in superseded
                    and arrays["entity_id"][top] == query.entity_id
                    and arrays["attribute"][top] == query.attribute)
    truth_mask = arrays["fact_id"] == query.truth_fact_id
    if truth_mask.any():
        truth_score = float(score[truth_mask][0])
        rank = int((score > truth_score).sum()) if np.isfinite(truth_score) else -1
    else:
        rank = -1
    return Outcome(correct, bool(contaminated), got.tokens, rank, top_fact,
                   int(np.isfinite(score).sum()), str(arrays["value"][top]))


def policy_grid() -> list[PolicySpec]:
    specs = [PolicySpec(f"decay-{lam:g}", "decay", lam=lam) for lam in LAMBDAS]
    specs += [PolicySpec(f"decay-{lam:g}-pruned", "decay", lam=lam, prune=True)
              for lam in (0.05, 0.2)]
    specs += [
        PolicySpec("eviction-0.9", "eviction", threshold=0.90),
        PolicySpec("eviction-0.95", "eviction", threshold=0.95),
        PolicySpec("eviction-0.9+decay", "eviction", lam=0.005, threshold=0.90),
        PolicySpec("consolidation", "consolidation"),
        PolicySpec("recency-first", "recency"),
        PolicySpec("random-ties", "random"),
        PolicySpec("oracle", "oracle"),
    ]
    return specs
