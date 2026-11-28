"""The store: append-only, with deliberately weak eviction.

Nothing is deleted when a fact is superseded. That is a design decision rather
than an oversight: if stale facts vanished, decay would have nothing to fix and
the experiment would measure a database instead of a memory policy.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field

import numpy as np

from .churn import World
from .facts import Fact


@dataclass
class Store:
    facts: list[Fact] = field(default_factory=list)
    evicted: set[int] = field(default_factory=set)
    eviction_log: list[tuple[int, int, str]] = field(default_factory=list)

    @classmethod
    def from_world(cls, world: World) -> "Store":
        return cls(facts=list(world.facts))

    # -- views used by retrieval -------------------------------------------
    def active(self) -> list[Fact]:
        return [f for f in self.facts if f.fact_id not in self.evicted]

    @property
    def size(self) -> int:
        return len(self.facts)

    def live_size(self) -> int:
        return len(self.facts) - len(self.evicted)

    # -- policies ----------------------------------------------------------
    def evict_interference(self, threshold: float = 0.88) -> "Store":
        """Drop a fact when a newer one describes a near-identical entity.

        The trigger is entity similarity plus matching attribute, not age. Two
        accounts with adjacent numbers, or two people with one-letter name
        differences, are indistinguishable to a lexical retriever and equally
        fresh to a temporal one; only a contradiction check separates them.

        Similarity depends on the pair of entities, not on the pair of facts, so
        it is computed once per entity pair. Recomputing it per fact pair is
        quadratic in the number of facts and dominates the whole sweep otherwise.
        """
        names = sorted({f.entity_id: f.entity_name for f in self.facts}.items())
        entity_ids = [entity_id for entity_id, _ in names]
        label = dict(names)
        similar: dict[int, list[int]] = {entity_id: [] for entity_id in entity_ids}
        for i, a in enumerate(entity_ids):
            for b in entity_ids[i + 1:]:
                if difflib.SequenceMatcher(None, label[a], label[b]).ratio() >= threshold:
                    similar[a].append(b)
                    similar[b].append(a)

        newest: dict[tuple[int, str], float] = {}
        for fact in self.facts:
            key = (fact.entity_id, fact.attribute)
            newest[key] = max(newest.get(key, -np.inf), fact.t_valid_from)

        for fact in self.facts:
            rivals = similar.get(fact.entity_id, [])
            if not rivals:
                continue
            cutoff = max((newest.get((r, fact.attribute), -np.inf) for r in rivals), default=-np.inf)
            if np.isfinite(cutoff) and fact.t_valid_from < cutoff:
                self.evicted.add(fact.fact_id)
                self.eviction_log.append((fact.fact_id, -1, "interference"))
        return self

    def superseded_ids(self) -> set[int]:
        return {f.fact_id for f in self.facts if f.superseded_by is not None}

    def arrays(self) -> dict[str, np.ndarray]:
        active = self.active()
        return {
            "fact_id": np.array([f.fact_id for f in active]),
            "entity_id": np.array([f.entity_id for f in active]),
            "t_valid_from": np.array([f.t_valid_from for f in active], dtype=float),
            "t_valid_to": np.array([np.nan if f.t_valid_to is None else f.t_valid_to
                                    for f in active], dtype=float),
            "text": np.array([f.text for f in active], dtype=object),
            "value": np.array([f.value for f in active], dtype=object),
            "attribute": np.array([f.attribute for f in active], dtype=object),
        }
