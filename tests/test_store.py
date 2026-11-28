"""Tests that would have caught the two bugs this project actually had.

1. A store that serves facts from the future.
2. An inverted validity interval that silently makes a fact never valid.
"""

import numpy as np
import pytest

from mdl.churn import World
from mdl.facts import InvalidInterval, build_fact
from mdl.retrieve import Bm25Index, decay_weights, score_vector, top_k
from mdl.store import Store
from mdl.tasks import answer, make_queries


def small_world(churn="fast", interference=False, seed=0):
    world = World(n_entities=12, churn=churn, interference=interference, seed=seed).build()
    return world.churn_to(360)


def test_inverted_interval_is_rejected():
    with pytest.raises(InvalidInterval):
        build_fact(fact_id=0, entity_id=0, entity_name="a", attribute="address", value="x",
                   t_created=10.0, t_valid_from=10.0, t_valid_to=5.0)
    with pytest.raises(InvalidInterval):
        build_fact(fact_id=1, entity_id=0, entity_name="a", attribute="", value="x",
                   t_created=0.0, t_valid_from=0.0, t_valid_to=None)


def test_supersession_closes_the_old_interval_without_deleting():
    world = small_world()
    store = Store.from_world(world)
    superseded = [f for f in store.facts if f.superseded_by is not None]
    assert superseded, "fast churn should supersede something"
    assert all(f.t_valid_to is not None for f in superseded)
    assert len(store.facts) == len(world.facts)


def test_a_query_cannot_retrieve_a_fact_from_the_future():
    world = small_world()
    store = Store.from_world(world)
    arrays = store.arrays()
    index = Bm25Index(arrays["text"].tolist())
    queries = make_queries(world, 40, seed=3)
    for query in queries[:20]:
        relevance = index.scores(query.text)
        outcome = answer(index, relevance, arrays, query, 0.0, 5,
                         store_superseded=store.superseded_ids())
        top = np.where(arrays["fact_id"] == outcome.top1_fact_id)[0]
        assert arrays["t_valid_from"][top][0] <= query.t_now + 1e-9


def test_decay_prefers_the_newer_of_two_equally_relevant_facts():
    texts = ["a address old", "a address new"]
    index = Bm25Index(texts)
    relevance = index.scores("what is the address of a")
    weights = decay_weights(np.array([0.0, 100.0]), t_now=100.0, lam=0.01)
    score = score_vector(relevance, weights, 0.01)
    assert top_k(score, 1, texts).indices[0] == 1


def test_decay_weight_is_one_at_zero_lambda():
    weights = decay_weights(np.array([0.0, 500.0, 1000.0]), t_now=1000.0, lam=0.0)
    assert np.allclose(weights, 1.0)


def test_answer_is_exact_when_only_the_valid_fact_is_eligible():
    world = small_world()
    store = Store.from_world(world)
    arrays = store.arrays()
    index = Bm25Index(arrays["text"].tolist())
    queries = make_queries(world, 40, seed=5)
    correct = [answer(index, index.scores(q.text), arrays, q, 0.0, 5, valid_only=True).correct
               for q in queries]
    assert np.mean(correct) > 0.99


def test_interference_eviction_at_a_strict_threshold_changes_nothing():
    world = small_world(interference=True)
    plain = Store.from_world(world)
    evicted = Store.from_world(world).evict_interference(threshold=0.999)
    assert evicted.live_size() == plain.live_size()
