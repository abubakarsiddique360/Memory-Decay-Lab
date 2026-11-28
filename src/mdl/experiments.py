"""The sweep: worlds, queries, policies, and the lambda-star estimate.

Runtime is dominated by BM25, which is computed once per world and reused across
every decay rate — regenerating relevance per lambda would cost more than the
effect being measured.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .churn import World
from .policies import LAMBDAS, PolicySpec, make_store, policy_grid, run_query
from .retrieve import Bm25Index
from .tasks import make_queries

CHURN_LEVELS = ("slow", "medium", "fast")
INTERFERENCE = (False, True)
SEEDS = 20
QUERIES_PER_WORLD = 120
HORIZON_DAYS = 720.0


def build_world(churn: str, interference: bool, seed: int, n_entities: int = 50) -> World:
    world = World(n_entities=n_entities, churn=churn, interference=interference, seed=seed).build()
    return world.churn_to(HORIZON_DAYS)


def run_world(world: World, seed: int, policies: list[PolicySpec]) -> pd.DataFrame:
    queries = make_queries(world, QUERIES_PER_WORLD, seed=seed + 1000)
    rows = []
    cache: dict[tuple[str, float], tuple[Bm25Index, dict, list[int]]] = {}
    configurations = {(spec.kind, spec.threshold if spec.kind == "eviction" else 0.0)
                      for spec in policies}
    for kind, threshold in sorted(configurations):
        store = make_store(world, kind, threshold=threshold or 0.90)
        arrays = store.arrays()
        index = Bm25Index(arrays["text"].tolist())
        superseded = store.superseded_ids()
        rel = np.vstack([index.scores(q.text) for q in queries])
        truth_age = {}
        for query in queries:
            hit = arrays["t_valid_from"][arrays["fact_id"] == query.truth_fact_id]
            truth_age[query.query_id] = float(query.t_now - hit[0]) if hit.size else float("nan")
        for spec in [s for s in policies
                     if s.kind == kind
                     and (s.threshold == threshold or s.kind != "eviction")]:
            for i, query in enumerate(queries):
                outcome = run_query(index, rel[i], arrays, query, spec, superseded,
                                    rng=np.random.default_rng(seed * 10_000 + i))
                rows.append({
                    "churn": world.churn, "interference": world.interference, "seed": seed,
                    "policy": spec.label(), "lam": spec.lam, "prune": spec.prune,
                    "query_id": query.query_id, "entity_id": query.entity_id,
                    "attribute": query.attribute, "age_days": truth_age[query.query_id],
                    "correct": outcome.correct, "contaminated": outcome.contaminated,
                    "tokens": outcome.tokens, "rank": outcome.rank_of_correct,
                    "live_facts": int(np.isfinite(rel[i] * (arrays["t_valid_from"] <= query.t_now)).sum()),
                })
    return pd.DataFrame(rows)


def fit_lambda_star(curve: pd.DataFrame) -> dict[str, float]:
    """Quadratic fit to accuracy against log-lambda, with the peak reported in lambda.

    Fitting in log space keeps the eight grid points roughly equidistant, which
    a plain quadratic over 0 to 1 does not.
    """
    curve = curve.sort_values("lam")
    x = curve["lam"].to_numpy(float)
    y = curve["accuracy"].to_numpy(float)
    keep = x > 0
    if keep.sum() < 3:
        return {"lam_star": 0.0, "peak_accuracy": float(y.max()), "a": float("nan")}
    lx = np.log10(x[keep])
    coeffs = np.polyfit(lx, y[keep], 2)
    a, b, _ = coeffs
    if a >= 0:
        idx = int(np.argmax(y))
        return {"lam_star": float(x[idx]), "peak_accuracy": float(min(1.0, y[idx])), "a": float(a)}
    peak_lx = -b / (2 * a)
    lo, hi = lx.min(), lx.max()
    peak_lx = float(np.clip(peak_lx, lo, hi))
    peak = float(np.clip(np.polyval(coeffs, peak_lx), 0.0, 1.0))
    return {"lam_star": float(10 ** peak_lx), "peak_accuracy": peak,
            "a": float(a), "log_peak": peak_lx, "at_grid_edge": bool(np.isclose(peak_lx, lo) or np.isclose(peak_lx, hi))}


def cluster_bootstrap_lambda_star(frame: pd.DataFrame, n_boot: int = 400, seed: int = 0) -> dict:
    """Bootstrap over entities, not queries: repeated queries about one entity are not independent."""
    rng = np.random.default_rng(seed)
    decay = frame[(frame["policy"].str.startswith("decay-")) & (~frame["prune"])]
    per_entity = decay.groupby(["churn", "interference", "lam", "entity_id"])["correct"].mean().reset_index()
    out = {}
    for (churn, interference), block in per_entity.groupby(["churn", "interference"]):
        entities = block["entity_id"].unique()
        point = fit_lambda_star(
            block.groupby("lam")["correct"].mean().reset_index().rename(columns={"correct": "accuracy"}))
        draws = []
        for _ in range(n_boot):
            pick = rng.choice(entities, size=len(entities), replace=True)
            sample = block[block["entity_id"].isin(pick)]
            curve = sample.groupby("lam")["correct"].mean().reset_index().rename(columns={"correct": "accuracy"})
            draws.append(fit_lambda_star(curve)["lam_star"])
        lo, hi = np.quantile(draws, [0.025, 0.975])
        out[f"{churn}|{interference}"] = {
            "lam_star": point["lam_star"], "peak_accuracy": point["peak_accuracy"],
            "lo": float(lo), "hi": float(hi),
            "accuracy_at_zero": float(block[block["lam"] == 0]["correct"].mean()),
        }
    return out


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["churn", "interference", "policy", "lam", "prune"]).agg(
        accuracy=("correct", "mean"),
        contamination=("contaminated", "mean"),
        tokens=("tokens", "mean"),
        mean_rank=("rank", "mean"),
        n=("correct", "size"),
    ).reset_index()
    return grouped.sort_values(["churn", "interference", "policy"])


def main(out: str = "results", seeds: int = SEEDS) -> None:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    policies = policy_grid()
    frames = []
    for churn in CHURN_LEVELS:
        for interference in INTERFERENCE:
            for seed in range(seeds):
                world = build_world(churn, interference, seed)
                frames.append(run_world(world, seed, policies))
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(out_dir / "queries.csv", index=False)

    summary = summarise(frame)
    summary.to_csv(out_dir / "summary.csv", index=False)

    stars = cluster_bootstrap_lambda_star(frame)
    decay_curve = summary[(~summary["prune"]) & summary["policy"].str.startswith("decay-")]

    payload = {
        "lambda_star": stars,
        "lambdas": list(LAMBDAS),
        "grid": summary.to_dict(orient="records"),
        "n_worlds": len(CHURN_LEVELS) * len(INTERFERENCE) * seeds,
        "queries_per_world": QUERIES_PER_WORLD,
        "seeds": seeds,
        "tau_days": 30.0,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(stars, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    main(ap.parse_args().out, ap.parse_args().seeds)
