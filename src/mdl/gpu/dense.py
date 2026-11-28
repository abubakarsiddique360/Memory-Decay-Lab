"""Dense retrieval at production scale.

At 50 entities the correct fact is usually the only candidate, so decay has
little to do. At a million facts every query has thousands of plausible
neighbours and recency becomes the main tie-breaker. That is why the scale
experiment is the decisive test rather than a demonstration.

Shape of the work: similarity is one GEMM per query chunk and is independent of
the decay rate, so it is computed once and cached. Decay is then a broadcast
multiply over that matrix, which is exactly the shape a GPU likes.
"""

from __future__ import annotations

import time

import numpy as np
import torch

D_MODEL = 384


def synthetic_world(n_facts: int, n_slots: int, horizon: float = 720.0, seed: int = 0):
    """A churn history as arrays: one row per fact, validity from the next row."""
    rng = np.random.default_rng(seed)
    slot = rng.integers(0, n_slots, n_facts)
    t_from = rng.uniform(0.0, horizon, n_facts)
    order = np.lexsort((t_from, slot))
    slot, t_from = slot[order], t_from[order]

    t_to = np.full(n_facts, np.inf, dtype=float)
    same_slot_next = np.r_[slot[1:] == slot[:-1], False]
    t_to[:-1] = np.where(same_slot_next[:-1], t_from[1:], np.inf)

    attributes = np.array(["address", "phone", "plan", "employer", "birth_date", "blood_group"])
    attr = attributes[slot % len(attributes)]
    entity = slot // len(attributes)
    value = np.array([f"value {i}" for i in range(n_facts)])
    text = np.char.add(np.char.add(np.char.add(np.char.add("entity ", entity.astype(str)), " "),
                                   np.char.add(attr, " ")), value)
    return {"slot": slot, "entity": entity, "attr": attr, "t_from": t_from,
            "t_to": t_to, "text": text, "value": value}


def truth_fact(world: dict, slot: int, t_now: float) -> int:
    """Index of the fact valid in ``slot`` at ``t_now`` (-1 when there is none)."""
    lo = np.searchsorted(world["slot"], slot, side="left")
    hi = np.searchsorted(world["slot"], slot, side="right")
    candidates = np.arange(lo, hi)
    valid = candidates[world["t_from"][candidates] <= t_now]
    return int(valid[np.argmax(world["t_from"][valid])]) if valid.size else -1


def make_queries(world: dict, n: int, seed: int = 0, t_now: float = 720.0):
    """Queries asked at a single snapshot time, so every fact has one well-defined age."""
    rng = np.random.default_rng(seed + 5)
    slots = rng.integers(0, world["slot"].max() + 1, n)
    texts, truth = [], []
    for slot in slots:
        idx = truth_fact(world, int(slot), t_now)
        if idx < 0:
            continue
        entity = int(world["entity"][idx])
        attr = str(world["attr"][idx]).replace("_", " ")
        texts.append(f"what is the {attr} of entity {entity}")
        truth.append(idx)
    return texts, np.array(truth)


@torch.no_grad()
def encode(texts, model, tokenizer, device: str, batch: int = 512) -> torch.Tensor:
    out = []
    for i in range(0, len(texts), batch):
        enc = tokenizer(list(texts[i:i + batch]), return_tensors="pt", padding=True,
                        truncation=True, max_length=32).to(device)
        hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
        pooled = torch.nn.functional.normalize(pooled.float(), dim=-1)
        out.append(pooled.cpu())
    return torch.cat(out)


def run_scale(model_id: str, store_sizes, lambdas, n_queries: int = 500,
              device: str = "cuda", seed: int = 0) -> dict:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    if device == "cuda":
        model = model.half()

    results = {}
    for n_facts in store_sizes:
        world = synthetic_world(n_facts, n_slots=max(64, n_facts // 8), seed=seed)
        started = time.perf_counter()
        fact_vecs = encode(world["text"], model, tokenizer, device)
        encode_seconds = time.perf_counter() - started

        query_texts, truth = make_queries(world, n_queries, seed=seed)
        query_vecs = encode(query_texts, model, tokenizer, device)

        fact_gpu = fact_vecs.to(device).half()
        query_gpu = query_vecs.to(device).half()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        sim = query_gpu @ fact_gpu.T                       # (Q, N) fp16
        t_from = torch.as_tensor(world["t_from"], dtype=torch.float32, device=device)
        truth_idx = torch.as_tensor(truth, device=device)

        per_lambda = {}
        for lam in lambdas:
            weight = torch.exp(-lam * (720.0 - t_from).clamp_min(0) / 30.0)
            chosen = []
            for start in range(0, sim.shape[0], 64):
                block = sim[start:start + 64].float() * weight.unsqueeze(0)
                chosen.append(block.argmax(dim=1))
            chosen = torch.cat(chosen)
            per_lambda[lam] = float((chosen == truth_idx).float().mean())
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device == "cuda" else 0.0
        results[n_facts] = {
            "facts": int(n_facts), "queries": int(len(truth)),
            "encode_seconds": encode_seconds,
            "seconds": elapsed,
            "queries_per_second": float(len(truth) * len(lambdas) / elapsed),
            "peak_vram_mb": peak,
            "accuracy": {str(lam): acc for lam, acc in per_lambda.items()},
        }
        del fact_gpu, query_gpu, sim
        if device == "cuda":
            torch.cuda.empty_cache()
    return results
