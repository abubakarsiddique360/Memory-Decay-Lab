# Memory-Decay-Lab

> Remembering everything is not neutral. At high churn it is worse than choosing
> to forget, and this measures how fast to forget.

A memory store that keeps every version of every fact and ranks purely by
relevance returns the current address and the one from two years ago, and the
answer depends on which one happened to score higher. Forgetting is therefore not
a storage optimisation. It is a correctness mechanism.

Eight decay rates, three churn rates, interference on and off, twenty seeds, one
frozen generator, and the token-budget control that a reviewer asks about first.

## Headline result

| Churn | Optimal Î» | Accuracy at Î»\* | Accuracy at Î» = 0 | Stale-first at Î» = 0 |
|---|---:|---:|---:|---:|
| slow (180 d) | 0.00058 [0.00050, 0.00066] | 0.984 | 0.882 | 7% |
| medium (30 d) | 0.00170 [0.00155, 0.00184] | 0.922 | 0.537 | 36% |
| fast (7 d) | 0.00266 [0.00255, 0.00279] | 0.904 | 0.415 | 46% |

Intervals are a cluster bootstrap over entities, not over queries: several
questions about one person are not independent evidence.

The optimum is interior and the peak is flat between roughly 0.002 and 0.02, which
is a design statement rather than a tuning result: **any modest decay is much
better than none, and the exact rate matters far less than the decision to decay at
all.** Î»\* increases monotonically with churn, as hypothesised, but the peak is
broad enough that a single default of Î» = 0.005 would have landed within two
points of the optimum at every churn level tested.

![Accuracy against decay rate](figures/fig1_decay.png)

## Why the optimum exists, and why it collapses

Two failure modes trade against each other.

- **No decay.** Superseded facts are never deleted, so the stale version of a fact
  competes with the current one on equal relevance and sometimes wins. This is the
  contamination column above: 46% of fast-churn answers are a stale fact ranked
  first.
- **Too much decay.** Permanent attributes â€” a birth date, a blood group â€” were
  written once, years ago. Aggressive decay demotes them below facts that are
  recent and irrelevant. At Î» = 1, accuracy falls to 0.25 at every churn level for
  exactly this reason.

The middle of the curve is where stale facts lose and permanent facts survive, and
the retention curve shows it directly.

![Retention curve](figures/fig2_retention.png)

## The confound, controlled

Decay is often implemented as a weight floor that prunes the tail, which shortens
the retrieved context. If decayed retrieval wins, the sceptical explanation is
"you used fewer tokens".

| Fast churn | Î» = 0 | Î» = 0.01 |
|---|---:|---:|
| Mean retrieved tokens, fixed k = 5 | 25.6 | 25.7 |
| Mean retrieved tokens, pruning variant | 25.6 | 24.3 |
| Accuracy, fixed k | 0.410 | 0.861 |
| Accuracy, pruning variant | 0.410 | 0.744 |

At a matched budget the gain survives untouched, and it is *larger* than in the
pruning variant â€” pruning removes the correct fact along with the stale ones. The
effect is not a context-length artefact; it is the opposite.

## Policies, at the same token budget

| Policy | slow | medium | fast |
|---|---:|---:|---:|
| decay Î» = 0 | 0.845 | 0.535 | 0.410 |
| decay Î» = Î»\* | **0.925** | **0.893** | **0.863** |
| recency-first among near-equal scores | 0.670 | 0.365 | 0.338 |
| eviction, name similarity â‰¥ 0.90 | 0.670 | 0.478 | 0.389 |
| eviction, name similarity â‰¥ 0.95 | 0.845 | 0.535 | 0.410 |
| consolidation (delete stale rows) | 0.922 | 0.877 | 0.858 |
| oracle (only currently valid facts) | 0.922 | 0.877 | 0.858 |

Three things this table says that the plan did not expect.

**Eviction by entity similarity does not beat decay.** At a strict threshold it
does nothing at all, because the only pairs similar enough to merge are below it;
at a loose threshold it destroys legitimate records and lands *below* doing
nothing. Name similarity is not a sharp enough duplicate signal to act on, and the
honest recommendation is an identifier, not a threshold.

**Recency-first is not the strong baseline it is usually assumed to be.** Ranking
by age among near-equal relevance does better than nothing and far worse than a
decay weight, because age and relevance have to be traded, not ordered.

**Decay matches the oracle.** At Î»\* the controller is as accurate as a store that
knows which facts are valid, without being told. That is the strongest form of the
result: it is not closing a gap to a hypothetical, it closes the gap entirely.

![Policies](figures/fig3_policies.png)

## At production scale

Dense retrieval with a 90 MB encoder, one snapshot, 500 queries. Similarity is one
matmul per query chunk and is cached; decay is a broadcast multiply on top.

| Facts | Best Î» | Accuracy at best Î» | Accuracy at Î» = 0 | Queries/s | Peak VRAM |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.01 | 0.834 | 0.240 | 104,149 | 56 MB |
| 100,000 | 0.005â€“0.01 | 0.540 | 0.096 | 116,236 | 297 MB |
| 1,000,000 | 0.005 | 0.236 | 0.036 | 10,573 | 2,479 MB |

The *ratio* decay buys grows with scale (3.5x, 5.6x, 6.6x) while the optimal rate
barely moves â€” the rule transfers, which is the practical finding. But absolute
accuracy at a million facts is 0.24, and that number needs a plain explanation:
with numeric entity names, most of the residual error is the encoder confusing
`entity 185` with `entity 1850`, not staleness. At scale the binding constraint
becomes entity disambiguation, and decay cannot fix a retrieval model that cannot
tell two entities apart.

![Scale](figures/fig4_scale.png)

## Use

```bash
pip install -e .
mdl sweep --churn fast --budget matched      # the sweep for one churn level
mdl policy-card                              # the one-page rule
python -m mdl.experiments --out results      # the full grid, about four minutes
python -m mdl.figures
python -m mdl.gpu.scale --sizes 1000,100000,1000000 --queries 500   # needs a GPU
```

`configs/smoke.json` is the same pipeline at a fraction of the size.

## The policy card

`mdl policy-card` prints it; the source is [docs/policy-card.md](docs/policy-card.md).

| If your domain changes | Use | Expect |
|---|---|---|
| yearly (birth dates, legal names) | Î» = 0.0005 | stale facts are already rare; decay is nearly free |
| monthly (addresses, plans) | Î» = 0.002 | contamination drops from 36% to under 1% |
| weekly (prices, availability) | Î» = 0.005 | contamination drops from 46% to under 1% |
| anything | never above Î» = 0.05 | permanent facts start dying and accuracy falls below doing nothing |

## Repository layout

```
src/mdl/
  facts.py      schema, validity, validation that rejects inverted intervals
  churn.py      the world clock, supersession, entity names
  store.py      append-only store, interference eviction
  retrieve.py   BM25 and the decay multiplier, kept separate
  tasks.py      queries with exact ground truth, contamination flag
  policies.py   decay, eviction, consolidation, recency, oracle
  experiments.py the sweep, Î»\* by quadratic fit, cluster bootstrap
  gpu/dense.py  synthetic world at scale, batched dense retrieval
docs/
  report.md       the write-up
  policy-card.md  the one-page rule
```

## What this is not

- **Not a memory store.** It is a policy study you can bolt onto one. The store in
  this repository is deliberately simple so that the policy is the only variable.
- **Not a language-model experiment.** The answer is a lookup. Adding a model would
  add variance and tell us nothing about which fact survived retrieval.
- **Not a claim of novelty.** Recency weighting and decay exist in streaming
  systems and in agent memory implementations. The contribution here is narrower:
  an accuracy optimum measured against churn with the token-budget confound
  removed, plus the decay-versus-eviction comparison above.

## Limitations

- The worlds are generated. Fifty entities, six attributes and a churn clock are a
  model of a memory store, not an audit of one.
- Two attribute lifetimes only. Real stores have attributes that change on a
  schedule nobody wrote down, which is exactly where the decay rate would be
  hardest to set.
- The scale experiment uses numeric entity names and a small encoder, so its
  absolute accuracy is limited by entity confusion rather than by staleness. It is
  reported because that limitation is the interesting part.
- Î»\* comes from a quadratic fit in log-Î». The peak is flat, so the point estimate
  is more precise than it is meaningful; the interval describes the fit, not the
  uncertainty in what a practitioner should do.

## Licence

MIT. See [LICENSE](LICENSE). The generator is part of the repository so that others
can extend the world rather than argue with it.
