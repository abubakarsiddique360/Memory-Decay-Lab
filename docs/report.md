# Forgetting as a correctness mechanism

Abu Bakar Siddique Â· November 2026

## The question

If an agent forgets on purpose, does it answer better than an agent that
remembers everything? Every memory project advertises retention. Context is
finite, facts have different lifetimes, and a store that ranks purely by relevance
will eventually return last year's address with total confidence.

## What was built

A synthetic world of 50 entities and six attributes on a simulated clock, where
ephemeral attributes are superseded on a schedule (one change per entity per 180,
30 or 7 days) and permanent ones never change. A store that never deletes. BM25
relevance multiplied by an exponential decay term, kept strictly separate. 120
questions per world whose ground truth is the fact valid at the query instant, 20
seeds, three churn rates, interference on and off.

Two controls do the load-bearing work. The store at time *t* contains only facts
written by *t* â€” without that mask a query can retrieve the future, which was a
real bug in the first version of this code and produced a flat curve that looked
like a null result. And every decay setting retrieves the same number of facts, so
the retrieved token count is matched by construction rather than by adjustment.

## Results

| Churn | Optimal Î» (95% CI) | Accuracy at Î»\* | Accuracy at Î» = 0 | Stale-first at Î» = 0 |
|---|---:|---:|---:|---:|
| slow | 0.00058 [0.00050, 0.00066] | 0.984 | 0.882 | 0.070 |
| medium | 0.00170 [0.00155, 0.00184] | 0.922 | 0.537 | 0.357 |
| fast | 0.00266 [0.00255, 0.00279] | 0.904 | 0.415 | 0.463 |

Accuracy is an inverted U in Î» at every churn level, with the peak strictly
positive. The mechanism is visible in the contamination column: decay removes
stale-first answers almost completely (0.070 â†’ 0.000) and the accuracy gain is
largest when contamination was worst.

Î»\* increases monotonically with churn, which is the claim that turns the result
from a curiosity into a design rule. But the confidence intervals are narrow around
a peak that is *flat*: from 0.002 to 0.02 the curve moves by less than two points.
Reporting a precise Î»\* from a flat optimum would overstate what the data supports,
so the policy card gives bands, not values.

![Accuracy against decay rate](../figures/fig1_decay.png)

## The token-budget confound

Two configurations, fast churn, same questions:

| | Î» = 0 | Î» = 0.01 |
|---|---:|---:|
| Fixed k = 5: tokens | 25.6 | 25.7 |
| Fixed k = 5: accuracy | 0.410 | 0.861 |
| Pruning floor 0.02: tokens | 25.6 | 24.3 |
| Pruning floor 0.02: accuracy | 0.410 | 0.744 |

The gain survives at a matched budget and is *smaller* when pruning is allowed,
because pruning discards the correct fact along with the stale ones. Decay is not
acting as a context-length optimiser; if anything, the length-saving
implementation is the worse one.

## Decay against the alternatives

| Policy | slow | medium | fast |
|---|---:|---:|---:|
| decay Î» = 0 | 0.845 | 0.535 | 0.410 |
| decay Î» = Î»\* | 0.925 | 0.893 | 0.863 |
| recency-first | 0.670 | 0.365 | 0.338 |
| eviction â‰¥ 0.90 | 0.670 | 0.478 | 0.389 |
| eviction â‰¥ 0.95 | 0.845 | 0.535 | 0.410 |
| consolidation | 0.922 | 0.877 | 0.858 |
| oracle | 0.922 | 0.877 | 0.858 |

**The hypothesis that interference eviction beats time decay is not supported.** A
0.90 similarity threshold fires on genuine records as well as duplicates and lands
below doing nothing. A 0.95 threshold never fires, because the near-duplicate pairs
sit at 0.90-0.93. The duplicate signal available from names is too blunt to act on,
and the honest conclusion is that identity has to come from an identifier, not from
a string distance.

**Recency-first is weaker than assumed.** Ranking by age inside a near-equal
relevance band beats nothing and loses badly to a decay weight, because the two
signals need to be *traded*, not ordered.

**Decay reaches the oracle.** At Î»\* the policy matches a store that is told which
facts are currently valid. There is no remaining headroom in this world, which is
both the strongest version of the result and a warning that the world may be too
kind.

## At scale

| Facts | Best Î» | Accuracy | Î» = 0 | Queries/s | VRAM |
|---:|---:|---:|---:|---:|---:|
| 10Â³ | 0.01 | 0.834 | 0.240 | 104,149 | 56 MB |
| 10âµ | 0.005 | 0.540 | 0.096 | 116,236 | 297 MB |
| 10â¶ | 0.005 | 0.236 | 0.036 | 10,573 | 2,479 MB |

The benefit of decay grows with store size (3.5x, 5.6x, 6.6x) while the optimal
rate stays in the same narrow band. That is the transferable claim: a rate chosen
on a small store does not have to be re-tuned for a large one.

The absolute accuracy at a million facts is low, and the cause is worth stating.
With numeric entity names, the encoder confuses `entity 185` with `entity 1850`,
so most residual errors are entity-resolution errors rather than staleness. At
production scale the binding constraint moves from "which version is current" to
"which entity is this", and decay cannot compensate for a retrieval model that
cannot tell two entities apart.

## Validity

| Threat | Control |
|---|---|
| Decay wins because context shrank | fixed-k matched budget, plus a pruning variant that shows the opposite direction |
| Stale facts deleted, so nothing to measure | append-only store; supersession, never deletion |
| Ceiling effect | interference plus high churn; Î» = 0 accuracy is 0.41 at fast churn |
| Entity-level dependence | cluster bootstrap over entities |
| Generator drift | frozen seeds, generator shipped with the repository |
| Single domain | two attribute lifetimes, permanent and ephemeral, deliberately in conflict |

## What would falsify this

A flat or monotone-decreasing accuracyâ€“Î» curve would falsify H1a, and on the first
working version of the code it was monotone decreasing â€” because the store was
serving facts from the future. That is worth recording: the hypothesis was not
saved by a better statistic, it was saved by finding a bug. Before trusting any
decay result of your own, check that the store cannot see past the query time.

## Files

- `results/summary.csv` â€” every policy Ã— churn Ã— interference cell
- `results/queries.csv` â€” one row per query, so any later slice needs no re-run
- `results/metrics.json` â€” Î»\*, intervals, the grid
- `results/scale.json` â€” the GPU runs, with throughput and peak VRAM
