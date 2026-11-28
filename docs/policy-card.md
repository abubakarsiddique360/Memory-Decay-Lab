# The policy card

One page. Print it and put it next to the memory layer.

## The rule

```
weight(fact) = exp(-lambda * age_in_days / 30)
score(query, fact) = bm25(query, fact) * weight(fact)
```

Keep the two terms multiplied and never fold decay into the relevance model,
otherwise you cannot tell which one moved the answer.

## Choosing lambda

| Domain churn | Example attributes | lambda | What it buys |
|---|---|---:|---|
| yearly | birth date, blood group, legal name | 0.0005 | almost nothing, and costs almost nothing |
| monthly | address, phone, plan | 0.002 | contamination 36% → 0.3% |
| weekly | price, availability, employer | 0.005 | contamination 46% → 0.7% |
| anything | — | never above 0.05 | permanent facts die and accuracy drops below no decay |

Measured accuracies at these settings, 50 entities, 120 questions per world:
0.925 (slow), 0.893 (medium), 0.863 (fast), against 0.845, 0.535, 0.410 with no
decay at all.

## Three things not to do

1. **Do not use a single lambda across attributes with different lifetimes.** The
   optimum trades stale facts against permanent ones; when the store holds both,
   that trade has no single best answer. Tag the attribute lifetime and use two
   settings, or pin permanent attributes at lambda = 0.
2. **Do not delete stale rows.** Deleting them makes the problem disappear for the
   wrong reason: the store stops being able to fail. Supersede, never delete, and
   let the policy decide.
3. **Do not deduplicate on name similarity.** At a threshold loose enough to fire,
   merge errors cost more accuracy than the duplicates ever did (0.389 versus 0.410
   at fast churn). Use an identifier.

## How to check it on your own store

1. Sample 200 real queries and record the fact that answered each one.
2. Hold the retrieved token count fixed across lambda, by fixing k.
3. Sweep lambda over 0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05.
4. Report accuracy *and* the share of answers that came from a superseded row.
   The second number explains the first, and it is the one that moves first.

If accuracy does not have an interior maximum on your data, your store is either
not churning or is already deleting stale facts. Both are worth knowing before
tuning anything.
