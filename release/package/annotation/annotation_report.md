# Independent annotation report: working-a-v0.1

Annotators A and B: two student annotators (not authors)
Annotated: A 731/731, B 200/200

In every table, first = the first-named labels, second = the second-named.

## Annotator A vs B (overlap)

200 items, raw agreement 0.86, kappa (3 labels) 0.688, kappa (SAME vs not) 0.725

| first | second | n |
|---|---|---|
| DIFFERENT_EVENT | DIFFERENT_EVENT | 124 |
| DIFFERENT_EVENT | SAME_EVENT | 9 |
| SAME_EVENT | DIFFERENT_EVENT | 10 |
| SAME_EVENT | SAME_EVENT | 48 |
| SAME_EVENT | UNCERTAIN | 1 |
| UNCERTAIN | DIFFERENT_EVENT | 5 |
| UNCERTAIN | SAME_EVENT | 3 |

## Annotator A vs B (overlap, candidate pairs only)

151 items, raw agreement 0.861, kappa (3 labels) 0.712, kappa (SAME vs not) 0.765

| first | second | n |
|---|---|---|
| DIFFERENT_EVENT | DIFFERENT_EVENT | 86 |
| DIFFERENT_EVENT | SAME_EVENT | 5 |
| SAME_EVENT | DIFFERENT_EVENT | 9 |
| SAME_EVENT | SAME_EVENT | 44 |
| UNCERTAIN | DIFFERENT_EVENT | 5 |
| UNCERTAIN | SAME_EVENT | 2 |

Adjudication: 28 disagreements, 28 adjudicated, 0 open

## Independent labels vs existing labels (581 candidates)

581 items, raw agreement 0.861, kappa (3 labels) 0.676, kappa (SAME vs not) 0.703

| first | second | n |
|---|---|---|
| DIFFERENT_EVENT | DIFFERENT_EVENT | 372 |
| DIFFERENT_EVENT | SAME_EVENT | 15 |
| DIFFERENT_EVENT | UNCERTAIN | 2 |
| SAME_EVENT | DIFFERENT_EVENT | 46 |
| SAME_EVENT | SAME_EVENT | 128 |
| SAME_EVENT | UNCERTAIN | 5 |
| UNCERTAIN | DIFFERENT_EVENT | 9 |
| UNCERTAIN | SAME_EVENT | 4 |

## ... existing labels by a person

185 items, raw agreement 0.816, kappa (3 labels) 0.492, kappa (SAME vs not) 0.519

| first | second | n |
|---|---|---|
| DIFFERENT_EVENT | DIFFERENT_EVENT | 23 |
| DIFFERENT_EVENT | SAME_EVENT | 15 |
| DIFFERENT_EVENT | UNCERTAIN | 2 |
| SAME_EVENT | DIFFERENT_EVENT | 7 |
| SAME_EVENT | SAME_EVENT | 128 |
| SAME_EVENT | UNCERTAIN | 5 |
| UNCERTAIN | DIFFERENT_EVENT | 1 |
| UNCERTAIN | SAME_EVENT | 4 |

## ... existing labels by Claude

396 items, raw agreement 0.881, kappa (3 labels) 0.0, kappa (SAME vs not) 0.0

| first | second | n |
|---|---|---|
| DIFFERENT_EVENT | DIFFERENT_EVENT | 349 |
| SAME_EVENT | DIFFERENT_EVENT | 39 |
| UNCERTAIN | DIFFERENT_EVENT | 8 |

kappa is not informative here: one side uses a single label, so chance agreement equals observed agreement; read the confusion matrix instead

## Blocking

| stratum | population | annotated | SAME_EVENT | rate (95% CI) | est. missed |
|---|---|---|---|---|---|
| same_article | 733 | 40 | 21 | 0.525 (0.375, 0.6706) | 384.8 |
| near_miss | 5365 | 60 | 1 | 0.0167 (0.0029, 0.0886) | 89.4 |
| conflict | 108446 | 30 | 0 | 0.0 (0.0, 0.1135) | 0.0 |
| nothing_shared | 64166 | 20 | 1 | 0.05 (0.0089, 0.2361) | 3208.3 |

Estimated links missed by blocking: 3682.5 (range [861.5, 28425.1]); candidate SAME_EVENT: 179; estimated blocking recall: 0.046

## Event mentions

150 annotated; is an event: {'yes': 147, 'no': 3, 'precision_unweighted': 0.98, 'precision_95ci': (0.9429, 0.9932), 'precision_weighted': 0.982}

| field | correct | empty ok | wrong | missing | accuracy | 95% CI | weighted |
|---|---|---|---|---|---|---|---|
| event_type | 110 | 0 | 36 | 1 | 0.748 | (0.6724, 0.8115) | 0.823 |
| event_trigger | 84 | 0 | 61 | 2 | 0.571 | (0.4906, 0.6486) | 0.619 |
| substance | 83 | 6 | 21 | 37 | 0.605 | (0.5247, 0.6808) | 0.585 |
| quantity | 66 | 12 | 17 | 52 | 0.531 | (0.4502, 0.6095) | 0.55 |
| unit | 65 | 17 | 13 | 52 | 0.558 | (0.4771, 0.6356) | 0.561 |
| location | 73 | 7 | 39 | 28 | 0.544 | (0.4636, 0.6226) | 0.554 |
| event_date | 29 | 97 | 14 | 7 | 0.857 | (0.7915, 0.9046) | 0.859 |
| agency | 103 | 9 | 22 | 13 | 0.762 | (0.6869, 0.8235) | 0.795 |

accuracy = (CORRECT + EMPTY_OK) / (CORRECT + EMPTY_OK + WRONG + MISSING), over mentions judged to be events; weighted = stratum results weighted by stratum size in all mentions
