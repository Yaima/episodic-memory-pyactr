# Weighing models on unseen human data

Test: Betts et al. (2018), Experiments 2 and 3. Priming in percentage points. The models were fitted to Rodd et al. (2016) and Gaskell et al. (2019), and frozen before these results were read (human/frozen_predictions.json).

| Experiment | Condition | People | Weighted traces | Weighted traces, spacing-dependent decay | Episodes consulted sometimes | Same priming everywhere |
|---|---|---|---|---|---|---|
| 2 | one early | 5 | 5.1 | 6.8 | 7.1 | 6.5 |
| 2 | one late | 5 | 6.8 | 7.5 | 7.1 | 6.5 |
| 2 | three spaced | 13 | 14.7 | 16.2 | 7.1 | 6.5 |
| 3 | one | 6 | 5.7 | 7.0 | 7.1 | 6.5 |
| 3 | three massed | 7 | 14.2 | 15.8 | 7.1 | 6.5 |
| 3 | three spaced | 12 | 14.2 | 16.0 | 7.1 | 6.5 |

Root mean squared error, in percentage points:

| Model | Fitting studies | Test study | Test study without massed repetition |
|---|---|---|---|
| Weighted traces | 3.9 | 3.2 | 1.5 |
| Weighted traces, spacing-dependent decay | 3.3 | 4.4 | 2.7 |
| Episodes consulted sometimes | 4.4 | 3.4 | 3.7 |
| Same priming everywhere | 3.7 | 3.6 | 3.9 |

The last column was added after the results were seen, to show where the error comes from.
