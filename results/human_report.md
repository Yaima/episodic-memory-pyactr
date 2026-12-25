# Comparison with human word-meaning priming

Priming is the rise, in percentage points, in responses that fit the primed meaning. Model values are means over 200 simulated participants with bootstrap 95% intervals, which describe simulation noise only.

## rodd2016

Human results: Rodd et al. (2016), Experiment 2, Results, Discussion and Fig. 4. https://doi.org/10.1016/j.jml.2015.10.006

Unprimed rate: human 20.0; lexicon only 20.6; episodes tried first 20.2; episodes compete with lexicon 19.8.

| Delay | Human | Lexicon only | Episodes tried first | Episodes compete with lexicon |
|---|---|---|---|---|
| 1 min | 15.0 | 37.5 [35.6, 39.4] | 79.8 [78.6, 81.0] | 39.5 [37.7, 41.2] |
| 20 min | 8.2 | 15.7 [13.9, 17.4] | 79.6 [78.4, 80.8] | 17.5 [15.7, 19.3] |
| 40 min | 7.8 | 12.2 [10.3, 14.0] | 78.8 [77.6, 80.0] | 13.2 [11.5, 15.0] |

## gaskell2019

Human results: Gaskell et al. (2019), Tables 1 and 3. https://doi.org/10.1016/j.cognition.2018.09.007

Unprimed rate: human 25.2; lexicon only 25.3; episodes tried first 25.3; episodes compete with lexicon 25.3.

| Delay | Human | Lexicon only | Episodes tried first | Episodes compete with lexicon |
|---|---|---|---|---|
| 15 min | 4.0, 2.0, 8.0, 5.0, 10.0, 9.0 | 18.8 [16.7, 20.9] | 74.6 [73.0, 76.1] | 18.7 [16.7, 20.8] |
| 2 h | 1.0, 4.0 (slept) | 8.4 [6.2, 10.6] | 68.4 [66.7, 70.1] | 9.3 [7.1, 11.4] |
| 12 h | 2.0, 8.0 (slept) | 4.6 [2.4, 6.7] | 17.5 [15.0, 19.7] | 4.1 [2.0, 6.3] |
| 24 h | 3.0 (slept), 10.0 (slept) | 3.0 [0.6, 5.1] | 7.9 [5.8, 10.1] | 2.0 [0.0, 4.0] |

## Error

Root mean squared error over all human values, in percentage points. Predicting no priming at all gives 7.5.

| Model | Standard parameters | Range over the sweep |
|---|---|---|
| Lexicon only | 10.7 | 3.6 to 36.0 |
| Episodes tried first | 58.5 | 33.3 to 69.6 |
| Episodes compete with lexicon | 11.2 | 3.6 to 36.1 |

The sweep has 36 settings of noise, decay and threshold (human_sweep.csv). In each one the unprimed rate is matched again.
