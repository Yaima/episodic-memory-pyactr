# Experiment results

200 simulated runs per condition. Means with bootstrap 95% intervals across runs.
The intervals describe simulation noise only. These are model results, not human data.

## Overall

| Metric | baseline | episodic | episodic_no_context |
|---|---|---|---|
| Meaning accuracy, ambiguous words | 0.321 [0.316, 0.326] | 0.881 [0.879, 0.883] | 0.306 [0.302, 0.309] |
| Meaning accuracy, all words | 0.674 [0.672, 0.677] | 0.921 [0.920, 0.922] | 0.668 [0.666, 0.669] |
| Agreement accuracy, all words | 0.993 [0.993, 0.993] | 0.993 [0.993, 0.993] | 0.993 [0.993, 0.993] |
| Simulated response time (s) | 0.118 [0.118, 0.118] | 0.217 [0.216, 0.217] | 0.185 [0.185, 0.186] |

## Difference from baseline (paired by run)

| Metric | episodic | episodic_no_context |
|---|---|---|
| Meaning accuracy, ambiguous words | 0.560 [0.556, 0.565] | -0.015 [-0.021, -0.010] |
| Meaning accuracy, all words | 0.247 [0.245, 0.249] | -0.007 [-0.009, -0.004] |
| Agreement accuracy, all words | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Simulated response time (s) | 0.099 [0.098, 0.099] | 0.068 [0.067, 0.068] |

## Meaning accuracy, ambiguous words by block

Block 6 follows a simulated 24-hour pause.

| Block | baseline | episodic | episodic_no_context |
|---|---|---|---|
| 1 | 0.298 [0.287, 0.308] | 0.299 [0.288, 0.309] | 0.149 [0.137, 0.160] |
| 2 | 0.326 [0.314, 0.339] | 1.000 [1.000, 1.000] | 0.339 [0.330, 0.347] |
| 3 | 0.328 [0.318, 0.338] | 1.000 [1.000, 1.000] | 0.348 [0.341, 0.355] |
| 4 | 0.336 [0.325, 0.347] | 1.000 [1.000, 1.000] | 0.358 [0.352, 0.363] |
| 5 | 0.344 [0.334, 0.353] | 1.000 [1.000, 1.000] | 0.353 [0.348, 0.358] |
| 6 | 0.295 [0.282, 0.307] | 0.989 [0.984, 0.993] | 0.288 [0.276, 0.299] |

## Simulated response time (s) by block

Block 6 follows a simulated 24-hour pause.

| Block | baseline | episodic | episodic_no_context |
|---|---|---|---|
| 1 | 0.170 [0.169, 0.170] | 0.570 [0.569, 0.570] | 0.460 [0.459, 0.460] |
| 2 | 0.108 [0.108, 0.108] | 0.130 [0.129, 0.130] | 0.119 [0.119, 0.120] |
| 3 | 0.104 [0.104, 0.104] | 0.115 [0.115, 0.116] | 0.111 [0.111, 0.111] |
| 4 | 0.103 [0.103, 0.103] | 0.112 [0.112, 0.112] | 0.109 [0.109, 0.109] |
| 5 | 0.103 [0.103, 0.103] | 0.111 [0.110, 0.111] | 0.107 [0.107, 0.108] |
| 6 | 0.121 [0.120, 0.121] | 0.263 [0.261, 0.265] | 0.207 [0.205, 0.209] |

## Meaning accuracy by category

| Category | baseline | episodic | episodic_no_context |
|---|---|---|---|
| multi-sense | 0.263 [0.258, 0.268] | 0.873 [0.871, 0.875] | 0.238 [0.234, 0.242] |
| irregular | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| novel | 0.833 [0.832, 0.833] | 0.833 [0.833, 0.833] | 0.833 [0.833, 0.833] |
| regular | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| heteronym | 0.423 [0.414, 0.431] | 0.895 [0.892, 0.899] | 0.424 [0.417, 0.431] |
| suppletive | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

## Agreement accuracy by category

| Category | baseline | episodic | episodic_no_context |
|---|---|---|---|
| multi-sense | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| irregular | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| novel | 0.958 [0.958, 0.958] | 0.958 [0.958, 0.958] | 0.958 [0.958, 0.958] |
| regular | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| heteronym | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| suppletive | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

## Where answers came from

| Condition | episode | lexical | rule | precision of episodes |
|---|---|---|---|---|
| baseline | 0.000 | 0.973 | 0.027 | n/a |
| episodic | 0.830 | 0.143 | 0.027 | 1.000 |
| episodic_no_context | 0.878 | 0.095 | 0.027 | 0.670 |
