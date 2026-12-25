# Errata for the original paper

The [original paper](https://github.com/Yaima/episodic-memory-pyactr/blob/fd988be278330027b5a3073869ab89ef823a9e2d/paper/Final_Report.pdf) is no longer in the current files, but it remains in the git history. Its results came from the code at commit `fd988be`, which had the errors below. **Its main conclusions are not supported.** The corrected paper is [paper.pdf](paper.pdf), and its source is `paper.tex`.

Each check below was run on that commit with pyactr 0.3.3. The code at that commit has 32 test cases, and the original paper reports 26.

## Errors that invalidate the results

### 1. The 100% accuracy was guaranteed

The goal chunk was created with the correct `number` and `person`. The scorer then read those values back from the goal.

**Check:** we set every lexical entry to a wrong number. The baseline still scored 32 of 32.

### 2. The 45% speedup came from a loop in the baseline

The baseline rule `retrieve_subject` had no condition to stop it firing again. It fired 16 times per trial until pyactr's default 1-second limit ended the simulation. The rule that uses the retrieved word never fired.

**Check:** we made that rule wait for the retrieval buffer and changed nothing else. The baseline then became the faster condition in all three repeats.

| | With EM | Without EM |
|---|---|---|
| Original code | 0.0042–0.0046 s | 0.0097–0.0120 s |
| Loop fixed | 0.0037–0.0046 s | 0.0023–0.0029 s |

### 3. Processing time was computer time, not model time

It was measured with `time.time()`, and it included printing the trace. ACT-R's predictions are about simulated time.

### 4. Episodic memory was almost never used

pyactr ignores the chunk type when it matches a retrieval request. A request for an `episode` with a given meaning therefore usually returned the `word` chunk just added for that trial.

**Check:** in one run of 32 trials, 30 retrievals returned a word, 1 a goal and 1 an episode.

The separate similarity search in Python (Listing 2) had no effect on the answers. It compared unrelated features, and it used Python's `hash()`, which changes between runs.

### 5. Table I does not show retrieval accuracy

The value was the number of episodes returned so far, divided by the number of searches so far. Nothing checked whether an episode was correct. Every value in Table I equals 2 divided by the number of earlier trials:

| Table I | Trial | Calculation |
|---|---|---|
| Ambiguous, 0.5 to 0.286 | 5 to 8 | 2/4 to 2/7 |
| Novel, 0.167 to 0.133 | 13 to 16 | 2/12 to 2/15 |
| Extreme, 0.08 | 26 | 2/25 |

The "decline" is the denominator growing. It says nothing about the categories.

### 6. Memory growth was not a finding

"Memory utilization" was the number of episodes divided by a fixed limit of 1,000. It rises by 0.001 per episode by definition.

### 7. There was no forgetting or learning over time

Every trial restarted the clock at 0.1 s, and stored chunks were stamped with time 0. Recency and decay, which the paper describes, could not affect the results.

## Other problems

- **Test items.** *Go* and *went* are verbs but were treated as nouns. *Bare* is an adjective. *Criterion* was labelled Latin but comes from Greek. *Lead* appeared twice, and in one set both meanings had the same label. *Set* had one label for two meanings. *Person* and *people* were labelled low frequency, but they are very common.
- **LLM analysis.** The prompt told the model that success rates were 100% before it analysed them.
- **Parameters.** Decay (0.7) and threshold (0.35) were chosen on the same items used for the results.
- **Partial matching.** The earlier README reported 45–50% accuracy with partial matching. We could not reproduce it. Nine runs gave 18 to 26 correct out of 32 (56–81%).
- **References.** The text mentions Tulving (1972) and Kumaran et al. (2016), but neither is in the reference list. The seven listed references are not cited in the text. The missing 2016 reference appears to be: Kumaran, D., Hassabis, D., & McClelland, J. L. (2016). What learning systems do intelligent agents need? Complementary learning systems theory updated. *Trends in Cognitive Sciences, 20*, 512–534. https://doi.org/10.1016/j.tics.2016.05.004

## Claims in the original paper, and where they stand

| Claim | Status |
|---|---|
| Episodic memory cuts processing time by 45% | Wrong. In the corrected model it is slower in every block. |
| 100% accuracy in all categories | Wrong. It was guaranteed by the scoring. |
| Strongest benefit for ambiguous words | Not supported by the original data. The corrected model shows it for contexts already seen, unless general knowledge already settles the meaning. |
| Retrieval accuracy varies by category | Wrong. See error 5. |
| Supports generalisation | Not supported. In the corrected model, new contexts give no benefit. |
