# Episodic Memory in an ACT-R Language Agent

This project asks:

> How does adding episodic memory to an ACT-R agent affect its accuracy and speed when a word's meaning depends on context?

The agent is built with [pyactr](https://github.com/jakdot/pyactr), a Python implementation of the ACT-R cognitive architecture.

The paper is [paper/paper.pdf](paper/paper.pdf).

> **This is a corrected version.** The [original paper](https://github.com/Yaima/episodic-memory-pyactr/blob/fd988be278330027b5a3073869ab89ef823a9e2d/paper/Final_Report.pdf) reported a 45% speedup and 100% accuracy, which came from errors in the original code. [paper/ERRATA.md](paper/ERRATA.md) explains each one.

## Findings

Means over 200 simulated runs per condition, with bootstrap 95% intervals. The full tables are in [results/report.md](results/report.md).

| Condition | Meaning accuracy, ambiguous words | Agreement accuracy, all words | Simulated response time (s) |
|---|---|---|---|
| Baseline | 0.321 [0.316, 0.326] | 0.993 | 0.118 [0.118, 0.118] |
| Episodic | 0.881 [0.879, 0.883] | 0.993 | 0.217 [0.216, 0.217] |
| Episodic, no context cue | 0.306 [0.302, 0.309] | 0.993 | 0.185 [0.185, 0.186] |
| Spreading | 0.512 [0.506, 0.517] | 0.993 | 0.117 [0.117, 0.117] |
| Episodic + spreading | 0.909 [0.907, 0.911] | 0.993 | 0.216 [0.216, 0.217] |

"Spreading" lets the context prime the lexicon through ACT-R's spreading activation. It stands for general knowledge, such as *aviation* going with the turning sense of *bank*.

![Accuracy and response time by block](results/results.png)

- **Episodic memory made the agent more accurate, not faster.** It was slower in every block, because a failed search for an episode costs time before the lexicon is tried.
- **The gain appears only after a word has been seen in that context.** In block 1, accuracy is the same as the baseline (0.299 and 0.298). From block 2 it is 1.000.
- **The gain comes from the context cue.** Without that cue, episodes do not help. In block 1 they hurt (0.149), because any episode of the word comes from another context and so holds another meaning.
- **The gain shrinks as general knowledge gets stronger.** Over spreading activation, episodes add 0.40 at the published association strength (S = 1.6), 0.11 at S = 3 and nothing at S = 5. The time cost stays the same. See [results/sweep_association.csv](results/sweep_association.csv).
- **Episodes mostly survive a simulated 24-hour pause.** Accuracy is 0.989 afterwards, but responses are slower (0.263 s, against 0.111 s before the pause).
- **Agreement accuracy does not differ.** Every ambiguous item is singular, so this measure cannot separate the conditions.

Against the baseline, the accuracy gain held in all 27 settings of the [parameter sweep](results/sweep.csv) (0.40 to 0.55), and so did the slowdown (0.07 to 0.17 s).

### What this does not show

- **The learning experiment is a simulation.** It has no human counterpart, and where the model could be tested against people it did not match them (see below). The intervals describe simulation noise only.
- **The size of the gain follows from the design.** Contexts are repeated exactly, and only episodes store them. The result shows that the mechanism works and what it costs. It does not show how large the effect would be in people.
- **Episodes do not generalise to new contexts.** The agent matches context labels exactly.
- **The links used by spreading activation were assigned, not measured.** Each ambiguous meaning is linked to one context, all with equal strength.
- **Whether episodic memory explains such effects in people is debated.** Rodd et al. (2013) argued against an episodic account of word-meaning priming. Gaskell et al. (2019) proposed that each encounter temporarily binds a word to its context.

## Comparison with human data

In word-meaning priming studies, people hear a sentence that uses an ambiguous word in its less common meaning, and are later tested on the word alone. [human_comparison.py](human_comparison.py) runs the models through two published studies and compares the rise in primed-meaning responses, in percentage points.

| Delay | People | Lexicon only | Episodes tried first | Episodes compete with lexicon |
|---|---|---|---|---|
| 1 min | 15.0 | 37.5 | 79.8 | 39.5 |
| 20 min | 8.2 | 15.7 | 79.6 | 17.5 |
| 40 min | 7.8 | 12.2 | 78.8 | 13.2 |
| 15 min | 2 to 10 | 18.8 | 74.6 | 18.7 |
| 2 h | 1 (awake), 4 (slept) | 8.4 | 68.4 | 9.3 |
| 12 h | 2 (awake), 8 (slept) | 4.6 | 17.5 | 4.1 |
| 24 h | 3 (awake first), 10 (slept first) | 3.0 | 7.9 | 2.0 |

The first three rows are from Rodd et al. (2016), Experiment 2, and the rest from Gaskell et al. (2019).

![Priming in people and in the models](results/human.png)

- **No model matches people at the standard parameters.** All of them predict too much priming in the first hour. Predicting no priming at all has a smaller error (7.5 points) than any of them (10.7, 58.5 and 11.2).
- **Trying episodes first fails badly.** The agent follows a single experience almost completely, while people shift only slightly. The error is at least 33 points in all 36 parameter settings tested.
- **The other two fade over hours, as people do,** but in the first hour their priming is about 1.5 to 3 times as strong. Slower decay (0.4) brings their error down to 3.6, but that value was found by looking at the human data, so it is not a test.
- **No model explains the effect of sleep.**

Only the *unprimed* human rate is used to set up the models. The human values are published group averages, listed with their sources in [human/priming.json](human/priming.json). The 15-minute delay is our estimate from the procedure in Gaskell et al. People really waited between sentence and test. For the models the delay is simulated by moving the model's clock forward, with no sleep and no other language in between. Both studies are simulated with the 88 words of Rodd et al.; Gaskell et al. used 87, drawn from that study and one other. Full tables are in [results/human_report.md](results/human_report.md).

### Weighing experience against general knowledge

[weighing.py](weighing.py) tests three models in which one experience counts for less. Each has one free number, fitted only to the two studies above. Their predictions for a third study, Betts et al. (2018), were [saved](human/frozen_predictions.json) before its results were read. Its abstract had been read, so the direction of its main finding was known.

| Betts et al. (2018) | People | Weighted traces | Spacing-dependent decay | Episodes consulted sometimes | Same priming everywhere |
|---|---|---|---|---|---|
| Exp. 2, one early | 5 | 5.1 | 6.8 | 7.1 | 6.5 |
| Exp. 2, one late | 5 | 6.8 | 7.5 | 7.1 | 6.5 |
| Exp. 2, three spaced | 13 | 14.7 | 16.2 | 7.1 | 6.5 |
| Exp. 3, one | 6 | 5.7 | 7.0 | 7.1 | 6.5 |
| Exp. 3, three massed | 7 | 14.2 | 15.8 | 7.1 | 6.5 |
| Exp. 3, three spaced | 12 | 14.2 | 16.0 | 7.1 | 6.5 |
| **Error** | | **3.2** | **4.4** | **3.4** | **3.6** |

![Predictions for the unseen study](results/weighing.png)

- **Weighted traces predict single and spaced exposures to within 2.2 points.** Each experience adds a little to general knowledge, about 0.28 of a standard ACT-R presentation. This model has no separate episodes.
- **They fail on massed repetition.** Three sentences in a row helped people hardly more than one, but the model predicts twice the effect.
- **The overall lead is small.** Predicting the same priming everywhere is nearly as good (3.6 against 3.2).

## How it works

On each trial the agent sees a word form and a context label. It must give the meaning and the grammatical number. The goal never contains the answer.

1. **Episode** (episodic conditions only): recall an earlier event with this word, and with this context unless the context cue is removed.
2. **Lexicon**: recall a lexical entry for the word. In the spreading conditions, the context also raises the activation of the related meaning.
3. **Default rule**: if both fail, a final *-s* means plural, and anything else is singular. Using the rule only when retrieval fails follows the blocking account in Taatgen and Anderson (2002).

Recalling a chunk strengthens it, whether or not the answer was right. The agent then gets feedback. In every condition this strengthens the correct lexical entry, or creates one for a new word. The episodic conditions also store the event as its own trace (Logan, 1988). That is the only difference between an episodic condition and its reference.

Each run has 25 items, shown in random order in each of 6 blocks. A 24-hour pause comes before the last block. Trial order is matched across conditions.

### Parameters

| Parameter | Value | Source |
|---|---|---|
| Decay *d* | 0.5 | Recommended value, ACT-R tutorial, unit 4 |
| Activation noise *s* | 0.25 | Typical value, Taatgen, Lebiere and Anderson (2005). Anderson et al. (2004) give about 0.4, so it is also swept from 0.1 to 0.5 |
| Rule firing | 0.05 s | ACT-R and pyactr default |
| Association strength *S* | 1.6 | Fan-effect model, ACT-R tutorial, unit 5. The tutorial recommends no value, so it is also swept from 1 to 5 |
| Latency factor *F* | 0.35·e^τ | General relation, Anderson et al. (2004) |
| Retrieval threshold *τ* | −5 | **Our choice.** Below the prior activation of every known word (lowest: −4.11) |
| Time between trials | 5 s | **Our choice** |
| Lifetime exposure | 112.5 million words in 15 years | Brasoveanu and Dotlačil (2020), ch. 7 |

The main sweep varies *τ* (−4, −5, −6), *s* (0.1, 0.25, 0.5) and *d* (0.4, 0.5, 0.6), with 20 runs per condition in each setting.

### Stimuli

`stimuli/stimuli.json` is generated by `scripts/build_stimuli.py`. The items, context labels and categories were chosen by hand. The rest is looked up:

- **Word frequencies** come from wordfreq (Speer, 2022).
- **Senses and glosses** come from WordNet 3.0.
- **Sense frequencies** come from the SemCor counts shipped with WordNet, with add-one smoothing. These counts are small. *Bass*, for example, has 3 tagged uses, none in either sense used here, so its two senses start out equal.

## Usage

Requires Python 3.10 or later.

```bash
git clone https://github.com/Yaima/episodic-memory-pyactr.git
cd episodic-memory-pyactr
pip install -r requirements.txt
```

Run the experiment (about a minute on 4 cores). Output goes to `outputs/`:

```bash
python main.py
```

Reproduce everything in `results/`, including the sweeps (about 4 minutes on 4 cores):

```bash
python main.py --sweep --out results
```

Compare the models with the human results (about 3 minutes on 4 cores):

```bash
python human_comparison.py --out results
python weighing.py --out results
```

Run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Build the paper (run twice, needs the IEEEtran class):

```bash
cd paper && pdflatex paper.tex
```

`--llm-analysis` adds commentary from an OpenAI model. It is optional, and no result depends on it. It needs `pip install -r requirements-llm.txt` and an `OPENAI_API_KEY`.

## References

- ACT-R Research Group. *ACT-R Tutorial*, units 4 and 5. http://act-r.psy.cmu.edu/
- Berko, J. (1958). The child's learning of English morphology. *Word, 14*(2–3), 150–177. https://doi.org/10.1080/00437956.1958.11659661
- Betts, H. N., Gilbert, R. A., Cai, Z. G., Okedara, Z. B., & Rodd, J. M. (2018). Retuning of lexical-semantic representations: Repetition and spacing effects in word-meaning priming. *Journal of Experimental Psychology: Learning, Memory, and Cognition, 44*(7), 1130–1150. https://doi.org/10.1037/xlm0000507
- Anderson, J. R., Bothell, D., Byrne, M. D., Douglass, S., Lebiere, C., & Qin, Y. (2004). An integrated theory of the mind. *Psychological Review, 111*(4), 1036–1060. https://doi.org/10.1037/0033-295X.111.4.1036
- Brasoveanu, A., & Dotlačil, J. (2020). *Computational Cognitive Modeling and Linguistic Theory*. Springer. https://doi.org/10.1007/978-3-030-31846-8
- Fellbaum, C. (Ed.) (1998). *WordNet: An Electronic Lexical Database*. MIT Press.
- Gaskell, M. G., Cairney, S. A., & Rodd, J. M. (2019). Contextual priming of word meanings is stabilized over sleep. *Cognition, 182*, 109–126. https://doi.org/10.1016/j.cognition.2018.09.007
- Logan, G. D. (1988). Toward an instance theory of automatization. *Psychological Review, 95*(4), 492–527. https://doi.org/10.1037/0033-295X.95.4.492
- Pavlik, P. I., & Anderson, J. R. (2005). Practice and forgetting effects on vocabulary memory: An activation-based model of the spacing effect. *Cognitive Science, 29*(4), 559–586. https://doi.org/10.1207/s15516709cog0000_14
- Rodd, J. M., Lopez Cutrin, B., Kirsch, H., Millar, A., & Davis, M. H. (2013). Long-term priming of the meanings of ambiguous words. *Journal of Memory and Language, 68*(2), 180–198. https://doi.org/10.1016/j.jml.2012.08.002
- Rodd, J. M., Cai, Z. G., Betts, H. N., Hanby, B., Hutchinson, C., & Adler, A. (2016). The impact of recent and long-term experience on access to word meanings: Evidence from large-scale internet-based experiments. *Journal of Memory and Language, 87*, 16–37. https://doi.org/10.1016/j.jml.2015.10.006
- Speer, R. (2022). *rspeer/wordfreq: v3.0* [Software]. https://doi.org/10.5281/zenodo.7199437
- Taatgen, N. A., & Anderson, J. R. (2002). Why do children learn to say "broke"? *Cognition, 86*(2), 123–155. https://www.ai.rug.nl/~niels/publications/Past-Tense-published.pdf
- Taatgen, N. A., Lebiere, C., & Anderson, J. R. (2005). Modeling paradigms in ACT-R. In R. Sun (Ed.), *Cognition and Multi-Agent Interaction* (pp. 29–52). Cambridge University Press. https://doi.org/10.1017/CBO9780511610721.003
- Tulving, E. (2002). Episodic memory: From mind to brain. *Annual Review of Psychology, 53*, 1–25. https://doi.org/10.1146/annurev.psych.53.100901.135114

## Contact

- **GitHub**: [https://github.com/Yaima](https://github.com/Yaima)
- **Issues**: [Submit feedback or contributions here](https://github.com/Yaima/episodic-memory-pyactr/issues)
- **Email**: [yaimamvaldivia@gmail.com](mailto:yaimamvaldivia@gmail.com)

## License

MIT. See [LICENSE](LICENSE).
