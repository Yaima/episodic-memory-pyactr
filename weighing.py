"""Models that weigh one experience against general knowledge, tested on unseen data.

human_comparison.py showed that following a retrieved episode, or giving one
sentence the full strength of a use, predicts far too much priming. Each model
here has one free number that limits how much a single experience counts:

  weighted    each sentence adds a trace of weight w to the word's primed meaning
  spaced      the same, but a trace decays faster if the meaning was already
              active when it was laid down (Pavlik & Anderson, 2005)
  consulted   the lexicon is unchanged by the sentence; with probability m the
              agent consults its episodes first, otherwise it uses the lexicon

The free number is fitted to Rodd et al. (2016) and Gaskell et al. (2019) only.
The test is Betts et al. (2018), Experiments 2 and 3, which vary how often and
how closely together a word is met. Each study's unprimed rate is matched as in
human_comparison.py. Nothing else is fitted.

Usage:
  python weighing.py --freeze   fit, and write the predictions before the test
  python weighing.py [--out outputs]   compare the frozen models with the test data
"""
import argparse
import json
from pathlib import Path

import numpy as np

from human_comparison import DATA, TRIAL_SECONDS, WORDS, make_item, primed_share, study_points, unprimed_rate
from models.agent_model import Parameters, prior_activation

HUMAN = Path(__file__).parent / "human"
FROZEN = HUMAN / "frozen_predictions.json"
TEST = HUMAN / "betts2018.json"
P = Parameters()
# Decay of a trace laid down at activation m: SCALE * exp(m) + INTERCEPT.
SCALE, INTERCEPT = 0.217, 0.177
LABELS = {
    "weighted": "Weighted traces",
    "spaced": "Weighted traces, spacing-dependent decay",
    "consulted": "Episodes consulted sometimes",
}
GRIDS = {
    "weighted": np.geomspace(0.01, 1, 81),
    "spaced": np.geomspace(0.001, 1, 121),
    "consulted": np.linspace(0, 1, 101),
}

# Schedules of Betts et al. (2018), from their Methods sections and Figures 3
# and 5. Each list gives the seconds between each sentence and the test. A
# condition can have several equally likely lists, one per block.
MINUTE = 60
# 169 sentences in three 6-minute blocks: 66 massed, 22 single, 66 spaced and
# 15 fillers. Three massed sentences follow one another.
MASSED_GAP = 18 * MINUTE / 169
E3_BLOCKS = (27.5 * MINUTE, 21 * MINUTE, 14.5 * MINUTE)  # mean 21 min, blocks 6.5 min apart
SCHEDULES = {
    "experiment 2": {
        "one early": [[24.5 * MINUTE]],
        "one late": [[13.5 * MINUTE]],
        "three spaced": [[24.5 * MINUTE, 19 * MINUTE, 13.5 * MINUTE]],
    },
    "experiment 3": {
        "one": [[b] for b in E3_BLOCKS],
        "three massed": [[b + MASSED_GAP, b, b - MASSED_GAP] for b in E3_BLOCKS],
        "three spaced": [list(E3_BLOCKS)],
    },
}


def traces(model, value, ages, prior):
    """Summed strength, per word, that the sentences add to the primed meaning at test."""
    total = np.zeros_like(prior)
    laid = []
    for age in ages:  # oldest first
        if model == "spaced":
            strength = np.exp(prior) + sum(value * (then - age) ** -d for then, d in laid)
            laid.append((age, SCALE * strength + INTERCEPT))
        else:
            laid.append((age, P.decay))
    for age, d in laid:
        total = total + value * age ** -d
    return total


def predict(model, value, ages, share, draws=4000, seed=0):
    """Rate of primed-meaning responses when the word is tested alone."""
    rng = np.random.default_rng(seed)
    noise = lambda: rng.logistic(0, P.noise, size=(draws, len(WORDS)))
    prior = lambda primed: np.array([prior_activation(make_item(w, share, primed), P.decay) for w in WORDS])
    mine, other = prior(True), prior(False) + noise()
    if model != "consulted":
        return float((np.log(np.exp(mine) + traces(model, value, ages, mine)) + noise() > other).mean())
    lexical = (mine + noise() > other).mean()
    recalled = np.zeros((draws, len(WORDS)), dtype=bool)
    for age in ages:
        recalled |= -P.decay * np.log(age) + noise() >= P.threshold
    return float(lexical + value * recalled.mean() * (1 - lexical))


def fitted_errors(model, value, shares):
    """Prediction error, in percentage points, for each value of the fitting studies."""
    errors = []
    for study in DATA["studies"]:
        base, known = predict(model, value, [], shares[study]), {}
        for row in study_points(study).itertuples():
            age = row.delay_seconds + TRIAL_SECONDS / 2
            if age not in known:
                known[age] = predict(model, value, [age], shares[study]) - base
            errors.append(100 * (known[age] - row.priming))
    return np.array(errors)


def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors))))


def fit():
    shares = {s: primed_share(unprimed_rate(s), P.noise) for s in DATA["studies"]}
    out = {}
    for model, grid in GRIDS.items():
        scores = [rmse(fitted_errors(model, v, shares)) for v in grid]
        best = int(np.argmin(scores))
        out[model] = {"value": round(float(grid[best]), 4), "fit_error": round(scores[best], 2)}
    return out


def predict_test_study(values, rates):
    """Predicted priming, in percentage points, for each condition of the test study."""
    out = {}
    for model, value in values.items():
        out[model] = {}
        for experiment, conditions in SCHEDULES.items():
            share = primed_share(rates[experiment], P.noise)
            base = predict(model, value, [], share)
            out[model][experiment] = {
                name: round(100 * (float(np.mean([predict(model, value, ages, share) for ages in lists])) - base), 1)
                for name, lists in conditions.items()}
    return out


def freeze():
    models = fit()
    values = {m: r["value"] for m, r in models.items()}
    human = np.concatenate([100 * study_points(s)["priming"] for s in DATA["studies"]])
    # The test study's unprimed rate is not known yet. Rodd et al. used the same words.
    rates = {e: unprimed_rate("rodd2016") for e in SCHEDULES}
    record = {
        "note": "Written before the results of Betts et al. (2018) were read. Its abstract had been seen: "
                "spaced but not massed repetition increased priming. Priming is in percentage points, "
                "assuming the unprimed rate of Rodd et al. (2016).",
        "models": models,
        "constant_priming": round(float(human.mean()), 1),
        "constant_fit_error": round(rmse(human - human.mean()), 2),
        "predictions": predict_test_study(values, rates),
    }
    FROZEN.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


def evaluate():
    """Score the frozen models on the test study. Only its unprimed rates are used as input."""
    frozen, test = json.loads(FROZEN.read_text()), json.loads(TEST.read_text())
    human = {e: {c: round(100 * (v - test["unprimed"][e]), 1) for c, v in cells.items()}
             for e, cells in test["primed"].items()}
    predictions = predict_test_study({m: r["value"] for m, r in frozen["models"].items()}, test["unprimed"])
    predictions["constant"] = {e: {c: frozen["constant_priming"] for c in cells} for e, cells in human.items()}
    fit_errors = {**{m: r["fit_error"] for m, r in frozen["models"].items()}, "constant": frozen["constant_fit_error"]}

    def error(model, skip=()):
        return rmse([predictions[model][e][c] - v for e, cells in human.items() for c, v in cells.items() if c not in skip])

    scores = {m: {"fit_error": fit_errors[m], "test_error": round(error(m), 1),
                  "test_error_without_massed": round(error(m, ("three massed",)), 1)} for m in predictions}
    return {"human": human, "predictions": predictions, "scores": scores}


def format_report(result):
    labels = {**LABELS, "constant": "Same priming everywhere"}
    names = list(result["predictions"])
    lines = ["# Weighing models on unseen human data", "",
             "Test: Betts et al. (2018), Experiments 2 and 3. Priming in percentage points. The models were fitted to "
             "Rodd et al. (2016) and Gaskell et al. (2019), and frozen before these results were read "
             "(human/frozen_predictions.json).", "",
             "| Experiment | Condition | People | " + " | ".join(labels[n] for n in names) + " |",
             "|---" * (len(names) + 3) + "|"]
    for experiment, cells in result["human"].items():
        for condition, value in cells.items():
            lines.append(f"| {experiment[-1]} | {condition} | {value:.0f} | "
                         + " | ".join(f"{result['predictions'][n][experiment][condition]:.1f}" for n in names) + " |")
    lines += ["", "Root mean squared error, in percentage points:", "",
              "| Model | Fitting studies | Test study | Test study without massed repetition |", "|---|---|---|---|"]
    lines += [f"| {labels[n]} | {s['fit_error']:.1f} | {s['test_error']:.1f} | {s['test_error_without_massed']:.1f} |"
              for n, s in result["scores"].items()]
    lines += ["", "The last column was added after the results were seen, to show where the error comes from."]
    return "\n".join(lines) + "\n"


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    styles = {"weighted": ("#257de0", "o"), "spaced": ("#00b894", "D"), "consulted": ("#f47230", "s")}
    ink, muted = "#191919", "#666666"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="#ffffff", sharey=True)
    for axis, (experiment, cells) in zip(axes, result["human"].items()):
        x = np.arange(len(cells))
        axis.bar(x, cells.values(), width=0.62, color="#dcdcdc", label="People")
        for offset, (model, (color, marker)) in zip((-0.18, 0, 0.18), styles.items()):
            axis.scatter(x + offset, result["predictions"][model][experiment].values(), s=72, color=color,
                         marker=marker, edgecolor="#ffffff", linewidth=1.2, zorder=3, label=LABELS[model])
        axis.set_xticks(x, [c.capitalize() for c in cells])
        axis.set_title(f"Betts et al. (2018), {experiment.capitalize()}", loc="left", color=ink, fontsize=11)
        axis.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#c2c2c2")
    axes[0].set_ylabel("Priming (percentage points)", color=muted)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False, labelcolor=ink)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--freeze", action="store_true", help="fit the models and record their predictions")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.freeze:
        if TEST.exists():
            parser.error("the test results are already here, so predictions can no longer be frozen")
        freeze()
        return
    args.out.mkdir(parents=True, exist_ok=True)
    result = evaluate()
    report = format_report(result)
    (args.out / "weighing_report.md").write_text(report)
    (args.out / "weighing.json").write_text(json.dumps(result, indent=1) + "\n")
    plot(result, args.out / "weighing.png")
    print(report)


if __name__ == "__main__":
    main()
