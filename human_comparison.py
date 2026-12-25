"""Compare the memory models with published word-meaning priming results.

People hear a sentence that uses an ambiguous word in its less common meaning.
Later they hear the word alone and say the first related word they think of.
Priming is the rise in responses that fit the primed meaning, against words
that were not primed. The human results are in human/priming.json.

The relative frequency of the two meanings is set so that each model matches
the *unprimed* human rate. Nothing is fitted to the primed results, so every
priming effect below is a prediction. All other parameters are those of main.py.

Usage: python human_comparison.py [--participants 200] [--out outputs]
"""
import argparse
import itertools
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from main import estimate
from models.agent_model import (BASELINE, COMPETING, EPISODIC_NO_CONTEXT, AgentModel, Parameters,
                                prior_activation)

DATA = json.loads((Path(__file__).parent / "human" / "priming.json").read_text())
WORDS = DATA["words"]
MODELS = {
    BASELINE: "Lexicon only",
    EPISODIC_NO_CONTEXT: "Episodes tried first",
    COMPETING: "Episodes compete with lexicon",
}
SWEEP = {"noise": (0.1, 0.25, 0.4, 0.5), "decay": (0.4, 0.5, 0.6), "threshold": (-4.0, -5.0, -6.0)}
TRIAL_SECONDS = 10  # one sentence and one word, as in Rodd et al. (2016)


def study_points(study):
    """One row per published value, with priming as primed minus unprimed."""
    table = pd.DataFrame(DATA["studies"][study]["points"])
    table["priming"] = table["primed"] - table["unprimed"]
    return table


def unprimed_rate(study):
    """Mean unprimed rate, counting each group once."""
    table = study_points(study)
    first = table["delay_seconds"] == table["delay_seconds"].min()
    return float(table[first]["unprimed"].mean())


def primed_share(rate, noise):
    """Share of a word's past uses with the primed meaning that gives this unprimed rate.

    The less common meaning wins when the noise difference exceeds the gap in
    activation, ln(share / (1 - share)).
    """
    draws = np.random.default_rng(0).logistic(0, noise, size=(2, 2_000_000))
    gap = np.quantile(draws[0] - draws[1], rate)
    return float(1 / (1 + np.exp(-gap)))


def make_item(word, share, primed):
    scale = 1e9  # `sense_share` adds one to the count and one per sense to the total
    return {"form": word["form"], "context": "sentence", "number": "sg", "known": True,
            "zipf": word["zipf"], "meaning": "primed" if primed else "other",
            "sense": {"semcor_count": (share if primed else 1 - share) * scale - 1,
                      "semcor_total": scale - 2, "n_senses": 2}}


def simulate_participant(job):
    """One simulated person in one study. Returns a row per word."""
    seed, model, study, share, parameters = job
    np.random.seed(seed)
    random.seed(seed)
    order = np.random.default_rng(seed)
    items = {w["form"]: make_item(w, share, True) for w in WORDS}
    others = [make_item(w, share, False) for w in WORDS]
    agent = AgentModel([*items.values(), *others], model, parameters)

    delays = [None, *sorted(set(study_points(study)["delay_seconds"]))]
    events = []
    for slot, index in enumerate(order.permutation(len(WORDS))):
        form, delay = WORDS[index]["form"], delays[slot % len(delays)]
        heard = slot * TRIAL_SECONDS
        if delay is not None:
            events.append((heard, "sentence", form, delay))
        # Words are tested halfway between two sentences.
        events.append((heard + (delay or 0) + TRIAL_SECONDS / 2, "test", form, delay))
    rows = []
    for time, kind, form, delay in sorted(events, key=lambda e: e[:3]):
        agent.clock = max(agent.clock, float(time))
        if kind == "sentence":
            agent.learn(items[form])
        else:
            response = agent.respond(form, "none")
            rows.append({"seed": seed, "model": model, "study": study, "delay": delay or 0,
                         "primed_meaning": response["meaning"] == "primed", "source": response["source"]})
    return rows


def predict(model, delay, share, parameters=Parameters(), draws=4000, seed=0, shares=None):
    """The same prediction straight from ACT-R's equations, for parameter sweeps.

    Returns the rate of primed-meaning responses among the words answered.
    """
    rng = np.random.default_rng(seed)
    d, tau = parameters.decay, parameters.threshold
    shares = np.full(len(WORDS), share) if shares is None else shares
    prior = lambda primed: np.array([
        prior_activation(make_item(w, q, primed), d) for w, q in zip(WORDS, shares)])
    noise = lambda: rng.logistic(0, parameters.noise, size=(draws, len(WORDS)))
    trace = 0.0 if delay is None else (delay + TRIAL_SECONDS / 2) ** -d
    primed = np.log(np.exp(prior(True)) + trace) + noise()
    other = prior(False) + noise()
    episode = np.log(trace) + noise() if trace else np.full_like(other, -np.inf)
    if model == COMPETING:
        primed = np.maximum(primed, episode)
    answered = np.maximum(primed, other) >= tau
    chosen = primed > other
    if model == EPISODIC_NO_CONTEXT:
        recalled = episode >= tau
        answered, chosen = answered | recalled, chosen | recalled
    return float(chosen[answered].mean())


def rmse(model, parameters, shares):
    """Root mean squared error of predicted priming, in percentage points, over all human points."""
    errors = []
    for study in DATA["studies"]:
        unprimed = predict(model, None, shares[study], parameters)
        by_delay = {}
        for row in study_points(study).itertuples():
            if row.delay_seconds not in by_delay:
                by_delay[row.delay_seconds] = predict(model, row.delay_seconds, shares[study], parameters) - unprimed
            errors.append(100 * (by_delay[row.delay_seconds] - row.priming))
    return float(np.sqrt(np.mean(np.square(errors))))


def sweep():
    rows = []
    for values in itertools.product(*SWEEP.values()):
        setting = dict(zip(SWEEP, values))
        parameters = Parameters(**setting)
        shares = {s: primed_share(unprimed_rate(s), parameters.noise) for s in DATA["studies"]}
        rows.append({**setting, **{m: rmse(m, parameters, shares) for m in MODELS}})
    return pd.DataFrame(rows)


def summarise(trials):
    rates = trials.groupby(["study", "model", "delay", "seed"])["primed_meaning"].mean()
    out = {}
    for study in DATA["studies"]:
        out[study] = {}
        for model in MODELS:
            wide = rates[study, model].unstack("delay")
            out[study][model] = {
                "unprimed": estimate(wide[0]),
                "priming": {str(int(d)): estimate(wide[d] - wide[0]) for d in wide.columns if d},
            }
    return out


def model_error(summary, model):
    errors = [100 * (summary[study][model]["priming"][str(row.delay_seconds)]["mean"] - row.priming)
              for study in DATA["studies"] for row in study_points(study).itertuples()]
    return float(np.sqrt(np.mean(np.square(errors))))


def duration(seconds):
    return f"{seconds // 60} min" if seconds < 3600 else f"{seconds // 3600} h"


def format_report(summary, table, participants):
    def cell(e):
        return f"{100 * e['mean']:.1f} [{100 * e['ci95'][0]:.1f}, {100 * e['ci95'][1]:.1f}]"

    human_error = np.sqrt(np.mean([(100 * p) ** 2 for s in DATA["studies"] for p in study_points(s)["priming"]]))
    lines = ["# Comparison with human word-meaning priming", "",
             "Priming is the rise, in percentage points, in responses that fit the primed meaning. "
             f"Model values are means over {participants} simulated participants with bootstrap 95% intervals, "
             "which describe simulation noise only.", ""]
    for study, data in DATA["studies"].items():
        points = study_points(study)
        lines += [f"## {study}", "", f"Human results: {data['source']}", "",
                  f"Unprimed rate: human {100 * unprimed_rate(study):.1f}; "
                  + "; ".join(f"{label.lower()} {100 * summary[study][m]['unprimed']['mean']:.1f}"
                              for m, label in MODELS.items()) + ".", "",
                  "| Delay | Human | " + " | ".join(MODELS.values()) + " |", "|---" * (len(MODELS) + 2) + "|"]
        for delay, group in points.groupby("delay_seconds"):
            people = ", ".join(f"{100 * r.priming:.1f}" + (" (slept)" if r.sleep else "") for r in group.itertuples())
            lines.append(f"| {duration(delay)} | {people} | "
                         + " | ".join(cell(summary[study][m]["priming"][str(delay)]) for m in MODELS) + " |")
        lines.append("")
    lines += ["## Error", "",
              "Root mean squared error over all human values, in percentage points. "
              f"Predicting no priming at all gives {human_error:.1f}.", "",
              "| Model | Standard parameters | Range over the sweep |", "|---|---|---|"]
    lines += [f"| {label} | {model_error(summary, m):.1f} | {table[m].min():.1f} to {table[m].max():.1f} |"
              for m, label in MODELS.items()]
    lines += ["", f"The sweep has {len(table)} settings of noise, decay and threshold (human_sweep.csv). "
              "In each one the unprimed rate is matched again."]
    return "\n".join(lines) + "\n"


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    styles = {BASELINE: ("#257de0", "o"), EPISODIC_NO_CONTEXT: ("#f47230", "s"), COMPETING: ("#00b894", "D")}
    titles = {"rodd2016": "Rodd et al. (2016), Experiment 2", "gaskell2019": "Gaskell et al. (2019)"}
    ink, muted = "#191919", "#666666"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor="#ffffff", sharey=True)
    for axis, (study, title) in zip(axes, titles.items()):
        points = study_points(study)
        delays = sorted(points["delay_seconds"].unique())
        place = {d: i for i, d in enumerate(delays)}
        for model, (color, marker) in styles.items():
            values = [summary[study][model]["priming"][str(d)] for d in delays]
            y = np.array([100 * v["mean"] for v in values])
            ci = 100 * np.array([v["ci95"] for v in values])
            axis.errorbar(range(len(delays)), y, yerr=[y - ci[:, 0], ci[:, 1] - y], color=color, linewidth=2,
                          marker=marker, markersize=8, markeredgecolor="#ffffff", elinewidth=1.2, label=MODELS[model])
        for slept, label in ((False, "People"), (True, "People, after sleep")):
            rows = points[points["sleep"] == slept]
            axis.scatter([place[d] for d in rows["delay_seconds"]], 100 * rows["priming"], s=64, zorder=5,
                         facecolor="#ffffff" if slept else ink, edgecolor=ink, linewidth=1.6, label=label)
        axis.set_xticks(range(len(delays)), [duration(d) for d in delays])
        axis.set_xlabel("Delay between sentence and test", color=muted)
        axis.set_title(title, loc="left", color=ink, fontsize=11)
        axis.set_ylim(0, None)
        axis.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#c2c2c2")
    axes[0].set_ylabel("Priming (percentage points)", color=muted)
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=5, frameon=False, labelcolor=ink)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--participants", type=int, default=200, help="simulated participants per model and study")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.participants < 2:
        parser.error("--participants must be at least 2")
    args.out.mkdir(parents=True, exist_ok=True)

    shares = {s: primed_share(unprimed_rate(s), Parameters().noise) for s in DATA["studies"]}
    jobs = [(seed, m, s, shares[s], Parameters())
            for s in DATA["studies"] for m in MODELS for seed in range(args.participants)]
    with ProcessPoolExecutor(args.workers) as pool:
        trials = pd.DataFrame(row for rows in pool.map(simulate_participant, jobs, chunksize=4) for row in rows)
    summary, table = summarise(trials), sweep()
    report = format_report(summary, table, args.participants)
    (args.out / "human_report.md").write_text(report)
    (args.out / "human_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    table.round(2).to_csv(args.out / "human_sweep.csv", index=False)
    plot(summary, args.out / "human.png")
    print(report)


if __name__ == "__main__":
    main()
