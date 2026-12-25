# MIT License
#
# Copyright (c) 2024 Yaima Valdivia
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Run the experiment: does episodic memory help an ACT-R agent read words in context?

    python main.py                 main experiment
    python main.py --sweep         parameter sweeps as well
    python main.py --llm-analysis  optional LLM commentary (needs OPENAI_API_KEY)
"""
import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from models.agent_model import (BASELINE, CONDITIONS, EPISODIC, EPISODIC_SPREADING, SOURCES, SPREADING,
                                AgentModel, Parameters)
from modules.episodic_memory import EPISODE

ROOT = Path(__file__).resolve().parent
AMBIGUOUS = ("heteronym", "multi-sense")

LEARNING_BLOCKS = 5
INTER_TRIAL_SECONDS = 5.0
RETENTION_SECONDS = 24 * 3600.0  # pause before the last block

SWEEP = {
    "threshold": (-4.0, -5.0, -6.0),
    "noise": (0.1, 0.25, 0.5),
    "decay": (0.4, 0.5, 0.6),
}
# Each contrast is a condition and the reference it is compared with.
MAIN_CONTRAST = (EPISODIC, BASELINE)
SPREADING_CONTRAST = (EPISODIC_SPREADING, SPREADING)
ASSOCIATION_SWEEP = {"association": (1.0, 1.6, 2.0, 3.0, 4.0, 5.0)}
METRICS = {
    "ambiguous_meaning_accuracy": "Meaning accuracy, ambiguous words",
    "meaning_accuracy": "Meaning accuracy, all words",
    "number_accuracy": "Agreement accuracy, all words",
    "time": "Simulated response time (s)",
}


def load_items() -> List[Dict[str, Any]]:
    path = ROOT / "stimuli" / "stimuli.json"
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def simulate(job: Tuple[int, str, Parameters]) -> List[Dict[str, Any]]:
    """One simulated participant in one condition."""
    seed, condition, parameters = job
    items = load_items()
    # Trial order depends on the seed alone, so conditions are paired by seed.
    order = np.random.default_rng(seed)
    np.random.seed(seed)  # pyactr draws activation noise from the global generator

    agent = AgentModel(items, condition, parameters)
    rows = []
    for block in range(1, LEARNING_BLOCKS + 2):
        if block > LEARNING_BLOCKS:
            agent.wait(RETENTION_SECONDS)
        for index in order.permutation(len(items)):
            item = items[index]
            response = agent.run_trial(item)
            rows.append({
                "seed": seed, "condition": condition, "block": block,
                "form": item["form"], "context": item["context"], "category": item["category"],
                "response": response["meaning"], "source": response["source"],
                "meaning_correct": response["meaning_correct"],
                "number_correct": response["number_correct"], "time": response["time"],
            })
            agent.wait(INTER_TRIAL_SECONDS)
    return rows


def run_jobs(jobs, workers: int) -> pd.DataFrame:
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(simulate, jobs, chunksize=4)
        return pd.DataFrame(row for rows in results for row in rows)


def per_run(trials: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    """Average within each simulated run; runs are the unit of analysis."""
    keys = [*by, "condition", "seed"]
    table = trials.groupby(keys).agg(
        meaning_accuracy=("meaning_correct", "mean"),
        number_accuracy=("number_correct", "mean"),
        time=("time", "mean"),
    )
    ambiguous = trials[trials["category"].isin(AMBIGUOUS)]
    table["ambiguous_meaning_accuracy"] = ambiguous.groupby(keys)["meaning_correct"].mean()
    return table


def estimate(values: pd.Series, resamples: int = 2000) -> Dict[str, Any]:
    """Mean with a percentile-bootstrap 95% interval across simulated runs."""
    data = values.to_numpy(dtype=float)
    draws = np.random.default_rng(0).integers(len(data), size=(resamples, len(data)))
    low, high = np.percentile(data[draws].mean(axis=1), [2.5, 97.5])
    return {"mean": float(data.mean()), "ci95": [float(low), float(high)]}


def compare(table: pd.DataFrame, condition: str, reference: str) -> Dict[str, Any]:
    """Difference between two conditions, paired by run, for each metric."""
    wide = table.unstack("condition")
    return {m: estimate(wide[m][condition] - wide[m][reference]) for m in METRICS}


def summarise(trials: pd.DataFrame) -> Dict[str, Any]:
    overall, by_block = per_run(trials, []), per_run(trials, ["block"])
    by_category = per_run(trials, ["category"])
    summary: Dict[str, Any] = {"conditions": {}, "differences": {}}
    for condition in CONDITIONS:
        mine = trials[trials["condition"] == condition]
        episodes = mine[mine["source"] == EPISODE]
        summary["conditions"][condition] = {
            "overall": {m: estimate(overall.loc[condition][m]) for m in METRICS},
            "by_block": {
                int(b): {m: estimate(by_block.loc[(b, condition)][m]) for m in METRICS}
                for b in sorted(trials["block"].unique())
            },
            "by_category": {
                c: {m: estimate(by_category.loc[(c, condition)][m])
                    for m in ("meaning_accuracy", "number_accuracy", "time")}
                for c in trials["category"].unique()
            },
            "answer_source": {s: float((mine["source"] == s).mean()) for s in SOURCES},
            "episodic_precision": float(episodes["meaning_correct"].mean()) if len(episodes) else None,
        }
    contrasts = [(c, BASELINE) for c in CONDITIONS if c != BASELINE] + [SPREADING_CONTRAST]
    for condition, reference in contrasts:
        summary["differences"][f"{condition} - {reference}"] = {
            "overall": compare(overall, condition, reference),
            "by_block": {int(b): compare(by_block.loc[b], condition, reference)
                         for b in sorted(trials["block"].unique())},
        }
    return summary


def run_sweep(grid: Dict[str, Tuple[float, ...]], contrast: Tuple[str, str], runs: int,
              workers: int) -> pd.DataFrame:
    """Repeat one comparison at every combination of the parameter values in `grid`."""
    condition, reference = contrast
    rows = []
    for values in itertools.product(*grid.values()):
        setting = dict(zip(grid, values))
        jobs = [(seed, c, Parameters(**setting)) for seed in range(runs) for c in contrast]
        table = per_run(run_jobs(jobs, workers), [])
        differences = compare(table, condition, reference)
        row = dict(setting)
        for metric in ("ambiguous_meaning_accuracy", "number_accuracy", "time"):
            for name in (reference, condition):
                row[f"{metric}_{name}"] = table.loc[name][metric].mean()
            row[f"{metric}_difference"] = differences[metric]["mean"]
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = differences[metric]["ci95"]
        rows.append(row)
    return pd.DataFrame(rows)


def format_report(summary: Dict[str, Any]) -> str:
    """Markdown tables of the results. No interpretation is written here."""
    def cell(e):
        return f"{e['mean']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]"

    def table(corner, columns, rows):
        body = ["| " + " | ".join([str(label), *cells]) + " |" for label, cells in rows]
        return ["", "| " + " | ".join([corner, *columns]) + " |", "|---" * (len(columns) + 1) + "|", *body, ""]

    conditions, differences = summary["conditions"], summary["differences"]
    lines = [
        "# Experiment results", "",
        f"{summary['design']['runs']} simulated runs per condition. "
        "Means with bootstrap 95% intervals across runs.",
        "The intervals describe simulation noise only. These are model results, not human data.", "",
        "## Overall",
        *table("Metric", CONDITIONS, [
            (label, [cell(conditions[c]["overall"][m]) for c in CONDITIONS]) for m, label in METRICS.items()]),
        "## Differences (paired by run)",
        *table("Contrast", METRICS.values(), [
            (name, [cell(d["overall"][m]) for m in METRICS]) for name, d in differences.items()]),
    ]
    for metric in ("ambiguous_meaning_accuracy", "time"):
        lines += [
            f"## {METRICS[metric]} by block", "",
            f"Block {LEARNING_BLOCKS + 1} follows a simulated 24-hour pause.",
            *table("Block", CONDITIONS, [
                (b, [cell(conditions[c]["by_block"][b][metric]) for c in CONDITIONS])
                for b in conditions[BASELINE]["by_block"]]),
        ]
    for metric, label in (("meaning_accuracy", "Meaning accuracy"), ("number_accuracy", "Agreement accuracy")):
        lines += [f"## {label} by category", *table("Category", CONDITIONS, [
            (k, [cell(conditions[c]["by_category"][k][metric]) for c in CONDITIONS])
            for k in conditions[BASELINE]["by_category"]])]
    sources = []
    for name, data in conditions.items():
        precision = data["episodic_precision"]
        sources.append((name, [f"{data['answer_source'][s]:.3f}" for s in SOURCES]
                        + ["n/a" if precision is None else f"{precision:.3f}"]))
    lines += ["## Where answers came from", *table("Condition", [*SOURCES, "precision of episodes"], sources)]
    return "\n".join(lines).rstrip() + "\n"


def plot(summary: Dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    # The no-context control is in the report; five lines would hide each other.
    shown = {
        BASELINE: ("Baseline", "#257de0", "o"),
        EPISODIC: ("Episodic", "#f47230", "s"),
        SPREADING: ("Spreading", "#00b894", "D"),
        EPISODIC_SPREADING: ("Episodic + spreading", "#f2a600", "^"),
    }
    ink, muted = "#191919", "#666666"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor="#ffffff")
    panels = (("ambiguous_meaning_accuracy", "Meaning accuracy on ambiguous words", (0, 1.05)),
              ("time", "Simulated response time, all words (s)", (0, None)))
    for axis, (metric, title, limits) in zip(axes, panels):
        for condition, (label, color, marker) in shown.items():
            blocks = summary["conditions"][condition]["by_block"]
            x = np.array([int(b) for b in blocks], dtype=float)
            y = np.array([blocks[b][metric]["mean"] for b in blocks])
            ci = np.array([blocks[b][metric]["ci95"] for b in blocks])
            axis.errorbar(x, y, yerr=[y - ci[:, 0], ci[:, 1] - y], color=color, linewidth=2,
                          marker=marker, markersize=8, markeredgecolor="#ffffff",
                          linestyle="--" if condition == EPISODIC_SPREADING else "-",
                          elinewidth=1.2, label=label)
        axis.axvline(LEARNING_BLOCKS + 0.5, color="#c2c2c2", linewidth=1, linestyle="--")
        axis.text(LEARNING_BLOCKS + 0.45, 0.03, "24 h pause", transform=axis.get_xaxis_transform(),
                  ha="right", color=muted, fontsize=9)
        axis.set_title(title, loc="left", color=ink, fontsize=11)
        axis.set_xlabel("Block", color=muted)
        axis.set_ylim(*limits)
        axis.set_facecolor("#ffffff")
        axis.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#c2c2c2")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(shown), frameon=False, labelcolor=ink)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=200, help="simulated runs per condition")
    parser.add_argument("--sweep", action="store_true", help="also run the parameter sweeps")
    parser.add_argument("--sweep-runs", type=int, default=20, help="runs per condition and sweep cell")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--llm-analysis", action="store_true", help="add LLM commentary (OPENAI_API_KEY)")
    args = parser.parse_args()
    if min(args.runs, args.sweep_runs) < 2:
        parser.error("at least 2 runs are needed to estimate an interval")
    args.out.mkdir(parents=True, exist_ok=True)

    parameters = Parameters()
    trials = run_jobs([(s, c, parameters) for s in range(args.runs) for c in CONDITIONS], args.workers)
    trials.to_csv(args.out / "trials.csv", index=False)
    summary = {
        "design": {
            "runs": args.runs, "items": len(load_items()), "learning_blocks": LEARNING_BLOCKS,
            "inter_trial_seconds": INTER_TRIAL_SECONDS, "retention_seconds": RETENTION_SECONDS,
            "parameters": parameters.as_dict(), "pyactr": version("pyactr"), "numpy": version("numpy"),
        },
        **summarise(trials),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report = format_report(summary)
    (args.out / "report.md").write_text(report, encoding="utf-8")
    plot(summary, args.out / "results.png")
    print(report)

    if args.sweep:
        for name, grid, contrast in (("sweep", SWEEP, MAIN_CONTRAST),
                                     ("sweep_association", ASSOCIATION_SWEEP, SPREADING_CONTRAST)):
            sweep = run_sweep(grid, contrast, args.sweep_runs, args.workers)
            sweep.to_csv(args.out / f"{name}.csv", index=False, float_format="%.4f")
            print(sweep.to_string(index=False, float_format="%.3f"))

    if args.llm_analysis:
        from modules.openai_client import query_openai
        (args.out / "llm_analysis.md").write_text(query_openai(report) + "\n", encoding="utf-8")

    print(f"Results saved in {args.out}/")


if __name__ == "__main__":
    main()
