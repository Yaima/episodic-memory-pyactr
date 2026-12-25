"""Recompute whole runs from the equations printed in paper/paper.tex.

Nothing here uses pyactr's or the agent's activation code, so agreement means
that the paper describes what the simulator does.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import INTER_TRIAL_SECONDS, RETENTION_SECONDS, load_items  # noqa: E402
from models.agent_model import CONDITIONS, AgentModel, Parameters  # noqa: E402

DECAY, THRESHOLD, ASSOCIATION, FIRING = 0.5, -5.0, 1.6, 0.05
LATENCY = 0.35 * math.exp(THRESHOLD)


def prior(item):
    sense = item["sense"]
    share = (sense["semcor_count"] + 1) / (sense["semcor_total"] + sense["n_senses"]) if sense else 1
    n = 112.5e6 * 10 ** item["zipf"] / 1e9 * share
    return math.log(n / (1 - DECAY)) - DECAY * math.log(15 * 365 * 24 * 3600)


def retrieve(chunks, now, topic=None):
    """Return the best chunk, or None, and the time the attempt takes."""
    best, best_activation = None, THRESHOLD
    for chunk in chunks:
        strength = sum((now - t) ** -DECAY for t in chunk["times"])
        if chunk["prior"] is not None:
            strength += math.exp(chunk["prior"])
        activation = math.log(strength)
        if topic and chunk["context"] == topic:
            activation += ASSOCIATION - math.log(2)
        # On an exact tie the first chunk wins, as in pyactr. Noise rules ties out in real runs.
        if activation >= THRESHOLD and (best is None or activation > best_activation):
            best, best_activation = chunk, activation
    return best, LATENCY * math.exp(-best_activation)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_equations_reproduce_the_simulation(condition):
    items = load_items()
    agent = AgentModel(items, condition, Parameters(noise=0.0))
    lexicon = [dict(i, prior=prior(i), times=[]) for i in items if i["known"]]
    episodes, clock, order = [], 0.0, np.random.default_rng(7)

    for block in range(6):
        if block == 5:
            clock += RETENTION_SECONDS
            agent.wait(RETENTION_SECONDS)
        for index in order.permutation(len(items)):
            item, chunk, now = items[index], None, clock + FIRING
            if condition.startswith("episodic"):
                chunk, latency = retrieve([
                    e for e in episodes if e["form"] == item["form"]
                    and (condition == "episodic_no_context" or e["context"] == item["context"])], now)
                now += latency + FIRING
            if chunk is None:
                topic = item["context"] if "spreading" in condition and item["context"] != "neutral" else None
                chunk, latency = retrieve([w for w in lexicon if w["form"] == item["form"]], now, topic)
                now += latency + FIRING

            response = agent.run_trial(item)
            if chunk is None:
                expected = (None, "pl" if item["form"].endswith("s") else "sg")
            else:
                expected = (chunk["meaning"], chunk["number"])
                chunk["times"].append(now)  # retrieval is practice
            assert (response["meaning"], response["number"]) == expected
            assert response["time"] == pytest.approx(now - clock, abs=2e-4)

            clock = now
            entry = next((w for w in lexicon if (w["form"], w["meaning"]) == (item["form"], item["meaning"])), None)
            if entry is None:
                entry = dict(item, prior=None, times=[])
                lexicon.append(entry)
            entry["times"].append(clock)
            if condition.startswith("episodic"):
                episodes.append(dict(item, prior=None, times=[clock]))
            clock += INTER_TRIAL_SECONDS
            agent.wait(INTER_TRIAL_SECONDS)
