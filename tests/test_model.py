"""Checks that the experiment measures what it says it measures."""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import load_items, simulate  # noqa: E402
from models.agent_model import (BASELINE, CONDITIONS, EPISODIC, AgentModel, Parameters,  # noqa: E402
                                prior_activation, sense_share)

QUIET = Parameters(noise=0.0)
ITEMS = load_items()


def item(form, context="neutral"):
    return next(i for i in ITEMS if i["form"] == form and i["context"] == context)


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_answer_comes_from_memory_and_not_from_the_goal(condition):
    """With wrong knowledge the agent must answer wrongly."""
    corrupted = copy.deepcopy(ITEMS)
    for entry in corrupted:
        entry["number"] = "pl" if entry["number"] == "sg" else "sg"
        entry["meaning"] = "corrupted"
    response = AgentModel(corrupted, condition, QUIET).run_trial(item("cat"))
    assert response["source"] == "lexical"
    assert not response["number_correct"]
    assert not response["meaning_correct"]


def test_baseline_uses_one_retrieval_and_no_episodes():
    agent = AgentModel(ITEMS, BASELINE, QUIET)
    first = agent.run_trial(item("cat"))
    assert agent.episodic_memory is None
    assert first["source"] == "lexical"
    latency = QUIET.resolved_latency_factor * math.exp(-prior_activation(item("cat"), 0.5))
    assert first["time"] == pytest.approx(2 * QUIET.rule_firing + latency, abs=2e-4)


def test_failed_episode_costs_the_threshold_latency():
    base = AgentModel(ITEMS, BASELINE, QUIET).run_trial(item("cat"))["time"]
    episodic = AgentModel(ITEMS, EPISODIC, QUIET).run_trial(item("cat"))["time"]
    # One extra production and one retrieval failure of 0.35 s.
    assert episodic - base == pytest.approx(0.05 + 0.35, abs=2e-4)


def test_second_encounter_retrieves_the_episode_with_the_same_context():
    agent = AgentModel(ITEMS, EPISODIC, QUIET)
    for context in ("aviation", "medical"):
        assert agent.run_trial(item("bank", context))["source"] == "lexical"
        agent.wait(5)
    for context in ("aviation", "medical"):
        response = agent.run_trial(item("bank", context))
        assert response["source"] == "episode" and response["meaning_correct"]
        agent.wait(5)


def test_episode_activation_follows_the_base_level_equation():
    agent = AgentModel(ITEMS, EPISODIC, QUIET)
    agent.run_trial(item("cat"))
    agent.wait(100)
    response = agent.run_trial(item("cat"))
    activation = -0.5 * math.log(100 + QUIET.rule_firing)
    expected = 2 * QUIET.rule_firing + QUIET.resolved_latency_factor * math.exp(-activation)
    assert response["source"] == "episode"
    assert response["time"] == pytest.approx(expected, abs=2e-4)


def test_old_episodes_are_forgotten():
    agent = AgentModel(ITEMS, EPISODIC, QUIET)
    agent.run_trial(item("cat"))
    agent.wait(math.exp(10) * 1.1)  # activation falls below -5 after exp(10) s
    assert agent.run_trial(item("cat"))["source"] == "lexical"


@pytest.mark.parametrize("form,number", [("wug", "sg"), ("wugs", "pl"), ("pidia", "sg")])
def test_unknown_words_use_the_default_rule(form, number):
    response = AgentModel(ITEMS, EPISODIC, QUIET).respond(form, "neutral")
    assert (response["source"], response["number"], response["meaning"]) == ("rule", number, None)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_every_condition_learns_new_words(condition):
    agent = AgentModel(ITEMS, condition, QUIET)
    agent.run_trial(item("pidia"))
    agent.wait(5)
    assert agent.run_trial(item("pidia"))["number_correct"]


def test_priors():
    # Evenly spaced exposures: the closed form approximates the exact sum.
    n, lifetime = 1000, 15 * 365 * 24 * 3600
    ages = np.arange(1, n + 1) * lifetime / n
    exact = math.log((ages ** -0.5).sum())
    zipf = math.log10(n / 112.5e6 * 1e9)
    assert prior_activation({"zipf": zipf, "sense": None}, 0.5) == pytest.approx(exact, abs=0.05)
    assert sense_share(item("bank", "financial")) > sense_share(item("bank", "aviation")) > 0


def test_same_seed_gives_same_trials_and_conditions_share_order():
    job = (3, EPISODIC, Parameters())
    first = simulate(job)
    assert first == simulate(job)
    baseline = simulate((3, BASELINE, Parameters()))
    assert [(r["form"], r["context"]) for r in first] == [(r["form"], r["context"]) for r in baseline]


def test_stimuli_are_unambiguous_given_context():
    pairs = [(i["form"], i["context"]) for i in ITEMS]
    assert len(set(pairs)) == len(pairs)
