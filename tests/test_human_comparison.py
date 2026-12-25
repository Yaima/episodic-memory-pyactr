import sys
from math import exp, log
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from human_comparison import (DATA, MODELS, WORDS, make_item, predict, primed_share,  # noqa: E402
                              study_points, unprimed_rate)
from models.agent_model import COMPETING, EPISODIC_NO_CONTEXT, AgentModel, Parameters, prior_activation  # noqa: E402

QUIET = Parameters(noise=0.0)


def test_human_values_match_the_articles():
    """Priming stated in the articles' own text, apart from rounding of the table means."""
    rodd = study_points("rodd2016").set_index("delay_seconds")["priming"]
    assert rodd[60] == pytest.approx(0.15) and rodd[1200] == pytest.approx(0.08, abs=0.005)
    gaskell = study_points("gaskell2019").set_index("group")["priming"]
    stated = {"24 h morning, session 1": 0.093, "24 h morning, session 2": 0.031,
              "24 h evening, session 1": 0.085, "24 h evening, session 2": 0.096}
    for group, value in stated.items():
        assert gaskell[group] == pytest.approx(value, abs=0.011)


@pytest.mark.parametrize("study", DATA["studies"])
@pytest.mark.parametrize("model", MODELS)
def test_calibration_reproduces_the_unprimed_rate(study, model):
    share = primed_share(unprimed_rate(study), Parameters().noise)
    assert predict(model, None, share) == pytest.approx(unprimed_rate(study), abs=0.005)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("delay", (60, 7200, 86400))
def test_equations_and_agent_choose_alike_without_noise(model, delay):
    share, words = 0.38, WORDS[::8]
    agent = AgentModel([make_item(w, share, p) for w in words for p in (True, False)], model, QUIET)
    chosen = []
    for word in words:
        agent.learn(make_item(word, share, True))
        agent.wait(delay + 5)
        chosen.append(agent.respond(word["form"], "none")["meaning"] == "primed")
    expected = [_alone(model, delay, word, share) for word in words]
    assert chosen == expected


def _alone(model, delay, word, share):
    """The model's choice worked out by hand from ACT-R's equations."""
    trace = (delay + 5) ** -0.5
    primed = log(exp(prior_activation(make_item(word, share, True), 0.5)) + trace)
    other = prior_activation(make_item(word, share, False), 0.5)
    if model == EPISODIC_NO_CONTEXT and log(trace) >= QUIET.threshold:
        return True
    if model == COMPETING:
        primed = max(primed, log(trace))
    return primed > other


def test_unprimed_words_get_no_benefit_from_other_words():
    first, second = WORDS[0], WORDS[1]
    items = [make_item(w, 0.38, p) for w in (first, second) for p in (True, False)]
    for model in MODELS:
        agent = AgentModel(items, model, QUIET)
        agent.learn(make_item(first, 0.38, True))
        agent.wait(60)
        assert agent.respond(second["form"], "none")["meaning"] == "other"
