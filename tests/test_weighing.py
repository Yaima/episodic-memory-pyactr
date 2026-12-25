import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import human_comparison  # noqa: E402
import weighing  # noqa: E402
from models.agent_model import BASELINE  # noqa: E402

FROZEN = json.loads(weighing.FROZEN.read_text())


def test_full_weight_equals_the_lexicon_only_model():
    for delay in (60, 86400):
        expected = human_comparison.predict(BASELINE, delay, 0.38)
        assert weighing.predict("weighted", 1.0, [delay + 5], 0.38) == pytest.approx(expected, abs=0.005)


@pytest.mark.parametrize("model", weighing.GRIDS)
def test_zero_weight_gives_no_priming(model):
    assert weighing.predict(model, 0.0, [600], 0.38) == pytest.approx(weighing.predict(model, 0.0, [], 0.38))


def test_frozen_predictions_are_reproduced_from_the_frozen_values():
    values = {m: r["value"] for m, r in FROZEN["models"].items()}
    rates = {e: human_comparison.unprimed_rate("rodd2016") for e in weighing.SCHEDULES}
    assert weighing.predict_test_study(values, rates) == FROZEN["predictions"]


def test_spacing_model_matches_a_worked_example():
    """Decay of a second trace: SCALE * exp(activation) + INTERCEPT."""
    prior, gap, age = np.array([-1.0]), 60.0, 600.0
    first = weighing.SCALE * np.exp(-1.0) + weighing.INTERCEPT
    second = weighing.SCALE * (np.exp(-1.0) + 0.5 * gap ** -first) + weighing.INTERCEPT
    expected = 0.5 * (age + gap) ** -first + 0.5 * age ** -second
    assert weighing.traces("spaced", 0.5, [age + gap, age], prior)[0] == pytest.approx(expected)


def test_schedules_cover_the_test_conditions():
    primed = json.loads(weighing.TEST.read_text())["primed"]
    assert {e: list(c) for e, c in weighing.SCHEDULES.items()} == {e: list(c) for e, c in primed.items()}
