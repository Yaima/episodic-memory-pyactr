"""ACT-R agent that interprets a written noun in context and picks verb agreement.

On each trial the agent sees a word form and a context label. It must find the
word's meaning and grammatical number. The goal never holds the answer.

Strategy order:
1. (episodic conditions only) recall an earlier event with this word;
2. recall a lexical entry for the word;
3. otherwise apply the default rule: final -s means plural, else singular.
The regular rule applies only when retrieval fails, as in the blocking account
used by Taatgen and Anderson (2002).

In the spreading conditions the context also primes the lexicon. The goal holds
the context as a topic chunk, and each sense of an ambiguous word is linked to
its topic beforehand, so ACT-R's spreading activation favours the related sense.
This stands for general knowledge ("aviation goes with the turning sense").
"""
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import pyactr as actr

from modules.episodic_memory import EPISODE, EpisodicMemory

BASELINE = "baseline"
EPISODIC = "episodic"
EPISODIC_NO_CONTEXT = "episodic_no_context"
SPREADING = "spreading"
EPISODIC_SPREADING = "episodic_spreading"
CONDITIONS = (BASELINE, EPISODIC, EPISODIC_NO_CONTEXT, SPREADING, EPISODIC_SPREADING)
# Used only in the comparison with human data (human_comparison.py): one request
# by word form, so episodes and lexical entries compete on activation.
COMPETING = "competing"

LEXICAL = "lexical"
NEUTRAL = "neutral"  # context label of words with one modelled meaning
SOURCES = (EPISODE, LEXICAL, "rule")

# Lifetime exposure of a 15-year-old speaker, from Brasoveanu and Dotlacil
# (2020, ch. 7), who take the midpoint of the Hart and Risley (1995) estimates.
LIFETIME_WORDS = 112.5e6
LIFETIME_SECONDS = 15 * 365 * 24 * 3600


@dataclass(frozen=True)
class Parameters:
    """Subsymbolic parameters. See README.md for where each value comes from."""

    decay: float = 0.5
    noise: float = 0.25
    threshold: float = -5.0
    rule_firing: float = 0.05
    # Maximum associative strength S; used only in the spreading conditions.
    association: float = 1.6
    # None ties F to the threshold: F = 0.35 * exp(threshold).
    latency_factor: Optional[float] = None

    @property
    def resolved_latency_factor(self) -> float:
        if self.latency_factor is not None:
            return self.latency_factor
        return 0.35 * math.exp(self.threshold)

    def as_dict(self) -> Dict[str, float]:
        return {**asdict(self), "latency_factor": self.resolved_latency_factor}


def sense_share(item: Dict[str, Any]) -> float:
    """Share of a form's uses that carry this sense (add-one smoothed SemCor)."""
    sense = item["sense"]
    if sense is None:
        return 1.0
    return (sense["semcor_count"] + 1) / (sense["semcor_total"] + sense["n_senses"])


def prior_activation(item: Dict[str, Any], decay: float) -> float:
    """Base-level activation from a lifetime of evenly spaced exposures.

    ACT-R's equation for evenly spaced presentations: ln(n / (1 - d)) - d ln(L).
    A Zipf value is log10 of occurrences per billion words.
    """
    n = 10 ** item["zipf"] / 1e9 * LIFETIME_WORDS * sense_share(item)
    return math.log(n / (1 - decay)) - decay * math.log(LIFETIME_SECONDS)


def _respond_from(kind: str, stage: str) -> str:
    return f"""
        =g>
            isa trial
            stage {stage}
        =retrieval>
            isa {kind}
            kind {kind}
            meaning =m
            number =n
        ==>
        =g>
            isa trial
            stage done
            meaning =m
            number =n
            source {kind}
    """


def _request(kind: str, when: str, stage: str, failed: bool, use_context: bool) -> str:
    context_test = "context =c" if use_context else ""
    failure_test = "?retrieval>\nstate error" if failed else ""
    return f"""
        =g>
            isa trial
            stage {when}
            form =f
            {context_test}
        {failure_test}
        ==>
        =g>
            isa trial
            stage {stage}
        +retrieval>
            isa {kind}
            kind {kind}
            form =f
            {context_test}
    """


def _default_rule(final_s: str, number: str) -> str:
    return f"""
        =g>
            isa trial
            stage lexicon
            final_s {final_s}
        ?retrieval>
            state error
        ==>
        =g>
            isa trial
            stage done
            number {number}
            source rule
    """


_REQUEST_ANY = """
    =g>
        isa trial
        stage start
        form =f
    ==>
    =g>
        isa trial
        stage lexicon
    +retrieval>
        form =f
"""

_USE_ANY = """
    =g>
        isa trial
        stage lexicon
    =retrieval>
        kind =k
        meaning =m
        number =n
    ==>
    =g>
        isa trial
        stage done
        meaning =m
        number =n
        source =k
"""


class AgentModel:
    def __init__(self, items: List[Dict[str, Any]], condition: str = EPISODIC,
                 parameters: Parameters = Parameters()):
        if condition not in (*CONDITIONS, COMPETING):
            raise ValueError(f"Unknown condition {condition!r}; expected one of {(*CONDITIONS, COMPETING)}")
        self.condition = condition
        self.parameters = parameters
        self.clock = 0.0

        self.spreading = condition in (SPREADING, EPISODIC_SPREADING)

        self.model = actr.ACTRModel(
            subsymbolic=True,
            baselevel_learning=True,
            # The exact base-level equation. pyactr's optimized variant uses the
            # time since the latest use where ACT-R uses the chunk's lifetime.
            optimized_learning=False,
            decay=parameters.decay,
            instantaneous_noise=parameters.noise,
            retrieval_threshold=parameters.threshold,
            latency_factor=parameters.resolved_latency_factor,
            rule_firing=parameters.rule_firing,
            # Total source activation W = 1. Only slots that hold a chunk spread,
            # and `topic` is the only such slot.
            buffer_spreading_activation={"g": 1} if self.spreading else {},
            strength_of_association=parameters.association,
        )
        actr.chunktype("topic", "label")
        actr.chunktype("trial", "stage form context topic final_s meaning number source")
        actr.chunktype(LEXICAL, "kind form meaning number topic")
        actr.chunktype("episode", "kind form context meaning number event")

        episodic = condition not in (BASELINE, SPREADING)
        self.episodic_memory = EpisodicMemory(self.model.decmem) if episodic else None
        self._add_lexicon(items)
        self._add_productions()

    def _add_lexicon(self, items: List[Dict[str, Any]]) -> None:
        for item in items:
            if item["known"]:
                chunk = self._lexical_chunk(item)
                self.model.decmem.add(chunk, [])  # no uses yet within the experiment
                self.model.decmem.add_activation(chunk, prior_activation(item, self.parameters.decay))

    def _topic(self, context: str) -> Dict[str, Any]:
        """The topic slot, or nothing when context has nothing to spread to."""
        if not self.spreading or context == NEUTRAL:
            return {}
        return {"topic": actr.makechunk(typename="topic", label=context)}

    def _lexical_chunk(self, item: Dict[str, Any]):
        return actr.makechunk(typename=LEXICAL, kind=LEXICAL, form=item["form"],
                              meaning=item["meaning"], number=item["number"],
                              **self._topic(item["context"]))

    def _add_productions(self) -> None:
        add = self.model.productionstring
        if self.condition == COMPETING:
            add(name="request_any", string=_REQUEST_ANY)
            add(name="use_any", string=_USE_ANY)
        elif not self.episodic_memory:
            add(name="request_lexical", string=_request(LEXICAL, "start", "lexicon", False, False))
        else:
            use_context = self.condition != EPISODIC_NO_CONTEXT
            add(name="request_episode", string=_request(EPISODE, "start", "episodic", False, use_context))
            add(name="use_episode", string=_respond_from(EPISODE, "episodic"))
            add(name="episode_failed", string=_request(LEXICAL, "episodic", "lexicon", True, False))
        if self.condition != COMPETING:
            add(name="use_lexical", string=_respond_from(LEXICAL, "lexicon"))
        add(name="default_plural", string=_default_rule("yes", "pl"))
        add(name="default_singular", string=_default_rule("no", "sg"))

    def respond(self, form: str, context: str, trace: bool = False) -> Dict[str, Any]:
        """Run one trial. Only the form and the context are given to the agent."""
        goal, retrieval = self.model.goal, self.model.retrieval
        goal.add(actr.makechunk(typename="trial", stage="start", form=form, context=context,
                                final_s="yes" if form.endswith("s") else "no",
                                **self._topic(context)))
        start = self.clock
        simulation = self.model.simulation(initial_time=start, trace=trace, gui=False)
        # Step event by event: `simulation.run(t)` would move the clock on to `t`.
        while str(next(iter(goal)).stage) != "done":
            if simulation.peek() == math.inf:
                raise RuntimeError(f"No response to {form!r}; goal: {next(iter(goal))}")
            simulation.step()
        final = next(iter(goal))
        self.clock = simulation.show_time()

        source = str(final.source)
        # Harvest what was retrieved, so its use strengthens it. The goal is
        # dropped: keeping it would give every condition an episodic trace.
        retrieval.clear(self.clock)
        retrieval.state = retrieval._FREE
        goal.pop()
        return {
            "meaning": None if source == "rule" else str(final.meaning),
            "number": str(final.number),
            "source": source,
            "time": self.clock - start,
        }

    def learn(self, item: Dict[str, Any]) -> None:
        """Feedback: the correct entry is studied, in every condition alike.

        This also gives every condition an entry for a new word. The episodic
        conditions store the event as well, and that is their only advantage.
        """
        self.model.decmem.add(self._lexical_chunk(item), self.clock)
        if self.episodic_memory:
            self.episodic_memory.store(item["form"], item["context"], item["meaning"],
                                       item["number"], self.clock)

    def run_trial(self, item: Dict[str, Any], trace: bool = False) -> Dict[str, Any]:
        response = self.respond(item["form"], item["context"], trace)
        response["meaning_correct"] = response["meaning"] == item["meaning"]
        response["number_correct"] = response["number"] == item["number"]
        if self.episodic_memory:
            self.episodic_memory.record_request(response["source"] == EPISODE,
                                                response["meaning_correct"])
        self.learn(item)
        return response

    def wait(self, seconds: float) -> None:
        """Let simulated time pass between trials."""
        self.clock += seconds
