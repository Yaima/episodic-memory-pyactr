"""Episodic memory as event-specific chunks in ACT-R declarative memory.

An episode records one processing event: which word form was seen, in which
context, at which moment, and what feedback said it meant. Each episode is a
separate trace (Logan, 1988) because its `event` slot is unique, and it is
bound to its context (Tulving, 2002). Nothing here computes activation: ACT-R's
own base-level equation, noise, threshold and latency govern retrieval.
"""
from typing import Any, Dict

import pyactr as actr

EPISODE = "episode"


class EpisodicMemory:
    def __init__(self, decmem):
        self.decmem = decmem
        self.n_episodes = 0
        self.n_requests = 0
        self.n_hits = 0
        self.n_correct = 0

    def store(self, form: str, context: str, meaning: str, number: str, time: float) -> None:
        """Encode one event at simulated time `time` (seconds)."""
        self.n_episodes += 1
        # pyactr ignores the chunk type when it matches a retrieval request, so
        # `kind` is what keeps episodes and lexical entries apart.
        self.decmem.add(
            actr.makechunk(
                typename="episode",
                kind=EPISODE,
                form=form,
                context=context,
                meaning=meaning,
                number=number,
                event=f"e{self.n_episodes}",
            ),
            time,
        )

    def record_request(self, hit: bool, correct: bool) -> None:
        self.n_requests += 1
        self.n_hits += hit
        self.n_correct += hit and correct

    def statistics(self) -> Dict[str, Any]:
        """Hit rate = retrievals / requests. Precision = correct / retrievals."""
        return {
            "episodes": self.n_episodes,
            "requests": self.n_requests,
            "hit_rate": self.n_hits / self.n_requests if self.n_requests else None,
            "precision": self.n_correct / self.n_hits if self.n_hits else None,
        }
