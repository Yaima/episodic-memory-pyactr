"""Build human/priming.json: published human results and the words tested.

The percentages are copied from the articles named in each `source`. Word
frequencies are Zipf values from wordfreq. Homophones that were heard, such as
blue/blew, get the summed frequency of both spellings.

Usage: python scripts/build_human_data.py   (needs wordfreq)
"""
import json
import math
from pathlib import Path

from wordfreq import word_frequency

# Rodd et al. (2016), Appendix B: ambiguous words of Experiment 2.
WORDS = """appendix ball band bar bark bat bed blue/blew bonnet bow bowl box break bulb button cabinet
calf cap card case change chest china coach cold craft cricket cross cup deck draw/drawer fan fence figure
flower/flour gear glasses gum hair/hare hand interest iron issue jam joint key lace landing letter match
mark mould mouse nail night/knight note organ palm panel park pear/pair pen pipe plug punch pupil racket
record ring sea/see sign sink skip spade speaker spring staff step stitch straw strike sun/son temple
toast trailer trunk watch wave""".split()

MINUTE, HOUR = 60, 3600
RODD = "Rodd et al. (2016), Experiment 2, Results, Discussion and Fig. 4. https://doi.org/10.1016/j.jml.2015.10.006"
GASKELL = "Gaskell et al. (2019), Tables 1 and 3. https://doi.org/10.1016/j.cognition.2018.09.007"


def point(group, delay, unprimed, primed, sleep):
    return {"group": group, "delay_seconds": delay, "unprimed": unprimed, "primed": primed, "sleep": sleep}


STUDIES = {
    "rodd2016": {
        "source": RODD,
        "participants": 40,
        "points": [
            point("within participants", 1 * MINUTE, 0.20, 0.35, False),
            point("within participants", 20 * MINUTE, 0.20, 0.282, False),
            point("within participants", 40 * MINUTE, 0.20, 0.278, False),
        ],
    },
    "gaskell2019": {
        "source": GASKELL,
        # Session 1 came after a 7-minute exposure task and an 8-minute film.
        # Its delay is not reported exactly; 15 minutes is our estimate.
        "points": [
            point("2 h wake, session 1", 15 * MINUTE, 0.28, 0.32, False),
            point("2 h sleep, session 1", 15 * MINUTE, 0.26, 0.28, False),
            point("12 h wake, session 1", 15 * MINUTE, 0.26, 0.34, False),
            point("12 h sleep, session 1", 15 * MINUTE, 0.26, 0.31, False),
            point("24 h morning, session 1", 15 * MINUTE, 0.23, 0.33, False),
            point("24 h evening, session 1", 15 * MINUTE, 0.22, 0.31, False),
            point("2 h wake, session 2", 2 * HOUR, 0.28, 0.29, False),
            point("2 h sleep, session 2", 2 * HOUR, 0.26, 0.30, True),
            point("12 h wake, session 2", 12 * HOUR, 0.26, 0.28, False),
            point("12 h sleep, session 2", 12 * HOUR, 0.26, 0.34, True),
            point("24 h morning, session 2", 24 * HOUR, 0.23, 0.26, True),
            point("24 h evening, session 2", 24 * HOUR, 0.22, 0.32, True),
        ],
    },
}


def main():
    assert len(WORDS) == 88
    words = [{"form": w.replace("/", "_"),
              "zipf": round(math.log10(sum(word_frequency(x, "en") for x in w.split("/")) * 1e9), 2)}
             for w in WORDS]
    path = Path(__file__).resolve().parent.parent / "human" / "priming.json"
    path.write_text(json.dumps({"words": words, "studies": STUDIES}, indent=1) + "\n")


if __name__ == "__main__":
    main()
