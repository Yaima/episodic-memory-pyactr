"""Regenerate stimuli/stimuli.json from published lexical resources.

Only the choice of items, contexts and category labels is made here by hand.
Every number and gloss is looked up:

* word frequency: `wordfreq` (Speer, 2022), Zipf scale;
* senses, glosses and sense counts: WordNet 3.0 (Fellbaum, 1998) through NLTK.
  The counts are the SemCor tag counts distributed with WordNet.

Usage:
    pip install -r requirements-dev.txt
    python -m nltk.downloader wordnet
    python scripts/build_stimuli.py
"""
import json
from importlib.metadata import version
from pathlib import Path

from nltk.corpus import wordnet as wn
from wordfreq import zipf_frequency

OUT = Path(__file__).resolve().parent.parent / "stimuli" / "stimuli.json"

# form, meaning label, number, category, context, WordNet 3.0 sense key.
# Words with a single modelled meaning have no sense key and a neutral context.
ITEMS = [
    ("cat", "cat", "sg", "regular", "neutral", None),
    ("cats", "cat", "pl", "regular", "neutral", None),
    ("dog", "dog", "sg", "regular", "neutral", None),
    ("dogs", "dog", "pl", "regular", "neutral", None),
    ("child", "child", "sg", "irregular", "neutral", None),
    ("children", "child", "pl", "irregular", "neutral", None),
    ("criterion", "criterion", "sg", "irregular", "neutral", None),
    ("criteria", "criterion", "pl", "irregular", "neutral", None),
    ("person", "person", "sg", "suppletive", "neutral", None),
    ("people", "person", "pl", "suppletive", "neutral", None),
    # "wug" is from Berko (1958); "pidion/pidia" was made up for this project.
    ("wug", "wug", "sg", "novel", "neutral", None),
    ("wugs", "wug", "pl", "novel", "neutral", None),
    ("pidion", "pidion", "sg", "novel", "neutral", None),
    ("pidia", "pidion", "pl", "novel", "neutral", None),
    # Same spelling, different pronunciation and meaning.
    ("lead", "lead-position", "sg", "heteronym", "guidance", "lead%1:04:01::"),
    ("lead", "lead-metal", "sg", "heteronym", "material", "lead%1:27:00::"),
    ("bass", "bass-fish", "sg", "heteronym", "fishing", "bass%1:05:00::"),
    ("bass", "bass-instrument", "sg", "heteronym", "music", "bass%1:06:02::"),
    # Same spelling and pronunciation, several meanings.
    ("set", "set-mathematics", "sg", "multi-sense", "mathematics", "set%1:14:02::"),
    ("set", "set-collection", "sg", "multi-sense", "collection", "set%1:14:00::"),
    ("bank", "bank-financial", "sg", "multi-sense", "financial", "bank%1:14:00::"),
    ("bank", "bank-river", "sg", "multi-sense", "nature", "bank%1:17:01::"),
    ("bank", "bank-turn", "sg", "multi-sense", "aviation", "bank%1:04:00::"),
    ("bank", "bank-array", "sg", "multi-sense", "technology", "bank%1:14:01::"),
    ("bank", "bank-reserve", "sg", "multi-sense", "medical", "bank%1:21:00::"),
]


def build():
    items = []
    for form, meaning, number, category, context, key in ITEMS:
        item = {
            "form": form,
            "meaning": meaning,
            "number": number,
            "category": category,
            "context": context,
            "known": category != "novel",
            "zipf": zipf_frequency(form, "en", wordlist="best"),
            "sense": None,
        }
        if key:
            lemma = wn.lemma_from_key(key)
            senses = [l for l in wn.lemmas(form) if l.name().lower() == form]
            item["sense"] = {
                "wordnet_key": key,
                "gloss": lemma.synset().definition(),
                "semcor_count": lemma.count(),
                # Over all parts of speech, because `zipf` also covers them all.
                "semcor_total": sum(l.count() for l in senses),
                "n_senses": len(senses),
            }
        items.append(item)
    return {
        "sources": {
            "zipf": f"wordfreq {version('wordfreq')}, English, wordlist='best'",
            "sense": f"WordNet {wn.get_version()} with SemCor tag counts, via NLTK",
        },
        "items": items,
    }


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")
