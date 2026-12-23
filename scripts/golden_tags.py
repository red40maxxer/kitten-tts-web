"""spaCy en_core_web_sm tokens + tags, as misaki sees them: python scripts/golden_tags.py <in.txt> <out.jsonl>"""
import json
import sys

import spacy

nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
with open(sys.argv[1], encoding="utf-8") as f, open(sys.argv[2], "w", encoding="utf-8") as out:
    for line in f:
        text = line.rstrip("\n")
        if text.strip() and not text.startswith("#"):
            toks = [[t.text, t.tag_, t.whitespace_] for t in nlp(text)]
            out.write(json.dumps({"text": text, "tokens": toks}, ensure_ascii=False) + "\n")
