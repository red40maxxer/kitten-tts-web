"""Reference phonemes from the official kittenml front end.

usage: python scripts/golden_phonemes.py <model_dir> <sentences.txt> <out.jsonl>

<model_dir> is a local copy of a KittenML/kitten-tts-2-* repository (config.json, vocab.json, g2p/).
Each output line: {"text", "norm", "chunks", "tokens": [[text, tag, whitespace], ...]} where tokens is
spaCy's tokenisation of the normalised text (what misaki tags), kept for debugging the JS tokenizer.
"""
import json
import sys

from kittenml.kittentts2_tiny.frontend import Frontend
from kittenml.kittentts2_tiny.frontend.tts_norm import normalize


def main(model_dir, src, dst):
    with open(f"{model_dir}/vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    fe = Frontend("v1", vocab, f"{model_dir}/g2p")
    g2p = fe.g2p("en")
    nlp = g2p.g2p.nlp
    with open(src, encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip() and not ln.startswith("#")]
    with open(dst, "w", encoding="utf-8") as out:
        for text in lines:
            chunks, rep = fe(text, "en")
            norm = normalize(text)
            toks = [[t.text, t.tag_, t.whitespace_] for t in nlp(norm.lstrip())]
            out.write(json.dumps({"text": text, "norm": norm, "chunks": chunks, "tokens": toks,
                                  "fallback": [list(x) for x in rep.fallback]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
