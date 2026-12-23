"""Export what misaki uses from spaCy's en_core_web_sm 3.8.0 (tokenizer rules + tok2vec + tagger) for the
JS port: assets/spacy_en_sm.json.gz (tokenizer, norms, model config) and assets/spacy_en_sm.safetensors
(weights: int8 matrices with per-row scales, float16 vectors).

usage: python scripts/export_spacy.py [corpus.txt]   (with a corpus: also checks a numpy re-implementation
of the features and forward pass against spaCy's own tags)
"""
import gzip
import json
import os
import re
import sys

import numpy as np
import spacy
from spacy.attrs import NORM, ORTH
from spacy.symbols import IDS
from spacy.lang.norm_exceptions import BASE_NORMS
from spacy.tokenizer import Tokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
SYNTAX = set("^$\\.*+?()[]{}|/")


def py2js(p):
    """Python `re` pattern -> JS RegExp source for the 'u' flag."""
    p = p.replace("(?u)", "")
    out, i, in_class = [], 0, False
    while i < len(p):
        c = p[i]
        if c == "\\":
            n = p[i + 1]
            if n == "U":
                out.append("\\u{%X}" % int(p[i + 2:i + 10], 16))
                i += 10
                continue
            if n == "u":
                out.append(p[i:i + 6])
                i += 6
                continue
            if n == "x":
                out.append(p[i:i + 4])
                i += 4
                continue
            if n == "w":
                out.append("\\p{L}\\p{N}_" if in_class else "[\\p{L}\\p{N}_]")
            elif n == "W":
                if in_class:
                    raise ValueError("\\W in a class")
                out.append("[^\\p{L}\\p{N}_]")
            elif n in "dDsSbBntrfv0123456789":
                out.append("\\" + n)
            elif n in SYNTAX or (in_class and n == "-"):
                out.append("\\" + n)
            else:
                out.append(n)
            i += 2
            continue
        if in_class:
            if c == "]":
                in_class = False
            out.append(c)
        elif c == "[":
            in_class = True
            out.append(c)
            if p[i + 1:i + 2] == "^":
                out.append("^")
                i += 1
            if p[i + 1:i + 2] == "]":
                out.append("\\]")
                i += 1
        elif c == "{" and not re.match(r"\{\d+(,\d*)?\}", p[i:]):
            out.append("\\{")
        elif c == "}" and not re.search(r"\{\d+(,\d*)?$", "".join(out)):
            out.append("\\}")
        else:
            out.append(c)
        i += 1
    return "".join(out)


def params(nlp):
    t2v = nlp.get_pipe("tok2vec").model
    embeds = [n for n in t2v.walk() if n.name == "hashembed"]
    maxouts = [n for n in t2v.walk() if n.name == "maxout"]
    norms = [n for n in t2v.walk() if n.name == "layernorm"]
    soft = next(n for n in nlp.get_pipe("tagger").model.walk() if n.name == "softmax")
    tensors = {}
    for i, e in enumerate(embeds):
        tensors[f"embed.{i}"] = e.get_param("E")
    for i, (m, ln) in enumerate(zip(maxouts, norms)):
        tensors[f"maxout.{i}.W"] = m.get_param("W")
        tensors[f"maxout.{i}.b"] = m.get_param("b")
        tensors[f"ln.{i}.G"] = ln.get_param("G")
        tensors[f"ln.{i}.b"] = ln.get_param("b")
    tensors["softmax.W"] = soft.get_param("W")
    tensors["softmax.b"] = soft.get_param("b")
    seeds = [e.attrs["seed"] for e in embeds]
    columns = [e.attrs["column"] for e in embeds]
    return tensors, seeds, columns


def write_safetensors(path, tensors):
    # Matrices are stored as int8 with one float16 scale per row (last axis), `<name>.scale`: half the
    # download of float16. Small vectors stay float16.
    out = {}
    for k, v in tensors.items():
        v = np.asarray(v, dtype=np.float32)
        if v.size < 4096:
            out[k] = v.astype(np.float16)
            continue
        rows = v.reshape(-1, v.shape[-1])
        s = (np.abs(rows).max(1) / 127).astype(np.float16)
        s[s == 0] = 1
        out[k] = np.round(rows / s.astype(np.float32)[:, None]).clip(-127, 127).astype(np.int8).reshape(v.shape)
        out[k + ".scale"] = s
    header, blobs, off = {}, [], 0
    for k, v in out.items():
        b = np.ascontiguousarray(v).tobytes()
        header[k] = {"dtype": {"float16": "F16", "int8": "I8"}[v.dtype.name], "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(len(h).to_bytes(8, "little") + h + b"".join(blobs))


def check(nlp, tensors, seeds, corpus):
    """numpy forward pass with float16-rounded weights vs spaCy's tags."""
    from thinc.api import NumpyOps
    ops = NumpyOps()
    W = {k: v.astype(np.float16).astype(np.float32) for k, v in tensors.items()}
    labels = nlp.get_pipe("tagger").labels
    from spacy.attrs import IDS
    same = total = 0
    for text in corpus:
        doc = nlp(text)
        if not len(doc):
            continue
        ids = doc.to_array([IDS[a] for a in ["NORM", "PREFIX", "SUFFIX", "SHAPE", "SPACY", "IS_SPACE"]]).astype("uint64")
        cols = []
        for i in range(6):
            E = W[f"embed.{i}"]
            keys = ops.hash(np.ascontiguousarray(ids[:, i]), seeds[i]) % E.shape[0]
            cols.append(E[keys].sum(axis=1))
        x = np.concatenate(cols, axis=1)

        def maxout_ln(x, i):
            w = W[f"maxout.{i}.W"]
            y = x @ w.reshape(-1, w.shape[2]).T + W[f"maxout.{i}.b"].reshape(-1)
            y = y.reshape(len(x), w.shape[0], w.shape[1]).max(axis=2)
            mu, var = y.mean(1, keepdims=True), y.var(1, keepdims=True) + 1e-8
            return (y - mu) / np.sqrt(var) * W[f"ln.{i}.G"] + W[f"ln.{i}.b"]
        x = maxout_ln(x, 0)
        x = np.concatenate([np.zeros((4, x.shape[1]), np.float32), x, np.zeros((4, x.shape[1]), np.float32)])
        for i in range(1, 5):
            z = np.zeros((len(x) + 2, x.shape[1]), np.float32)
            z[1:-1] = x
            x = x + maxout_ln(np.concatenate([z[:-2], z[1:-1], z[2:]], axis=1), i)
        pred = (x[4:-4] @ W["softmax.W"].T + W["softmax.b"]).argmax(1)
        for tok, p in zip(doc, pred):
            total += 1
            same += tok.tag_ == labels[p]
    print(f"numpy forward, float16 weights: {same}/{total} tags == spaCy")


def main():
    nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
    if nlp.meta["version"] != "3.8.0":
        raise SystemExit("en_core_web_sm 3.8.0 expected")
    tok = nlp.tokenizer
    bare = Tokenizer(nlp.vocab, rules={}, prefix_search=tok.prefix_search, suffix_search=tok.suffix_search,
                     infix_finditer=tok.infix_finditer, url_match=tok.url_match)
    rules, matcher = {}, {}
    for string, subs in tok.rules.items():
        rules[string] = [[s[ORTH], s.get(NORM)] for s in subs]
        if tok.find_prefix(string) or tok.find_infix(string) or tok.find_suffix(string) or " " in string:
            matcher[string] = [t.text for t in bare(string)]
    tensors, seeds, columns = params(nlp)
    cfg = {
        "spacy_model": "en_core_web_sm-3.8.0",
        "prefix": py2js(tok.prefix_search.__self__.pattern),
        "suffix": py2js(tok.suffix_search.__self__.pattern),
        "infix": py2js(tok.infix_finditer.__self__.pattern),
        "url": py2js(tok.url_match.__self__.pattern),
        "rules": rules,
        "matcher": matcher,
        "lexeme_norm": {format(k, "016x"): v for k, v in nlp.vocab.lookups.get_table("lexeme_norm").items()},
        "base_norms": BASE_NORMS,
        "symbols": dict(IDS),
        "labels": list(nlp.get_pipe("tagger").labels),
        "seeds": seeds,
        "columns": columns,
    }
    getter = nlp.vocab.lex_attr_getters[NORM]
    for s in list(BASE_NORMS) + ["Hello", "colour", "DON'T", "n't", "realise", "Grey", "cause"]:
        h = format(nlp.vocab.strings.add(s) if s else 0, "016x")
        expect = cfg["lexeme_norm"].get(h, BASE_NORMS.get(s, s.lower()))
        assert getter(s) == expect, (s, getter(s), expect)
    os.makedirs(ROOT, exist_ok=True)
    with open(os.path.join(ROOT, "spacy_en_sm.json.gz"), "wb") as f:
        f.write(gzip.compress(json.dumps(cfg, ensure_ascii=False, separators=(",", ":")).encode(), 9, mtime=0))
    write_safetensors(os.path.join(ROOT, "spacy_en_sm.safetensors"), tensors)
    for n in ("spacy_en_sm.json.gz", "spacy_en_sm.safetensors"):
        print(n, os.path.getsize(os.path.join(ROOT, n)))
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            check(nlp, tensors, seeds, [ln.strip() for ln in f if ln.strip()])


if __name__ == "__main__":
    main()
