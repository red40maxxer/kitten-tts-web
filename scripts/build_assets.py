"""Regenerate assets/: misaki's US lexicons and KittenML's CMUdict lexicon as sorted, gzipped TSV.

usage: python scripts/build_assets.py [--cmu path/to/cmu_misaki_us.json]

Needs misaki==0.9.4 installed (`pip install misaki==0.9.4`). Without --cmu the CMUdict lexicon is downloaded
from KittenML/kitten-tts-2-nano on Hugging Face.
Each line is "word<TAB>phonemes"; heteronyms keep misaki's {tag: phonemes} object as JSON. Lines are sorted by
UTF-8 bytes, which is what src/frontend/lexicon.ts binary-searches.
"""
import argparse
import gzip
import importlib.metadata
import importlib.resources
import json
import os
import urllib.request

CMU_URL = "https://huggingface.co/KittenML/kitten-tts-2-nano/resolve/main/g2p/cmu_misaki_us.json"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")


def write(name, entries):
    lines = []
    for k, v in entries.items():
        if "\t" in k or "\n" in k:
            raise ValueError(f"bad key {k!r}")
        val = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        lines.append(f"{k}\t{val}\n".encode("utf-8"))
    lines.sort(key=lambda b: b.split(b"\t", 1)[0])
    path = os.path.join(ROOT, name)
    with open(path, "wb") as f:
        f.write(gzip.compress(b"".join(lines), compresslevel=9, mtime=0))
    print(f"{name}: {len(lines)} entries, {os.path.getsize(path)} bytes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmu")
    args = ap.parse_args()
    version = importlib.metadata.version("misaki")
    if version != "0.9.4":
        raise SystemExit(f"misaki 0.9.4 expected, found {version}")
    from misaki import data
    os.makedirs(ROOT, exist_ok=True)
    for name in ("us_gold", "us_silver"):
        text = importlib.resources.files(data).joinpath(f"{name}.json").read_text(encoding="utf-8")
        write(f"{name}.tsv.gz", json.loads(text))
    if args.cmu:
        with open(args.cmu, encoding="utf-8") as f:
            cmu = json.load(f)
    else:
        with urllib.request.urlopen(CMU_URL) as r:
            cmu = json.loads(r.read().decode("utf-8"))
    write("cmu_us.tsv.gz", cmu)


if __name__ == "__main__":
    main()
