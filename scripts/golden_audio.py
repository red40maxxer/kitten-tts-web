"""Reference audio from the official package for fixed phoneme chunks.

python scripts/golden_audio.py <model_dir> <family> <weights> <out_dir>

The models add unseeded Gaussian noise (RandomNormalLike) to their harmonic source, so two runs never match.
This writes a copy of the model repo to <out_dir>/<family>/ with that node replaced by zeros, then
<out_dir>/<family>-<weights>.json and float32 .bin files made with it. test/audio.test.mjs loads the same copy.
"""
import json
import os
import shutil
import sys

import onnx
from kittenml.kittentts2_tiny.model import KittenTTS2Tiny


def without_noise(src, dst):
    m = onnx.load(src)
    for n in m.graph.node:
        if n.op_type == "RandomNormalLike":
            n.CopyFrom(onnx.helper.make_node("Sub", [n.input[0], n.input[0]], list(n.output), name=n.name))
    onnx.save(m, dst)


def repo_copy(model_dir, dst):
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        en = json.load(f)["languages"]["en"]
    for f in ["config.json", "vocab.json", en["voices"]]:
        shutil.copy(os.path.join(model_dir, f), os.path.join(dst, f))
    for f in en["model_files"].values():
        if not os.path.exists(os.path.join(dst, f)):
            without_noise(os.path.join(model_dir, f), os.path.join(dst, f))

CASES = [
    ("hˈɛlOʊ.", "eleanor", 1.0, True),
    ("ˌI nˈid wˈɔTəɹ.", "otis", 1.0, True),
    ("mI pˈAn ɪz ə sˈɛvən ˌWt ʌv tˈɛn.", "edith", 1.0, False),
    ("kʊd ju plˈiz kˈɔl ðə nˈɜɹs? ˌI θˈɪŋk sˈʌmθɪŋ ɪz ɹˈɔŋ wɪð mI ˈIˌV.", "otis", 1.3, True),
    ("ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmpt ˌOvəɹ ðə lˈAzi dˈɔɡz.", "eleanor", 0.8, False),
]

model_dir, family, weights, out = sys.argv[1:5]
repo_copy(model_dir, os.path.join(out, family))
m = KittenTTS2Tiny(os.path.join(out, family), weights=weights, threads=1)
cases = []
for i, (ps, voice, speed, keep) in enumerate(CASES):
    _, key = m.resolve_voice(voice, "en")
    w = m._chunk("en", key, ps, speed, keep)
    name = f"{family}-{weights}-{i}.bin"
    w.astype("<f4").tofile(os.path.join(out, name))
    cases.append({"phonemes": ps, "voice": voice, "speed": speed, "keep_start": keep, "file": name, "tokens": m._tokens(ps)})
with open(os.path.join(out, f"{family}-{weights}.json"), "w", encoding="utf-8") as f:
    json.dump({"cases": cases}, f, ensure_ascii=False, indent=1)
