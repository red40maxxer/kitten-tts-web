"""BART G2P reference outputs: python scripts/golden_bart.py <model_dir> <out.jsonl> [n]"""
import json
import random
import sys

from kittenml.kittentts2_tiny.frontend.english import Fallback

model_dir, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
fb = Fallback(f"{model_dir}/g2p/g2p_bart_en_us", f"{model_dir}/g2p/cmu_misaki_us.json")
rng = random.Random(0)
words = [w for w in fb.cmu if w.isalpha() and w.isascii()]
words = rng.sample(words, n * 2 // 3)
words = [w.capitalize() if rng.random() < 0.3 else w for w in words]
letters = "abcdefghijklmnopqrstuvwxyz"
words += ["".join(rng.choice(letters) for _ in range(rng.randint(3, 14))) for _ in range(n - len(words))]
with open(dst, "w", encoding="utf-8") as out:
    for w in words:
        out.write(json.dumps({"word": w, "phonemes": fb._bart(w)}, ensure_ascii=False) + "\n")
