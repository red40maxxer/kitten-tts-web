"""Write a .npz holding only some voices, to pass as `voicePack` (one voice is 0.5 MB; the full packs are 2-5 MB).

usage: python scripts/voice_pack.py pico out.npz otis [frank ...]
"""
import io
import sys
import urllib.request
import zipfile

import numpy as np

model, out, *keys = sys.argv[1:]
url = f"https://huggingface.co/KittenML/kitten-tts-2-{model}/resolve/main/voices_en.npz"
packs = np.load(io.BytesIO(urllib.request.urlopen(url).read()))
missing = [k for k in keys if k not in packs]
if missing or not keys:
    sys.exit(f"voices {missing or '(none given)'} not in {model}; it has: {', '.join(packs.files)}")
# np.savez writes zip64 headers, which parseNpz does not read: write a plain stored zip of float32 .npy files
with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
    for k in keys:
        buf = io.BytesIO()
        np.save(buf, packs[k].astype("<f4"))
        z.writestr(k + ".npy", buf.getvalue())
