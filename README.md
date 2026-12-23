# kitten-tts-web

Unofficial browser port of [KittenML](https://github.com/KittenML/KittenTTS)'s **Kitten TTS 2 pico** (7M params) and
**nano** (17M) English models. Not affiliated with KittenML.

- Plain ES modules, no build step to use it. One runtime dependency: `onnxruntime-web`, single-threaded WASM
  (no COOP/COEP, no SharedArrayBuffer).
- Inference runs in a Web Worker. Models, voices and the BART G2P load from Hugging Face and are kept in the
  Cache API.
- The English front end is a full port of the official one: tts_norm, misaki, CMUdict, BART, and spaCy's
  tokenizer and tagger. It gives the same phonemes as the Python package on 748/748 test sentences, and the same
  audio, bit for bit, for the same phonemes.

## Use

```js
import { KittenTTS } from './dist/index.js';

const tts = await KittenTTS.load({ model: 'pico', weights: 'int4', onProgress: (p) => console.log(p) });
tts.voices;                                   // [{ key, name, description }, ...]

const { audio, sampleRate } = await tts.generate('My pain is a seven out of ten.', { voice: 'Eleanor', speed: 1 });

for await (const { audio, sampleRate, phonemes } of tts.stream(longText, { voice: 'Otis', signal })) {
  // play each sentence as soon as it is ready
}

await tts.phonemize('Dr. Smith said 2:30 p.m.');  // ['dˈɑktəɹ smˈɪθ sˈɛd tˈu θˈɜɹTi pˌiˈɛm.']
tts.dispose();
```

`index.html` is a small demo (`npm run serve`, then open http://127.0.0.1:8080/).

Options for `load`:
- `model`: `'pico'` or `'nano'`.
- `weights`: `'int8'` or `'int4'`.
- `ortUrl`: defaults to onnxruntime-web 1.31.1 on jsDelivr.
- `hub`: defaults to `https://huggingface.co`.
- `assets`: defaults to this package's `assets/`.
- `voicePack`: URL of a `.npz` with only the voices you use, made with
  `python scripts/voice_pack.py pico otis.npz otis` (0.5 MB per voice instead of all of them).
- `cacheName`: `null` turns off caching.

Options for `stream`/`generate`:
- `voice`, `speed`, `signal` (an `AbortSignal`).
- `split`: `'sentence'` (the default) synthesizes every sentence on its own, for earlier first audio and lower
  memory. `'model'` uses the Python package's chunking (whole text up to 350 phonemes) and gives identical output.

`KittenEngine` from `dist/engine.js` is the same engine without a worker. Pass it `onnxruntime-node` or
`onnxruntime-web` yourself.

## Sizes

- Fetched from Hugging Face:
  - model: pico 4.0 MB (int4) / 8.0 MB (int8); nano 8.8 MB / 17.4 MB
  - voices: 2.1 MB (pico) / 5.2 MB (nano), or 0.5 MB per voice with `voicePack`
  - BART G2P: 3.0 MB, loaded only for words missing from every lexicon
- onnxruntime-web WASM: 14.8 MB
- Committed in `assets/`: 3.8 MB in total (`npm run assets` rebuilds them; needs Python with
  misaki 0.9.4 and spaCy en_core_web_sm 3.8.0).

## Limitations

- English only.
- The models add random noise to their voice source, so two runs never give identical audio. That is upstream
  behaviour too.
- Peak memory is far above the 40–50 MB native figure. In desktop Chrome, the renderer process peaks at about
  280–350 MB with pico and 350–450 MB with nano. Most of that is onnxruntime-web: compiling its WASM, creating
  the session, and the WASM heap, which grows with the longest chunk and never shrinks. iOS browsers are not
  tested.
- The sizes above add up to about 25 MB of downloads on first use with pico int4.

## Speed

These are desktop Chrome timings with the CPU throttled 4×, as a rough stand-in for a phone. The engine ran on
the main thread, because Chrome cannot throttle workers.

| model | first audio, "Hello." | first audio, 12 words | first sentence of a 4-sentence paragraph | real-time factor |
|---|---|---|---|---|
| pico | 0.6 s | 1.7 s | 2.4 s | 0.5–0.7 |
| nano | 1.3 s | 3.9 s | 5.3 s | 1.0–1.2 |

int4 and int8 run at the same speed. int4 is half the download.

## Tests

```sh
npm test               # typecheck, build, unit tests, phonemes vs Python (748 sentences), BART vs transformers (1500 words)
npm run test:audio     # audio vs Python via onnxruntime-node (requires scripts/golden_audio.py output)
npm run test:browser   # headless Chrome: time to first audio, real-time factor, peak memory
```

The golden files come from `scripts/golden_*.py`, which run the official `kittenml` package. `npm run test:audio`
needs `scripts/golden_audio.py` output in `test/.cache/audio`, made with the same onnxruntime version as
onnxruntime-node (1.31.1). Different onnxruntime versions give slightly different int8/int4 results.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and asset regeneration instructions.

## License

Apache-2.0. The exception is `src/frontend/num2words.ts`, a port of num2words, which stays LGPL-2.1. See NOTICE
for credits: KittenML, misaki, CMUdict, spaCy, num2words.
