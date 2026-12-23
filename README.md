# kitten-tts-web

Unofficial browser port of [KittenML](https://github.com/KittenML/KittenTTS)'s **Kitten TTS 2 pico** (7M params) and
**nano** (17M) English models. Not affiliated with KittenML.

- Plain ES modules, no build step to use it. Zero runtime dependencies: ships a built-in ~149 KB Rust WebAssembly
  (`simd128`) ONNX runtime (`dist/kitten_wasm.wasm`), single-threaded (no COOP/COEP, no SharedArrayBuffer).
  `onnxruntime-web` remains supported as an optional fallback via `ortUrl` or `KittenEngine`.
- Inference runs in a Web Worker. Models, voices and the BART G2P load from Hugging Face and are kept in the
  Cache API.
- The English front end is a full port of the official one: tts_norm, misaki, CMUdict, BART, and spaCy's
  tokenizer and tagger. It gives the same phonemes as the Python package on 748/748 test sentences, and matching
  audio for the same phonemes (bit for bit with `onnxruntime-web` 1.31.1).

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
- `wasmUrl`: URL of `kitten_wasm.wasm`; defaults to `dist/kitten_wasm.wasm` next to the module.
- `ortUrl`: optional `onnxruntime-web` fallback URL. When set, loads `onnxruntime-web` instead of the built-in
  WASM runtime.
- `hub`: defaults to `https://huggingface.co`.
- `assets`: defaults to this package's `assets/`.
- `voicePack`: URL of a `.npz` with only the voices you use, made with
  `python scripts/voice_pack.py pico otis.npz otis` (0.5 MB per voice instead of all of them).
- `cacheName`: `null` turns off caching.

Options for `stream`/`generate`:
- `voice`, `speed`, `signal` (an `AbortSignal`).
- `split`: `'sentence'` (the default) synthesizes every sentence on its own, for earlier first audio and lower
  memory. `'model'` uses the Python package's chunking (whole text up to 350 phonemes) and gives identical output.

`KittenEngine` from `dist/engine.js` is the same engine without a worker. Pass it `await createWasmOrt()` from
`dist/wasm-ort.js`, `onnxruntime-node`, or `onnxruntime-web`.

## Sizes

- Built-in Rust WASM runtime: **149 KB** (`dist/kitten_wasm.wasm`, replacing the 14.8 MB `onnxruntime-web` WASM).
- Fetched from Hugging Face:
  - model: pico 4.0 MB (int4) / 8.0 MB (int8); nano 8.8 MB / 17.4 MB
  - voices: 2.1 MB (pico) / 5.2 MB (nano), or 0.5 MB per voice with `voicePack`
  - BART G2P: 3.0 MB, loaded lazily only for OOV words
- Committed in `assets/`: 3.8 MB (`npm run assets` rebuilds them; needs Python with
  misaki 0.9.4 and spaCy en_core_web_sm 3.8.0).

First-use total for `pico:int4` is ~8.5 MB with one voice (`voicePack`) or ~10.1 MB with all voices (down from
~25 MB with `onnxruntime-web`).

## Limitations

- English only.
- The models add random noise to their voice source, so two runs never give identical audio. That is upstream
  behaviour too.
- Built-in WASM linear memory stays around ~12 MB after load and ~43 MB during sentence synthesis for `pico:int4`
  (~21 MB loaded / ~52 MB sentences for `nano:int4`).
- Total Chrome renderer commit (including blank tab ~18 MB, V8 heap, and the JS English front end) peaks around
  ~157–162 MB for sentence synthesis (~246–258 MB for a 16 s single chunk) with `pico:int4`, and ~208–229 MB for
  sentences (~342–349 MB single chunk) with `nano:int4` — roughly half of `onnxruntime-web`'s 280–450 MB, and
  ~15× faster load (~0.5–0.8 s vs ~7.6 s at 4× CPU throttle). iOS browsers are not tested.

## Speed

These are desktop Chrome timings with the CPU throttled 4×, as a rough stand-in for a phone. The engine ran on
the main thread, because Chrome cannot throttle workers.

| model | load | first audio, "Hello." | first audio, 12 words | first sentence of a 4-sentence paragraph | real-time factor |
|---|---|---|---|---|---|
| pico:int4 | 0.5 s | 0.57 s | 1.7 s | 2.2 s | 0.51–0.53 |
| pico:int8 | 0.6 s | 0.50 s | 1.6 s | 2.3 s | 0.50–0.52 |
| nano:int4 | 0.6 s | 1.5 s | 4.7 s | 6.2 s | 1.12–1.23 |
| nano:int8 | 0.8 s | 1.3 s | 4.1 s | 5.6 s | 1.02–1.16 |

Unthrottled in a Web Worker on desktop Chrome: `pico` loads in ~0.2 s, speaks "Hello." in ~115 ms, at ~0.12 RTF;
`nano` loads in ~0.2 s, speaks "Hello." in ~340 ms, at ~0.25 RTF.

## Tests

```sh
npm test               # typecheck, build, unit tests, phonemes vs Python (748 sentences), BART vs transformers (1500 words)
npm run build:wasm     # compile wasm/ to dist/kitten_wasm.wasm (simd128)
npm run test:wasm      # audio vs Python via built-in WASM runtime (requires scripts/golden_audio.py output)
npm run test:audio     # audio vs Python via onnxruntime-node (requires scripts/golden_audio.py output)
npm run test:browser   # headless Chrome: time to first audio, real-time factor, peak memory (pass --ort for onnxruntime-web)
```

The golden files come from `scripts/golden_*.py`, which run the official `kittenml` package. `npm run test:audio`
needs `scripts/golden_audio.py` output in `test/.cache/audio`, made with the same onnxruntime version as
onnxruntime-node (1.31.1). Different onnxruntime versions give slightly different int8/int4 results.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and asset regeneration instructions.

## License

Apache-2.0. The exception is `src/frontend/num2words.ts`, a port of num2words, which stays LGPL-2.1. See NOTICE
for credits: KittenML, misaki, CMUdict, spaCy, num2words.
