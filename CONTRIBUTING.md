# Contributing

Thanks for your interest in `kitten-tts-web`.

## Development setup

Requires Node.js >= 20.

```sh
npm install
npm test          # typecheck, build, unit tests, phoneme parity (748 sentences), BART parity (1500 words)
npm run serve     # starts demo at http://127.0.0.1:8080/
```

Because this repository ships pre-built plain ES modules in `dist/` (no bundler required for browser use), run `npm run build` and include updated `dist/` files when modifying `src/`.

## Rust WASM Runtime

The built-in ONNX runtime in `wasm/` builds to `dist/kitten_wasm.wasm` with `simd128` enabled:

```sh
rustup target add wasm32-unknown-unknown
npm run build:wasm   # compiles wasm/ to dist/kitten_wasm.wasm
npm run test:wasm    # audio parity vs golden files (requires scripts/golden_audio.py output)
```

When modifying `wasm/`, run `npm run build:wasm` and include the updated `dist/kitten_wasm.wasm`.

## Optional Parity & Browser Tests

- **Audio parity** (`npm run test:audio`): requires Python with `kittenml`, `onnx`, and `onnxruntime==1.31.1` (matching `onnxruntime-node`). Generate the noiseless reference files first:
  ```sh
  python scripts/golden_audio.py <pico_model_dir> pico int4 test/.cache/audio
  python scripts/golden_audio.py <pico_model_dir> pico int8 test/.cache/audio
  python scripts/golden_audio.py <nano_model_dir> nano int4 test/.cache/audio
  python scripts/golden_audio.py <nano_model_dir> nano int8 test/.cache/audio
  npm run test:audio
  ```
- **Browser benchmark** (`npm run test:browser`): launches headless Chrome via `puppeteer-core`. Pass `--chrome <path>` or set `CHROME_PATH` if Chrome is in a non-default location.
- **Regenerating `assets/`** (`npm run assets`): requires Python with `misaki==0.9.4`, `spacy`, and `en_core_web_sm==3.8.0`.

## Licensing

Contributions are accepted under Apache-2.0 (`LICENSE`), except modifications to `src/frontend/num2words.ts`, which remains under LGPL-2.1-or-later (`licenses/LGPL-2.1.txt`). See `NOTICE` for third-party attributions.
