// Built-in Rust WASM runtime vs onnxruntime-node (unoptimized, single-threaded) on the same noiseless models
// and phonemes (scripts/golden_audio.py writes the reference model/case files).
// usage: node test/wasm-audio.test.mjs    (reference files in test/.cache/audio, wasm at dist/kitten_wasm.wasm)
import fs from 'node:fs';
import * as ortNode from 'onnxruntime-node';
import { KittenEngine } from '../dist/engine.js';
import { createWasmOrt } from '../dist/wasm-ort.js';
import { localFetch } from './local.mjs';

const dir = new URL('./.cache/audio/', import.meta.url);
if (!fs.existsSync(new URL('pico-int8.json', dir))) {
  console.error('Missing golden audio in test/.cache/audio/. Generate it first with scripts/golden_audio.py (see README.md).');
  process.exit(1);
}
const wasmUrl = new URL('../dist/kitten_wasm.wasm', import.meta.url);
if (!fs.existsSync(wasmUrl)) {
  console.error(`Missing WASM binary at ${wasmUrl.pathname}. Run npm run build:wasm first.`);
  process.exit(1);
}
const ortWasm = await createWasmOrt(wasmUrl);

const NOISELESS = 'https://noiseless.test/KittenML/kitten-tts-2-';
const fetchNoiseless = async (url) => {
  if (!url.startsWith(NOISELESS)) return localFetch(url);
  const [family, , , ...file] = url.slice(NOISELESS.length).split('/');
  return new Response(fs.readFileSync(new URL(`${family}/${file.join('/')}`, dir)));
};

let cases = 0;
let allExact = true;
let allFinite = true;
let minSnr = Infinity;
for (const model of ['pico', 'nano']) {
  for (const weights of ['int8', 'int4']) {
    const manifest = JSON.parse(fs.readFileSync(new URL(`${model}-${weights}.json`, dir), 'utf8'));
    const tLoad = performance.now();
    const ttsWasm = await KittenEngine.load(ortWasm, {
      model, weights, fetch: fetchNoiseless, cacheName: null, hub: 'https://noiseless.test',
    });
    const loadMs = performance.now() - tLoad;
    const ttsRef = await KittenEngine.load(ortNode, {
      model, weights, fetch: fetchNoiseless, cacheName: null, hub: 'https://noiseless.test',
      sessionOptions: { graphOptimizationLevel: 'disabled', intraOpNumThreads: 1, interOpNumThreads: 1 },
    });
    console.log(`${model} ${weights}: wasm loaded in ${loadMs.toFixed(0)} ms`);
    for (const c of manifest.cases) {
      if (JSON.stringify(ttsWasm.tokens(c.phonemes)) !== JSON.stringify(c.tokens)) throw new Error(`tokens differ: ${c.phonemes}`);
      const ref = await ttsRef.synthesizeChunk(c.phonemes, c.voice, c.speed, c.keep_start);
      const t0 = performance.now();
      const got = await ttsWasm.synthesizeChunk(c.phonemes, c.voice, c.speed, c.keep_start);
      const ms = performance.now() - t0;
      const exact = got.length === ref.length;
      if (!exact) allExact = false;
      let maxDiff = 0, err = 0, sig = 0, finite = true;
      for (let i = 0; i < got.length; i++) {
        if (!Number.isFinite(got[i])) finite = false;
      }
      if (!finite) allFinite = false;
      if (exact && finite) {
        for (let i = 0; i < got.length; i++) {
          const d = Math.abs(got[i] - ref[i]);
          maxDiff = Math.max(maxDiff, d);
          err += d * d;
          sig += ref[i] * ref[i];
        }
      }
      const snr = exact && finite ? (err ? 10 * Math.log10(sig / err) : Infinity) : -Infinity;
      minSnr = Math.min(minSnr, snr);
      cases++;
      console.log(`${model} ${weights} ${c.voice} x${c.speed}: ${got.length}/${ref.length} samples, max |diff| ${finite ? maxDiff.toExponential(2) : 'NaN'}, SNR ${snr.toFixed(1)} dB, ${ms.toFixed(0)} ms`);
    }
    await ttsWasm.release();
    await ttsRef.release();
  }
}
console.log(`${cases} cases, exact lengths: ${allExact}, finite: ${allFinite}, min SNR: ${minSnr.toFixed(1)} dB`);
process.exit(cases === 20 && allExact && allFinite && minSnr >= 15 ? 0 : 1);
