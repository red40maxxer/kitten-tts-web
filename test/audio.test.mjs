// JS engine (onnxruntime-node) vs the official package on the same phonemes, with the models' random
// noise source zeroed on both sides (scripts/golden_audio.py writes the reference files).
// usage: node test/audio.test.mjs    (reference files are expected in test/.cache/audio)
import fs from 'node:fs';
import * as ort from 'onnxruntime-node';
import { KittenEngine } from '../dist/engine.js';
import { localFetch } from './local.mjs';

const dir = new URL('./.cache/audio/', import.meta.url);
if (!fs.existsSync(new URL('pico-int8.json', dir))) {
  console.error('Missing golden audio in test/.cache/audio/. Generate it first with scripts/golden_audio.py (see README.md).');
  process.exit(1);
}
const NOISELESS = 'https://noiseless.test/KittenML/kitten-tts-2-';
const fetchNoiseless = async (url) => {
  if (!url.startsWith(NOISELESS)) return localFetch(url);
  const [family, , , ...file] = url.slice(NOISELESS.length).split('/');
  return new Response(fs.readFileSync(new URL(`${family}/${file.join('/')}`, dir)));
};
let worst = 0;
for (const model of ['pico', 'nano']) {
  for (const weights of ['int8', 'int4']) {
    const ref = JSON.parse(fs.readFileSync(new URL(`${model}-${weights}.json`, dir), 'utf8'));
    const tts = await KittenEngine.load(ort, {
      model, weights, fetch: fetchNoiseless, cacheName: null, hub: 'https://noiseless.test',
      sessionOptions: { intraOpNumThreads: 1, interOpNumThreads: 1 },
    });
    for (const c of ref.cases) {
      const buf = fs.readFileSync(new URL(c.file, dir));
      const want = new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
      if (JSON.stringify(tts.tokens(c.phonemes)) !== JSON.stringify(c.tokens)) throw new Error(`tokens differ: ${c.phonemes}`);
      const got = await tts.synthesizeChunk(c.phonemes, c.voice, c.speed, c.keep_start);
      let maxDiff = 0, err = 0, sig = 0;
      if (got.length === want.length) {
        for (let i = 0; i < got.length; i++) {
          const d = Math.abs(got[i] - want[i]);
          maxDiff = Math.max(maxDiff, d);
          err += d * d;
          sig += want[i] * want[i];
        }
      }
      const snr = got.length === want.length ? (err ? 10 * Math.log10(sig / err) : Infinity) : -Infinity;
      worst = Math.max(worst, got.length === want.length ? maxDiff : Infinity);
      console.log(`${model} ${weights} ${c.voice} x${c.speed}: ${got.length}/${want.length} samples, max |diff| ${maxDiff.toExponential(2)}, SNR ${snr.toFixed(1)} dB`);
    }
    await tts.release();
  }
}
console.log(`worst max |diff|: ${worst.toExponential(2)}`);
process.exit(worst < 1e-3 ? 0 : 1);
