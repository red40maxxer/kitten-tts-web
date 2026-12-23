// JS front end vs the official kittenml front end (golden files from scripts/golden_phonemes.py).
// usage: node test/phonemes.test.mjs [golden.jsonl ...]   (default: test/golden/*.jsonl)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadEnglishFrontend } from '../dist/frontend/load.js';
import { localFetch, readJson } from './local.mjs';

const root = path.dirname(fileURLToPath(import.meta.url));
const files = process.argv.slice(2).length ? process.argv.slice(2)
  : fs.readdirSync(path.join(root, 'golden')).filter((f) => f.startsWith('phonemes-')).map((f) => path.join(root, 'golden', f));

const vocab = await readJson('kitten-tts-2-pico', 'vocab.json');
const get = async (url) => new Uint8Array(await (await localFetch(url)).arrayBuffer());
const fe = await loadEnglishFrontend(get, {
  assets: new URL('../assets/', import.meta.url).href,
  bart: 'https://huggingface.co/KittenML/kitten-tts-2-pico/resolve/main/g2p/g2p_bart_en_us/',
}, vocab);

let failed = false;
for (const file of files) {
  const rows = fs.readFileSync(file, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
  let same = 0;
  const diffs = [];
  const t0 = performance.now();
  for (const r of rows) {
    const chunks = await fe.phonemize(r.text, 'model');
    if (JSON.stringify(chunks) === JSON.stringify(r.chunks)) same++;
    else diffs.push(`  ${JSON.stringify(r.text)}\n    py: ${r.chunks.join(' | ')}\n    js: ${chunks.join(' | ')}`);
  }
  const ms = (performance.now() - t0) / rows.length;
  console.log(`${path.basename(file)}: ${same}/${rows.length} exact (${(100 * same / rows.length).toFixed(1)}%), ${ms.toFixed(1)} ms/sentence`);
  if (diffs.length) console.log(diffs.join('\n'));
  if (same / rows.length < 0.95) failed = true;
}
process.exit(failed ? 1 : 0);
