// JS BART G2P vs transformers (golden file from scripts/golden_bart.py).
import fs from 'node:fs';
import { parseSafetensors } from '../dist/assets.js';
import { BartG2P } from '../dist/frontend/bart.js';
import { hfFile } from './local.mjs';

const repo = 'kitten-tts-2-pico', dir = 'g2p/g2p_bart_en_us/';
const cfg = JSON.parse(fs.readFileSync(await hfFile(repo, dir + 'config.json'), 'utf8'));
const bart = new BartG2P(cfg, parseSafetensors(fs.readFileSync(await hfFile(repo, dir + 'model.safetensors'))));
const rows = fs.readFileSync(new URL('./golden/bart.jsonl', import.meta.url), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
let same = 0;
const t0 = performance.now();
for (const { word, phonemes } of rows) {
  const js = bart.word(word).replaceAll('ɾ', 'T').replaceAll('ʔ', 't');
  if (js === phonemes) same++;
  else console.log(`  ${word}: py ${phonemes} js ${js}`);
}
console.log(`bart: ${same}/${rows.length} words identical, ${((performance.now() - t0) / rows.length).toFixed(2)} ms/word`);
process.exit(same === rows.length ? 0 : 1);
