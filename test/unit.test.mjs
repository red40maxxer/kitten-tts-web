// Unit and regression tests for front-end splitting, lazy fallback, Worker API lifecycle, num2words, and asset parsers.
import assert from 'node:assert/strict';
import { parseNpz, parseSafetensors } from '../dist/assets.js';
import { EnglishFrontend } from '../dist/frontend/english.js';
import { loadEnglishFrontend } from '../dist/frontend/load.js';
import { cardinalFloat, num2words } from '../dist/frontend/num2words.js';
import { KittenTTS } from '../dist/index.js';
import { localFetch, readJson } from './local.mjs';

// 1. num2words negative floats
assert.equal(cardinalFloat(-0.5), 'minus zero point five');
assert.equal(cardinalFloat(-12.34), 'minus twelve point three four');
assert.equal(cardinalFloat(0.5), 'zero point five');
assert.equal(num2words(-0.25), 'minus zero point two five');

// 2. parseSafetensors (F32, F16, and I8 with per-row scales)
{
  const makeSafetensors = (entries) => {
    const header = {};
    let offset = 0;
    const chunks = [];
    for (const [name, dtype, shape, bytes] of entries) {
      header[name] = { dtype, shape, data_offsets: [offset, offset + bytes.byteLength] };
      chunks.push(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
      offset += bytes.byteLength;
    }
    const h = new TextEncoder().encode(JSON.stringify(header));
    const pad = (8 - (h.length % 8)) % 8;
    const out = new Uint8Array(8 + h.length + pad + offset);
    new DataView(out.buffer).setBigUint64(0, BigInt(h.length + pad), true);
    out.set(h, 8);
    out.fill(0x20, 8 + h.length, 8 + h.length + pad);
    let o = 8 + h.length + pad;
    for (const c of chunks) { out.set(c, o); o += c.length; }
    return out;
  };
  const buf = makeSafetensors([
    ['a', 'F32', [2], new Float32Array([1.5, -2.25])],
    ['b', 'F16', [2], new Uint16Array([0x3c00, 0xc000])], // 1.0, -2.0
    ['c', 'I8', [2, 2], new Int8Array([10, -20, 50, 100])],
    ['c.scale', 'F32', [2], new Float32Array([0.1, 0.01])],
  ]);
  const parsed = parseSafetensors(buf);
  assert.deepEqual([...parsed.get('a')], [1.5, -2.25]);
  assert.deepEqual([...parsed.get('b')], [1, -2]);
  assert.equal(parsed.has('c.scale'), false);
  const c = [...parsed.get('c')].map((v) => Math.round(v * 100) / 100);
  assert.deepEqual(c, [1, -2, 0.5, 1]);
}

// 3. parseNpz rejects empty/non-zip cleanly (returns empty map)
assert.equal(parseNpz(new Uint8Array(0)).size, 0);

// 4. Sentence splitting and lazy phonemizeStream
const vocab = await readJson('kitten-tts-2-pico', 'vocab.json');
const get = async (u) => new Uint8Array(await (await localFetch(u)).arrayBuffer());
const fe = await loadEnglishFrontend(get, {
  assets: new URL('../assets/', import.meta.url).href,
  bart: 'https://huggingface.co/KittenML/kitten-tts-2-pico/resolve/main/g2p/g2p_bart_en_us/',
}, vocab);

for (const [text, expectedChunks] of [
  ['The U.S. economy grew by 2.5%.', 1],
  ['P.S. I love you.', 1],
  ['Use one tbsp. twice daily.', 1],
  ['Wait... what did you say?', 1],
  ['J.K. Rowling wrote a book.', 1],
  ['So did I. Then we left.', 2],
  ['i need water. please help.', 2],
  ['Hello! How are you?', 2],
]) {
  const chunks = await fe.phonemize(text, 'sentence');
  assert.equal(chunks.length, expectedChunks, JSON.stringify({ text, chunks }));
}

// Malformed or huge numbers (on which the Python reference raises) must not abort the whole call
for (const text of [
  'It was 1..5°F.', '1.2.°C', '..5.5°F', 'The 1' + '0'.repeat(308) + 'th time.',
  'Note: 1' + '0'.repeat(308) + ' then.', 'Cost: $' + '9'.repeat(400) + ' total.',
]) {
  const chunks = await fe.phonemize(`${text} Then we go on.`, 'sentence');
  assert.ok(chunks.join(' ').includes('ɡˌO ˌɔn'), JSON.stringify({ text: text.slice(0, 40), chunks }));
}

// Lazy streaming must not trigger loadFallback before reaching an OOV sentence
let fallbackCalls = 0;
const lazyFe = new EnglishFrontend({
  tagger: fe.tagger,
  gold: fe.lexicon.golds.raw,
  silver: fe.lexicon.silvers.raw,
  vocab,
  loadFallback: async () => {
    fallbackCalls++;
    throw new Error('fallback should not load for sentence 1');
  },
});
const iter = lazyFe.phonemizeStream('Hello world. Xyzzyblargfoobar.', 'sentence');
const first = await iter.next();
assert.equal(first.done, false);
assert.equal(fallbackCalls, 0);

// 5. KittenTTS Worker lifecycle & cancellation (mock Worker)
const origLocation = globalThis.location;
const origWorker = globalThis.Worker;
globalThis.location = { href: 'http://localhost/' };
let lastWorker = null;
let failNextStart = false;
globalThis.Worker = class MockWorker {
  constructor() {
    this.posted = [];
    this.terminated = false;
    this.failStart = failNextStart;
    failNextStart = false;
    lastWorker = this;
  }
  postMessage(msg) {
    this.posted.push(msg);
    if (msg.type === 'load') {
      queueMicrotask(() => {
        if (this.failStart) this.onerror?.({ message: 'worker failed' });
        else this.onmessage?.({ data: { type: 'loaded', voices: [{ key: 'eleanor', name: 'Eleanor', description: '' }], sampleRate: 24000 } });
      });
    }
  }
  terminate() { this.terminated = true; }
};

try {
  // 5a. load() error terminates worker
  failNextStart = true;
  await assert.rejects(KittenTTS.load(), /worker failed/);
  assert.equal(lastWorker.terminated, true);

  // 5b. Already-aborted signal skips posting generate
  const tts = await KittenTTS.load();
  const ac0 = new AbortController();
  ac0.abort();
  for await (const _ of tts.stream('Hello.', { signal: ac0.signal })) assert.fail('should not yield');
  assert.equal(lastWorker.posted.filter((m) => m.type === 'generate').length, 0);

  // 5c. Early consumer break sends cancel
  const streamP = (async () => {
    for await (const c of tts.stream('One. Two.')) {
      assert.equal(c.index, 0);
      break;
    }
  })();
  await new Promise((r) => setTimeout(r, 10));
  const id1 = lastWorker.posted.find((m) => m.type === 'generate').id;
  lastWorker.onmessage({ data: { type: 'chunk', id: id1, audio: new Float32Array(10), phonemes: 'a', index: 0 } });
  await streamP;
  assert.ok(lastWorker.posted.some((m) => m.type === 'cancel' && m.id === id1));

  // 5d. Mid-stream abort resolves immediately and sends cancel
  const ac1 = new AbortController();
  const abortP = (async () => {
    for await (const _ of tts.stream('Long.', { signal: ac1.signal })) assert.fail('should not yield');
  })();
  await new Promise((r) => setTimeout(r, 10));
  const id2 = lastWorker.posted.filter((m) => m.type === 'generate')[1].id;
  ac1.abort();
  await abortP;
  assert.ok(lastWorker.posted.some((m) => m.type === 'cancel' && m.id === id2));

  // 5e. dispose() rejects pending Promises and future calls
  const pPh = tts.phonemize('Hello');
  const pGen = tts.generate('Hello');
  tts.dispose();
  assert.equal(lastWorker.terminated, true);
  await assert.rejects(pPh, /disposed/);
  await assert.rejects(pGen, /disposed/);
  await assert.rejects(tts.phonemize('After'), /disposed/);
  await assert.rejects(tts.generate('After'), /disposed/);

  // 5f. Post-load worker crash rejects pending Promises
  const tts2 = await KittenTTS.load();
  const pCrash = tts2.phonemize('Crash test');
  lastWorker.onerror({ message: 'OOM' });
  await assert.rejects(pCrash, /OOM/);
} finally {
  globalThis.location = origLocation;
  globalThis.Worker = origWorker;
}

// 6. Built-in Rust WASM runtime wrapper (createWasmOrt)
{
  const { createWasmOrt, WasmTensor } = await import('../dist/wasm-ort.js');
  const t = new WasmTensor('float32', new Float32Array([1, 2]), [2]);
  assert.equal(t.type, 'float32');
  assert.deepEqual(t.dims, [2]);
  t.dispose();

  const ortWasm = await createWasmOrt();
  await assert.rejects(ortWasm.InferenceSession.create(new Uint8Array(0)), /empty ONNX model/);
  await assert.rejects(ortWasm.InferenceSession.create(new Uint8Array([0xff, 0xff, 0xff])));
}

console.log('unit tests: all passed');
