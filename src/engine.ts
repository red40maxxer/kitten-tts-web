// Synthesis for the Kitten TTS 2 tiny models (port of kittenml kittentts2_tiny/model.py), runtime-agnostic:
// pass onnxruntime-web (browser) or onnxruntime-node.
import type * as Ort from 'onnxruntime-common';
import { fetchBytes, parseNpz, type FetchOptions } from './assets.js';
import type { EnglishFrontend, Split } from './frontend/english.js';
import { loadEnglishFrontend } from './frontend/load.js';

export type ModelFamily = 'pico' | 'nano';
export type Weights = 'int8' | 'int4';

export interface Voice {
  key: string;
  name: string;
  description: string;
}

export interface OrtModule {
  InferenceSession: { create(model: Uint8Array, options?: Ort.InferenceSession.SessionOptions): Promise<Ort.InferenceSession> };
  Tensor: typeof Ort.Tensor;
}

export interface EngineOptions extends FetchOptions {
  model?: ModelFamily;
  weights?: Weights;
  /** Base URL of the model repositories; `<hub>/KittenML/kitten-tts-2-<model>/resolve/main/` is appended. */
  hub?: string;
  /** URL of this package's assets/ directory. */
  assets?: string;
  /** URL of a .npz with only the voices you use (see scripts/voice_pack.py); default: the repo's voices_en.npz, all voices. */
  voicePack?: string;
  sessionOptions?: Ort.InferenceSession.SessionOptions;
}

export interface SpeakOptions {
  voice?: string;
  speed?: number;
  /** 'sentence' (default): one chunk per sentence. 'model': kittenml's chunking, for identical output. */
  split?: Split;
}

export interface Chunk {
  audio: Float32Array;
  phonemes: string;
  index: number;
}

interface RepoConfig {
  sample_rate?: number;
  languages: Record<string, { model_file: string; model_files?: Record<string, string>; voices: string }>;
  voices: Record<string, Voice[]>;
}

export const SAMPLE_RATE = 24000;
const GAP_S = 0.15;
const END_TOKEN = 10;

const roundHalfEven = (x: number): number => {
  const f = Math.floor(x), d = x - f;
  return d > 0.5 || (d === 0.5 && f % 2 !== 0) ? f + 1 : f;
};

export class KittenEngine {
  readonly voices: readonly Voice[];
  readonly sampleRate: number;
  readonly frontend: EnglishFrontend;
  private readonly ort: OrtModule;
  private readonly session: Ort.InferenceSession;
  private readonly vocab: Readonly<Record<string, number>>;
  private readonly packs: ReadonlyMap<string, Float32Array>;
  // onnxruntime-web cannot run one session concurrently
  private queue: Promise<void> = Promise.resolve();

  private constructor(ort: OrtModule, session: Ort.InferenceSession, cfg: RepoConfig, vocab: Record<string, number>,
    packs: Map<string, Float32Array>, frontend: EnglishFrontend) {
    this.ort = ort;
    this.session = session;
    this.vocab = vocab;
    this.packs = packs;
    this.frontend = frontend;
    this.voices = (cfg.voices['en'] ?? []).filter((v) => packs.has(v.key)); // only those in the voice pack
    this.sampleRate = cfg.sample_rate ?? SAMPLE_RATE;
  }

  static async load(ort: OrtModule, opts: EngineOptions = {}): Promise<KittenEngine> {
    const model = opts.model ?? 'pico', weights = opts.weights ?? 'int8';
    const hub = (opts.hub ?? 'https://huggingface.co').replace(/\/$/, '');
    const repo = `${hub}/KittenML/kitten-tts-2-${model}/resolve/main/`;
    const assets = opts.assets ?? new URL('../assets/', import.meta.url).href;
    const get = (url: string): Promise<Uint8Array> => fetchBytes(url, opts);
    const text = async (url: string): Promise<string> => new TextDecoder().decode(await get(url));
    const [cfg, vocab] = await Promise.all([
      text(repo + 'config.json').then((t) => JSON.parse(t) as RepoConfig),
      text(repo + 'vocab.json').then((t) => JSON.parse(t) as Record<string, number>),
    ]);
    const en = cfg.languages['en'];
    if (!en) throw new Error(`kitten-tts-2-${model} has no English model`);
    const file = (en.model_files ?? { int8: en.model_file })[weights];
    if (!file) throw new Error(`kitten-tts-2-${model} has no ${weights} weights`);
    const [modelBytes, packs, frontend] = await Promise.all([
      get(repo + file),
      get(opts.voicePack ?? repo + en.voices).then(parseNpz),
      loadEnglishFrontend(get, { assets, bart: repo + 'g2p/g2p_bart_en_us/' }, vocab),
    ]);
    const session = await ort.InferenceSession.create(modelBytes, opts.sessionOptions);
    return new KittenEngine(ort, session, cfg, vocab, packs, frontend);
  }

  private voiceKey(voice?: string): string {
    if (!voice) return this.voices[0]!.key;
    const want = voice.toLowerCase();
    const hit = this.voices.find((v) => [v.key, v.name, v.description].some((s) => s.toLowerCase() === want));
    if (!hit) throw new Error(`no voice ${voice}; voices: ${this.voices.map((v) => v.name).join(', ')}`);
    return hit.key;
  }

  tokens(phonemes: string): number[] {
    const ids = [0];
    for (const ch of phonemes) {
      const id = this.vocab[ch] ?? ('()'.includes(ch) ? this.vocab[','] : undefined);
      if (id !== undefined) ids.push(id);
    }
    ids.push(END_TOKEN, 0);
    return ids;
  }

  /** One phoneme chunk -> trimmed, faded audio (model.py _chunk). */
  async synthesizeChunk(phonemes: string, voice?: string, speed = 1, keepStart = true): Promise<Float32Array> {
    if (!Number.isFinite(speed) || speed <= 0) throw new RangeError(`invalid speed: ${speed}`);
    const key = this.voiceKey(voice);
    const pack = this.packs.get(key);
    if (!pack) throw new Error(`voice pack ${key} missing`);
    const tok = this.tokens(phonemes);
    const rows = pack.length / 256, row = Math.min(tok.length - 1, rows - 1);
    const { Tensor } = this.ort;
    const feeds = {
      input_ids: new Tensor('int64', BigInt64Array.from(tok, (t) => BigInt(t)), [1, tok.length]),
      style: new Tensor('float32', pack.slice(row * 256, row * 256 + 256), [1, 256]),
      speed: new Tensor('float32', Float32Array.of(speed), [1]),
    };
    const run = this.queue.then(() => this.session.run(feeds));
    this.queue = run.then(() => undefined, () => undefined);
    const out = await run;
    const wavT = out[this.session.outputNames[0]!]!, durT = out[this.session.outputNames[1]!]!;
    try {
      return trimAndFade(wavT.data as Float32Array, durT.data as BigInt64Array, keepStart);
    } finally {
      wavT.dispose();
      durT.dispose();
    }
  }

  async phonemize(text: string, split: Split = 'sentence'): Promise<string[]> {
    return this.frontend.phonemize(text, split);
  }

  /** Audio per chunk (long text is cut at sentence ends), as soon as each is ready. */
  async *stream(text: string, opts: SpeakOptions & { signal?: AbortSignal } = {}): AsyncGenerator<Chunk> {
    const { signal, voice, speed = 1, split = 'sentence' } = opts;
    if (signal?.aborted) return;
    let i = 0;
    for await (const phonemes of this.frontend.phonemizeStream(text, split)) {
      if (signal?.aborted) return;
      const audio = await this.synthesizeChunk(phonemes, voice, speed, i === 0);
      if (signal?.aborted) return;
      yield { audio, phonemes, index: i++ };
    }
  }

  async generate(text: string, opts: SpeakOptions & { signal?: AbortSignal } = {}): Promise<Float32Array> {
    const parts: Float32Array[] = [];
    for await (const c of this.stream(text, opts)) parts.push(c.audio);
    return joinChunks(parts, Math.trunc(GAP_S * this.sampleRate));
  }

  async release(): Promise<void> {
    await this.queue;
    await this.session.release();
  }
}

/** Clip to [-1, 1], cut the leading/trailing pause frames and apply 5 ms fades, in one copy (model.py _chunk). */
function trimAndFade(wav: Float32Array, dur: BigInt64Array, keepStart: boolean): Float32Array {
  let total = 0;
  for (const d of dur) total += Number(d);
  const first = Number(dur[0] ?? 0n), last = Number(dur[dur.length - 1] ?? 0n);
  const spf = Math.max(1, roundHalfEven(wav.length / Math.max(total, 1)));
  const lead = keepStart ? 0 : Math.max(0, first - 1) * spf;
  const trail = Math.max(0, last - 1) * spf;
  const [a, b] = lead + trail + spf < wav.length ? [lead, wav.length - trail] : [0, wav.length];
  const w = new Float32Array(b - a);
  for (let i = 0; i < w.length; i++) w[i] = Math.min(1, Math.max(-1, wav[a + i]!));
  const f = Math.min(120, w.length >> 3);
  if (f === 1) w[0] = 0;
  else if (f > 1) {
    // np.linspace(0, 1, f) and np.linspace(1, 0, f) in float32: i * step + start, last value exact
    const step = 1 / (f - 1);
    for (let i = 0; i < f; i++) {
      const end = i === f - 1;
      w[i]! *= Math.fround(end ? 1 : i * step);
      w[w.length - f + i]! *= Math.fround(end ? 0 : i * -step + 1);
    }
  }
  return w;
}

export function joinChunks(parts: readonly Float32Array[], gap: number): Float32Array {
  const len = parts.reduce((n, p) => n + p.length, 0) + gap * Math.max(0, parts.length - 1);
  const out = new Float32Array(len);
  let o = 0;
  parts.forEach((p, i) => {
    out.set(p, o);
    o += p.length + (i < parts.length - 1 ? gap : 0);
  });
  return out;
}
