import type { Voice } from './engine.js';
import type { Split } from './frontend/english.js';
import type { LoadOptions, Reply, Request, SpeakOptions } from './protocol.js';

export type { Voice, ModelFamily, Weights } from './engine.js';
export type { Split } from './frontend/english.js';
export type { LoadOptions, SpeakOptions } from './protocol.js';

export interface KittenLoadOptions extends LoadOptions {
  onProgress?: (p: { url: string; loaded: number; total: number }) => void;
  /** Worker script URL; defaults to the worker.js next to this module. */
  workerUrl?: string | URL;
}

export interface AudioChunk {
  audio: Float32Array;
  sampleRate: number;
  phonemes: string;
  index: number;
}

export interface StreamOptions extends SpeakOptions {
  signal?: AbortSignal;
}

const GAP_S = 0.15;

type Listener = (msg: Reply) => void;

/** Kitten TTS 2 tiny models in a Web Worker (built-in Rust WASM runtime; optional onnxruntime-web via `ortUrl`). */
export class KittenTTS {
  readonly voices: readonly Voice[];
  readonly sampleRate: number;
  private readonly worker: Worker;
  private readonly listeners = new Map<number, Listener>();
  private nextId = 1;
  private closedError: string | null = null;

  private constructor(worker: Worker, voices: Voice[], sampleRate: number) {
    this.worker = worker;
    this.voices = voices;
    this.sampleRate = sampleRate;
    worker.onmessage = ({ data }: MessageEvent<Reply>) => {
      if ('id' in data && data.id !== null) this.listeners.get(data.id)?.(data);
    };
    worker.onerror = (e) => this.failAll(e.message || 'worker crashed');
    worker.onmessageerror = () => this.failAll('worker message error');
  }

  private failAll(message: string): void {
    this.closedError ??= message;
    const pending = [...this.listeners.entries()];
    this.listeners.clear();
    for (const [id, fn] of pending) fn({ type: 'error', id, message });
  }

  static load(opts: KittenLoadOptions = {}): Promise<KittenTTS> {
    const { onProgress, workerUrl, ...rest } = opts;
    // the worker resolves URLs against its own location, so resolve relative ones against the page here
    for (const k of ['ortUrl', 'wasmUrl', 'hub', 'assets', 'voicePack'] as const) if (rest[k]) rest[k] = new URL(rest[k], location.href).href;
    const worker = new Worker(workerUrl ?? new URL('./worker.js', import.meta.url), { type: 'module' });
    return new Promise((resolve, reject) => {
      worker.onerror = (e) => {
        worker.terminate();
        reject(new Error(e.message || 'worker failed to start'));
      };
      worker.onmessage = ({ data }: MessageEvent<Reply>) => {
        if (data.type === 'progress') onProgress?.(data);
        else if (data.type === 'loaded') resolve(new KittenTTS(worker, data.voices, data.sampleRate));
        else if (data.type === 'error') {
          worker.terminate();
          reject(new Error(data.message));
        }
      };
      worker.postMessage({ type: 'load', opts: rest } satisfies Request);
    });
  }

  private request(req: Request, listener: Listener): void {
    if (this.closedError) throw new Error(this.closedError);
    if ('id' in req) this.listeners.set(req.id, listener);
    this.worker.postMessage(req);
  }

  /** Audio per chunk (see `split`), yielded as soon as each is synthesized. */
  async *stream(text: string, opts: StreamOptions = {}): AsyncGenerator<AudioChunk> {
    if (this.closedError) throw new Error(this.closedError);
    const { signal, ...speak } = opts;
    if (signal?.aborted) return;
    const id = this.nextId++;
    const ready: Reply[] = [];
    let wake: (() => void) | null = null;
    let finished = false;
    const push = (msg: Reply): void => {
      ready.push(msg);
      wake?.();
    };
    const onAbort = (): void => {
      if (!this.closedError) this.worker.postMessage({ type: 'cancel', id } satisfies Request);
      finished = true;
      push({ type: 'done', id });
    };
    signal?.addEventListener('abort', onAbort, { once: true });
    this.request({ type: 'generate', id, text, opts: speak }, push);
    const next = (): Promise<Reply> => {
      const msg = ready.shift();
      if (msg) return Promise.resolve(msg);
      return new Promise<void>((r) => { wake = r; }).then(() => { wake = null; return next(); });
    };
    try {
      for (;;) {
        const msg = await next();
        if (msg.type === 'chunk') {
          if (!signal?.aborted) yield { audio: msg.audio, sampleRate: this.sampleRate, phonemes: msg.phonemes, index: msg.index };
        } else if (msg.type === 'error') {
          finished = true;
          throw new Error(msg.message);
        } else if (msg.type === 'done') {
          finished = true;
          return;
        }
      }
    } finally {
      signal?.removeEventListener('abort', onAbort);
      this.listeners.delete(id);
      if (!finished && !this.closedError) this.worker.postMessage({ type: 'cancel', id } satisfies Request);
    }
  }

  async generate(text: string, opts: StreamOptions = {}): Promise<{ audio: Float32Array; sampleRate: number }> {
    const parts: Float32Array[] = [];
    for await (const c of this.stream(text, opts)) parts.push(c.audio);
    const gap = Math.trunc(GAP_S * this.sampleRate);
    const audio = new Float32Array(parts.reduce((n, p) => n + p.length, 0) + gap * Math.max(0, parts.length - 1));
    let o = 0;
    for (const p of parts) {
      audio.set(p, o);
      o += p.length + gap;
    }
    return { audio, sampleRate: this.sampleRate };
  }

  phonemize(text: string, split?: Split): Promise<string[]> {
    if (this.closedError) return Promise.reject(new Error(this.closedError));
    const id = this.nextId++;
    return new Promise((resolve, reject) =>
      this.request({ type: 'phonemize', id, text, ...(split ? { split } : {}) }, (msg) => {
        this.listeners.delete(id);
        if (msg.type === 'phonemes') resolve(msg.chunks);
        else if (msg.type === 'error') reject(new Error(msg.message));
      }));
  }

  dispose(): void {
    this.worker.terminate();
    this.failAll('KittenTTS disposed');
  }
}
