/// <reference lib="webworker" />
import { KittenEngine, type OrtModule } from './engine.js';
import type { Reply, Request } from './protocol.js';
import { createWasmOrt } from './wasm-ort.js';

export const DEFAULT_ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';

const scope = self as unknown as DedicatedWorkerGlobalScope;
const post = (msg: Reply, transfer: Transferable[] = []): void => scope.postMessage(msg, transfer);
const cancelled = new Set<number>();
const controllers = new Map<number, AbortController>();
let engine: Promise<KittenEngine> | null = null;
let queue: Promise<void> = Promise.resolve();

interface OrtWeb extends OrtModule {
  env: { wasm: { numThreads?: number; proxy?: boolean; wasmPaths?: string } };
}

async function load(req: Extract<Request, { type: 'load' }>): Promise<KittenEngine> {
  const { ortUrl, wasmUrl, ...opts } = req.opts;
  const onProgress = (p: { url: string; loaded: number; total: number }): void => post({ type: 'progress', ...p });
  if (ortUrl) {
    const ort = (await import(/* @vite-ignore */ ortUrl)) as OrtWeb;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths ??= new URL('./', ortUrl).href;
    return KittenEngine.load(ort, {
      ...opts,
      onProgress,
      sessionOptions: { executionProviders: ['wasm'], enableCpuMemArena: false },
    });
  }
  const ort = await createWasmOrt(wasmUrl ? { wasmUrl } : undefined);
  return KittenEngine.load(ort, { ...opts, onProgress });
}

async function handle(req: Exclude<Request, { type: 'load' | 'cancel' }>): Promise<void> {
  if (!engine) throw new Error('load() first');
  const tts = await engine;
  if (req.type === 'phonemize') {
    post({ type: 'phonemes', id: req.id, chunks: await tts.phonemize(req.text, req.split) });
    return;
  }
  const ac = new AbortController();
  if (cancelled.has(req.id)) ac.abort();
  controllers.set(req.id, ac);
  try {
    for await (const c of tts.stream(req.text, { ...req.opts, signal: ac.signal })) {
      if (ac.signal.aborted) break;
      post({ type: 'chunk', id: req.id, ...c }, [c.audio.buffer]);
    }
  } finally {
    controllers.delete(req.id);
  }
  post({ type: 'done', id: req.id });
}

scope.onmessage = ({ data: req }: MessageEvent<Request>) => {
  if (req.type === 'cancel') {
    cancelled.add(req.id);
    controllers.get(req.id)?.abort();
    return;
  }
  if (req.type === 'load') {
    engine = load(req);
    engine.then(
      (tts) => post({ type: 'loaded', voices: [...tts.voices], sampleRate: tts.sampleRate }),
      (e: unknown) => post({ type: 'error', id: null, message: String((e as Error)?.message ?? e) }),
    );
    return;
  }
  queue = queue
    .then(() => (cancelled.has(req.id) ? post({ type: 'done', id: req.id }) : handle(req)))
    .catch((e: unknown) => post({ type: 'error', id: req.id, message: String((e as Error)?.message ?? e) }))
    .finally(() => cancelled.delete(req.id));
};
