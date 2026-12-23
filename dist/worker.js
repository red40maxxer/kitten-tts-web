/// <reference lib="webworker" />
import { KittenEngine } from './engine.js';
import { createWasmOrt } from './wasm-ort.js';
export const DEFAULT_ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';
const scope = self;
const post = (msg, transfer = []) => scope.postMessage(msg, transfer);
const cancelled = new Set();
const controllers = new Map();
let engine = null;
let queue = Promise.resolve();
async function load(req) {
    const { ortUrl, wasmUrl, ...opts } = req.opts;
    const onProgress = (p) => post({ type: 'progress', ...p });
    if (ortUrl) {
        const ort = (await import(/* @vite-ignore */ ortUrl));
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
async function handle(req) {
    if (!engine)
        throw new Error('load() first');
    const tts = await engine;
    if (req.type === 'phonemize') {
        post({ type: 'phonemes', id: req.id, chunks: await tts.phonemize(req.text, req.split) });
        return;
    }
    const ac = new AbortController();
    if (cancelled.has(req.id))
        ac.abort();
    controllers.set(req.id, ac);
    try {
        for await (const c of tts.stream(req.text, { ...req.opts, signal: ac.signal })) {
            if (ac.signal.aborted)
                break;
            post({ type: 'chunk', id: req.id, ...c }, [c.audio.buffer]);
        }
    }
    finally {
        controllers.delete(req.id);
    }
    post({ type: 'done', id: req.id });
}
scope.onmessage = ({ data: req }) => {
    if (req.type === 'cancel') {
        cancelled.add(req.id);
        controllers.get(req.id)?.abort();
        return;
    }
    if (req.type === 'load') {
        engine = load(req);
        engine.then((tts) => post({ type: 'loaded', voices: [...tts.voices], sampleRate: tts.sampleRate }), (e) => post({ type: 'error', id: null, message: String(e?.message ?? e) }));
        return;
    }
    queue = queue
        .then(() => (cancelled.has(req.id) ? post({ type: 'done', id: req.id }) : handle(req)))
        .catch((e) => post({ type: 'error', id: req.id, message: String(e?.message ?? e) }))
        .finally(() => cancelled.delete(req.id));
};
