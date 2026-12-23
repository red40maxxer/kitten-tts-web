const GAP_S = 0.15;
/** Kitten TTS 2 tiny models in a Web Worker (onnxruntime-web, single-threaded WASM). */
export class KittenTTS {
    voices;
    sampleRate;
    worker;
    listeners = new Map();
    nextId = 1;
    constructor(worker, voices, sampleRate) {
        this.worker = worker;
        this.voices = voices;
        this.sampleRate = sampleRate;
        worker.onmessage = ({ data }) => {
            if ('id' in data && data.id !== null)
                this.listeners.get(data.id)?.(data);
        };
    }
    static load(opts = {}) {
        const { onProgress, workerUrl, ...rest } = opts;
        // the worker resolves URLs against its own location, so resolve relative ones against the page here
        for (const k of ['ortUrl', 'hub', 'assets'])
            if (rest[k])
                rest[k] = new URL(rest[k], location.href).href;
        const worker = new Worker(workerUrl ?? new URL('./worker.js', import.meta.url), { type: 'module' });
        return new Promise((resolve, reject) => {
            worker.onerror = (e) => reject(new Error(e.message || 'worker failed to start'));
            worker.onmessage = ({ data }) => {
                if (data.type === 'progress')
                    onProgress?.(data);
                else if (data.type === 'loaded')
                    resolve(new KittenTTS(worker, data.voices, data.sampleRate));
                else if (data.type === 'error') {
                    worker.terminate();
                    reject(new Error(data.message));
                }
            };
            worker.postMessage({ type: 'load', opts: rest });
        });
    }
    request(req, listener) {
        if ('id' in req)
            this.listeners.set(req.id, listener);
        this.worker.postMessage(req);
    }
    /** Audio per chunk (see `split`), yielded as soon as each is synthesized. */
    async *stream(text, opts = {}) {
        const { signal, ...speak } = opts;
        const id = this.nextId++;
        const ready = [];
        let wake = null;
        const onAbort = () => this.worker.postMessage({ type: 'cancel', id });
        signal?.addEventListener('abort', onAbort, { once: true });
        this.request({ type: 'generate', id, text, opts: speak }, (msg) => {
            ready.push(msg);
            wake?.();
        });
        const next = () => {
            const msg = ready.shift();
            if (msg)
                return Promise.resolve(msg);
            return new Promise((r) => { wake = r; }).then(() => { wake = null; return next(); });
        };
        try {
            for (;;) {
                const msg = await next();
                if (msg.type === 'chunk') {
                    if (!signal?.aborted)
                        yield { audio: msg.audio, sampleRate: this.sampleRate, phonemes: msg.phonemes, index: msg.index };
                }
                else if (msg.type === 'error')
                    throw new Error(msg.message);
                else if (msg.type === 'done')
                    return;
            }
        }
        finally {
            signal?.removeEventListener('abort', onAbort);
            this.listeners.delete(id);
        }
    }
    async generate(text, opts = {}) {
        const parts = [];
        for await (const c of this.stream(text, opts))
            parts.push(c.audio);
        const gap = Math.trunc(GAP_S * this.sampleRate);
        const audio = new Float32Array(parts.reduce((n, p) => n + p.length, 0) + gap * Math.max(0, parts.length - 1));
        let o = 0;
        for (const p of parts) {
            audio.set(p, o);
            o += p.length + gap;
        }
        return { audio, sampleRate: this.sampleRate };
    }
    phonemize(text, split) {
        const id = this.nextId++;
        return new Promise((resolve, reject) => this.request({ type: 'phonemize', id, text, ...(split ? { split } : {}) }, (msg) => {
            this.listeners.delete(id);
            if (msg.type === 'phonemes')
                resolve(msg.chunks);
            else if (msg.type === 'error')
                reject(new Error(msg.message));
        }));
    }
    dispose() {
        this.worker.terminate();
        this.listeners.clear();
    }
}
