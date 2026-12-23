export class WasmTensor {
    type;
    data;
    dims;
    constructor(type, data, dims) {
        this.type = type;
        this.data = data;
        this.dims = dims;
    }
    dispose() { }
}
const DEFAULT_OUTPUT_NAMES = ['waveform', 'durations'];
const decoder = new TextDecoder();
const moduleCache = new Map();
const toArrayBuffer = (bytes) => bytes instanceof ArrayBuffer
    ? bytes
    : bytes.buffer instanceof ArrayBuffer && bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
        ? bytes.buffer
        : new Uint8Array(bytes).buffer;
const isNode = () => typeof globalThis.process?.versions?.node === 'string';
const readUtf8 = (wasm, ptr, len) => len > 0 ? decoder.decode(new Uint8Array(wasm.memory.buffer, ptr, len)) : '';
const lastError = (wasm) => readUtf8(wasm, wasm.get_last_error_ptr(), wasm.get_last_error_len()) || 'unknown WASM error';
function randomSeed() {
    if (typeof globalThis.crypto?.getRandomValues === 'function') {
        const buf = globalThis.crypto.getRandomValues(new Uint32Array(2));
        return [buf[0], buf[1]];
    }
    return [(Math.random() * 0x100000000) >>> 0, (Math.random() * 0x100000000) >>> 0];
}
async function compileFromUrl(url, customFetch) {
    if (url.protocol === 'file:' && isNode()) {
        const fsSpec = 'node:fs/promises';
        const { readFile } = (await import(fsSpec));
        return WebAssembly.compile(toArrayBuffer(await readFile(url)));
    }
    const doFetch = customFetch ?? globalThis.fetch;
    const res = await doFetch(url.href);
    if (!res.ok)
        throw new Error(`${url.href}: HTTP ${res.status}`);
    const contentType = (res.headers.get('content-type') ?? '').split(';', 1)[0].trim().toLowerCase();
    if (!customFetch && typeof WebAssembly.compileStreaming === 'function' && contentType === 'application/wasm') {
        const clone = res.clone();
        try {
            const mod = await WebAssembly.compileStreaming(clone);
            void res.body?.cancel().catch(() => undefined);
            return mod;
        }
        catch {
            // fall back to arrayBuffer + compile
        }
    }
    return WebAssembly.compile(await res.arrayBuffer());
}
async function loadModule(opts) {
    if (opts.wasmBytes)
        return WebAssembly.compile(toArrayBuffer(opts.wasmBytes));
    const rawUrl = opts.wasmUrl ?? new URL('./kitten_wasm.wasm', import.meta.url);
    const url = rawUrl instanceof URL ? rawUrl : new URL(rawUrl, import.meta.url);
    if (opts.fetch)
        return compileFromUrl(url, opts.fetch);
    const key = url.href;
    let cached = moduleCache.get(key);
    if (!cached) {
        cached = compileFromUrl(url).catch((err) => {
            moduleCache.delete(key);
            throw err;
        });
        moduleCache.set(key, cached);
    }
    return cached;
}
class WasmSession {
    outputNames;
    wasm;
    handle;
    constructor(wasm, handle, outputNames) {
        this.wasm = wasm;
        this.handle = handle;
        this.outputNames = outputNames;
    }
    async run(feeds) {
        const wasm = this.wasm;
        if (this.handle === 0 || !wasm)
            throw new Error('WASM session has been released');
        const ids = feeds['input_ids']?.data;
        const style = feeds['style']?.data;
        const speed = feeds['speed']?.data;
        if (!(ids instanceof BigInt64Array))
            throw new TypeError('input_ids must be a BigInt64Array tensor');
        if (!(style instanceof Float32Array))
            throw new TypeError('style must be a Float32Array tensor');
        if (!(speed instanceof Float32Array) || speed.length < 1)
            throw new TypeError('speed must be a Float32Array tensor');
        const { handle } = this;
        const idsPtr = ids.byteLength > 0 ? wasm.alloc(ids.byteLength) : 0;
        if (ids.byteLength > 0 && idsPtr === 0)
            throw new Error('WASM alloc failed for input_ids');
        let stylePtr = 0;
        let trapped = false;
        try {
            if (ids.byteLength > 0)
                new BigInt64Array(wasm.memory.buffer, idsPtr, ids.length).set(ids);
            stylePtr = style.byteLength > 0 ? wasm.alloc(style.byteLength) : 0;
            if (style.byteLength > 0 && stylePtr === 0)
                throw new Error('WASM alloc failed for style');
            if (style.byteLength > 0)
                new Float32Array(wasm.memory.buffer, stylePtr, style.length).set(style);
            const [seedLo, seedHi] = randomSeed();
            let rc;
            try {
                rc = wasm.run_model(handle, idsPtr, ids.length, stylePtr, style.length, speed[0], seedLo, seedHi);
            }
            catch (err) {
                trapped = true;
                this.handle = 0;
                this.wasm = null;
                throw err;
            }
            if (rc !== 0)
                throw new Error(lastError(wasm));
        }
        finally {
            if (!trapped) {
                if (stylePtr !== 0)
                    wasm.dealloc(stylePtr, style.byteLength);
                if (idsPtr !== 0)
                    wasm.dealloc(idsPtr, ids.byteLength);
            }
        }
        const wavPtr = wasm.get_waveform_ptr(handle);
        const wavLen = wasm.get_waveform_len(handle);
        const durPtr = wasm.get_durations_ptr(handle);
        const durLen = wasm.get_durations_len(handle);
        const wav = new Float32Array(wasm.memory.buffer, wavPtr, wavLen).slice();
        const dur = new BigInt64Array(wasm.memory.buffer, durPtr, durLen).slice();
        return {
            [this.outputNames[0]]: new WasmTensor('float32', wav, [wav.length]),
            [this.outputNames[1]]: new WasmTensor('int64', dur, [dur.length]),
        };
    }
    async release() {
        if (this.handle !== 0 && this.wasm) {
            this.wasm.free_model(this.handle);
        }
        this.handle = 0;
        this.wasm = null;
    }
}
export async function createWasmOrt(opts) {
    const cfg = typeof opts === 'string' || opts instanceof URL ? { wasmUrl: opts } : (opts ?? {});
    const module = await loadModule(cfg);
    return {
        InferenceSession: {
            async create(model, _options) {
                if (model.byteLength === 0)
                    throw new Error('empty ONNX model');
                // Fresh instance per session so releasing drops linear memory completely.
                const instance = await WebAssembly.instantiate(module, {});
                const wasm = instance.exports;
                const ptr = wasm.alloc(model.byteLength);
                if (ptr === 0)
                    throw new Error('WASM alloc failed for model');
                let handle = 0;
                try {
                    new Uint8Array(wasm.memory.buffer, ptr, model.byteLength).set(model);
                    handle = wasm.load_model(ptr, model.byteLength);
                }
                finally {
                    wasm.dealloc(ptr, model.byteLength);
                }
                if (handle === 0)
                    throw new Error(lastError(wasm));
                const rawNames = readUtf8(wasm, wasm.get_output_names_ptr(handle), wasm.get_output_names_len(handle));
                const names = rawNames.split('\n').filter(Boolean);
                return new WasmSession(wasm, handle, names.length >= 2 ? names : DEFAULT_OUTPUT_NAMES);
            },
        },
        Tensor: WasmTensor,
    };
}
