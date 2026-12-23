import type * as Ort from 'onnxruntime-common';
import type { OrtModule } from './engine.js';

export type WasmTensorData = Float32Array | BigInt64Array | Int32Array | Uint8Array;

export interface WasmOrtOptions {
  wasmUrl?: string | URL;
  wasmBytes?: Uint8Array | ArrayBuffer;
  fetch?: typeof fetch;
}

export class WasmTensor {
  readonly type: string;
  readonly data: WasmTensorData;
  readonly dims: readonly number[];

  constructor(type: string, data: WasmTensorData, dims: readonly number[]) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }

  dispose(): void {}
}

interface KittenWasmExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  alloc: (len: number) => number;
  dealloc: (ptr: number, len: number) => void;
  load_model: (ptr: number, len: number) => number;
  free_model: (handle: number) => void;
  run_model: (
    handle: number,
    idsPtr: number,
    idsLen: number,
    stylePtr: number,
    styleLen: number,
    speed: number,
    seedLo: number,
    seedHi: number,
  ) => number;
  get_waveform_ptr: (handle: number) => number;
  get_waveform_len: (handle: number) => number;
  get_durations_ptr: (handle: number) => number;
  get_durations_len: (handle: number) => number;
  get_output_names_ptr: (handle: number) => number;
  get_output_names_len: (handle: number) => number;
  get_last_error_ptr: () => number;
  get_last_error_len: () => number;
}

const DEFAULT_OUTPUT_NAMES: readonly string[] = ['waveform', 'durations'];
const decoder = new TextDecoder();
const moduleCache = new Map<string, Promise<WebAssembly.Module>>();

const toArrayBuffer = (bytes: Uint8Array | ArrayBuffer): ArrayBuffer =>
  bytes instanceof ArrayBuffer
    ? bytes
    : bytes.buffer instanceof ArrayBuffer && bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
      ? bytes.buffer
      : new Uint8Array(bytes).buffer;

const isNode = (): boolean =>
  typeof (globalThis as { process?: { versions?: { node?: string } } }).process?.versions?.node === 'string';

const readUtf8 = (wasm: KittenWasmExports, ptr: number, len: number): string =>
  len > 0 ? decoder.decode(new Uint8Array(wasm.memory.buffer, ptr, len)) : '';

const lastError = (wasm: KittenWasmExports): string =>
  readUtf8(wasm, wasm.get_last_error_ptr(), wasm.get_last_error_len()) || 'unknown WASM error';

function randomSeed(): [number, number] {
  if (typeof globalThis.crypto?.getRandomValues === 'function') {
    const buf = globalThis.crypto.getRandomValues(new Uint32Array(2));
    return [buf[0]!, buf[1]!];
  }
  return [(Math.random() * 0x100000000) >>> 0, (Math.random() * 0x100000000) >>> 0];
}

async function compileFromUrl(url: URL, customFetch?: typeof fetch): Promise<WebAssembly.Module> {
  if (url.protocol === 'file:' && isNode()) {
    const fsSpec = 'node:fs/promises';
    const { readFile } = (await import(fsSpec)) as { readFile: (path: URL) => Promise<Uint8Array> };
    return WebAssembly.compile(toArrayBuffer(await readFile(url)));
  }
  const doFetch = customFetch ?? globalThis.fetch;
  const res = await doFetch(url.href);
  if (!res.ok) throw new Error(`${url.href}: HTTP ${res.status}`);
  const contentType = (res.headers.get('content-type') ?? '').split(';', 1)[0]!.trim().toLowerCase();
  if (!customFetch && typeof WebAssembly.compileStreaming === 'function' && contentType === 'application/wasm') {
    const clone = res.clone();
    try {
      const mod = await WebAssembly.compileStreaming(clone);
      void res.body?.cancel().catch(() => undefined);
      return mod;
    } catch {
      // fall back to arrayBuffer + compile
    }
  }
  return WebAssembly.compile(await res.arrayBuffer());
}

async function loadModule(opts: WasmOrtOptions): Promise<WebAssembly.Module> {
  if (opts.wasmBytes) return WebAssembly.compile(toArrayBuffer(opts.wasmBytes));
  const rawUrl = opts.wasmUrl ?? new URL('./kitten_wasm.wasm', import.meta.url);
  const url = rawUrl instanceof URL ? rawUrl : new URL(rawUrl, import.meta.url);
  if (opts.fetch) return compileFromUrl(url, opts.fetch);
  const key = url.href;
  let cached = moduleCache.get(key);
  if (!cached) {
    cached = compileFromUrl(url).catch((err: unknown) => {
      moduleCache.delete(key);
      throw err;
    });
    moduleCache.set(key, cached);
  }
  return cached;
}

class WasmSession {
  readonly outputNames: readonly string[];
  private wasm: KittenWasmExports | null;
  private handle: number;

  constructor(wasm: KittenWasmExports, handle: number, outputNames: readonly string[]) {
    this.wasm = wasm;
    this.handle = handle;
    this.outputNames = outputNames;
  }

  async run(feeds: Ort.InferenceSession.FeedsType): Promise<Ort.InferenceSession.ReturnType> {
    const wasm = this.wasm;
    if (this.handle === 0 || !wasm) throw new Error('WASM session has been released');
    const ids = feeds['input_ids']?.data;
    const style = feeds['style']?.data;
    const speed = feeds['speed']?.data;
    if (!(ids instanceof BigInt64Array)) throw new TypeError('input_ids must be a BigInt64Array tensor');
    if (!(style instanceof Float32Array)) throw new TypeError('style must be a Float32Array tensor');
    if (!(speed instanceof Float32Array) || speed.length < 1) throw new TypeError('speed must be a Float32Array tensor');

    const { handle } = this;
    const idsPtr = ids.byteLength > 0 ? wasm.alloc(ids.byteLength) : 0;
    if (ids.byteLength > 0 && idsPtr === 0) throw new Error('WASM alloc failed for input_ids');
    let stylePtr = 0;
    let trapped = false;
    try {
      if (ids.byteLength > 0) new BigInt64Array(wasm.memory.buffer, idsPtr, ids.length).set(ids);
      stylePtr = style.byteLength > 0 ? wasm.alloc(style.byteLength) : 0;
      if (style.byteLength > 0 && stylePtr === 0) throw new Error('WASM alloc failed for style');
      if (style.byteLength > 0) new Float32Array(wasm.memory.buffer, stylePtr, style.length).set(style);

      const [seedLo, seedHi] = randomSeed();
      let rc: number;
      try {
        rc = wasm.run_model(handle, idsPtr, ids.length, stylePtr, style.length, speed[0]!, seedLo, seedHi);
      } catch (err) {
        trapped = true;
        this.handle = 0;
        this.wasm = null;
        throw err;
      }
      if (rc !== 0) throw new Error(lastError(wasm));
    } finally {
      if (!trapped) {
        if (stylePtr !== 0) wasm.dealloc(stylePtr, style.byteLength);
        if (idsPtr !== 0) wasm.dealloc(idsPtr, ids.byteLength);
      }
    }

    const wavPtr = wasm.get_waveform_ptr(handle);
    const wavLen = wasm.get_waveform_len(handle);
    const durPtr = wasm.get_durations_ptr(handle);
    const durLen = wasm.get_durations_len(handle);
    const wav = new Float32Array(wasm.memory.buffer, wavPtr, wavLen).slice();
    const dur = new BigInt64Array(wasm.memory.buffer, durPtr, durLen).slice();

    return {
      [this.outputNames[0]!]: new WasmTensor('float32', wav, [wav.length]),
      [this.outputNames[1]!]: new WasmTensor('int64', dur, [dur.length]),
    } as unknown as Ort.InferenceSession.ReturnType;
  }

  async release(): Promise<void> {
    if (this.handle !== 0 && this.wasm) {
      this.wasm.free_model(this.handle);
    }
    this.handle = 0;
    this.wasm = null;
  }
}

export async function createWasmOrt(opts?: WasmOrtOptions | string | URL): Promise<OrtModule> {
  const cfg: WasmOrtOptions =
    typeof opts === 'string' || opts instanceof URL ? { wasmUrl: opts } : (opts ?? {});
  const module = await loadModule(cfg);

  return {
    InferenceSession: {
      async create(model: Uint8Array, _options?: Ort.InferenceSession.SessionOptions): Promise<Ort.InferenceSession> {
        if (model.byteLength === 0) throw new Error('empty ONNX model');
        // Fresh instance per session so releasing drops linear memory completely.
        const instance = await WebAssembly.instantiate(module, {});
        const wasm = instance.exports as KittenWasmExports;
        const ptr = wasm.alloc(model.byteLength);
        if (ptr === 0) throw new Error('WASM alloc failed for model');
        let handle = 0;
        try {
          new Uint8Array(wasm.memory.buffer, ptr, model.byteLength).set(model);
          handle = wasm.load_model(ptr, model.byteLength);
        } finally {
          wasm.dealloc(ptr, model.byteLength);
        }
        if (handle === 0) throw new Error(lastError(wasm));
        const rawNames = readUtf8(wasm, wasm.get_output_names_ptr(handle), wasm.get_output_names_len(handle));
        const names = rawNames.split('\n').filter(Boolean);
        return new WasmSession(wasm, handle, names.length >= 2 ? names : DEFAULT_OUTPUT_NAMES) as unknown as Ort.InferenceSession;
      },
    },
    Tensor: WasmTensor as unknown as typeof Ort.Tensor,
  };
}
