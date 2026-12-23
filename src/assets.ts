export type Fetch = (url: string) => Promise<Response>;
export type Progress = (info: { url: string; loaded: number; total: number }) => void;

export interface FetchOptions {
  fetch?: Fetch;
  /** Cache API bucket; `null` disables caching. */
  cacheName?: string | null;
  onProgress?: Progress;
}

export const DEFAULT_CACHE = 'kitten-tts-web-v1';

// An ArrayBuffer holding exactly these bytes: the view's own buffer when it spans all of it, else a copy
// (Node's Buffers are often views into a shared pool).
const own = (b: Uint8Array): ArrayBuffer =>
  b.buffer instanceof ArrayBuffer && b.byteOffset === 0 && b.byteLength === b.buffer.byteLength
    ? b.buffer : new Uint8Array(b).buffer;

async function readBody(res: Response, url: string, onProgress?: Progress): Promise<Uint8Array> {
  const total = Number(res.headers.get('content-length') ?? 0);
  if (!res.body || !onProgress) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const parts: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    onProgress({ url, loaded, total: Math.max(total, loaded) });
  }
  if (parts.length === 1) return parts[0]!;
  const out = new Uint8Array(loaded);
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

export async function fetchBytes(url: string, opts: FetchOptions = {}): Promise<Uint8Array> {
  const doFetch = opts.fetch ?? ((u: string) => fetch(u));
  const cacheName = opts.cacheName === undefined ? DEFAULT_CACHE : opts.cacheName;
  const cache = cacheName && typeof caches !== 'undefined' ? await caches.open(cacheName).catch(() => null) : null;
  const hit = await cache?.match(url);
  if (hit) { // report a cache hit at once, so a progress bar does not look like a download
    const bytes = new Uint8Array(await hit.arrayBuffer());
    opts.onProgress?.({ url, loaded: bytes.length, total: bytes.length });
    return bytes;
  }
  const res = await doFetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  if (cache) {
    const bytes = await readBody(res, url, opts.onProgress);
    await cache.put(url, new Response(own(bytes), { headers: { 'content-type': 'application/octet-stream' } }))
      .catch(() => undefined);
    return bytes;
  }
  return readBody(res, url, opts.onProgress);
}

export async function gunzip(bytes: Uint8Array): Promise<Uint8Array> {
  const stream = new Blob([own(bytes)]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** Typed view over the bytes when they are aligned (no copy), else over an aligned copy. */
function view<T>(b: Uint8Array, size: number, make: (buf: ArrayBuffer, offset: number, length: number) => T): T {
  if (b.buffer instanceof ArrayBuffer && b.byteOffset % size === 0) return make(b.buffer, b.byteOffset, b.byteLength / size);
  return make(new Uint8Array(b).buffer, 0, b.byteLength / size);
}
const f32 = (b: Uint8Array): Float32Array => view(b, 4, (buf, o, n) => new Float32Array(buf, o, n));

function npyFloat32(bytes: Uint8Array): Float32Array {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const major = bytes[6]!;
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const start = (major === 1 ? 10 : 12) + headerLen;
  const header = new TextDecoder().decode(bytes.subarray(major === 1 ? 10 : 12, start));
  if (!header.includes("'<f4'") || header.includes("'fortran_order': True")) throw new Error(`unsupported npy: ${header}`);
  return f32(bytes.subarray(start));
}

/** Uncompressed (np.savez) .npz -> { name: float32 array }. */
export function parseNpz(bytes: Uint8Array): Map<string, Float32Array> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Map<string, Float32Array>();
  let o = 0;
  while (o + 30 <= bytes.length && view.getUint32(o, true) === 0x04034b50) {
    const method = view.getUint16(o + 8, true);
    const size = view.getUint32(o + 18, true);
    const nameLen = view.getUint16(o + 26, true), extraLen = view.getUint16(o + 28, true);
    const name = new TextDecoder().decode(bytes.subarray(o + 30, o + 30 + nameLen));
    if (method !== 0 || size === 0xffffffff) throw new Error(`npz entry ${name}: only stored, non-zip64 entries`);
    const dataStart = o + 30 + nameLen + extraLen;
    out.set(name.replace(/\.npy$/, ''), npyFloat32(bytes.subarray(dataStart, dataStart + size)));
    o = dataStart + size;
  }
  return out;
}

function halfToFloat(src: Uint8Array): Float32Array {
  const h = view(src, 2, (buf, o, n) => new Uint16Array(buf, o, n)), out = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const v = h[i]!, s = v & 0x8000 ? -1 : 1, e = (v >> 10) & 0x1f, m = v & 0x3ff;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

/** .safetensors (F32, F16, or I8 with a per-row `<name>.scale`) -> { name: float32 array }. */
export function parseSafetensors(bytes: Uint8Array): Map<string, Float32Array> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const n = Number(view.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + n))) as
    Record<string, { dtype: string; data_offsets: [number, number] }>;
  const out = new Map<string, Float32Array>(), int8: string[] = [];
  for (const [name, t] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const data = bytes.subarray(8 + n + t.data_offsets[0], 8 + n + t.data_offsets[1]);
    if (t.dtype === 'F32') out.set(name, f32(data));
    else if (t.dtype === 'F16') out.set(name, halfToFloat(data));
    else if (t.dtype === 'I8') {
      out.set(name, Float32Array.from(new Int8Array(data.buffer, data.byteOffset, data.byteLength)));
      int8.push(name);
    } else throw new Error(`${name}: dtype ${t.dtype} unsupported`);
  }
  for (const name of int8) {
    const w = out.get(name)!, s = out.get(name + '.scale');
    if (!s) throw new Error(`${name}: int8 tensor without ${name}.scale`);
    const cols = w.length / s.length;
    for (let i = 0; i < w.length; i++) w[i]! *= s[Math.floor(i / cols)]!;
    out.delete(name + '.scale');
  }
  return out;
}
