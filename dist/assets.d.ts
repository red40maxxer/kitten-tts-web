export type Fetch = (url: string) => Promise<Response>;
export type Progress = (info: {
    url: string;
    loaded: number;
    total: number;
}) => void;
export interface FetchOptions {
    fetch?: Fetch;
    /** Cache API bucket; `null` disables caching. */
    cacheName?: string | null;
    onProgress?: Progress;
}
export declare const DEFAULT_CACHE = "kitten-tts-web-v1";
export declare function fetchBytes(url: string, opts?: FetchOptions): Promise<Uint8Array>;
export declare function gunzip(bytes: Uint8Array): Promise<Uint8Array>;
/** Uncompressed (np.savez) .npz -> { name: float32 array }. */
export declare function parseNpz(bytes: Uint8Array): Map<string, Float32Array>;
/** .safetensors (F32, F16, or I8 with a per-row `<name>.scale`) -> { name: float32 array }. */
export declare function parseSafetensors(bytes: Uint8Array): Map<string, Float32Array>;
