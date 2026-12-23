import type { Voice } from './engine.js';
import type { Split } from './frontend/english.js';
import type { LoadOptions, SpeakOptions } from './protocol.js';
export type { Voice, ModelFamily, Weights } from './engine.js';
export type { Split } from './frontend/english.js';
export type { LoadOptions, SpeakOptions } from './protocol.js';
export interface KittenLoadOptions extends LoadOptions {
    onProgress?: (p: {
        url: string;
        loaded: number;
        total: number;
    }) => void;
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
/** Kitten TTS 2 tiny models in a Web Worker (built-in Rust WASM runtime; optional onnxruntime-web via `ortUrl`). */
export declare class KittenTTS {
    readonly voices: readonly Voice[];
    readonly sampleRate: number;
    private readonly worker;
    private readonly listeners;
    private nextId;
    private closedError;
    private constructor();
    private failAll;
    static load(opts?: KittenLoadOptions): Promise<KittenTTS>;
    private request;
    /** Audio per chunk (see `split`), yielded as soon as each is synthesized. */
    stream(text: string, opts?: StreamOptions): AsyncGenerator<AudioChunk>;
    generate(text: string, opts?: StreamOptions): Promise<{
        audio: Float32Array;
        sampleRate: number;
    }>;
    phonemize(text: string, split?: Split): Promise<string[]>;
    dispose(): void;
}
