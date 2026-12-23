import type * as Ort from 'onnxruntime-common';
import { type FetchOptions } from './assets.js';
import type { EnglishFrontend, Split } from './frontend/english.js';
export type ModelFamily = 'pico' | 'nano';
export type Weights = 'int8' | 'int4';
export interface Voice {
    key: string;
    name: string;
    description: string;
}
export interface OrtModule {
    InferenceSession: {
        create(model: Uint8Array, options?: Ort.InferenceSession.SessionOptions): Promise<Ort.InferenceSession>;
    };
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
export declare const SAMPLE_RATE = 24000;
export declare class KittenEngine {
    readonly voices: readonly Voice[];
    readonly sampleRate: number;
    readonly frontend: EnglishFrontend;
    private readonly ort;
    private readonly session;
    private readonly vocab;
    private readonly packs;
    private queue;
    private constructor();
    static load(ort: OrtModule, opts?: EngineOptions): Promise<KittenEngine>;
    private voiceKey;
    tokens(phonemes: string): number[];
    /** One phoneme chunk -> trimmed, faded audio (model.py _chunk). */
    synthesizeChunk(phonemes: string, voice?: string, speed?: number, keepStart?: boolean): Promise<Float32Array>;
    phonemize(text: string, split?: Split): Promise<string[]>;
    /** Audio per chunk (long text is cut at sentence ends), as soon as each is ready. */
    stream(text: string, opts?: SpeakOptions & {
        signal?: AbortSignal;
    }): AsyncGenerator<Chunk>;
    generate(text: string, opts?: SpeakOptions & {
        signal?: AbortSignal;
    }): Promise<Float32Array>;
    release(): Promise<void>;
}
export declare function joinChunks(parts: readonly Float32Array[], gap: number): Float32Array;
