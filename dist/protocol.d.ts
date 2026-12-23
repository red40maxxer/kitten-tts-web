import type { EngineOptions, SpeakOptions, Voice } from './engine.js';
import type { Split } from './frontend/english.js';
export type LoadOptions = Omit<EngineOptions, 'fetch' | 'onProgress' | 'sessionOptions'> & {
    ortUrl?: string;
    wasmUrl?: string;
};
export type { SpeakOptions };
export type Request = {
    type: 'load';
    opts: LoadOptions;
} | {
    type: 'generate';
    id: number;
    text: string;
    opts: SpeakOptions;
} | {
    type: 'phonemize';
    id: number;
    text: string;
    split?: Split;
} | {
    type: 'cancel';
    id: number;
};
export type Reply = {
    type: 'progress';
    url: string;
    loaded: number;
    total: number;
} | {
    type: 'loaded';
    voices: Voice[];
    sampleRate: number;
} | {
    type: 'chunk';
    id: number;
    audio: Float32Array;
    phonemes: string;
    index: number;
} | {
    type: 'phonemes';
    id: number;
    chunks: string[];
} | {
    type: 'done';
    id: number;
} | {
    type: 'error';
    id: number | null;
    message: string;
};
