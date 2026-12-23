import { type TaggedToken } from './misaki.js';
import type { Fallback } from './fallback.js';
import type { SortedDict } from './lexicon.js';
export declare const MAX_PHON = 350;
export type Split = 'model' | 'sentence';
export interface Tagger {
    tag(text: string): TaggedToken[];
}
export interface EnglishAssets {
    tagger: Tagger;
    gold: SortedDict;
    silver: SortedDict;
    vocab: Readonly<Record<string, number>>;
    /** Loads CMUdict + BART the first time a word needs them (retried if it fails). */
    loadFallback: () => Promise<Fallback>;
}
export declare class EnglishFrontend {
    private readonly lexicon;
    private readonly tagger;
    private readonly vocab;
    private readonly loadFallback;
    private fallback;
    private loading;
    constructor(assets: EnglishAssets);
    private ensureFallback;
    /** One G2P pass over tagged tokens; null if it needs the fallback and that is not loaded yet. */
    private pass;
    phonemizeTokens(tokens: readonly TaggedToken[]): Promise<string>;
    g2p(text: string, normalise?: boolean): Promise<{
        text: string;
        phonemes: string;
    }>;
    /**
     * text -> phoneme chunks of at most MAX_PHON symbols, yielded incrementally in 'sentence' mode.
     * 'model' reproduces kittenml exactly: the whole text in one chunk when it fits, else sentences packed into
     * chunks. 'sentence' makes every sentence its own chunk (earlier first audio, smaller inference peak).
     */
    phonemizeStream(text: string, split?: Split): AsyncGenerator<string>;
    phonemize(text: string, split?: Split): Promise<string[]>;
}
