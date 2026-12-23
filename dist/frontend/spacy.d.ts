import type { TaggedToken } from './misaki.js';
export interface SpacyConfig {
    prefix: string;
    suffix: string;
    infix: string;
    url: string;
    rules: Record<string, [orth: string, norm: string | null][]>;
    matcher: Record<string, string[]>;
    lexeme_norm: Record<string, string>;
    base_norms: Record<string, string>;
    symbols: Record<string, number>;
    labels: string[];
    seeds: number[];
}
interface Tok {
    text: string;
    norm: string | null;
    spacy: boolean;
}
export declare function hashString(s: string): bigint;
/** thinc's MurmurHash3_x86_128_uint64 -> 4 uint32 keys. */
export declare function hashKeys(val: bigint, seed: number): [number, number, number, number];
export declare function wordShape(text: string): string;
export declare class SpacyTagger {
    private readonly prefix;
    private readonly suffix;
    private readonly infix;
    private readonly url;
    private readonly rules;
    private readonly matcher;
    private readonly lexemeNorm;
    private readonly baseNorms;
    private readonly symbols;
    private readonly labels;
    private readonly seeds;
    private readonly embeds;
    private readonly layers;
    private readonly softW;
    private readonly softB;
    private readonly width;
    private readonly hashCache;
    constructor(cfg: SpacyConfig, tensors: ReadonlyMap<string, Float32Array>);
    private findPrefix;
    private findSuffix;
    private special;
    private splitAffixes;
    private tokenizeSpan;
    private applySpecialCases;
    tokenize(text: string): Tok[];
    private hash;
    private lexNorm;
    private features;
    private maxoutLn;
    tagTokens(toks: readonly Tok[]): string[];
    tag(text: string): TaggedToken[];
}
export {};
