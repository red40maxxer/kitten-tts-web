import type { SortedDict } from './lexicon.js';
export interface TaggedToken {
    text: string;
    tag: string;
    whitespace: string;
}
export interface MToken extends TaggedToken {
    phonemes: string | null;
    isHead: boolean;
    alias: string | null;
    stress: number | null;
    currency: string | null;
    numFlags: string;
    prespace: boolean;
    rating: number | null;
}
export type Fallback = (token: MToken) => [string | null, number | null];
type Result = [string | null, number | null];
interface Ctx {
    futureVowel: boolean | null;
    futureTo: boolean;
}
export declare function subtokenize(word: string): string[];
export declare function applyStress(ps: string | null, stress: number | null): string | null;
export declare class Lexicon {
    private readonly golds;
    private readonly silvers;
    private readonly capStresses;
    constructor(gold: SortedDict, silver: SortedDict);
    private goldStr;
    getNNP(word: string): Result;
    private getSpecialCase;
    isKnown(word: string): boolean;
    lookup(word: string, tag: string | null, stress: number | null, ctx: Ctx | null): Result;
    private s;
    stemS(word: string, tag: string | null, stress: number | null, ctx: Ctx | null): Result;
    private ed;
    private stemEd;
    private ing;
    private stemIng;
    private getWord;
    private static isNumber;
    private getNumber;
    private appendCurrency;
    call(tk: MToken, ctx: Ctx): Result;
}
export declare class G2P {
    private readonly lexicon;
    private readonly fallback;
    private readonly unk;
    constructor(lexicon: Lexicon, fallback: Fallback, unk?: string);
    /** Tagged tokens of the text (spaCy's tokenizer + tagger in misaki) -> phoneme string. */
    phonemize(tagged: readonly TaggedToken[]): {
        phonemes: string;
        tokens: MToken[];
    };
}
export {};
