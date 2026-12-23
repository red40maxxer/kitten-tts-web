import type { BartG2P } from './bart.js';
import type { SortedDict } from './lexicon.js';
import type { MToken } from './misaki.js';
export declare class Fallback {
    private readonly cmu;
    private readonly bart;
    private readonly pieces;
    private readonly memo;
    constructor(cmu: SortedDict, bart: BartG2P);
    private bartWord;
    private cmuWord;
    private word;
    say(text: string): string;
    readonly call: (token: MToken) => [string | null, number | null];
}
