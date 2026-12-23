import { EnglishFrontend } from './english.js';
export type GetBytes = (url: string) => Promise<Uint8Array>;
export interface FrontendUrls {
    /** Directory holding this package's assets/ files. */
    assets: string;
    /** The model repository's g2p/g2p_bart_en_us/ directory. */
    bart: string;
}
export declare function loadEnglishFrontend(get: GetBytes, urls: FrontendUrls, vocab: Readonly<Record<string, number>>): Promise<EnglishFrontend>;
