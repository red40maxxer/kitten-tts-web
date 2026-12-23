import { gunzip, parseSafetensors } from '../assets.js';
import { BartG2P, type BartConfig } from './bart.js';
import { EnglishFrontend } from './english.js';
import { Fallback } from './fallback.js';
import { SortedDict } from './lexicon.js';
import { SpacyTagger, type SpacyConfig } from './spacy.js';

export type GetBytes = (url: string) => Promise<Uint8Array>;

export interface FrontendUrls {
  /** Directory holding this package's assets/ files. */
  assets: string;
  /** The model repository's g2p/g2p_bart_en_us/ directory. */
  bart: string;
}

const join = (base: string, file: string): string => new URL(file, base.endsWith('/') ? base : base + '/').href;
const json = <T>(bytes: Uint8Array): T => JSON.parse(new TextDecoder().decode(bytes)) as T;

export async function loadEnglishFrontend(get: GetBytes, urls: FrontendUrls,
  vocab: Readonly<Record<string, number>>): Promise<EnglishFrontend> {
  const gz = async (f: string): Promise<Uint8Array> => gunzip(await get(join(urls.assets, f)));
  const [gold, silver, spacyCfg, spacyWeights] = await Promise.all([
    gz('us_gold.tsv.gz'), gz('us_silver.tsv.gz'), gz('spacy_en_sm.json.gz'), get(join(urls.assets, 'spacy_en_sm.safetensors')),
  ]);
  const tagger = new SpacyTagger(json<SpacyConfig>(spacyCfg), parseSafetensors(spacyWeights));
  const loadFallback = async (): Promise<Fallback> => {
    const [cmu, cfg, weights] = await Promise.all([
      gz('cmu_us.tsv.gz'), get(join(urls.bart, 'config.json')), get(join(urls.bart, 'model.safetensors')),
    ]);
    return new Fallback(new SortedDict(cmu), new BartG2P(json<BartConfig>(cfg), parseSafetensors(weights)));
  };
  return new EnglishFrontend({ tagger, gold: new SortedDict(gold), silver: new SortedDict(silver), vocab, loadFallback });
}
