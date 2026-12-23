import { gunzip, parseSafetensors } from '../assets.js';
import { BartG2P } from './bart.js';
import { EnglishFrontend } from './english.js';
import { Fallback } from './fallback.js';
import { SortedDict } from './lexicon.js';
import { SpacyTagger } from './spacy.js';
const join = (base, file) => new URL(file, base.endsWith('/') ? base : base + '/').href;
const json = (bytes) => JSON.parse(new TextDecoder().decode(bytes));
export async function loadEnglishFrontend(get, urls, vocab) {
    const gz = async (f) => gunzip(await get(join(urls.assets, f)));
    const [gold, silver, spacyCfg, spacyWeights] = await Promise.all([
        gz('us_gold.tsv.gz'), gz('us_silver.tsv.gz'), gz('spacy_en_sm.json.gz'), get(join(urls.assets, 'spacy_en_sm.safetensors')),
    ]);
    const tagger = new SpacyTagger(json(spacyCfg), parseSafetensors(spacyWeights));
    const loadFallback = async () => {
        const [cmu, cfg, weights] = await Promise.all([
            gz('cmu_us.tsv.gz'), get(join(urls.bart, 'config.json')), get(join(urls.bart, 'model.safetensors')),
        ]);
        return new Fallback(new SortedDict(cmu), new BartG2P(json(cfg), parseSafetensors(weights)));
    };
    return new EnglishFrontend({ tagger, gold: new SortedDict(gold), silver: new SortedDict(silver), vocab, loadFallback });
}
