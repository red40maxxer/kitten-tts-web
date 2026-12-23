// Port of kittenml kittentts2_tiny/frontend (English): tts_norm -> misaki -> CMUdict -> BART -> FOLD -> vocab,
// and the sentence chunking of front_end().
import { normalize } from './normalize.js';
import { G2P, Lexicon } from './misaki.js';
export const MAX_PHON = 350;
const SENT_MULTI = /(?<=[.!?…।])\s+|(?<=[。！？])/u;
const INITIAL_END = /(?:^|\s)[A-Za-z]\.$/;
const ONLY_INITIALS = /^(?:[A-Za-z]\.\s*)+$/;
const INITIAL_START = /^[A-Za-z]\./;
const ABBREV_END = /(?:^|\s)(?:[b-df-hj-np-tv-z]+|etc|al|approx|misc|eg|ie|cf|ca|op|cit|ed|eds|vol|no|fig|ch|sec|art|par|est|tel|ext)\.$/i;
function splitSentences(text) {
    const out = [];
    for (const raw of text.split(SENT_MULTI)) {
        const part = raw.trim();
        if (!part)
            continue;
        const prev = out[out.length - 1];
        const startsLower = /^\p{Ll}/u.test(part);
        const join = prev !== undefined && ((INITIAL_END.test(prev) && (INITIAL_START.test(part) || startsLower || ONLY_INITIALS.test(prev)))
            || (prev.endsWith('...') && startsLower)
            || (ABBREV_END.test(prev) && startsLower));
        if (join)
            out[out.length - 1] = `${prev} ${part}`;
        else
            out.push(part);
    }
    return out;
}
const FOLD = Object.entries({
    '\u032a': '', '\u0329': '', '\u030d': '', '\u032f': '', '\u026d': 'l', '\u026b': 'l', '\u0275': '\u00f8',
    '\u03b5': '\u025b', '\u0005': '', '\u0006': '', '\u0007': '', '\u0008': '', '{': '', '}': '', '[': '', ']': '',
    '\u00bf': '', '\u00a1': '', '\u202f': ' ',
});
export class EnglishFrontend {
    lexicon;
    tagger;
    vocab;
    loadFallback;
    fallback = null;
    loading = null;
    constructor(assets) {
        this.lexicon = new Lexicon(assets.gold, assets.silver);
        this.tagger = assets.tagger;
        this.vocab = new Set(Object.keys(assets.vocab).filter((k) => k !== '\u0289'));
        this.loadFallback = assets.loadFallback;
    }
    async ensureFallback() {
        this.loading ??= this.loadFallback().then((f) => (this.fallback = f), (e) => {
            this.loading = null;
            throw e;
        });
        return this.loading;
    }
    /** One G2P pass over tagged tokens; null if it needs the fallback and that is not loaded yet. */
    pass(tokens) {
        let missing = false;
        const fb = this.fallback;
        const g2p = new G2P(this.lexicon, fb ? fb.call : () => {
            missing = true;
            return [null, null];
        });
        const raw = g2p.phonemize(tokens).phonemes;
        if (missing)
            return null;
        let ps = raw.trim();
        for (const [src, dst] of FOLD)
            if (ps.includes(src))
                ps = ps.replaceAll(src, dst);
        return [...ps].filter((c) => this.vocab.has(c)).join('');
    }
    async phonemizeTokens(tokens) {
        const first = this.pass(tokens);
        if (first !== null)
            return first;
        await this.ensureFallback();
        return this.pass(tokens);
    }
    async g2p(text, normalise = true) {
        const t = normalise ? normalize(text) : text;
        return { text: t, phonemes: await this.phonemizeTokens(this.tagger.tag(t.trimStart())) };
    }
    /**
     * text -> phoneme chunks of at most MAX_PHON symbols, yielded incrementally in 'sentence' mode.
     * 'model' reproduces kittenml exactly: the whole text in one chunk when it fits, else sentences packed into
     * chunks. 'sentence' makes every sentence its own chunk (earlier first audio, smaller inference peak).
     */
    async *phonemizeStream(text, split = 'model') {
        if (split === 'sentence') {
            for (const sent of splitSentences(normalize(text ?? ''))) {
                for (const ps of wrap((await this.g2p(sent, false)).phonemes))
                    if (ps)
                        yield ps;
            }
            return;
        }
        const whole = await this.g2p(text ?? '');
        if (whole.phonemes.length <= MAX_PHON) {
            if (whole.phonemes)
                yield whole.phonemes;
            return;
        }
        let cur = '';
        for (const sent of whole.text.split(SENT_MULTI)) {
            if (!sent.trim())
                continue;
            for (const ps of wrap((await this.g2p(sent, false)).phonemes)) {
                if (cur && cur.length + 1 + ps.length > MAX_PHON) {
                    yield cur;
                    cur = ps;
                }
                else
                    cur = `${cur} ${ps}`.trim();
            }
        }
        if (cur)
            yield cur;
    }
    async phonemize(text, split = 'model') {
        const chunks = [];
        for await (const c of this.phonemizeStream(text, split))
            chunks.push(c);
        return chunks;
    }
}
function* wrap(ps) {
    while (ps.length > MAX_PHON) {
        const space = ps.lastIndexOf(' ', MAX_PHON - 1);
        const cut = space > 0 ? space : MAX_PHON;
        yield ps.slice(0, cut);
        ps = ps.slice(cut).trim();
    }
    if (ps)
        yield ps;
}
