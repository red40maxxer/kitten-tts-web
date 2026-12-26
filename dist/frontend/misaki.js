// Port of misaki 0.9.4 en.py (US English, trf=False): lexicon lookup, stress rules and the token merging
// around it. spaCy's tokens and Penn tags come from spacy.ts.
import { num2words } from './num2words.js';
const NONE = [null, null];
const PRIMARY = 'ˈ', SECONDARY = 'ˌ', STRESSES = 'ˌˈ';
const DIPHTHONGS = new Set('AIOQWYʤʧ');
const VOWELS = new Set('AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ');
const CONSONANTS = new Set('bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ');
const US_TAUS = new Set('AIOWYiuæɑəɛɪɹʊʌ');
const SUBTOKEN_JUNKS = new Set("',-._‘’/");
const PUNCTS = new Set(';:,.!?—…"“”');
const NON_QUOTE_PUNCTS = new Set(';:,.!?—…');
const PUNCT_TAGS = new Set(['.', ',', '-LRB-', '-RRB-', '``', '""', "''", ':', '$', '#', 'NFP']);
const PUNCT_TAG_PHONEMES = {
    '-LRB-': '(', '-RRB-': ')', '``': '“', '""': '”', "''": '”',
};
const CURRENCIES = {
    $: ['dollar', 'cent'], '£': ['pound', 'pence'], '€': ['euro', 'cent'],
};
const ORDINALS = new Set(['st', 'nd', 'rd', 'th']);
const NUMBER_SUFFIXES = ['ing', "'d", 'ed', "'s", 'st', 'nd', 'rd', 'th', 's'];
const ADD_SYMBOLS = { '.': 'dot', '/': 'slash' };
const SYMBOLS = { '%': 'percent', '&': 'and', '+': 'plus', '@': 'at' };
const SUBTOKEN_REGEX = /^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|['‘’]{2,}|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|[^-_\p{L}'‘’\d]|['‘’]+$/gu;
const isAlpha = (s) => /^\p{L}+$/u.test(s);
const isDigit = (s) => /^[0-9]+$/.test(s);
const isLower = (s) => s === s.toLowerCase();
const isUpper = (s) => s === s.toUpperCase();
const isCasedUpper = (s) => s === s.toUpperCase() && s !== s.toLowerCase();
const capitalize = (s) => s.charAt(0).toUpperCase() + s.slice(1).toLowerCase();
const isLexiconChars = (s) => /^[-'A-Za-z]*$/.test(s);
const hasAny = (s, set) => [...s].some((c) => set.has(c));
export function subtokenize(word) {
    return word.match(SUBTOKEN_REGEX) ?? [];
}
export function applyStress(ps, stress) {
    if (ps === null || stress === null)
        return ps;
    const restress = (p) => {
        const chars = [...p];
        const keyed = chars.map((c, i) => {
            if (!STRESSES.includes(c))
                return [i, c];
            let j = i;
            while (j < chars.length && !VOWELS.has(chars[j]))
                j++;
            return [j - 0.5, c];
        });
        keyed.sort((a, b) => a[0] - b[0] || (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
        return keyed.map(([, c]) => c).join('');
    };
    const noStress = !ps.includes(PRIMARY) && !ps.includes(SECONDARY);
    if (stress < -1)
        return ps.replaceAll(PRIMARY, '').replaceAll(SECONDARY, '');
    if (stress === -1 || ((stress === 0 || stress === -0.5) && ps.includes(PRIMARY))) {
        return ps.replaceAll(SECONDARY, '').replaceAll(PRIMARY, SECONDARY);
    }
    if ((stress === 0 || stress === 0.5 || stress === 1) && noStress) {
        return hasAny(ps, VOWELS) ? restress(SECONDARY + ps) : ps;
    }
    if (stress >= 1 && !ps.includes(PRIMARY) && ps.includes(SECONDARY))
        return ps.replaceAll(SECONDARY, PRIMARY);
    if (stress > 1 && noStress)
        return hasAny(ps, VOWELS) ? restress(PRIMARY + ps) : ps;
    return ps;
}
const stressWeight = (ps) => [...ps].reduce((n, c) => n + (DIPHTHONGS.has(c) ? 2 : 1), 0);
function parentTag(tag) {
    if (tag === null)
        return tag;
    if (tag.startsWith('VB'))
        return 'VERB';
    if (tag.startsWith('NN'))
        return 'NOUN';
    if (tag.startsWith('ADV') || tag.startsWith('RB'))
        return 'ADV';
    if (tag.startsWith('ADJ') || tag.startsWith('JJ'))
        return 'ADJ';
    return tag;
}
/** misaki's dictionary pair with grow_dictionary() applied at lookup time. */
class Dict {
    raw;
    parsed = new Map();
    constructor(raw) {
        this.raw = raw;
    }
    rawGet(k) {
        const hit = this.parsed.get(k);
        if (hit !== undefined)
            return hit;
        const v = this.raw.get(k);
        if (v === undefined)
            return undefined;
        const e = v.startsWith('{') ? JSON.parse(v) : v;
        if (typeof e !== 'string')
            this.parsed.set(k, e);
        return e;
    }
    get(word) {
        const direct = this.rawGet(word);
        if (direct !== undefined || word.length < 2)
            return direct;
        if (word === capitalize(word)) {
            const k = word.toLowerCase();
            if (k !== capitalize(k))
                return this.rawGet(k);
        }
        else if (isLower(word)) {
            const k = capitalize(word);
            if (k !== word)
                return this.rawGet(k);
        }
        return undefined;
    }
    has(word) {
        return this.get(word) !== undefined;
    }
}
export class Lexicon {
    golds;
    silvers;
    capStresses = [0.5, 2];
    constructor(gold, silver) {
        this.golds = new Dict(gold);
        this.silvers = new Dict(silver);
    }
    goldStr(word, tag = 'DEFAULT') {
        const e = this.golds.get(word);
        return (typeof e === 'string' ? e : e?.[tag]) ?? '';
    }
    getNNP(word) {
        const parts = [];
        for (const c of word) {
            if (!isAlpha(c))
                continue;
            const p = this.golds.get(c.toUpperCase());
            if (typeof p !== 'string')
                return NONE;
            parts.push(p);
        }
        const ps = applyStress(parts.join(''), 0);
        const i = ps.lastIndexOf(SECONDARY);
        return [i < 0 ? ps : ps.slice(0, i) + PRIMARY + ps.slice(i + 1), 3];
    }
    getSpecialCase(word, tag, stress, ctx) {
        const ADD = ADD_SYMBOLS[word], SYM = SYMBOLS[word];
        if (tag === 'ADD' && ADD)
            return this.lookup(ADD, null, -0.5, ctx);
        if (SYM)
            return this.lookup(SYM, null, null, ctx);
        const stripped = word.replace(/^\.+|\.+$/g, '');
        if (stripped.includes('.') && isAlpha(word.replaceAll('.', ''))
            && Math.max(...word.split('.').map((s) => s.length)) < 3)
            return this.getNNP(word);
        if (word === 'a' || word === 'A')
            return [tag === 'DT' ? 'ɐ' : 'ˈA', 4];
        if (word === 'am' || word === 'Am' || word === 'AM') {
            if (tag.startsWith('NN'))
                return this.getNNP(word);
            if (ctx.futureVowel === null || word !== 'am' || (stress !== null && stress > 0))
                return [this.goldStr('am'), 4];
            return ['ɐm', 4];
        }
        if (word === 'an' || word === 'An' || word === 'AN') {
            if (word === 'AN' && tag.startsWith('NN'))
                return this.getNNP(word);
            return ['ɐn', 4];
        }
        if (word === 'I' && tag === 'PRP')
            return [`${SECONDARY}I`, 4];
        if ((word === 'by' || word === 'By' || word === 'BY') && parentTag(tag) === 'ADV')
            return ['bˈI', 4];
        if (word === 'to' || word === 'To' || (word === 'TO' && (tag === 'TO' || tag === 'IN'))) {
            return [ctx.futureVowel === null ? this.goldStr('to') : ctx.futureVowel ? 'tʊ' : 'tə', 4];
        }
        if (word === 'in' || word === 'In' || (word === 'IN' && tag !== 'NNP')) {
            return [(ctx.futureVowel === null || tag !== 'IN' ? PRIMARY : '') + 'ɪn', 4];
        }
        if (word === 'the' || word === 'The' || (word === 'THE' && tag === 'DT')) {
            return [ctx.futureVowel === true ? 'ði' : 'ðə', 4];
        }
        if (tag === 'IN' && /^vs\.?$/i.test(word))
            return this.lookup('versus', null, null, ctx);
        if (word === 'used' || word === 'Used' || word === 'USED') {
            return [this.goldStr('used', (tag === 'VBD' || tag === 'JJ') && ctx.futureTo ? 'VBD' : 'DEFAULT'), 4];
        }
        return NONE;
    }
    isKnown(word) {
        if (this.golds.has(word) || SYMBOLS[word] || this.silvers.has(word))
            return true;
        if (!isAlpha(word) || !isLexiconChars(word))
            return false;
        if (word.length === 1)
            return true;
        if (isUpper(word) && this.golds.has(word.toLowerCase()))
            return true;
        return word.slice(1) === word.slice(1).toUpperCase();
    }
    lookup(word, tag, stress, ctx) {
        let isNNP = null;
        if (isCasedUpper(word) && !this.golds.has(word)) {
            word = word.toLowerCase();
            isNNP = tag === 'NNP';
        }
        let entry = this.golds.get(word);
        let rating = 4;
        if (entry === undefined && !isNNP) {
            entry = this.silvers.get(word);
            rating = 3;
        }
        let ps = null;
        if (typeof entry === 'string')
            ps = entry;
        else if (entry) {
            let t = tag;
            if (ctx && ctx.futureVowel === null && 'None' in entry)
                t = 'None';
            else if (t === null || !(t in entry))
                t = parentTag(t);
            ps = (t !== null && t in entry ? entry[t] : entry['DEFAULT']) ?? null;
        }
        if (ps === null || (isNNP && !ps.includes(PRIMARY))) {
            const nnp = this.getNNP(word);
            if (nnp[0] !== null)
                return nnp;
        }
        return [applyStress(ps, stress), rating];
    }
    s(stem) {
        if (!stem)
            return null;
        const last = stem[stem.length - 1];
        if ('ptkfθ'.includes(last))
            return stem + 's';
        if ('szʃʒʧʤ'.includes(last))
            return stem + 'ᵻz';
        return stem + 'z';
    }
    stemS(word, tag, stress, ctx) {
        if (word.length < 3 || !word.endsWith('s'))
            return NONE;
        let stem;
        if (!word.endsWith('ss') && this.isKnown(word.slice(0, -1)))
            stem = word.slice(0, -1);
        else if ((word.endsWith("'s") || (word.length > 4 && word.endsWith('es') && !word.endsWith('ies')))
            && this.isKnown(word.slice(0, -2)))
            stem = word.slice(0, -2);
        else if (word.length > 4 && word.endsWith('ies') && this.isKnown(word.slice(0, -3) + 'y'))
            stem = word.slice(0, -3) + 'y';
        else
            return NONE;
        const [ps, rating] = this.lookup(stem, tag, stress, ctx);
        return [this.s(ps), rating];
    }
    ed(stem) {
        if (!stem)
            return null;
        const last = stem[stem.length - 1];
        if ('pkfθʃsʧ'.includes(last))
            return stem + 't';
        if (last === 'd')
            return stem + 'ᵻd';
        if (last !== 't')
            return stem + 'd';
        if (stem.length < 2)
            return stem + 'ɪd';
        if (US_TAUS.has(stem[stem.length - 2]))
            return stem.slice(0, -1) + 'ɾᵻd';
        return stem + 'ᵻd';
    }
    stemEd(word, tag, stress, ctx) {
        if (word.length < 4 || !word.endsWith('d'))
            return NONE;
        let stem;
        if (!word.endsWith('dd') && this.isKnown(word.slice(0, -1)))
            stem = word.slice(0, -1);
        else if (word.length > 4 && word.endsWith('ed') && !word.endsWith('eed') && this.isKnown(word.slice(0, -2))) {
            stem = word.slice(0, -2);
        }
        else
            return NONE;
        const [ps, rating] = this.lookup(stem, tag, stress, ctx);
        return [this.ed(ps), rating];
    }
    ing(stem) {
        if (!stem)
            return null;
        if (stem.length > 1 && stem.endsWith('t') && US_TAUS.has(stem[stem.length - 2]))
            return stem.slice(0, -1) + 'ɾɪŋ';
        return stem + 'ɪŋ';
    }
    stemIng(word, tag, stress, ctx) {
        if (word.length < 5 || !word.endsWith('ing'))
            return NONE;
        let stem;
        if (word.length > 5 && this.isKnown(word.slice(0, -3)))
            stem = word.slice(0, -3);
        else if (this.isKnown(word.slice(0, -3) + 'e'))
            stem = word.slice(0, -3) + 'e';
        else if (word.length > 5 && /([bcdgklmnprstvxz])\1ing$|cking$/.test(word) && this.isKnown(word.slice(0, -4))) {
            stem = word.slice(0, -4);
        }
        else
            return NONE;
        const [ps, rating] = this.lookup(stem, tag, stress, ctx);
        return [this.ing(ps), rating];
    }
    getWord(word, tag, stress, ctx) {
        const special = this.getSpecialCase(word, tag, stress, ctx);
        if (special[0] !== null)
            return special;
        const wl = word.toLowerCase();
        if (word.length > 1 && isAlpha(word.replaceAll("'", '')) && word !== wl && (tag !== 'NNP' || word.length > 7)
            && !this.golds.has(word) && !this.silvers.has(word)
            && (isUpper(word) || word.slice(1) === word.slice(1).toLowerCase())
            && (this.golds.has(wl) || this.silvers.has(wl)
                || [this.stemS, this.stemEd, this.stemIng].some((fn) => fn.call(this, wl, tag, stress, ctx)[0]))) {
            word = wl;
        }
        if (this.isKnown(word))
            return this.lookup(word, tag, stress, ctx);
        if (word.endsWith("s'") && this.isKnown(word.slice(0, -2) + "'s"))
            return this.lookup(word.slice(0, -2) + "'s", tag, stress, ctx);
        if (word.endsWith("'") && this.isKnown(word.slice(0, -1)))
            return this.lookup(word.slice(0, -1), tag, stress, ctx);
        const s = this.stemS(word, tag, stress, ctx);
        if (s[0] !== null)
            return s;
        const ed = this.stemEd(word, tag, stress, ctx);
        if (ed[0] !== null)
            return ed;
        const ing = this.stemIng(word, tag, stress ?? 0.5, ctx);
        return ing[0] !== null ? ing : NONE;
    }
    static isNumber(word, isHead) {
        if (![...word].some(isDigit))
            return false;
        for (const s of NUMBER_SUFFIXES) {
            if (word.endsWith(s)) {
                word = word.slice(0, -s.length);
                break;
            }
        }
        return [...word].every((c, i) => isDigit(c) || c === ',' || c === '.' || (isHead && i === 0 && c === '-'));
    }
    getNumber(word, currency, isHead, numFlags) {
        const m = /[a-z']+$/.exec(word);
        const suffix = m ? m[0] : null;
        if (suffix)
            word = word.slice(0, -suffix.length);
        const result = [];
        const push = (r) => {
            result.push([r[0] ?? '', r[1] ?? 0]);
        };
        if (word.startsWith('-')) {
            push(this.lookup('minus', null, null, null));
            word = word.slice(1);
        }
        const extend = (num, first = true, escape = false) => {
            const splits = (escape ? String(num) : num2words(BigInt(num))).split(/[^a-z]+/);
            splits.forEach((w, i) => {
                if (w !== 'and' || numFlags.includes('&')) {
                    if (first && i === 0 && splits.length > 1 && w === 'one' && numFlags.includes('a'))
                        result.push(['ə', 4]);
                    else
                        push(this.lookup(w, null, w === 'point' ? -2 : null, null));
                }
                else if (w === 'and' && numFlags.includes('n') && result.length) {
                    const last = result[result.length - 1];
                    result[result.length - 1] = [last[0] + 'ən', last[1]];
                }
            });
        };
        const cur = currency !== null ? CURRENCIES[currency] : undefined;
        if (isDigit(word) && suffix !== null && ORDINALS.has(suffix)) {
            extend(num2words(BigInt(word), 'ordinal'), true, true);
        }
        else if (!result.length && word.length === 4 && !cur && isDigit(word)) {
            extend(num2words(Number(word), 'year'), true, true);
        }
        else if (!isHead && !word.includes('.')) {
            const num = word.replaceAll(',', '');
            if (num[0] === '0' || num.length > 3)
                for (const n of num)
                    extend(n, false);
            else if (num.length === 3 && !num.endsWith('00')) {
                extend(num[0]);
                if (num[1] === '0') {
                    push(this.lookup('O', null, -2, null));
                    extend(num[2], false);
                }
                else
                    extend(num.slice(1), false);
            }
            else
                extend(num);
        }
        else if ((word.split('.').length - 1) > 1 || !isHead) {
            let first = true;
            for (const num of word.replaceAll(',', '').split('.')) {
                if (!num) { /* skip */ }
                else if (num[0] === '0' || (num.length !== 2 && [...num.slice(1)].some((n) => n !== '0'))) {
                    for (const n of num)
                        extend(n, false);
                }
                else
                    extend(num, first);
                first = false;
            }
        }
        else if (cur && (!word.includes('.') || (word.split('.').length === 2 && word.split('.')[1].length < 3))) {
            let pairs = word.replaceAll(',', '').split('.').slice(0, 2).map((n, i) => [n ? Number(n) : 0, cur[i]]);
            if (pairs.length > 1) {
                if (pairs[1][0] === 0)
                    pairs = pairs.slice(0, 1);
                else if (pairs[0][0] === 0)
                    pairs = pairs.slice(1);
            }
            pairs.forEach(([num, unit], i) => {
                if (i > 0)
                    push(this.lookup('and', null, null, null));
                extend(num, i === 0);
                push(Math.abs(num) !== 1 && unit !== 'pence' ? this.stemS(unit + 's', null, null, null) : this.lookup(unit, null, null, null));
            });
        }
        else {
            let w;
            if (isDigit(word))
                w = num2words(BigInt(word));
            else if (!word.includes('.'))
                w = num2words(BigInt(word.replaceAll(',', '')), suffix && ORDINALS.has(suffix) ? 'ordinal' : 'cardinal');
            else {
                const plain = word.replaceAll(',', '');
                w = plain[0] === '.' ? 'point ' + [...plain.slice(1)].map((n) => num2words(Number(n))).join(' ')
                    : num2words(parseFloat(plain));
            }
            extend(w, true, true);
        }
        if (!result.length)
            return NONE;
        const ps = result.map(([p]) => p).join(' ');
        const rating = Math.min(...result.map(([, r]) => r));
        if (suffix === 's' || suffix === "'s")
            return [this.s(ps), rating];
        if (suffix === 'ed' || suffix === "'d")
            return [this.ed(ps), rating];
        if (suffix === 'ing')
            return [this.ing(ps), rating];
        return [ps, rating];
    }
    appendCurrency(ps, currency) {
        const cur = currency !== null ? CURRENCIES[currency] : undefined;
        if (!cur)
            return ps;
        const word = this.stemS(cur[0] + 's', null, null, null)[0];
        return word ? `${ps} ${word}` : ps;
    }
    call(tk, ctx) {
        const word = (tk.alias ?? tk.text).replaceAll('‘', "'").replaceAll('’', "'").normalize('NFKC');
        const stress = isLower(word) ? null : this.capStresses[isUpper(word) ? 1 : 0];
        const [ps, rating] = this.getWord(word, tk.tag, stress, ctx);
        if (ps !== null)
            return [applyStress(this.appendCurrency(ps, tk.currency), tk.stress), rating];
        if (Lexicon.isNumber(word, tk.isHead)) {
            let num;
            try {
                num = this.getNumber(word, tk.currency, tk.isHead, tk.numFlags);
            }
            catch {
                return NONE; // too big for num2words (Python raises): the fallback reads it digit by digit
            }
            return [applyStress(num[0], tk.stress), num[1]];
        }
        return NONE;
    }
}
function newToken(t) {
    return { ...t, phonemes: null, isHead: true, alias: null, stress: null, currency: null, numFlags: '',
        prespace: false, rating: null };
}
function mergeTokens(tokens, unk = null) {
    const stress = new Set(tokens.map((t) => t.stress).filter((s) => s !== null));
    const currency = tokens.map((t) => t.currency).filter((c) => c !== null);
    let phonemes = null;
    if (unk !== null) {
        phonemes = '';
        for (const tk of tokens) {
            if (tk.prespace && phonemes && !/\s$/u.test(phonemes) && tk.phonemes)
                phonemes += ' ';
            phonemes += tk.phonemes ?? unk;
        }
    }
    const weight = (s) => [...s].reduce((n, c) => n + (c === c.toLowerCase() ? 1 : 2), 0);
    let best = tokens[0];
    for (const t of tokens)
        if (weight(t.text) > weight(best.text))
            best = t;
    const last = tokens[tokens.length - 1];
    return {
        text: tokens.slice(0, -1).map((t) => t.text + t.whitespace).join('') + last.text,
        tag: best.tag,
        whitespace: last.whitespace,
        phonemes,
        isHead: tokens[0].isHead,
        alias: null,
        stress: stress.size === 1 ? [...stress][0] : null,
        currency: currency.length ? currency.sort().at(-1) : null,
        numFlags: [...new Set(tokens.flatMap((t) => [...t.numFlags]))].sort().join(''),
        prespace: tokens[0].prespace,
        rating: tokens.some((t) => t.rating === null) ? null : Math.min(...tokens.map((t) => t.rating)),
    };
}
function retokenize(tokens) {
    const words = [];
    let currency = null;
    tokens.forEach((token, i) => {
        const tks = token.alias === null && token.phonemes === null
            ? subtokenize(token.text).map((t) => ({ ...token, text: t, whitespace: '', isHead: true, prespace: false,
                currency: null, rating: null }))
            : [token];
        if (!tks.length)
            return;
        tks[tks.length - 1].whitespace = token.whitespace;
        tks.forEach((tk, j) => {
            if (tk.alias !== null || tk.phonemes !== null) {
                // already resolved
            }
            else if (tk.tag === '$' && CURRENCIES[tk.text]) {
                currency = tk.text;
                tk.phonemes = '';
                tk.rating = 4;
            }
            else if (tk.tag === ':' && (tk.text === '-' || tk.text === '–')) {
                tk.phonemes = '—';
                tk.rating = 3;
            }
            else if (PUNCT_TAGS.has(tk.tag) && ![...tk.text].every((c) => /[a-z]/.test(c.toLowerCase()))) {
                tk.phonemes = PUNCT_TAG_PHONEMES[tk.tag] ?? [...tk.text].filter((c) => PUNCTS.has(c)).join('');
                tk.rating = 4;
            }
            else if (currency !== null) {
                if (tk.tag !== 'CD')
                    currency = null;
                else if (j + 1 === tks.length && (i + 1 === tokens.length || tokens[i + 1].tag !== 'CD'))
                    tk.currency = currency;
            }
            else if (j > 0 && j < tks.length - 1 && tk.text === '2'
                && isAlpha(tks[j - 1].text.slice(-1) + tks[j + 1].text.charAt(0))) {
                tk.alias = 'to';
            }
            const prev = words[words.length - 1];
            if (tk.alias !== null || tk.phonemes !== null)
                words.push(tk);
            else if (Array.isArray(prev) && !prev[prev.length - 1].whitespace) {
                tk.isHead = false;
                prev.push(tk);
            }
            else
                words.push(tk.whitespace ? tk : [tk]);
        });
    });
    return words.map((w) => (Array.isArray(w) && w.length === 1 ? w[0] : w));
}
function tokenContext(ctx, ps, token) {
    let vowel = ctx.futureVowel;
    if (ps) {
        for (const c of ps) {
            if (VOWELS.has(c) || CONSONANTS.has(c) || NON_QUOTE_PUNCTS.has(c)) {
                vowel = NON_QUOTE_PUNCTS.has(c) ? null : VOWELS.has(c);
                break;
            }
        }
    }
    const futureTo = token.text === 'to' || token.text === 'To' || (token.text === 'TO' && (token.tag === 'TO' || token.tag === 'IN'));
    return { futureVowel: vowel, futureTo };
}
function resolveTokens(tokens) {
    const text = tokens.slice(0, -1).map((t) => t.text + t.whitespace).join('') + tokens[tokens.length - 1].text;
    const classes = new Set([...text].filter((c) => !SUBTOKEN_JUNKS.has(c)).map((c) => (isAlpha(c) ? 0 : isDigit(c) ? 1 : 2)));
    const prespace = text.includes(' ') || text.includes('/') || classes.size > 1;
    tokens.forEach((tk, i) => {
        if (tk.phonemes === null) {
            if (i === tokens.length - 1 && NON_QUOTE_PUNCTS.has(tk.text)) {
                tk.phonemes = tk.text;
                tk.rating = 3;
            }
            else if ([...tk.text].every((c) => SUBTOKEN_JUNKS.has(c))) {
                tk.phonemes = '';
                tk.rating = 3;
            }
        }
        else if (i > 0)
            tk.prespace = prespace;
    });
    if (prespace)
        return;
    let indices = [];
    tokens.forEach((tk, i) => {
        if (tk.phonemes)
            indices.push([tk.phonemes.includes(PRIMARY) ? 1 : 0, stressWeight(tk.phonemes), i]);
    });
    if (indices.length === 2 && tokens[indices[0][2]].text.length === 1) {
        const tk = tokens[indices[1][2]];
        tk.phonemes = applyStress(tk.phonemes, -0.5);
        return;
    }
    if (indices.length < 2 || indices.reduce((n, [b]) => n + b, 0) <= (indices.length + 1) >> 1)
        return;
    indices = indices.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]).slice(0, indices.length >> 1);
    for (const [, , i] of indices)
        tokens[i].phonemes = applyStress(tokens[i].phonemes, -0.5);
}
export class G2P {
    lexicon;
    fallback;
    unk;
    constructor(lexicon, fallback, unk = '') {
        this.lexicon = lexicon;
        this.fallback = fallback;
        this.unk = unk;
    }
    /** Tagged tokens of the text (spaCy's tokenizer + tagger in misaki) -> phoneme string. */
    phonemize(tagged) {
        const words = retokenize(tagged.map(newToken));
        let ctx = { futureVowel: null, futureTo: false };
        for (let wi = words.length - 1; wi >= 0; wi--) {
            const w = words[wi];
            if (!Array.isArray(w)) {
                if (w.phonemes === null)
                    [w.phonemes, w.rating] = this.lexicon.call(w, ctx);
                if (w.phonemes === null)
                    [w.phonemes, w.rating] = this.fallback(w);
                ctx = tokenContext(ctx, w.phonemes, w);
                continue;
            }
            let left = 0, right = w.length, shouldFallback = false;
            while (left < right) {
                const span = w.slice(left, right);
                const tk = span.some((t) => t.alias !== null || t.phonemes !== null) ? null : mergeTokens(span);
                const [ps, rating] = tk === null ? NONE : this.lexicon.call(tk, ctx);
                if (ps !== null) {
                    w[left].phonemes = ps;
                    w[left].rating = rating;
                    for (const x of w.slice(left + 1, right))
                        x.phonemes = '';
                    ctx = tokenContext(ctx, ps, tk);
                    right = left;
                    left = 0;
                }
                else if (left + 1 < right) {
                    left++;
                }
                else {
                    right--;
                    const t = w[right];
                    if (t.phonemes === null) {
                        if ([...t.text].every((c) => SUBTOKEN_JUNKS.has(c))) {
                            t.phonemes = '';
                            t.rating = 3;
                        }
                        else {
                            shouldFallback = true;
                            break;
                        }
                    }
                    left = 0;
                }
            }
            if (shouldFallback) {
                const [ps, rating] = this.fallback(mergeTokens(w));
                w[0].phonemes = ps;
                w[0].rating = rating;
                for (const x of w.slice(1)) {
                    x.phonemes = '';
                    x.rating = rating;
                }
            }
            else
                resolveTokens(w);
        }
        const tokens = words.map((w) => (Array.isArray(w) ? mergeTokens(w, this.unk) : w));
        for (const tk of tokens)
            if (tk.phonemes)
                tk.phonemes = tk.phonemes.replaceAll('ɾ', 'T').replaceAll('ʔ', 't');
        return { phonemes: tokens.map((t) => (t.phonemes ?? this.unk) + t.whitespace).join(''), tokens };
    }
}
