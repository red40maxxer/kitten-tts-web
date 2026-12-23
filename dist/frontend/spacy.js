const M64 = (1n << 64n) - 1n;
const encoder = new TextEncoder();
export function hashString(s) {
    const data = encoder.encode(s);
    const m = 0xc6a4a7935bd1e995n, len = data.length;
    let h = (1n ^ (BigInt(len) * m)) & M64;
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const blocks = len >> 3;
    for (let i = 0; i < blocks; i++) {
        let k = view.getBigUint64(i * 8, true);
        k = (k * m) & M64;
        k ^= k >> 47n;
        k = (k * m) & M64;
        h ^= k;
        h = (h * m) & M64;
    }
    const rest = len & 7;
    if (rest) {
        for (let i = rest - 1; i >= 0; i--)
            h ^= BigInt(data[blocks * 8 + i]) << BigInt(8 * i);
        h = (h * m) & M64;
    }
    h ^= h >> 47n;
    h = (h * m) & M64;
    h ^= h >> 47n;
    return h;
}
function fmix64(k) {
    k ^= k >> 33n;
    k = (k * 0xff51afd7ed558ccdn) & M64;
    k ^= k >> 33n;
    k = (k * 0xc4ceb9fe1a85ec53n) & M64;
    return k ^ (k >> 33n);
}
/** thinc's MurmurHash3_x86_128_uint64 -> 4 uint32 keys. */
export function hashKeys(val, seed) {
    let h1 = (val * 0x87c37b91114253d5n) & M64;
    h1 = ((h1 << 31n) | (h1 >> 33n)) & M64;
    h1 = (h1 * 0x4cf5ad432745937fn) & M64;
    const s = BigInt(seed);
    h1 ^= s ^ 8n;
    let h2 = s ^ 8n;
    h1 = (h1 + h2) & M64;
    h2 = (h2 + h1) & M64;
    h1 = fmix64(h1);
    h2 = fmix64(h2);
    h1 = (h1 + h2) & M64;
    h2 = (h2 + h1) & M64;
    return [Number(h1 & 0xffffffffn), Number(h1 >> 32n), Number(h2 & 0xffffffffn), Number(h2 >> 32n)];
}
const isAlphaChar = (c) => /\p{L}/u.test(c);
const isUpperChar = (c) => c !== c.toLowerCase() && c === c.toUpperCase();
export function wordShape(text) {
    const chars = Array.from(text);
    if (chars.length >= 100)
        return 'LONG';
    let shape = '', last = '', seq = 0;
    for (const c of chars) {
        const s = isAlphaChar(c) ? (isUpperChar(c) ? 'X' : 'x') : /\p{Nd}/u.test(c) ? 'd' : c;
        if (s === last)
            seq++;
        else {
            seq = 0;
            last = s;
        }
        if (seq < 4)
            shape += s;
    }
    return shape;
}
export class SpacyTagger {
    prefix;
    suffix;
    infix;
    url;
    rules;
    matcher;
    lexemeNorm;
    baseNorms;
    symbols;
    labels;
    seeds;
    embeds;
    layers;
    softW;
    softB;
    width;
    hashCache = new Map();
    constructor(cfg, tensors) {
        this.prefix = new RegExp(cfg.prefix, 'u');
        this.suffix = new RegExp(cfg.suffix, 'u');
        this.infix = new RegExp(cfg.infix, 'gu');
        this.url = new RegExp(cfg.url, 'u');
        this.rules = new Map(Object.entries(cfg.rules));
        const byFirst = new Map();
        for (const orths of Object.values(cfg.matcher)) {
            const list = byFirst.get(orths[0]) ?? [];
            list.push(orths);
            byFirst.set(orths[0], list);
        }
        this.matcher = byFirst;
        this.lexemeNorm = new Map(Object.entries(cfg.lexeme_norm));
        this.baseNorms = new Map(Object.entries(cfg.base_norms));
        this.symbols = new Map(Object.entries(cfg.symbols).map(([k, v]) => [k, BigInt(v)]));
        this.labels = cfg.labels;
        this.seeds = cfg.seeds;
        const get = (k) => {
            const t = tensors.get(k);
            if (!t)
                throw new Error(`spaCy weights lack ${k}`);
            return t;
        };
        this.embeds = cfg.seeds.map((_, i) => get(`embed.${i}`));
        this.softB = get('softmax.b');
        this.softW = get('softmax.W');
        this.width = this.softW.length / this.softB.length;
        this.layers = [0, 1, 2, 3, 4].map((i) => {
            const W = get(`maxout.${i}.W`), b = get(`maxout.${i}.b`);
            const nO = this.width, nP = b.length / nO;
            return { W, b, G: get(`ln.${i}.G`), g: get(`ln.${i}.b`), nO, nP, nI: W.length / (nO * nP) };
        });
    }
    findPrefix(s) {
        const m = this.prefix.exec(s);
        return m ? m[0].length : 0;
    }
    findSuffix(s) {
        const m = this.suffix.exec(s);
        return m ? m[0].length : 0;
    }
    special(s, out) {
        const rule = this.rules.get(s);
        if (!rule)
            return false;
        for (const [orth, norm] of rule)
            out.push({ text: orth, norm, spacy: false });
        return true;
    }
    splitAffixes(s, prefixes, suffixes) {
        let lastSize = -1;
        while (s && s.length !== lastSize) {
            if (this.rules.has(s))
                break;
            lastSize = s.length;
            const preLen = this.findPrefix(s);
            let prefix = '', minusPre = '', suffix = '', minusSuf = '';
            if (preLen) {
                prefix = s.slice(0, preLen);
                minusPre = s.slice(preLen);
                if (minusPre && this.rules.has(minusPre)) {
                    prefixes.push(prefix);
                    return minusPre;
                }
            }
            const sufLen = this.findSuffix(s.slice(preLen));
            if (sufLen) {
                suffix = s.slice(s.length - sufLen);
                minusSuf = s.slice(0, s.length - sufLen);
                if (minusSuf && this.rules.has(minusSuf)) {
                    suffixes.push(suffix);
                    return minusSuf;
                }
            }
            if (preLen && sufLen && preLen + sufLen <= s.length) {
                s = s.slice(preLen, s.length - sufLen);
                prefixes.push(prefix);
                suffixes.push(suffix);
            }
            else if (preLen) {
                s = minusPre;
                prefixes.push(prefix);
            }
            else if (sufLen) {
                s = minusSuf;
                suffixes.push(suffix);
            }
            if (this.rules.has(s))
                break;
        }
        return s;
    }
    tokenizeSpan(span, out) {
        if (this.special(span, out))
            return;
        const prefixes = [], suffixes = [];
        const s = this.splitAffixes(span, prefixes, suffixes);
        const push = (text) => {
            out.push({ text, norm: null, spacy: false });
        };
        prefixes.forEach(push);
        if (s && !this.special(s, out)) {
            if (this.url.test(s))
                push(s);
            else {
                let start = 0;
                for (const m of s.matchAll(this.infix)) {
                    const a = m.index, b = a + m[0].length;
                    if (a === 0)
                        continue;
                    if (a !== start)
                        push(s.slice(start, a));
                    if (a !== b)
                        push(s.slice(a, b));
                    start = b;
                }
                if (start < s.length)
                    push(s.slice(start));
            }
        }
        for (let i = suffixes.length - 1; i >= 0; i--)
            push(suffixes[i]);
    }
    applySpecialCases(toks) {
        const spans = [];
        toks.forEach((t, i) => {
            for (const orths of this.matcher.get(t.text) ?? []) {
                const n = orths.length;
                let ok = i + n <= toks.length;
                for (let j = 1; j < n && ok; j++)
                    ok = toks[i + j].text === orths[j];
                if (ok)
                    spans.push([i, i + n]);
            }
        });
        if (!spans.length)
            return toks;
        spans.sort((a, b) => (b[1] - b[0]) - (a[1] - a[0]) || a[0] - b[0]);
        const seen = new Set(), keep = [];
        for (const [a, b] of spans) {
            // spaCy's _filter_special_spans also marks the tokens of spans it rejects.
            if (!seen.has(a) && !seen.has(b - 1))
                keep.push([a, b]);
            for (let i = a; i < b; i++)
                seen.add(i);
        }
        keep.sort((x, y) => x[0] - y[0]);
        const out = [];
        let i = 0;
        for (const [a, b] of keep) {
            while (i < a)
                out.push(toks[i++]);
            const text = toks.slice(a, b).map((t, k) => t.text + (t.spacy && k < b - a - 1 ? ' ' : '')).join('');
            const rule = this.rules.get(text);
            if (!rule)
                out.push(...toks.slice(a, b));
            else {
                rule.forEach(([orth, norm]) => out.push({ text: orth, norm, spacy: false }));
                out[out.length - 1].spacy = toks[b - 1].spacy;
            }
            i = b;
        }
        while (i < toks.length)
            out.push(toks[i++]);
        return out;
    }
    tokenize(text) {
        const toks = [];
        if (!text)
            return toks;
        const flush = (span) => this.tokenizeSpan(span, toks);
        let start = 0, inWs = /\s/u.test(text[0]);
        let i = 0;
        for (const uc of text) {
            if (/\s/u.test(uc) !== inWs) {
                if (start < i)
                    flush(text.slice(start, i));
                if (uc === ' ') {
                    toks[toks.length - 1].spacy = true;
                    start = i + 1;
                }
                else
                    start = i;
                inWs = !inWs;
            }
            i += uc.length;
        }
        if (start < i) {
            flush(text.slice(start));
            toks[toks.length - 1].spacy = text.endsWith(' ') && !inWs;
        }
        return this.applySpecialCases(toks);
    }
    hash(s) {
        let h = this.hashCache.get(s);
        if (h === undefined) {
            h = this.symbols.get(s) ?? hashString(s);
            if (this.hashCache.size > 50000)
                this.hashCache.clear();
            this.hashCache.set(s, h);
        }
        return h;
    }
    lexNorm(s) {
        return this.lexemeNorm.get(this.hash(s).toString(16).padStart(16, '0')) ?? this.baseNorms.get(s) ?? s.toLowerCase();
    }
    features(t) {
        const chars = Array.from(t.text);
        const isSpace = /^\s+$/u.test(t.text);
        return [
            this.hash(t.norm ?? this.lexNorm(t.text)),
            this.hash(chars.slice(0, 1).join('')),
            this.hash(chars.slice(-3).join('')),
            this.hash(wordShape(t.text)),
            t.spacy ? 1n : 0n,
            isSpace ? 1n : 0n,
        ];
    }
    maxoutLn(x, rows, l, stride = l.nI) {
        const { W, b, G, g, nO, nP, nI } = l;
        const y = new Float32Array(rows * nO);
        for (let r = 0; r < rows; r++) {
            const xo = r * stride;
            let mean = 0;
            for (let o = 0; o < nO; o++) {
                let best = -Infinity;
                for (let p = 0; p < nP; p++) {
                    const row = (o * nP + p) * nI;
                    let s0 = 0, s1 = 0, s2 = 0, s3 = 0, i = 0;
                    for (; i + 3 < nI; i += 4) {
                        s0 += x[xo + i] * W[row + i];
                        s1 += x[xo + i + 1] * W[row + i + 1];
                        s2 += x[xo + i + 2] * W[row + i + 2];
                        s3 += x[xo + i + 3] * W[row + i + 3];
                    }
                    for (; i < nI; i++)
                        s0 += x[xo + i] * W[row + i];
                    const s = b[o * nP + p] + (s0 + s1) + (s2 + s3);
                    if (s > best)
                        best = s;
                }
                y[r * nO + o] = best;
                mean += best;
            }
            mean /= nO;
            let v = 0;
            for (let o = 0; o < nO; o++)
                v += (y[r * nO + o] - mean) ** 2;
            const inv = 1 / Math.sqrt(v / nO + 1e-8);
            for (let o = 0; o < nO; o++)
                y[r * nO + o] = (y[r * nO + o] - mean) * inv * G[o] + g[o];
        }
        return y;
    }
    tagTokens(toks) {
        const n = toks.length, d = this.width, E = this.embeds.length;
        if (!n)
            return [];
        const x = new Float32Array(n * d * E);
        toks.forEach((t, r) => {
            this.features(t).forEach((id, c) => {
                const table = this.embeds[c], rows = table.length / d, o = (r * E + c) * d;
                for (const key of hashKeys(id, this.seeds[c])) {
                    const row = (key % rows) * d;
                    for (let i = 0; i < d; i++)
                        x[o + i] += table[row + i];
                }
            });
        });
        // thinc pads PAD zero rows on each side. Window layer k only needs rows [k, N - k) to reach the tokens'
        // final rows, so it never reads past the padded array.
        const PAD = this.layers.length - 1, N = n + 2 * PAD;
        const h = new Float32Array(N * d);
        h.set(this.maxoutLn(x, n, this.layers[0]), PAD * d);
        for (let k = 1; k <= PAD; k++) {
            // the window [h[r-1], h[r], h[r+1]] is contiguous in h: read it in place with a row stride of d
            const y = this.maxoutLn(h.subarray((k - 1) * d), N - 2 * k, this.layers[k], d);
            for (let i = 0, o = k * d; i < y.length; i++)
                h[o + i] += y[i];
        }
        const nL = this.softB.length, tags = [];
        for (let r = PAD; r < PAD + n; r++) {
            let best = -Infinity, arg = 0;
            for (let l = 0; l < nL; l++) {
                let s = this.softB[l];
                for (let i = 0; i < d; i++)
                    s += h[r * d + i] * this.softW[l * d + i];
                if (s > best) {
                    best = s;
                    arg = l;
                }
            }
            tags.push(this.labels[arg]);
        }
        return tags;
    }
    tag(text) {
        const toks = this.tokenize(text);
        const tags = this.tagTokens(toks);
        return toks.map((t, i) => ({ text: t.text, tag: tags[i], whitespace: t.spacy ? ' ' : '' }));
    }
}
