const DIGITS = 'zero one two three four five six seven eight nine'.split(' ');
const TRANSLIT = {
    ø: 'o', Ø: 'O', ß: 'ss', æ: 'ae', Æ: 'AE', œ: 'oe', Œ: 'OE', ł: 'l', Ł: 'L', đ: 'd', Đ: 'D', '’': "'",
};
const RATING = 2;
const MEMO_MAX = 10_000;
export class Fallback {
    cmu;
    bart;
    pieces;
    memo = new Map();
    constructor(cmu, bart) {
        this.cmu = cmu;
        this.bart = bart;
        const letters = [...bart.graphemes.keys()].map((c) => c.replace(/[-\\\]^]/g, '\\$&')).join('');
        this.pieces = new RegExp(`(\\d+)|([${letters}]+)|([\\s\\S])`, 'gu');
    }
    bartWord(word) {
        let ps = this.memo.get(word);
        if (ps === undefined) {
            ps = this.bart.word(word).replaceAll('ɾ', 'T').replaceAll('ʔ', 't');
            if (this.memo.size >= MEMO_MAX)
                this.memo.clear();
            this.memo.set(word, ps);
        }
        return ps;
    }
    cmuWord(word) {
        const w = word.toLowerCase();
        const hit = this.cmu.get(w);
        if (hit !== undefined)
            return hit;
        if (w.endsWith("'s")) {
            const stem = this.cmu.get(w.slice(0, -2));
            if (stem !== undefined) {
                const last = stem[stem.length - 1] ?? '';
                return stem + ('ptkfθ'.includes(last) ? 's' : 'szʃʒʧʤ'.includes(last) ? 'ᵻz' : 'z');
            }
        }
        return undefined;
    }
    word(word) {
        const ps = this.cmuWord(word);
        if (ps === undefined && word.includes('-')) {
            return word.split('-').filter(Boolean).map((p) => this.word(p)).join(' ');
        }
        return ps || this.bartWord(word);
    }
    say(text) {
        const t = [...text].map((c) => TRANSLIT[c] ?? c).join('').normalize('NFKD').replace(/\p{Mn}/gu, '');
        const out = [];
        for (const [, digits, letters] of t.matchAll(this.pieces)) {
            if (digits)
                out.push([...digits].map((d) => this.word(DIGITS[+d])).join(' '));
            else if (letters) {
                const w = letters.replace(/^['\-.]+|['\-.]+$/g, '');
                if (w)
                    out.push(this.word(w));
            }
        }
        return out.filter(Boolean).join(' ');
    }
    call = (token) => {
        const ps = this.say(token.text);
        return ps ? [ps, RATING] : [null, null];
    };
}
