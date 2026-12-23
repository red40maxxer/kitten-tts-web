// SPDX-License-Identifier: LGPL-2.1-or-later
// Port of Python num2words 0.5.14 (lang_EN: cardinal, ordinal, year, float), (c) its authors. See NOTICE.
const LOW = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven',
    'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen', 'twenty'];
const MID = [['thousand', 1000n], ['hundred', 100n], ['ninety', 90n], ['eighty', 80n],
    ['seventy', 70n], ['sixty', 60n], ['fifty', 50n], ['forty', 40n], ['thirty', 30n]];
const ORDS = {
    one: 'first', two: 'second', three: 'third', four: 'fourth', five: 'fifth', six: 'sixth', seven: 'seventh',
    eight: 'eighth', nine: 'ninth', ten: 'tenth', eleven: 'eleventh', twelve: 'twelfth',
};
const CARDS = (() => {
    const lows = ['non', 'oct', 'sept', 'sext', 'quint', 'quadr', 'tr', 'b', 'm'];
    const units = ['', 'un', 'duo', 'tre', 'quattuor', 'quin', 'sex', 'sept', 'octo', 'novem'];
    const tens = ['dec', 'vigint', 'trigint', 'quadragint', 'quinquagint', 'sexagint', 'septuagint', 'octogint',
        'nonagint'];
    const gen = tens.flatMap((t) => units.map((u) => u + t)).reverse();
    const high = ['cent', ...gen, ...lows];
    const cards = [];
    let n = 3 + 3 * high.length;
    for (const w of high) {
        if (n <= 3)
            break;
        cards.push([w + 'illion', 10n ** BigInt(n)]);
        n -= 3;
    }
    cards.push(...MID);
    for (let i = 20; i >= 0; i--)
        cards.push([LOW[i], BigInt(i)]);
    return cards;
})();
const MAXVAL = 1000n * CARDS[0][1];
function splitnum(value) {
    for (const [word, elem] of CARDS) {
        if (elem > value)
            continue;
        const out = [];
        const div = value === 0n ? 1n : value / elem;
        const mod = value === 0n ? 0n : value % elem;
        out.push(div === 1n ? ['one', 1n] : splitnum(div));
        out.push([word, elem]);
        if (mod)
            out.push(splitnum(mod));
        return out;
    }
    return [];
}
function merge([ltext, lnum], [rtext, rnum]) {
    if (lnum === 1n && rnum < 100n)
        return [rtext, rnum];
    if (100n > lnum && lnum > rnum)
        return [`${ltext}-${rtext}`, lnum + rnum];
    if (lnum >= 100n && 100n > rnum)
        return [`${ltext} and ${rtext}`, lnum + rnum];
    if (rnum > lnum)
        return [`${ltext} ${rtext}`, lnum * rnum];
    return [`${ltext}, ${rtext}`, lnum + rnum];
}
const isPair = (x) => typeof x[0] === 'string';
function clean(val) {
    let out = val;
    while (val.length !== 1) {
        out = [];
        const left = val[0], right = val[1];
        if (isPair(left) && isPair(right)) {
            out.push(merge(left, right));
            if (val.length > 2)
                out.push(val.slice(2));
        }
        else {
            for (const elem of val) {
                if (isPair(elem))
                    out.push(elem);
                else
                    out.push(elem.length === 1 ? elem[0] : clean(elem));
            }
        }
        val = out;
    }
    return out[0];
}
export function cardinal(value) {
    if (typeof value === 'number' && !Number.isInteger(value))
        return cardinalFloat(value);
    let v = BigInt(value);
    let pre = '';
    if (v < 0n) {
        v = -v;
        pre = 'minus ';
    }
    if (v >= MAXVAL)
        throw new RangeError('number too big');
    return pre + clean(splitnum(v))[0];
}
export function ordinal(value) {
    const outwords = cardinal(value).split(' ');
    const lastwords = outwords[outwords.length - 1].split('-');
    let last = lastwords[lastwords.length - 1].toLowerCase();
    const known = ORDS[last];
    if (known)
        last = known;
    else
        last = (last.endsWith('y') ? last.slice(0, -1) + 'ie' : last) + 'th';
    lastwords[lastwords.length - 1] = last;
    outwords[outwords.length - 1] = lastwords.join('-');
    return outwords.join(' ');
}
export function year(value) {
    let val = Number(value);
    let suffix = '';
    if (val < 0) {
        val = -val;
        suffix = ' BC';
    }
    const high = Math.floor(val / 100), low = val % 100;
    if (high === 0 || (high % 10 === 0 && low < 10) || high >= 100)
        return cardinal(val) + suffix;
    const lowtext = low === 0 ? 'hundred' : low < 10 ? `oh-${cardinal(low)}` : cardinal(low);
    return `${cardinal(high)} ${lowtext}${suffix}`;
}
export function cardinalFloat(value) {
    const neg = value < 0 || Object.is(value, -0);
    const abs = Math.abs(value);
    const s = String(abs);
    const pre = neg ? 'minus ' : '';
    if (/e/i.test(s))
        return pre + cardinal(Math.trunc(abs));
    const dec = s.includes('.') ? s.slice(s.indexOf('.') + 1) : '';
    const out = [cardinal(Math.trunc(abs))];
    if (dec)
        out.push('point');
    for (const d of dec)
        out.push(cardinal(Number(d)));
    return pre + out.join(' ');
}
export function num2words(n, to = 'cardinal') {
    if (to === 'ordinal')
        return ordinal(n);
    if (to === 'year')
        return year(n);
    return cardinal(n);
}
