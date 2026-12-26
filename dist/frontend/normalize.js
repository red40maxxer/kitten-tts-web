// Port of kittenml kittentts2_tiny/frontend/tts_norm.py. re() gives \b and \w Python's Unicode meaning.
import { cardinal, ordinal, num2words } from './num2words.js';
const W = '[\\p{L}\\p{N}_]';
const BOUND = `(?:(?<=${W})(?!${W})|(?<!${W})(?=${W}))`;
export function re(src, flags = '') {
    return new RegExp(src.replace(/\\b/g, BOUND).replace(/\\w/g, '\\p{L}\\p{N}_'), 'gu' + flags);
}
const isUpperChar = (c) => !!c && c !== c.toLowerCase() && c === c.toUpperCase();
function sub(s, rx, fn) {
    return s.replace(rx, (match, ...rest) => {
        const whole = rest[rest.length - 1];
        const offset = rest[rest.length - 2];
        // Python raises on malformed or huge numbers ("1..5°F"); keep the match as written and carry on.
        try {
            return fn(match, rest.slice(0, -2), offset, whole);
        }
        catch {
            return match;
        }
    });
}
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September',
    'October', 'November', 'December'];
const UNITS = {
    km: 'kilometres', mi: 'miles', cm: 'centimetres', mm: 'millimetres', kg: 'kilograms', lb: 'pounds',
    lbs: 'pounds', oz: 'ounces', ml: 'millilitres', l: 'litres', ft: 'feet', in: 'inches', hr: 'hours',
    hrs: 'hours', min: 'minutes', mins: 'minutes', sec: 'seconds', secs: 'seconds', ms: 'milliseconds',
    gb: 'gigabytes', mb: 'megabytes', kb: 'kilobytes', tb: 'terabytes', hz: 'hertz', khz: 'kilohertz',
    mhz: 'megahertz', ghz: 'gigahertz', kw: 'kilowatts', mph: 'miles per hour', kph: 'kilometres per hour',
};
const MAG = { k: 'thousand', m: 'million', b: 'billion', t: 'trillion' };
const FRACTIONS = {
    '1/2': 'a half', '1/3': 'a third', '2/3': 'two thirds', '1/4': 'a quarter', '3/4': 'three quarters',
    '1/8': 'an eighth',
};
const ABBREV = {
    mr: 'Mister', mrs: 'Missus', ms: 'Miss', dr: 'Doctor', prof: 'Professor', rev: 'Reverend',
    hon: 'Honourable', ext: 'extension', approx: 'approximately', vs: 'versus', est: 'estimated',
    dept: 'department', univ: 'university', fig: 'figure', eq: 'equation', ref: 'reference', vol: 'volume',
    incl: 'including', excl: 'excluding', min: 'minimum', max: 'maximum', avg: 'average', mt: 'mount',
    ft: 'fort', appt: 'appointment', pp: 'pages', jr: 'Junior', sr: 'Senior', inc: 'Incorporated',
    ltd: 'Limited', corp: 'Corporation', mins: 'minutes', hrs: 'hours', wks: 'weeks', yrs: 'years',
};
const DAYS_MONTHS = {
    Mon: 'Monday', Tue: 'Tuesday', Tues: 'Tuesday', Wed: 'Wednesday', Weds: 'Wednesday', Thu: 'Thursday',
    Thur: 'Thursday', Thurs: 'Thursday', Fri: 'Friday', Sat: 'Saturday', Sun: 'Sunday',
    Jan: 'January', Feb: 'February', Mar: 'March', Apr: 'April', Jun: 'June', Jul: 'July', Aug: 'August',
    Sep: 'September', Sept: 'September', Oct: 'October', Nov: 'November', Dec: 'December',
};
const SYMBOLS = Object.entries({
    '%': ' percent ', '&': ' and ', '@': ' at ', '+': ' plus ', '=': ' equals ', '×': ' times ',
    '÷': ' divided by ', '<': ' less than ', '>': ' greater than ', '~': ' about ', '°': ' degrees ',
    '€': ' euros ', '£': ' pounds ', '¥': ' yen ', '©': ' copyright ', '™': ' trademark ', '§': ' section ',
});
const ROMAN = {
    i: 1, ii: 2, iii: 3, iv: 4, v: 5, vi: 6, vii: 7, viii: 8, ix: 9, x: 10, xi: 11, xii: 12,
};
const ROMAN_CTX = '(?:chapter|section|part|volume|book|act|phase|appendix|world war|type|class|figure|table|step|stage)';
const int = (s) => BigInt(s || 0);
function card(n) {
    try {
        return cardinal(n);
    }
    catch {
        return String(n);
    }
}
const yearWords = (y) => (y >= 1100 && y <= 1999) || (y >= 2000 && y <= 2099) ? num2words(y, 'year') : card(y);
const digitsWords = (s) => Array.from(s, (d) => card(int(d))).join(' ');
function decimal(tok) {
    tok = tok.replace(/,/g, '');
    if (!/\d/.test(tok))
        return tok;
    const i = tok.indexOf('.');
    if (i < 0)
        return card(int(tok));
    return `${card(int(tok.slice(0, i)))} point ${digitsWords(tok.slice(i + 1))}`;
}
function keepFinalDot(m, offset, whole, out) {
    if (!m.endsWith('.'))
        return out;
    const rest = whole.slice(offset + m.length);
    if (rest.trim() === '' || (/^\s/u.test(rest) && isUpperChar(rest.trim()[0])))
        return out + '.';
    return out;
}
const RX = {
    url: re(String.raw `https?://\S+|www\.\S+`),
    email: re(String.raw `\b[\w.+-]+@[\w-]+\.[\w.]+\b`),
    eg: re(String.raw `\be\.\s?g\.`, 'i'),
    ie: re(String.raw `\bi\.\s?e\.`, 'i'),
    etc: re(String.raw `\betc\.`, 'i'),
    vs: re(String.raw `\bvs\.?\b`, 'i'),
    iso: re(String.raw `\b(\d{4})-(\d{1,2})-(\d{1,2})\b`),
    slash: re(String.raw `\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b`),
    monthDay: re(String.raw `\b(` + MONTHS.join('|') + String.raw `)\s+(\d{1,2}),?\s+(\d{4})\b`, 'i'),
    time: re(String.raw `\b(\d{1,2}):(\d{2})(?:\s*([ap]\.?m\.?))?`, 'i'),
    bareHour: re(String.raw `\b(\d{1,2})\s*([ap])\.?m\.?(?![a-z])`, 'i'),
    phone: re(String.raw `\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]?\d{0,4}\b`),
    money: re(String.raw `\$\s?(\d[\d,]*(?:\.\d+)?)(?:\s?([KkMmBbTt])\b)?`),
    version: re(String.raw `\b(\d+)\.(\d+)\.(\d+)\b`),
    fraction: re(String.raw `\b(\d{1,3})/(\d{1,3})\b`),
    magnitude: re(String.raw `\b(\d[\d,]*(?:\.\d+)?)\s*([KMBT])\b`),
    unit: re(String.raw `\b(\d[\d,]*(?:\.\d+)?)\s?(` +
        Object.keys(UNITS).sort((a, b) => b.length - a.length).join('|') + String.raw `)\b`, 'i'),
    degree: re(String.raw `([-−]?[\d.]+)\s?°\s?([CF])\b`),
    saint: re(String.raw `\bSt\.\s+(?=[A-Z])`),
    streetEnd: re(String.raw `\bSt\.(?=\s*$)`),
    streetQuote: re(String.raw `\bSt\.(?=\s*["'\)])`),
    street: re(String.raw `\bSt\.(?!\s+[A-Z])`),
    ave: re(String.raw `\bAve\.`),
    rd: re(String.raw `\bRd\.`),
    blvd: re(String.raw `\bBlvd\.`),
    no: re(String.raw `\bNo\.\s*(?=\d)`),
    nos: re(String.raw `\bNos\.\s*(?=\d)`),
    dayMonth: Object.entries(DAYS_MONTHS).map(([k, v]) => [re(String.raw `\b` + k + String.raw `\.`), v]),
    abbrev: Object.entries(ABBREV).map(([k, v]) => [re(String.raw `\b` + k + String.raw `\.`, 'i'), v]),
    roman: re(String.raw `\b(` + ROMAN_CTX + String.raw `)\s+([IVX]{1,4})\b`, 'i'),
    ordinal: re(String.raw `\b(\d+)(?:st|nd|rd|th)\b`, 'i'),
    range: re(String.raw `\b(\d+)\s?[-–—]\s?(\d+)\b`),
    minus: re(String.raw `(?<![\w.])[-−](\d)`),
    number: re(String.raw `\b\d[\d,]*(?:\.\d+)?\b`),
};
function dates(s) {
    s = sub(s, RX.iso, (m, [y, mo, d]) => {
        const M = Number(mo), D = Number(d);
        if (!(M >= 1 && M <= 12 && D >= 1 && D <= 31))
            return m;
        return `${MONTHS[M - 1]} ${ordinal(D)}, ${yearWords(Number(y))}`;
    });
    s = sub(s, RX.slash, (m, [a, b, y]) => {
        const A = Number(a), B = Number(b);
        let Y = Number(y);
        if (!(A >= 1 && A <= 12 && B >= 1 && B <= 31))
            return m;
        if (Y < 100)
            Y += Y < 50 ? 2000 : 1900;
        return `${MONTHS[A - 1]} ${ordinal(B)}, ${yearWords(Y)}`;
    });
    return sub(s, RX.monthDay, (_m, [mon, d, y]) => `${mon} ${ordinal(Number(d))}, ${yearWords(Number(y))}`);
}
function times(s) {
    return sub(s, RX.time, (m, [hs, ms, ap], off, whole) => {
        let h = Number(hs);
        const mi = Number(ms), ampm = (ap ?? '').toLowerCase();
        if (h > 23 || mi > 59)
            return m;
        let suffix = '';
        if (ampm)
            suffix = ampm.startsWith('a') ? ' AM' : ' PM';
        else if (h === 0) {
            h = 12;
            suffix = ' AM';
        }
        const hour = card(h <= 12 || !suffix ? h : h - 12);
        let spoken;
        if (mi === 0)
            spoken = suffix ? hour : `${card(h)} o'clock`;
        else if (mi < 10)
            spoken = `${hour} oh ${card(mi)}`;
        else
            spoken = `${hour} ${card(mi)}`;
        return keepFinalDot(m, off, whole, spoken + suffix);
    });
}
function bareHour(s) {
    return sub(s, RX.bareHour, (m, [hs, ap], off, whole) => {
        const h = Number(hs);
        if (!(h >= 1 && h <= 12))
            return m;
        return keepFinalDot(m, off, whole, `${card(h)} ${ap.toLowerCase() === 'a' ? 'AM' : 'PM'}`);
    });
}
function phones(s) {
    return sub(s, RX.phone, (m) => {
        const digits = m.replace(/\D/g, '');
        if (digits.length < 7 || digits.length > 11)
            return m;
        const groups = [];
        let i = 0;
        if (digits.length === 11 && digits[0] === '1') {
            groups.push('one');
            i = 1;
        }
        for (const [a, b] of [[i, i + 3], [i + 3, i + 6], [i + 6, digits.length]]) {
            if (a < digits.length)
                groups.push(digitsWords(digits.slice(a, b)));
        }
        return groups.filter(Boolean).join(', ');
    });
}
function money(s) {
    return sub(s, RX.money, (_m, [raw, sufRaw]) => {
        const amt = raw.replace(/,/g, '');
        const suf = (sufRaw ?? '').toLowerCase();
        const dot = amt.indexOf('.');
        if (suf) {
            const whole = Number.isInteger(parseFloat(amt)) ? card(int(dot < 0 ? amt : amt.slice(0, dot)))
                : `${card(int(amt.slice(0, dot)))} point ${digitsWords(amt.slice(dot + 1))}`;
            return `${whole} ${MAG[suf]} dollars`;
        }
        if (dot >= 0) {
            const d = int(amt.slice(0, dot));
            const c = Number((amt.slice(dot + 1) + '00').slice(0, 2));
            const dollars = `${card(d)} dollar${d === 1n ? '' : 's'}`;
            return c ? `${dollars} and ${card(c)} cent${c === 1 ? '' : 's'}` : dollars;
        }
        return `${card(int(amt))} dollar${int(amt) === 1n ? '' : 's'}`;
    });
}
function fractions(s) {
    return sub(s, RX.fraction, (m, [as, bs]) => {
        const a = Number(as), b = Number(bs);
        const named = FRACTIONS[`${a}/${b}`];
        if (named)
            return named;
        if (b === 0)
            return m;
        return `${card(a)} ${ordinal(b)}${a !== 1 ? 's' : ''}`;
    });
}
function units(s) {
    s = sub(s, RX.unit, (_m, [n, unit]) => {
        let word = UNITS[unit.toLowerCase()];
        const plain = n.replace(/,/g, '');
        if (plain === '1' || plain === '1.0')
            word = word.replace(/s+$/, '');
        return `${decimal(n)} ${word}`;
    });
    return sub(s, RX.degree, (_m, [raw, unit]) => {
        const neg = raw[0] === '-' || raw[0] === '−';
        const val = decimal(neg ? raw.slice(1) : raw);
        return `${neg ? 'minus ' : ''}${val} degrees ${unit.toUpperCase() === 'C' ? 'Celsius' : 'Fahrenheit'}`;
    });
}
function abbrev(s) {
    s = s.replace(RX.saint, 'Saint ').replace(RX.streetEnd, 'Street.').replace(RX.streetQuote, 'Street.')
        .replace(RX.street, 'Street').replace(RX.ave, 'Avenue').replace(RX.rd, 'Road').replace(RX.blvd, 'Boulevard')
        .replace(RX.no, 'number ').replace(RX.nos, 'numbers ');
    for (const [rx, v] of RX.dayMonth)
        s = s.replace(rx, v);
    for (const [rx, v] of RX.abbrev)
        s = s.replace(rx, v);
    return s;
}
export function normalize(text) {
    let s = String(text).normalize('NFKC')
        .replaceAll('’', "'").replaceAll('‘', "'").replaceAll('“', '"').replaceAll('”', '"')
        .replaceAll('—', ' - ').replaceAll('–', '-').replaceAll('…', '...');
    s = s.replace(RX.url, ' link ').replace(RX.email, ' email address ').replace(RX.eg, 'for example,')
        .replace(RX.ie, 'that is,').replace(RX.etc, 'etcetera').replace(RX.vs, 'versus');
    s = dates(s);
    s = times(s);
    s = bareHour(s);
    s = phones(s);
    s = money(s);
    s = sub(s, RX.version, (_m, g) => g.map((x) => card(int(x))).join(' point '));
    s = fractions(s);
    s = sub(s, RX.magnitude, (_m, [n, u]) => `${decimal(n)} ${MAG[u.toLowerCase()]}`);
    s = units(s);
    s = abbrev(s);
    s = sub(s, RX.roman, (m, [ctx, r]) => {
        const v = ROMAN[r.toLowerCase()];
        return v ? `${ctx} ${card(v)}` : m;
    });
    s = sub(s, RX.ordinal, (_m, [n]) => ordinal(int(n)));
    s = sub(s, RX.range, (_m, [a, b]) => `${card(int(a))} to ${card(int(b))}`);
    for (const [k, v] of SYMBOLS)
        s = s.replaceAll(k, v);
    s = s.replace(RX.minus, 'minus $1');
    s = sub(s, RX.number, (tok) => !tok.includes(',') && /^\d{4}$/.test(tok) && +tok >= 1100 && +tok <= 2099 ? yearWords(+tok) : decimal(tok));
    return s.replaceAll(':', ',')
        .replace(/[_*`^|\\/\[\]{}<>]/gu, ' ')
        .replace(/\s+([.,!?;])/gu, '$1')
        .replace(/([.,!?;])(?=[^\s"',.!?;])/gu, '$1 ')
        .replace(/\s{2,}/gu, ' ')
        .trim();
}
