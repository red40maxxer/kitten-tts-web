// A read-only dictionary over sorted UTF-8 "key\tvalue\n" lines, searched in place (no per-entry objects).
const TAB = 9, NL = 10;
const encoder = new TextEncoder(), decoder = new TextDecoder();
export class SortedDict {
    bytes;
    starts;
    constructor(bytes) {
        this.bytes = bytes;
        let n = 0;
        for (let i = 0; i < bytes.length; i++)
            if (bytes[i] === NL)
                n++;
        const starts = new Uint32Array(n);
        let line = 0, start = 0;
        for (let i = 0; i < bytes.length; i++) {
            if (bytes[i] === NL) {
                starts[line++] = start;
                start = i + 1;
            }
        }
        this.starts = starts;
    }
    get size() {
        return this.starts.length;
    }
    compare(key, at) {
        const b = this.bytes;
        for (let i = 0;; i++) {
            const c = b[at + i];
            const end = c === TAB;
            if (i === key.length)
                return end ? 0 : -1;
            if (end)
                return 1;
            const d = key[i] - c;
            if (d)
                return d;
        }
    }
    get(key) {
        const k = encoder.encode(key);
        let lo = 0, hi = this.starts.length - 1;
        while (lo <= hi) {
            const mid = (lo + hi) >>> 1;
            const at = this.starts[mid];
            const c = this.compare(k, at);
            if (c === 0) {
                const v = at + k.length + 1;
                return decoder.decode(this.bytes.subarray(v, this.bytes.indexOf(NL, v)));
            }
            if (c < 0)
                hi = mid - 1;
            else
                lo = mid + 1;
        }
        return undefined;
    }
}
