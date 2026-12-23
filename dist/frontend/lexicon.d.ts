export declare class SortedDict {
    private readonly bytes;
    private readonly starts;
    constructor(bytes: Uint8Array);
    get size(): number;
    private compare;
    get(key: string): string | undefined;
}
