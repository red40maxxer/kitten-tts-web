export declare function cardinal(value: number | bigint): string;
export declare function ordinal(value: number | bigint): string;
export declare function year(value: number | bigint): string;
export declare function cardinalFloat(value: number): string;
export type NumTo = 'cardinal' | 'ordinal' | 'year';
export declare function num2words(n: number | bigint, to?: NumTo): string;
