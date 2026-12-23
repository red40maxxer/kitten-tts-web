import type { OrtModule } from './engine.js';
export type WasmTensorData = Float32Array | BigInt64Array | Int32Array | Uint8Array;
export interface WasmOrtOptions {
    wasmUrl?: string | URL;
    wasmBytes?: Uint8Array | ArrayBuffer;
    fetch?: typeof fetch;
}
export declare class WasmTensor {
    readonly type: string;
    readonly data: WasmTensorData;
    readonly dims: readonly number[];
    constructor(type: string, data: WasmTensorData, dims: readonly number[]);
    dispose(): void;
}
export declare function createWasmOrt(opts?: WasmOrtOptions | string | URL): Promise<OrtModule>;
