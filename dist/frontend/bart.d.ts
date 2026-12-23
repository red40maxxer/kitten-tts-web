export interface BartConfig {
    d_model: number;
    encoder_ffn_dim: number;
    max_position_embeddings: number;
    vocab_size: number;
    decoder_start_token_id: number;
    eos_token_id: number;
    grapheme_chars: string;
    phoneme_chars: string;
}
export type Tensors = ReadonlyMap<string, Float32Array>;
export declare class BartG2P {
    readonly graphemes: ReadonlyMap<string, number>;
    private readonly phonemes;
    private readonly cfg;
    private readonly tensors;
    private readonly shared;
    private readonly enc;
    private readonly dec;
    constructor(cfg: BartConfig, tensors: Tensors);
    private get;
    private embed;
    private ffn;
    private scaledQuery;
    /** Token ids (without <s> / </s>) -> phoneme string. */
    decodeIds(ids: readonly number[]): string;
    /** A word made only of `graphemes` characters -> phonemes (long words are cut into 62-char pieces). */
    word(word: string): string;
}
