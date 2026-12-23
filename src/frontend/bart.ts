// Greedy decoding for the 1-layer char-level BART G2P (PeterReid/graphemes_to_phonemes_en_us), matching
// transformers' generate(max_length=64, num_beams=1) with forced EOS.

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

interface Linear { w: Float32Array; b: Float32Array; out: number; inp: number }
interface Norm { w: Float32Array; b: Float32Array }
interface Attn { q: Linear; k: Linear; v: Linear; o: Linear }

const POS_OFFSET = 2;

function linear(x: Float64Array, l: Linear, rows: number): Float64Array {
  const { w, b, out, inp } = l;
  const y = new Float64Array(rows * out);
  for (let r = 0; r < rows; r++) {
    const xo = r * inp, yo = r * out;
    for (let o = 0; o < out; o++) {
      const wo = o * inp;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, i = 0;
      for (; i + 3 < inp; i += 4) {
        s0 += x[xo + i]! * w[wo + i]!;
        s1 += x[xo + i + 1]! * w[wo + i + 1]!;
        s2 += x[xo + i + 2]! * w[wo + i + 2]!;
        s3 += x[xo + i + 3]! * w[wo + i + 3]!;
      }
      for (; i < inp; i++) s0 += x[xo + i]! * w[wo + i]!;
      y[yo + o] = b[o]! + (s0 + s1) + (s2 + s3);
    }
  }
  return y;
}

function layerNorm(x: Float64Array, n: Norm, rows: number, d: number): void {
  for (let r = 0; r < rows; r++) {
    const o = r * d;
    let mean = 0, v = 0;
    for (let i = 0; i < d; i++) mean += x[o + i]!;
    mean /= d;
    for (let i = 0; i < d; i++) v += (x[o + i]! - mean) ** 2;
    const inv = 1 / Math.sqrt(v / d + 1e-5);
    for (let i = 0; i < d; i++) x[o + i] = (x[o + i]! - mean) * inv * n.w[i]! + n.b[i]!;
  }
}

// fdlibm s_erf.c (what libm and Python's math.erf compute), double precision and loop-free.
const ERX = 8.45062911510467529297e-01, EFX = 1.28379167095512586316e-01;
const PP = [1.28379167095512558561e-01, -3.25042107247001499370e-01, -2.84817495755985104766e-02,
  -5.77027029648944159157e-03, -2.37630166566501626084e-05];
const QQ = [3.97917223959155352819e-01, 6.50222499887672944485e-02, 5.08130628187576562776e-03,
  1.32494738004321644526e-04, -3.96022827877536812320e-06];
const PA = [-2.36211856075265944077e-03, 4.14856118683748331666e-01, -3.72207876035701323847e-01,
  3.18346619901161753674e-01, -1.10894694282396677476e-01, 3.54783043256182359371e-02, -2.16637559486879084300e-03];
const QA = [1.06420880400844228286e-01, 5.40397917702171048937e-01, 7.18286544141962662868e-02,
  1.26171219808761642112e-01, 1.36370839120290507362e-02, 1.19844998467991074170e-02];
const RA = [-9.86494403484714822705e-03, -6.93858572707181764372e-01, -1.05586262253232909814e+01,
  -6.23753324503260060396e+01, -1.62396669462573470355e+02, -1.84605092906711035994e+02,
  -8.12874355063065934246e+01, -9.81432934416914548592e+00];
const SA = [1.96512716674392571292e+01, 1.37657754143519042600e+02, 4.34565877475229228821e+02,
  6.45387271733267880336e+02, 4.29008140027567833386e+02, 1.08635005541779435134e+02,
  6.57024977031928170135e+00, -6.04244152148580987438e-02];
const RB = [-9.86494292470009928597e-03, -7.99283237680523006574e-01, -1.77579549177547519889e+01,
  -1.60636384855821916062e+02, -6.37566443368389627722e+02, -1.02509513161107724954e+03,
  -4.83519191608651397019e+02];
const SB = [3.03380607434824582924e+01, 3.25792512996573918826e+02, 1.53672958608443695994e+03,
  3.19985821950859553908e+03, 2.55305040643316442583e+03, 4.74528541206955367215e+02,
  -2.24409524465858183362e+01];

const poly = (c: readonly number[], z: number): number => {
  let r = 0;
  for (let i = c.length - 1; i >= 0; i--) r = r * z + c[i]!;
  return r;
};
const f64 = new Float64Array(1), u32 = new Uint32Array(f64.buffer);
const highWord = (x: number): number => {
  f64[0] = x;
  u32[0] = 0;
  return f64[0];
};

function erf(x: number): number {
  const ax = Math.abs(x);
  if (ax < 0.84375) {
    if (ax < 2 ** -28) return x + EFX * x;
    const z = x * x;
    return x + x * (poly(PP, z) / (1 + z * poly(QQ, z)));
  }
  const sign = x < 0 ? -1 : 1;
  if (ax < 1.25) {
    const s = ax - 1;
    return sign * (ERX + poly(PA, s) / (1 + s * poly(QA, s)));
  }
  if (ax >= 6) return sign;
  const s = 1 / (ax * ax);
  const rs = ax < 1 / 0.35 ? poly(RA, s) / (1 + s * poly(SA, s)) : poly(RB, s) / (1 + s * poly(SB, s));
  const z = highWord(ax);
  return sign * (1 - Math.exp(-z * z - 0.5625) * Math.exp((z - ax) * (z + ax) + rs) / ax);
}

function gelu(x: Float64Array): void {
  for (let i = 0; i < x.length; i++) x[i] = 0.5 * x[i]! * (1 + erf(x[i]! / Math.SQRT2));
}

function attend(q: Float64Array, k: Float64Array, v: Float64Array, qRows: number, kRows: number,
  d: number): Float64Array {
  const out = new Float64Array(qRows * d);
  const scores = new Float64Array(kRows);
  for (let r = 0; r < qRows; r++) {
    let max = -Infinity;
    for (let j = 0; j < kRows; j++) {
      let s = 0;
      for (let i = 0; i < d; i++) s += q[r * d + i]! * k[j * d + i]!;
      scores[j] = s;
      if (s > max) max = s;
    }
    let sum = 0;
    for (let j = 0; j < kRows; j++) sum += scores[j] = Math.exp(scores[j]! - max);
    for (let j = 0; j < kRows; j++) {
      const p = scores[j]! / sum;
      for (let i = 0; i < d; i++) out[r * d + i]! += p * v[j * d + i]!;
    }
  }
  return out;
}

function addInto(a: Float64Array, b: Float64Array): void {
  for (let i = 0; i < a.length; i++) a[i]! += b[i]!;
}

export class BartG2P {
  readonly graphemes: ReadonlyMap<string, number>;
  private readonly phonemes: readonly string[];
  private readonly cfg: BartConfig;
  private readonly tensors: Tensors;
  private readonly shared: Float32Array;
  private readonly enc: { pos: Float32Array; ln: Norm; attn: Attn; attnLn: Norm; fc1: Linear; fc2: Linear; ffnLn: Norm };
  private readonly dec: {
    pos: Float32Array; ln: Norm; attn: Attn; attnLn: Norm; cross: Attn; crossLn: Norm; fc1: Linear; fc2: Linear;
    ffnLn: Norm; bias: Float32Array;
  };

  constructor(cfg: BartConfig, tensors: Tensors) {
    this.cfg = cfg;
    this.tensors = tensors;
    this.graphemes = new Map([...cfg.grapheme_chars].map((c, i) => [c, i] as const).filter(([, i]) => i > 3));
    this.phonemes = [...cfg.phoneme_chars];
    this.shared = this.get('model.shared.weight');
    const norm = (p: string): Norm => ({ w: this.get(`${p}.weight`), b: this.get(`${p}.bias`) });
    const lin = (p: string, out: number, inp: number): Linear =>
      ({ w: this.get(`${p}.weight`), b: this.get(`${p}.bias`), out, inp });
    const d = cfg.d_model, f = cfg.encoder_ffn_dim;
    const attn = (p: string): Attn => ({ q: lin(`${p}.q_proj`, d, d), k: lin(`${p}.k_proj`, d, d),
      v: lin(`${p}.v_proj`, d, d), o: lin(`${p}.out_proj`, d, d) });
    const e = 'model.encoder', dl = 'model.decoder.layers.0';
    this.enc = { pos: this.get(`${e}.embed_positions.weight`), ln: norm(`${e}.layernorm_embedding`),
      attn: attn(`${e}.layers.0.self_attn`), attnLn: norm(`${e}.layers.0.self_attn_layer_norm`),
      fc1: lin(`${e}.layers.0.fc1`, f, d), fc2: lin(`${e}.layers.0.fc2`, d, f),
      ffnLn: norm(`${e}.layers.0.final_layer_norm`) };
    this.dec = { pos: this.get('model.decoder.embed_positions.weight'), ln: norm('model.decoder.layernorm_embedding'),
      attn: attn(`${dl}.self_attn`), attnLn: norm(`${dl}.self_attn_layer_norm`), cross: attn(`${dl}.encoder_attn`),
      crossLn: norm(`${dl}.encoder_attn_layer_norm`), fc1: lin(`${dl}.fc1`, f, d), fc2: lin(`${dl}.fc2`, d, f),
      ffnLn: norm(`${dl}.final_layer_norm`), bias: this.get('final_logits_bias') };
  }

  private get(name: string): Float32Array {
    const v = this.tensors.get(name);
    if (!v) throw new Error(`BART weights lack ${name}`);
    return v;
  }

  private embed(ids: readonly number[], pos: Float32Array, start: number, ln: Norm): Float64Array {
    const d = this.cfg.d_model, h = new Float64Array(ids.length * d);
    ids.forEach((id, r) => {
      const p = (start + r + POS_OFFSET) * d;
      for (let i = 0; i < d; i++) h[r * d + i] = this.shared[id * d + i]! + pos[p + i]!;
    });
    layerNorm(h, ln, ids.length, d);
    return h;
  }

  private ffn(h: Float64Array, rows: number, l: { fc1: Linear; fc2: Linear; ffnLn: Norm }): void {
    const a = linear(h, l.fc1, rows);
    gelu(a);
    addInto(h, linear(a, l.fc2, rows));
    layerNorm(h, l.ffnLn, rows, this.cfg.d_model);
  }

  private scaledQuery(h: Float64Array, l: Linear, rows: number): Float64Array {
    const q = linear(h, l, rows), s = 1 / Math.sqrt(this.cfg.d_model);
    for (let i = 0; i < q.length; i++) q[i]! *= s;
    return q;
  }

  /** Token ids (without <s> / </s>) -> phoneme string. */
  decodeIds(ids: readonly number[]): string {
    const d = this.cfg.d_model, src = [1, ...ids, 2], n = src.length, E = this.enc, D = this.dec;
    const h = this.embed(src, E.pos, 0, E.ln);
    const att = attend(this.scaledQuery(h, E.attn.q, n), linear(h, E.attn.k, n), linear(h, E.attn.v, n), n, n, d);
    addInto(h, linear(att, E.attn.o, n));
    layerNorm(h, E.attnLn, n, d);
    this.ffn(h, n, E);
    const ck = linear(h, D.cross.k, n), cv = linear(h, D.cross.v, n);

    const maxLen = this.cfg.max_position_embeddings;
    const keys = new Float64Array(maxLen * d), vals = new Float64Array(maxLen * d);
    const V = this.cfg.vocab_size, eos = this.cfg.eos_token_id;
    let tok = this.cfg.decoder_start_token_id, out = '';
    // transformers forces EOS as the 63rd token, so that step's decoder pass is skipped.
    for (let step = 0; step < maxLen - 2; step++) {
      const x = this.embed([tok], D.pos, step, D.ln);
      keys.set(linear(x, D.attn.k, 1), step * d);
      vals.set(linear(x, D.attn.v, 1), step * d);
      const sa = attend(this.scaledQuery(x, D.attn.q, 1), keys, vals, 1, step + 1, d);
      addInto(x, linear(sa, D.attn.o, 1));
      layerNorm(x, D.attnLn, 1, d);
      const ca = attend(this.scaledQuery(x, D.cross.q, 1), ck, cv, 1, n, d);
      addInto(x, linear(ca, D.cross.o, 1));
      layerNorm(x, D.crossLn, 1, d);
      this.ffn(x, 1, D);
      let best = -Infinity;
      for (let v = 0; v < V; v++) {
        let s = D.bias[v]!;
        for (let i = 0; i < d; i++) s += x[i]! * this.shared[v * d + i]!;
        if (s > best) {
          best = s;
          tok = v;
        }
      }
      if (tok === eos) break;
      if (tok > 3) out += this.phonemes[tok] ?? '';
    }
    return out;
  }

  /** A word made only of `graphemes` characters -> phonemes (long words are cut into 62-char pieces). */
  word(word: string): string {
    const step = this.cfg.max_position_embeddings - 2;
    const chars = [...word];
    let out = '';
    for (let i = 0; i < chars.length; i += step) {
      out += this.decodeIds(chars.slice(i, i + step).map((c) => this.graphemes.get(c) ?? 3));
    }
    return out;
  }
}
