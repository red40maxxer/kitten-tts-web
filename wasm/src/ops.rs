use alloc::vec;
use alloc::vec::Vec;

use kitten_kernels::{
    bin_same_raw, bin_scalar_raw, ceil_f64, exp_scalar, floor_f64, layer_norm_row_f32,
    leaky_relu_f32, ln_scalar, pow_f32_scalar, pow_scalar_raw, round_f64, sin_and_cos_scalar,
    softmax_row_f32, sqrt_f64, sum_f32_to_f64, unary_f32_raw,
};

use crate::proto::{DataType, NodeProto};
use crate::tensor::{
    broadcast_shape, broadcast_strides_into, checked_numel_of, compute_strides_into, copy_slice,
    f16_to_f32, f32_to_f16, normalize_axis, numel_of, BufferPool, Tensor, TensorData,
};

pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self { state }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    pub fn next_normal_f32(&mut self) -> f32 {
        let (n0, _) = self.next_normal_pair();
        n0
    }

    #[inline]
    pub fn next_normal_pair(&mut self) -> (f32, f32) {
        let u1 = (((self.next_u64() >> 11) as f32) + 1.0) / (((1u64 << 53) as f32) + 1.0);
        let u2 = ((self.next_u64() >> 11) as f32) / ((1u64 << 53) as f32);
        let r = kitten_kernels::sqrt_f32(-2.0f32 * ln_scalar(u1));
        let theta = 2.0f32 * core::f32::consts::PI * u2;
        let (s, c) = sin_and_cos_scalar(theta);
        (r * c, r * s)
    }

    pub fn fill_normal_f32(&mut self, out: &mut [f32], mean: f32, scale: f32) {
        let mut i = 0;
        while i + 2 <= out.len() {
            let (z0, z1) = self.next_normal_pair();
            out[i] = mean + scale * z0;
            out[i + 1] = mean + scale * z1;
            i += 2;
        }
        if i < out.len() {
            out[i] = mean + scale * self.next_normal_f32();
        }
    }
}

pub fn insertion_sort_usize(v: &mut [usize]) {
    for i in 1..v.len() {
        let x = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > x {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = x;
    }
}

#[inline]
fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo { lo } else if x > hi { hi } else { x }
}

#[inline]
fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo { lo } else if x > hi { hi } else { x }
}

#[inline]
fn clamp_i64(x: i64, lo: i64, hi: i64) -> i64 {
    if x < lo { lo } else if x > hi { hi } else { x }
}

#[inline]
fn clamp_isize(x: isize, lo: isize, hi: isize) -> isize {
    if x < lo { lo } else if x > hi { hi } else { x }
}

#[inline]
fn recip_f64(x: f64) -> f64 {
    1.0 / x
}

const OP_TABLE: &[(&str, u8)] = &[
    ("Add", 0), ("Sub", 1), ("Mul", 2), ("Div", 3), ("Pow", 4), ("Min", 5),
    ("Equal", 6), ("Greater", 7), ("Less", 8), ("LessOrEqual", 9), ("And", 10), ("Where", 11),
    ("Sin", 12), ("Cos", 13), ("Atan", 14), ("Exp", 15), ("Tanh", 16), ("Sigmoid", 17),
    ("Sqrt", 18), ("Reciprocal", 19), ("Floor", 20), ("Round", 21),
    ("LeakyRelu", 22), ("Clip", 23), ("LayerNormalization", 24), ("Softmax", 25),
    ("ReduceMean", 26), ("ReduceSum", 27), ("CumSum", 28), ("Resize", 29),
    ("Pad", 30), ("RandomNormalLike", 31), ("Constant", 32), ("ConstantOfShape", 33),
    ("Shape", 34), ("Reshape", 35), ("Transpose", 36), ("Slice", 37),
    ("Concat", 38), ("Unsqueeze", 39), ("Gather", 40), ("Expand", 41),
    ("Range", 42), ("Cast", 43), ("DequantizeLinear", 44),
];

pub fn eval_op(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
    rng: &mut Rng,
) -> Result<Tensor, &'static str> {
    let op_name = node.op_type.as_str();
    let id = OP_TABLE.iter().find(|&&(k, _)| k == op_name).map(|&(_, v)| v).ok_or("bad op")?;
    match id {
        0 => op_binary_arith(inputs, pool, ArithOp::Add),
        1 => op_binary_arith(inputs, pool, ArithOp::Sub),
        2 => op_binary_arith(inputs, pool, ArithOp::Mul),
        3 => op_binary_arith(inputs, pool, ArithOp::Div),
        4 => op_pow(inputs, pool),
        5 => op_min(inputs, pool),
        6 => op_compare(inputs, CmpOp::Equal),
        7 => op_compare(inputs, CmpOp::Greater),
        8 => op_compare(inputs, CmpOp::Less),
        9 => op_compare(inputs, CmpOp::LessOrEqual),
        10 => op_compare(inputs, CmpOp::And),
        11 => op_where(inputs, pool),
        12 => op_unary_vec(inputs, pool, 0),
        13 => op_unary_vec(inputs, pool, 1),
        14 => op_unary_vec(inputs, pool, 9),
        15 => op_unary_vec(inputs, pool, 2),
        16 => op_unary_vec(inputs, pool, 3),
        17 => op_unary_vec(inputs, pool, 4),
        18 => op_unary_float_op(inputs, pool, 5, sqrt_f64),
        19 => op_unary_float_op(inputs, pool, 6, recip_f64),
        20 => op_unary_float_op(inputs, pool, 7, floor_f64),
        21 => op_unary_float_op(inputs, pool, 8, round_f64),
        22 => op_leaky_relu(node, inputs, pool),
        23 => op_clip(inputs, pool),
        24 => op_layer_norm(node, inputs, pool),
        25 => op_softmax(node, inputs, pool),
        26 => op_reduce(node, inputs, pool, true),
        27 => op_reduce(node, inputs, pool, false),
        28 => op_cumsum(node, inputs, pool),
        29 => op_resize(node, inputs, pool),
        30 => op_pad(node, inputs, pool),
        31 => op_random_normal_like(node, inputs, pool, rng),
        32 => op_constant(node),
        33 => op_constant_of_shape(node, inputs, pool),
        34 => op_shape(node, inputs),
        35 => op_reshape(node, inputs, pool),
        36 => op_transpose(node, inputs, pool),
        37 => op_slice(inputs, pool),
        38 => op_concat(node, inputs, pool),
        39 => op_unsqueeze(node, inputs, pool),
        40 => op_gather(node, inputs, pool),
        41 => op_expand(inputs, pool),
        42 => op_range(inputs, pool),
        43 => op_cast(node, inputs, pool),
        _ => op_dequantize_linear(node, inputs, pool),
    }
}

fn req<'a>(inputs: &[Option<&'a Tensor>], idx: usize) -> Result<&'a Tensor, &'static str> {
    inputs.get(idx).and_then(|o| *o).ok_or("missing input")
}

fn opt<'a>(inputs: &[Option<&'a Tensor>], idx: usize) -> Option<&'a Tensor> {
    inputs.get(idx).and_then(|o| *o)
}

#[inline(never)]
pub(crate) fn read_i64_into(t: &Tensor, dst: &mut [i64]) -> Result<usize, &'static str> {
    match &t.data {
        TensorData::I64(v) => {
            if v.len() > dst.len() {
                return Err("too many elems");
            }
            copy_slice(&mut dst[..v.len()], v);
            Ok(v.len())
        }
        TensorData::I32(v) => {
            if v.len() > dst.len() {
                return Err("too many elems");
            }
            for (d, &s) in dst.iter_mut().zip(v.iter()) {
                *d = s as i64;
            }
            Ok(v.len())
        }
        _ => Err("not int tensor"),
    }
}

fn clone_f32(src: &[f32], pool: &mut BufferPool) -> Vec<f32> {
    let mut out = pool.take_f32_dirty(src.len());
    copy_slice(&mut out, src);
    out
}

#[inline(never)]
fn clone_tensor_data(data: &TensorData, pool: &mut BufferPool) -> TensorData {
    match data {
        TensorData::F32(v) => TensorData::F32(clone_f32(v, pool)),
        other => other.clone(),
    }
}

#[inline(never)]
fn broadcast_dims(a: &[usize], b: &[usize]) -> Result<(Vec<usize>, usize), &'static str> {
    let dims = broadcast_shape(a, b)?;
    if dims.len() > 8 {
        return Err("rank > 8");
    }
    let n = checked_numel_of(&dims)?;
    Ok((dims, n))
}

#[inline(never)]
unsafe fn copy_bytes_unchecked(dst: &mut [u8], doff: usize, src: &[u8], soff: usize, len: usize) {
    debug_assert!(doff + len <= dst.len());
    debug_assert!(soff + len <= src.len());
    core::ptr::copy_nonoverlapping(src.as_ptr().add(soff), dst.as_mut_ptr().add(doff), len);
}

#[inline(never)]
unsafe fn copy_elem_unchecked(dst: &mut [u8], doff: usize, src: &[u8], soff: usize, es: usize) {
    copy_bytes_unchecked(dst, doff * es, src, soff * es, es);
}

#[derive(Clone, Copy)]
enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy)]
enum CmpOp {
    Equal,
    Greater,
    Less,
    LessOrEqual,
    And,
}

struct StridedCursor {
    rank: usize,
    dims: [usize; 8],
    strides: [isize; 8],
    coord: [usize; 8],
    off: isize,
}

impl StridedCursor {
    #[inline(never)]
    fn new(dims: &[usize], strides: &[isize], init_off: isize) -> Self {
        let rank = dims.len().min(8);
        let mut d_arr = [0usize; 8];
        let mut s_arr = [0isize; 8];
        copy_slice(&mut d_arr[..rank], &dims[..rank]);
        copy_slice(&mut s_arr[..rank], &strides[..rank]);
        Self {
            rank,
            dims: d_arr,
            strides: s_arr,
            coord: [0usize; 8],
            off: init_off,
        }
    }

    #[inline(never)]
    fn step(&mut self) {
        for d in (0..self.rank).rev() {
            self.coord[d] += 1;
            self.off += self.strides[d];
            if self.coord[d] < self.dims[d] {
                break;
            }
            self.off -= self.coord[d] as isize * self.strides[d];
            self.coord[d] = 0;
        }
    }
}

struct BcastCursor {
    rank: usize,
    out_dims: [usize; 8],
    a_strides: [usize; 8],
    b_strides: [usize; 8],
    coord: [usize; 8],
    a_off: usize,
    b_off: usize,
}

impl BcastCursor {
    #[inline(never)]
    fn new(a_dims: &[usize], b_dims: &[usize], out_dims: &[usize]) -> Self {
        let rank = out_dims.len().min(8);
        let mut od = [0usize; 8];
        let mut ast = [0usize; 8];
        let mut bst = [0usize; 8];
        copy_slice(&mut od[..rank], &out_dims[..rank]);
        broadcast_strides_into(a_dims, out_dims, &mut ast[..rank]);
        broadcast_strides_into(b_dims, out_dims, &mut bst[..rank]);
        Self {
            rank,
            out_dims: od,
            a_strides: ast,
            b_strides: bst,
            coord: [0usize; 8],
            a_off: 0,
            b_off: 0,
        }
    }

    #[inline(never)]
    fn step(&mut self) {
        for d in (0..self.rank).rev() {
            self.coord[d] += 1;
            self.a_off += self.a_strides[d];
            self.b_off += self.b_strides[d];
            if self.coord[d] < self.out_dims[d] {
                break;
            }
            self.a_off -= self.coord[d] * self.a_strides[d];
            self.b_off -= self.coord[d] * self.b_strides[d];
            self.coord[d] = 0;
        }
    }
}

/// # Safety
/// `a`, `b`, `out` must be valid for the respective tensor element counts.
/// `out` may alias `a` iff `a_dims == out_dims`, or `b` iff `b_dims == out_dims`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn arith_f32_into(
    op_id: u8,
    a: *const f32,
    a_dims: &[usize],
    a_len: usize,
    b: *const f32,
    b_dims: &[usize],
    b_len: usize,
    out: *mut f32,
    out_dims: &[usize],
    n: usize,
) {
    if n == 0 {
        return;
    }
    if a_dims == b_dims {
        bin_same_raw(op_id, a, b, out, n);
    } else if a_len == 1 {
        bin_scalar_raw(op_id, b, *a, false, out, n);
    } else if b_len == 1 {
        bin_scalar_raw(op_id, a, *b, true, out, n);
    } else {
        let rank = out_dims.len();
        let mut cur = BcastCursor::new(a_dims, b_dims, out_dims);
        let run = out_dims[rank - 1];
        let sa = cur.a_strides[rank - 1];
        let sb = cur.b_strides[rank - 1];
        cur.rank = rank - 1;
        let outer = n / run;
        for oi in 0..outer {
            let dst = out.add(oi * run);
            if sa == 1 && sb == 1 {
                bin_same_raw(op_id, a.add(cur.a_off), b.add(cur.b_off), dst, run);
            } else if sa == 1 {
                bin_scalar_raw(op_id, a.add(cur.a_off), *b.add(cur.b_off), true, dst, run);
            } else if sb == 1 {
                bin_scalar_raw(op_id, b.add(cur.b_off), *a.add(cur.a_off), false, dst, run);
            } else {
                let (av, bv) = (*a.add(cur.a_off), *b.add(cur.b_off));
                let v = match op_id {
                    0 => av + bv,
                    1 => av - bv,
                    2 => av * bv,
                    _ => av / bv,
                };
                core::slice::from_raw_parts_mut(dst, run).fill(v);
            }
            cur.step();
        }
    }
}

#[inline(never)]
fn arith_f32(
    a: &[f32],
    a_dims: &[usize],
    b: &[f32],
    b_dims: &[usize],
    out_dims: &[usize],
    pool: &mut BufferPool,
    op: ArithOp,
) -> Vec<f32> {
    let n = numel_of(out_dims);
    let mut out = pool.take_f32_dirty(n);
    unsafe {
        arith_f32_into(
            op as u8,
            a.as_ptr(),
            a_dims,
            a.len(),
            b.as_ptr(),
            b_dims,
            b.len(),
            out.as_mut_ptr(),
            out_dims,
            n,
        );
    }
    out
}

#[inline(never)]
fn op_binary_arith(
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
    op: ArithOp,
) -> Result<Tensor, &'static str> {
    let a = req(inputs, 0)?;
    let b = req(inputs, 1)?;
    if a.dtype() != b.dtype() {
        return Err("dtype mismatch");
    }
    let (dims, n) = broadcast_dims(&a.dims, &b.dims)?;

    if let (TensorData::F32(x), TensorData::F32(y)) = (&a.data, &b.data) {
        let data = TensorData::F32(arith_f32(x, &a.dims, y, &b.dims, &dims, pool, op));
        return Ok(Tensor { dims, data });
    }

    let mut out_data = TensorData::alloc_unpooled(a.dtype(), n)?;
    let mut cur = BcastCursor::new(&a.dims, &b.dims, &dims);
    if let (TensorData::F64(x), TensorData::F64(y), TensorData::F64(out)) =
        (&a.data, &b.data, &mut out_data)
    {
        for d in out.iter_mut() {
            let (u, v) = (x[cur.a_off], y[cur.b_off]);
            *d = match op {
                ArithOp::Add => u + v,
                ArithOp::Sub => u - v,
                ArithOp::Mul => u * v,
                ArithOp::Div => u / v,
            };
            cur.step();
        }
    } else if matches!(a.dtype(), DataType::Int64 | DataType::Int32) {
        for i in 0..n {
            let u = read_as_i64(&a.data, cur.a_off).unwrap_or(0);
            let v = read_as_i64(&b.data, cur.b_off).unwrap_or(0);
            let r = match op {
                ArithOp::Add => u.wrapping_add(v),
                ArithOp::Sub => u.wrapping_sub(v),
                ArithOp::Mul => u.wrapping_mul(v),
                ArithOp::Div => {
                    if v == 0 {
                        return Err("div by zero");
                    }
                    u.wrapping_div(v)
                }
            };
            write_from_i64(&mut out_data, i, r);
            cur.step();
        }
    } else {
        return Err("bad dtype");
    }
    Ok(Tensor { dims, data: out_data })
}

#[inline(never)]
fn op_pow(inputs: &[Option<&Tensor>], pool: &mut BufferPool) -> Result<Tensor, &'static str> {
    let a = req(inputs, 0)?;
    let b = req(inputs, 1)?;
    let (dims, n) = broadcast_dims(&a.dims, &b.dims)?;
    let x = match &a.data {
        TensorData::F32(x) => x,
        _ => return Err("bad dtype"),
    };
    let mut out = pool.take_f32_dirty(n);
    if n > 0 {
        if b.numel() == 1 {
            let e = read_as_f64(&b.data, 0) as f32;
            unsafe { pow_scalar_raw(x.as_ptr(), e, out.as_mut_ptr(), x.len()); }
        } else if a.numel() == 1 && x[0] > 0.0 {
            if let TensorData::F32(y) = &b.data {
                let scale = ln_scalar(x[0]);
                unsafe {
                    bin_scalar_raw(2, y.as_ptr(), scale, true, out.as_mut_ptr(), n);
                    unary_f32_raw(2, out.as_mut_ptr(), out.as_mut_ptr(), n);
                }
            } else {
                let mut cur = BcastCursor::new(&a.dims, &b.dims, &dims);
                for d in out.iter_mut() {
                    let u = x[cur.a_off];
                    let v = read_as_f64(&b.data, cur.b_off) as f32;
                    *d = pow_f32_scalar(u, v);
                    cur.step();
                }
            }
        } else {
            let mut cur = BcastCursor::new(&a.dims, &b.dims, &dims);
            for d in out.iter_mut() {
                let u = x[cur.a_off];
                let v = read_as_f64(&b.data, cur.b_off) as f32;
                *d = pow_f32_scalar(u, v);
                cur.step();
            }
        }
    }
    Ok(Tensor {
        dims,
        data: TensorData::F32(out),
    })
}

#[inline(never)]
fn op_min(inputs: &[Option<&Tensor>], pool: &mut BufferPool) -> Result<Tensor, &'static str> {
    let first = req(inputs, 0)?;
    let mut acc_dims = first.dims.clone();
    let mut acc_data = clone_tensor_data(&first.data, pool);

    for item in inputs.iter().skip(1) {
        let rhs = item.ok_or("missing input")?;
        if acc_data.dtype() != rhs.dtype() {
            return Err("dtype mismatch");
        }
        let (dims, n) = broadcast_dims(&acc_dims, &rhs.dims)?;
        let mut next = TensorData::alloc_like_dirty(rhs.dtype(), n, pool)?;
        let mut cur = BcastCursor::new(&acc_dims, &rhs.dims, &dims);
        if matches!(rhs.dtype(), DataType::Float | DataType::Double) {
            for i in 0..n {
                write_from_f64(&mut next, i, f64::min(read_as_f64(&acc_data, cur.a_off), read_as_f64(&rhs.data, cur.b_off)));
                cur.step();
            }
        } else if matches!(rhs.dtype(), DataType::Int64 | DataType::Int32) {
            for i in 0..n {
                let u = read_as_i64(&acc_data, cur.a_off).unwrap_or(0);
                let v = read_as_i64(&rhs.data, cur.b_off).unwrap_or(0);
                write_from_i64(&mut next, i, u.min(v));
                cur.step();
            }
        } else {
            return Err("bad dtype");
        }
        if let TensorData::F32(old) = acc_data {
            pool.recycle_f32(old);
        }
        acc_data = next;
        acc_dims = dims;
    }

    Ok(Tensor {
        dims: acc_dims,
        data: acc_data,
    })
}

fn cmp_elem(a: &TensorData, ao: usize, b: &TensorData, bo: usize, op: CmpOp) -> Result<u8, &'static str> {
    if matches!(op, CmpOp::And) {
        return match (a, b) {
            (TensorData::Bool(x), TensorData::Bool(y)) => {
                Ok(((x[ao] != 0) && (y[bo] != 0)) as u8)
            }
            _ => Err("bad compare dtype"),
        };
    }
    let ord = match (a, b) {
        (TensorData::F32(x), TensorData::F32(y)) => x[ao].partial_cmp(&y[bo]),
        (TensorData::F64(x), TensorData::F64(y)) => x[ao].partial_cmp(&y[bo]),
        (TensorData::I64(x), TensorData::I64(y)) => Some(x[ao].cmp(&y[bo])),
        (TensorData::I32(x), TensorData::I32(y)) => Some(x[ao].cmp(&y[bo])),
        (TensorData::Bool(x), TensorData::Bool(y)) => Some(x[ao].cmp(&y[bo])),
        _ => return Err("bad compare dtype"),
    };
    Ok(match (ord, op) {
        (Some(core::cmp::Ordering::Equal), CmpOp::Equal | CmpOp::LessOrEqual) => 1,
        (Some(core::cmp::Ordering::Greater), CmpOp::Greater) => 1,
        (Some(core::cmp::Ordering::Less), CmpOp::Less | CmpOp::LessOrEqual) => 1,
        _ => 0,
    })
}

#[inline(never)]
fn op_compare(inputs: &[Option<&Tensor>], op: CmpOp) -> Result<Tensor, &'static str> {
    let a = req(inputs, 0)?;
    let b = req(inputs, 1)?;
    let (dims, n) = broadcast_dims(&a.dims, &b.dims)?;
    let mut out = vec![0u8; n];
    if n > 0 {
        let mut cur = BcastCursor::new(&a.dims, &b.dims, &dims);
        for d in out.iter_mut() {
            *d = cmp_elem(&a.data, cur.a_off, &b.data, cur.b_off, op)?;
            cur.step();
        }
    } else if a.dtype() != b.dtype()
        || (matches!(op, CmpOp::And) && a.dtype() != DataType::Bool)
        || matches!(a.dtype(), DataType::Float16 | DataType::Int8 | DataType::Int4)
    {
        return Err("bad compare dtype");
    }
    Ok(Tensor {
        dims,
        data: TensorData::Bool(out),
    })
}

#[allow(clippy::too_many_arguments)]
fn where_bytes(
    cond: &[u8],
    c_dims: &[usize],
    x: &[u8],
    x_dims: &[usize],
    y: &[u8],
    y_dims: &[usize],
    out: &mut [u8],
    out_dims: &[usize],
    es: usize,
) {
    let n = numel_of(out_dims);
    if n == 0 {
        return;
    }
    unsafe {
        if c_dims == x_dims && c_dims == y_dims {
            for (i, &c) in cond.iter().enumerate() {
                copy_elem_unchecked(out, i, if c != 0 { x } else { y }, i, es);
            }
            return;
        }
        let rank = out_dims.len();
        let mut cs_u = [0usize; 8];
        let mut cs = [0isize; 8];
        broadcast_strides_into(c_dims, out_dims, &mut cs_u[..rank]);
        for d in 0..rank {
            cs[d] = cs_u[d] as isize;
        }
        let mut c_cur = StridedCursor::new(out_dims, &cs[..rank], 0);
        let mut xy_cur = BcastCursor::new(x_dims, y_dims, out_dims);
        for i in 0..n {
            if *cond.get_unchecked(c_cur.off as usize) != 0 {
                copy_elem_unchecked(out, i, x, xy_cur.a_off, es);
            } else {
                copy_elem_unchecked(out, i, y, xy_cur.b_off, es);
            }
            c_cur.step();
            xy_cur.step();
        }
    }
}

#[inline(never)]
fn op_where(inputs: &[Option<&Tensor>], pool: &mut BufferPool) -> Result<Tensor, &'static str> {
    let cond = req(inputs, 0)?;
    let x = req(inputs, 1)?;
    let y = req(inputs, 2)?;
    if x.dtype() != y.dtype() {
        return Err("dtype mismatch");
    }
    let es = x.data.elem_size().ok_or("bad dtype")?;
    let x_bytes = x.data.as_bytes().ok_or("bad dtype")?;
    let y_bytes = y.data.as_bytes().ok_or("bad dtype")?;
    let c = cond.bool_slice()?;
    let cx = broadcast_shape(&cond.dims, &x.dims)?;
    let (dims, n) = broadcast_dims(&cx, &y.dims)?;

    let mut out_data = TensorData::alloc_like_dirty(x.dtype(), n, pool)?;
    let out_bytes = out_data.as_bytes_mut().ok_or("bad dtype")?;
    where_bytes(
        c, &cond.dims, x_bytes, &x.dims, y_bytes, &y.dims, out_bytes, &dims, es,
    );
    Ok(Tensor {
        dims,
        data: out_data,
    })
}

#[inline(never)]
fn op_unary_vec(
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
    op_id: u8,
) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    let v = x.f32_slice()?;
    let mut out = pool.take_f32_dirty(v.len());
    unsafe { unary_f32_raw(op_id, v.as_ptr(), out.as_mut_ptr(), v.len()); }
    Ok(Tensor {
        dims: x.dims.clone(),
        data: TensorData::F32(out),
    })
}

#[inline(never)]
fn op_unary_float_op(
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
    op_id: u8,
    f64_fn: fn(f64) -> f64,
) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    let data = match &x.data {
        TensorData::F32(v) => {
            let mut out = pool.take_f32_dirty(v.len());
            unsafe { unary_f32_raw(op_id, v.as_ptr(), out.as_mut_ptr(), v.len()); }
            TensorData::F32(out)
        }
        TensorData::F64(v) => TensorData::F64(v.iter().map(|&val| f64_fn(val)).collect()),
        _ => return Err("bad dtype"),
    };
    Ok(Tensor {
        dims: x.dims.clone(),
        data,
    })
}

#[inline(never)]
fn op_leaky_relu(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    let alpha = node.attr_float("alpha").unwrap_or(0.01);
    let v = x.f32_slice()?;
    let mut out = pool.take_f32_dirty(v.len());
    leaky_relu_f32(v, alpha, &mut out);
    Ok(Tensor {
        dims: x.dims.clone(),
        data: TensorData::F32(out),
    })
}

fn opt_scalar_f64(t: Option<&Tensor>, default: f64) -> f64 {
    match t {
        Some(x) if x.numel() > 0 => read_as_f64(&x.data, 0),
        _ => default,
    }
}

fn opt_scalar_i64(t: Option<&Tensor>, default: i64) -> i64 {
    t.and_then(|x| if x.numel() > 0 { read_as_i64(&x.data, 0) } else { None }).unwrap_or(default)
}

#[inline(never)]
fn op_clip(inputs: &[Option<&Tensor>], pool: &mut BufferPool) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    let min_t = opt(inputs, 1);
    let max_t = opt(inputs, 2);

    let n = x.numel();
    let mut out_data = TensorData::alloc_like_dirty(x.dtype(), n, pool)?;
    match (&x.data, &mut out_data) {
        (TensorData::F32(v), TensorData::F32(out)) => {
            let lo = opt_scalar_f64(min_t, f64::NEG_INFINITY) as f32;
            let hi = opt_scalar_f64(max_t, f64::INFINITY) as f32;
            for (dst, &val) in out.iter_mut().zip(v.iter()) {
                *dst = clamp_f32(val, lo, hi);
            }
        }
        (TensorData::F64(v), TensorData::F64(out)) => {
            let lo = opt_scalar_f64(min_t, f64::NEG_INFINITY);
            let hi = opt_scalar_f64(max_t, f64::INFINITY);
            for (dst, &val) in out.iter_mut().zip(v.iter()) {
                *dst = clamp_f64(val, lo, hi);
            }
        }
        _ if matches!(x.dtype(), DataType::Int64 | DataType::Int32) => {
            let lo = opt_scalar_i64(min_t, i64::MIN);
            let hi = opt_scalar_i64(max_t, i64::MAX);
            for i in 0..n {
                let v = read_as_i64(&x.data, i).unwrap_or(0);
                write_from_i64(&mut out_data, i, clamp_i64(v, lo, hi));
            }
        }
        _ => return Err("bad dtype"),
    }
    Ok(Tensor {
        dims: x.dims.clone(),
        data: out_data,
    })
}

#[inline(never)]
fn op_layer_norm(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    let scale = req(inputs, 1)?;
    let bias = opt(inputs, 2);
    let axis = node.attr_int("axis").unwrap_or(-1);
    let eps = node.attr_float("epsilon").unwrap_or(1e-5) as f64;

    let norm_axis = normalize_axis(axis, x.rank())?;
    let outer = numel_of(&x.dims[..norm_axis]);
    let inner = numel_of(&x.dims[norm_axis..]);

    let x_s = x.f32_slice()?;
    let sc_s = scale.f32_slice()?;
    let bi_s = match bias {
        Some(t) => Some(t.f32_slice()?),
        None => None,
    };
    if sc_s.len() != inner || bi_s.is_some_and(|b| b.len() != inner) {
        return Err("LN: len mismatch");
    }

    let mut out = pool.take_f32_dirty(x_s.len());
    if outer == 0 || inner == 0 {
        return Ok(Tensor {
            dims: x.dims.clone(),
            data: TensorData::F32(out),
        });
    }

    for row in 0..outer {
        let base = row * inner;
        layer_norm_row_f32(
            &x_s[base..base + inner],
            sc_s,
            bi_s,
            &mut out[base..base + inner],
            eps,
        );
    }

    Ok(Tensor {
        dims: x.dims.clone(),
        data: TensorData::F32(out),
    })
}

#[inline(never)]
fn op_softmax(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    let axis = node.attr_int("axis").unwrap_or(-1);
    let ax = normalize_axis(axis, x.rank())?;
    let x_s = x.f32_slice()?;
    let mut out = pool.take_f32_dirty(x_s.len());
    if x_s.is_empty() {
        return Ok(Tensor {
            dims: x.dims.clone(),
            data: TensorData::F32(out),
        });
    }

    let outer = numel_of(&x.dims[..ax]);
    let dim = x.dims[ax];
    let inner = numel_of(&x.dims[ax + 1..]);

    if inner == 1 {
        for r in 0..outer {
            let base = r * dim;
            softmax_row_f32(&x_s[base..base + dim], &mut out[base..base + dim]);
        }
    } else {
        let step = dim * inner;
        for o in 0..outer {
            let ob = o * step;
            for j in 0..inner {
                unsafe {
                    let xp = x_s.as_ptr().add(ob + j);
                    let op = out.as_mut_ptr().add(ob + j);
                    let mut m = f32::NEG_INFINITY;
                    for k in 0..dim {
                        let v = *xp.add(k * inner);
                        if v > m { m = v; }
                    }
                    let mut sum = 0.0f32;
                    for k in 0..dim {
                        let e = exp_scalar(*xp.add(k * inner) - m);
                        *op.add(k * inner) = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum;
                    for k in 0..dim {
                        *op.add(k * inner) *= inv;
                    }
                }
            }
        }
    }

    Ok(Tensor {
        dims: x.dims.clone(),
        data: TensorData::F32(out),
    })
}

struct ReducePlan {
    noop: bool,
    out_dims: Vec<usize>,
    map: [isize; 8],
    out_n: usize,
    reduce_count: usize,
    all_reduced: bool,
    last_only: bool,
}

#[inline(never)]
fn prepare_reduce(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    dims: &[usize],
) -> Result<ReducePlan, &'static str> {
    let rank = dims.len();
    if rank > 8 {
        return Err("rank > 8");
    }
    let keepdims = node.attr_int("keepdims").unwrap_or(1) != 0;
    let noop_attr = node.attr_int("noop_with_empty_axes").unwrap_or(0) != 0;
    let mut axes_buf = [0i64; 8];
    let raw_axes: Option<&[i64]> = if let Some(t) = opt(inputs, 1) {
        let n = read_i64_into(t, &mut axes_buf)?;
        Some(&axes_buf[..n])
    } else {
        node.attr_ints("axes")
    };

    let mut is_reduced = [false; 8];
    let noop = match raw_axes {
        Some(axes) if !axes.is_empty() => {
            for &a in axes {
                is_reduced[normalize_axis(a, rank)?] = true;
            }
            false
        }
        Some(_) if noop_attr => true,
        _ => {
            is_reduced[..rank].fill(true);
            false
        }
    };
    if noop {
        return Ok(ReducePlan {
            noop: true,
            out_dims: dims.to_vec(),
            map: [0; 8],
            out_n: 0,
            reduce_count: 1,
            all_reduced: false,
            last_only: false,
        });
    }

    let mut out_dims = Vec::with_capacity(rank);
    let mut reduce_count = 1usize;
    let mut all_reduced = true;
    for d in 0..rank {
        if is_reduced[d] {
            reduce_count *= dims[d];
            if keepdims {
                out_dims.push(1);
            }
        } else {
            all_reduced = false;
            out_dims.push(dims[d]);
        }
    }
    let last_only = rank >= 1 && is_reduced[rank - 1] && is_reduced[..rank - 1].iter().all(|&r| !r);

    let mut map = [0isize; 8];
    let mut stride = 1isize;
    for d in (0..rank).rev() {
        if !is_reduced[d] {
            map[d] = stride;
            stride *= dims[d] as isize;
        }
    }

    Ok(ReducePlan {
        noop: false,
        out_dims,
        map,
        out_n: stride as usize,
        reduce_count,
        all_reduced,
        last_only,
    })
}

#[inline(never)]
fn op_reduce(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
    is_mean: bool,
) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    let p = prepare_reduce(node, inputs, &x.dims)?;
    if p.noop {
        return Ok(Tensor {
            dims: p.out_dims,
            data: clone_tensor_data(&x.data, pool),
        });
    }
    if is_mean && p.reduce_count == 0 {
        return Err("empty reduce");
    }
    let scale = if is_mean { 1.0 / p.reduce_count as f64 } else { 1.0 };
    let map = &p.map[..x.rank()];
    let out_n = p.out_n;

    let mut out_data = TensorData::alloc_like(x.dtype(), out_n, pool)?;
    if let (TensorData::F32(src), TensorData::F32(out)) = (&x.data, &mut out_data) {
        if p.all_reduced || p.last_only {
            let inner = if p.all_reduced { src.len() } else { *x.dims.last().unwrap_or(&1) };
            let rows = if p.all_reduced { out_n.min(1) } else { out_n };
            for (r, dst) in out[..rows].iter_mut().enumerate() {
                let row = &src[r * inner..(r + 1) * inner];
                *dst = (sum_f32_to_f64(row) * scale) as f32;
            }
        } else if out_n > 0 && !src.is_empty() {
            let mut acc = vec![0.0f64; out_n];
            let mut cur = StridedCursor::new(&x.dims, map, 0);
            for &v in src {
                acc[cur.off as usize] += v as f64;
                cur.step();
            }
            for (dst, &s) in out.iter_mut().zip(acc.iter()) {
                *dst = (s * scale) as f32;
            }
        }
    } else if matches!(x.dtype(), DataType::Double | DataType::Int64 | DataType::Int32) {
        let n = x.numel();
        if out_n > 0 && n > 0 {
            let is_f64 = x.dtype() == DataType::Double;
            if is_mean && !is_f64 {
                return Err("bad dtype");
            }
            let mut cur = StridedCursor::new(&x.dims, map, 0);
            for i in 0..n {
                let o = cur.off as usize;
                if is_f64 {
                    let v = read_as_f64(&out_data, o) + read_as_f64(&x.data, i);
                    write_from_f64(&mut out_data, o, v);
                } else {
                    let v = read_as_i64(&out_data, o)
                        .unwrap_or(0)
                        .wrapping_add(read_as_i64(&x.data, i).unwrap_or(0));
                    write_from_i64(&mut out_data, o, v);
                }
                cur.step();
            }
            if is_mean {
                for i in 0..out_n {
                    let v = read_as_f64(&out_data, i);
                    write_from_f64(&mut out_data, i, v * scale);
                }
            }
        }
    } else {
        return Err("bad dtype");
    }

    Ok(Tensor {
        dims: p.out_dims,
        data: out_data,
    })
}

fn cumsum_index(k: usize, dim: usize, reverse: bool) -> usize {
    if reverse { dim - 1 - k } else { k }
}

#[inline(never)]
fn op_cumsum(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    let axis_t = req(inputs, 1)?;
    let axes = axis_t.as_i64_cow()?;
    if axes.len() != 1 {
        return Err("bad axis");
    }
    let ax = normalize_axis(axes[0], x.rank())?;
    let exclusive = node.attr_int("exclusive").unwrap_or(0) != 0;
    let reverse = node.attr_int("reverse").unwrap_or(0) != 0;

    let dt = x.dtype();
    let is_int = matches!(dt, DataType::Int64 | DataType::Int32);
    if !is_int && !matches!(dt, DataType::Float | DataType::Double) {
        return Err("bad dtype");
    }

    let outer = numel_of(&x.dims[..ax]);
    let dim = x.dims[ax];
    let inner = numel_of(&x.dims[ax + 1..]);
    let step = dim * inner;
    let mut out_data = TensorData::alloc_like(dt, x.numel(), pool)?;

    for o in 0..outer {
        let ob = o * step;
        for j in 0..inner {
            let mut acc_i = 0i64;
            let mut acc_f = 0.0f64;
            for step_i in 0..dim {
                let k = cumsum_index(step_i, dim, reverse);
                let idx = ob + k * inner + j;
                if is_int {
                    let v = read_as_i64(&x.data, idx).unwrap_or(0);
                    let w = if exclusive {
                        let prev = acc_i;
                        acc_i = acc_i.wrapping_add(v);
                        prev
                    } else {
                        acc_i = acc_i.wrapping_add(v);
                        acc_i
                    };
                    write_from_i64(&mut out_data, idx, w);
                } else {
                    let v = read_as_f64(&x.data, idx);
                    let w = if exclusive {
                        let prev = acc_f;
                        acc_f += v;
                        prev
                    } else {
                        acc_f += v;
                        acc_f
                    };
                    write_from_f64(&mut out_data, idx, w);
                }
            }
        }
    }

    Ok(Tensor {
        dims: x.dims.clone(),
        data: out_data,
    })
}

#[inline(never)]
fn op_resize(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    if node.attr_str("mode").unwrap_or("nearest") != "nearest" {
        return Err("bad resize mode");
    }
    let rank = x.rank();
    if rank > 8 {
        return Err("rank > 8");
    }
    let in_dims = &x.dims;

    let scales_t = opt(inputs, 2).filter(|t| t.numel() > 0);
    let sizes_t = opt(inputs, 3).filter(|t| t.numel() > 0);

    let mut out_dims = Vec::with_capacity(rank);
    let mut scales = [1.0f64; 8];
    if let Some(s) = sizes_t {
        let mut raw = [0i64; 8];
        if read_i64_into(s, &mut raw)? != rank {
            return Err("bad sizes len");
        }
        for d in 0..rank {
            if raw[d] < 0 {
                return Err("bad size");
            }
            let o = raw[d] as usize;
            out_dims.push(o);
            scales[d] = if in_dims[d] > 0 { o as f64 / in_dims[d] as f64 } else { 1.0 };
        }
    } else if let Some(s) = scales_t {
        if s.numel() != rank || !matches!(s.dtype(), DataType::Float | DataType::Double) {
            return Err("bad scales");
        }
        for d in 0..rank {
            let sc = read_as_f64(&s.data, d);
            scales[d] = sc;
            out_dims.push(floor_f64(in_dims[d] as f64 * sc).max(0.0) as usize);
        }
    } else {
        return Err("no scales/sizes");
    }

    let src = x.f32_slice()?;
    let out_n = checked_numel_of(&out_dims)?;
    let mut out = pool.take_f32_dirty(out_n);
    if out_n == 0 {
        return Ok(Tensor { dims: out_dims, data: TensorData::F32(out) });
    }
    if out_dims == *in_dims {
        copy_slice(&mut out, src);
        return Ok(Tensor { dims: out_dims, data: TensorData::F32(out) });
    }

    let mut flat_idx = Vec::with_capacity(out_dims.iter().sum());
    let mut offsets = [0usize; 8];
    for d in 0..rank {
        let id = in_dims[d];
        if id == 0 {
            return Err("empty dim");
        }
        offsets[d] = flat_idx.len();
        let max_i = (id - 1) as isize;
        let sc = scales[d];
        for i in 0..out_dims[d] {
            flat_idx.push(clamp_isize(floor_f64(i as f64 / sc) as isize, 0, max_i) as usize);
        }
    }

    let mut in_strides = [0usize; 8];
    compute_strides_into(in_dims, &mut in_strides[..rank]);
    let zero_strides = [0isize; 8];
    let mut cur = StridedCursor::new(&out_dims, &zero_strides[..rank], 0);
    for dst in out.iter_mut() {
        let mut soff = 0usize;
        for d in 0..rank {
            unsafe {
                let idx = *flat_idx.get_unchecked(*offsets.get_unchecked(d) + *cur.coord.get_unchecked(d));
                soff += idx * *in_strides.get_unchecked(d);
            }
        }
        *dst = unsafe { *src.get_unchecked(soff) };
        cur.step();
    }

    Ok(Tensor {
        dims: out_dims,
        data: TensorData::F32(out),
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PadMode {
    Constant,
    Reflect,
    Edge,
}

fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let n = len as isize;
    let period = 2 * (n - 1);
    let r = idx.rem_euclid(period);
    if r >= n { (period - r) as usize } else { r as usize }
}

fn pad_axis_index(o: usize, pb: usize, id: usize, mode: PadMode) -> usize {
    let idx = o as isize - pb as isize;
    if idx >= 0 && (idx as usize) < id {
        return idx as usize;
    }
    match mode {
        PadMode::Reflect => reflect_index(idx, id),
        PadMode::Edge => clamp_isize(idx, 0, id as isize - 1) as usize,
        PadMode::Constant => usize::MAX,
    }
}

#[allow(clippy::too_many_arguments)]
fn pad_bytes(
    src: &[u8],
    in_dims: &[usize],
    out: &mut [u8],
    out_dims: &[usize],
    pad_begin: &[usize],
    mode: PadMode,
    const_val: &[u8],
    es: usize,
) {
    if out.is_empty() {
        return;
    }
    let rank = in_dims.len();
    let mut in_strides = [0usize; 8];
    compute_strides_into(in_dims, &mut in_strides[..rank]);

    unsafe {
        let out_n = numel_of(out_dims);
        let zero_strides = [0isize; 8];
        let mut cur = StridedCursor::new(out_dims, &zero_strides[..rank], 0);
        for i in 0..out_n {
            let mut soff = 0usize;
            let mut oob = false;
            for d in 0..rank {
                let si = pad_axis_index(*cur.coord.get_unchecked(d), *pad_begin.get_unchecked(d), *in_dims.get_unchecked(d), mode);
                if si == usize::MAX {
                    oob = true;
                    break;
                }
                soff += si * *in_strides.get_unchecked(d);
            }
            if oob {
                copy_elem_unchecked(out, i, const_val, 0, es);
            } else {
                copy_elem_unchecked(out, i, src, soff, es);
            }
            cur.step();
        }
    }
}

#[inline(never)]
fn op_pad(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let data = req(inputs, 0)?;
    let pads_t = req(inputs, 1)?;
    let const_t = opt(inputs, 2);
    let axes_t = opt(inputs, 3);
    let mode = match node.attr_str("mode").unwrap_or("constant") {
        "constant" => PadMode::Constant,
        "reflect" => PadMode::Reflect,
        "edge" => PadMode::Edge,
        _ => return Err("bad pad mode"),
    };

    let es = data.data.elem_size().ok_or("bad dtype")?;
    let src_bytes = data.data.as_bytes().ok_or("bad dtype")?;

    let rank = data.rank();
    if rank > 8 {
        return Err("rank > 8");
    }
    let mut axes = [0usize; 8];
    #[allow(clippy::needless_range_loop)]
    for i in 0..rank { axes[i] = i; }
    let m = if let Some(t) = axes_t {
        let mut raw = [0i64; 8];
        let n_ax = read_i64_into(t, &mut raw)?;
        if n_ax > rank {
            return Err("bad axes");
        }
        #[allow(clippy::needless_range_loop)]
        for i in 0..n_ax {
            axes[i] = normalize_axis(unsafe { *raw.get_unchecked(i) }, rank)?;
        }
        n_ax
    } else {
        rank
    };
    let mut pads = [0i64; 16];
    if read_i64_into(pads_t, &mut pads)? != 2 * m {
        return Err("bad pads len");
    }

    let mut pad_begin = [0usize; 8];
    let mut seen_mask = 0u8;
    let mut out_dims = data.dims.clone();
    for i in 0..m {
        let (p0, p1) = unsafe { (*pads.get_unchecked(i), *pads.get_unchecked(m + i)) };
        if p0 < 0 || p1 < 0 {
            return Err("negative pad");
        }
        let ax = unsafe { *axes.get_unchecked(i) };
        let bit = 1u8 << ax;
        if (seen_mask & bit) != 0 {
            return Err("duplicate axis");
        }
        seen_mask |= bit;
        let pb = p0 as usize;
        let pe = p1 as usize;
        let cur_d = unsafe { *data.dims.get_unchecked(ax) };
        if mode != PadMode::Constant && cur_d == 0 && (pb > 0 || pe > 0) {
            return Err("empty dim");
        }
        let added = pb.checked_add(pe).ok_or("shape overflow")?;
        let new_d = cur_d.checked_add(added).ok_or("shape overflow")?;
        unsafe {
            *pad_begin.get_unchecked_mut(ax) = pb;
            *out_dims.get_unchecked_mut(ax) = new_d;
        }
    }
    let out_n = checked_numel_of(&out_dims)?;

    let mut const_buf = [0u8; 8];
    if let Some(ct) = const_t {
        if ct.dtype() != data.dtype() {
            return Err("dtype mismatch");
        }
        if let Some(cb) = ct.data.as_bytes() {
            if cb.len() >= es {
                unsafe { copy_bytes_unchecked(&mut const_buf, 0, cb, 0, es); }
            }
        }
    }

    let mut out_data = TensorData::alloc_like_dirty(data.dtype(), out_n, pool)?;
    let out_bytes = out_data.as_bytes_mut().ok_or("bad dtype")?;
    pad_bytes(
        src_bytes, &data.dims, out_bytes, &out_dims, &pad_begin[..rank], mode, &const_buf[..es], es,
    );

    Ok(Tensor {
        dims: out_dims,
        data: out_data,
    })
}

#[inline(never)]
fn op_random_normal_like(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
    rng: &mut Rng,
) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    let mean = node.attr_float("mean").unwrap_or(0.0);
    let scale = node.attr_float("scale").unwrap_or(1.0);
    if node.attr_int("dtype").unwrap_or(1) != 1 {
        return Err("bad dtype");
    }
    let n = x.numel();
    let mut out = pool.take_f32_dirty(n);
    rng.fill_normal_f32(&mut out, mean, scale);
    Ok(Tensor {
        dims: x.dims.clone(),
        data: TensorData::F32(out),
    })
}

#[inline(never)]
fn op_constant(node: &NodeProto) -> Result<Tensor, &'static str> {
    let tp = node.attr_tensor("value").ok_or("missing value")?;
    Tensor::from_proto(tp)
}

#[inline(never)]
fn op_constant_of_shape(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let shape_t = req(inputs, 0)?;
    let mut raw_shape = [0i64; 8];
    let rank = read_i64_into(shape_t, &mut raw_shape)?;
    let mut dims = Vec::with_capacity(rank);
    for &d in &raw_shape[..rank] {
        if d < 0 {
            return Err("negative dim");
        }
        dims.push(d as usize);
    }
    let n = checked_numel_of(&dims)?;

    let data = match node.attr_tensor("value") {
        None => TensorData::F32(pool.take_f32(n)),
        Some(tp) => {
            let val = Tensor::from_proto(tp)?;
            let es = val.data.elem_size().ok_or("bad dtype")?;
            let src = val.data.as_bytes().ok_or("bad dtype")?;
            let mut out_data = TensorData::alloc_like_dirty(val.dtype(), n, pool)?;
            if n > 0 && src.len() >= es {
                let dst = out_data.as_bytes_mut().ok_or("bad dtype")?;
                for i in 0..n {
                    unsafe { copy_elem_unchecked(dst, i, src, 0, es); }
                }
            }
            out_data
        }
    };

    Ok(Tensor { dims, data })
}

#[inline(never)]
fn op_shape(node: &NodeProto, inputs: &[Option<&Tensor>]) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    let rank = x.rank() as i64;
    let mut start = node.attr_int("start").unwrap_or(0);
    let mut end = node.attr_int("end").unwrap_or(rank);
    if start < 0 { start += rank; }
    if end < 0 { end += rank; }
    let s = clamp_i64(start, 0, rank) as usize;
    let e = clamp_i64(end, s as i64, rank) as usize;
    let out: Vec<i64> = x.dims[s..e].iter().map(|&d| d as i64).collect();
    Ok(Tensor {
        dims: vec![out.len()],
        data: TensorData::I64(out),
    })
}

#[inline(never)]
pub fn compute_reshape_dims(
    in_dims: &[usize],
    in_numel: usize,
    raw_shape: &[i64],
    allowzero: bool,
) -> Result<Vec<usize>, &'static str> {
    let mut out_dims = Vec::with_capacity(raw_shape.len());
    let mut infer_idx: Option<usize> = None;
    let mut known_prod = 1usize;

    for (i, &d) in raw_shape.iter().enumerate() {
        if d == -1 {
            if infer_idx.is_some() {
                return Err("multiple -1");
            }
            infer_idx = Some(i);
            out_dims.push(1);
        } else if d == 0 && !allowzero {
            let copied = *in_dims.get(i).ok_or("0 dim OOB")?;
            out_dims.push(copied);
            known_prod = known_prod.saturating_mul(copied);
        } else if d < 0 {
            return Err("negative dim");
        } else {
            let u = d as usize;
            out_dims.push(u);
            known_prod = known_prod.saturating_mul(u);
        }
    }

    if let Some(idx) = infer_idx {
        if known_prod == 0 {
            if in_numel == 0 {
                out_dims[idx] = 0;
            } else {
                return Err("cannot infer");
            }
        } else if !in_numel.is_multiple_of(known_prod) {
            return Err("indivisible");
        } else {
            out_dims[idx] = in_numel / known_prod;
        }
    }

    if checked_numel_of(&out_dims)? != in_numel {
        return Err("numel mismatch");
    }
    Ok(out_dims)
}

#[inline(never)]
fn op_reshape(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let data = req(inputs, 0)?;
    let shape_t = req(inputs, 1)?;
    let allowzero = node.attr_int("allowzero").unwrap_or(0) != 0;
    let mut raw = [0i64; 8];
    let m = read_i64_into(shape_t, &mut raw)?;
    let out_dims = compute_reshape_dims(&data.dims, data.numel(), &raw[..m], allowzero)?;
    Ok(Tensor {
        dims: out_dims,
        data: clone_tensor_data(&data.data, pool),
    })
}

fn transpose_u32_fast(
    src: &[u32],
    in_dims: &[usize],
    perm: &[usize],
    out: &mut [u32],
) -> bool {
    let rank = in_dims.len();
    unsafe {
        let sp = src.as_ptr();
        let op = out.as_mut_ptr();
        if (rank == 2 && perm == [1, 0]) || (rank == 3 && perm == [0, 2, 1]) {
            let (outer, b, c) = if rank == 2 {
                (1, in_dims[0], in_dims[1])
            } else {
                (in_dims[0], in_dims[1], in_dims[2])
            };
            let bc = b * c;
            for ia in 0..outer {
                let base = ia * bc;
                for ib in 0..b {
                    let sbase = base + ib * c;
                    for ic in 0..c {
                        *op.add(base + ic * b + ib) = *sp.add(sbase + ic);
                    }
                }
            }
            return true;
        }
        if rank == 4 && perm == [0, 2, 1, 3] {
            let (a, b, c, d) = (in_dims[0], in_dims[1], in_dims[2], in_dims[3]);
            let cd = c * d;
            let bd = b * d;
            let bcd = b * cd;
            for ia in 0..a {
                let ab = ia * bcd;
                for ib in 0..b {
                    for ic in 0..c {
                        core::ptr::copy_nonoverlapping(
                            sp.add(ab + ib * cd + ic * d),
                            op.add(ab + ic * bd + ib * d),
                            d,
                        );
                    }
                }
            }
            return true;
        }
    }
    false
}

fn transpose_bytes(
    src: &[u8],
    in_dims: &[usize],
    perm: &[usize],
    out_dims: &[usize],
    out: &mut [u8],
    es: usize,
) {
    let n = numel_of(out_dims);
    if n == 0 {
        return;
    }
    let rank = in_dims.len();
    if (0..rank).all(|i| perm[i] == i) {
        unsafe { copy_bytes_unchecked(out, 0, src, 0, n * es); }
        return;
    }
    if es == 4 {
        let src_u32 = unsafe { core::slice::from_raw_parts(src.as_ptr() as *const u32, n) };
        let dst_u32 = unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u32, n) };
        if transpose_u32_fast(src_u32, in_dims, perm, dst_u32) {
            return;
        }
    }
    let mut in_strides = [0usize; 8];
    compute_strides_into(in_dims, &mut in_strides[..rank]);
    let mut perm_strides = [0isize; 8];
    for i in 0..rank {
        perm_strides[i] = in_strides[perm[i]] as isize;
    }
    let mut cur = StridedCursor::new(out_dims, &perm_strides[..rank], 0);
    for i in 0..n {
        unsafe { copy_elem_unchecked(out, i, src, cur.off as usize, es); }
        cur.step();
    }
}

#[inline(never)]
fn op_transpose(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let data = req(inputs, 0)?;
    let es = data.data.elem_size().ok_or("bad dtype")?;
    let src_bytes = data.data.as_bytes().ok_or("bad dtype")?;

    let rank = data.rank();
    if rank > 8 {
        return Err("rank > 8");
    }
    let mut perm = [0usize; 8];
    match node.attr_ints("perm") {
        Some(p) => {
            if p.len() != rank {
                return Err("bad perm");
            }
            let mut seen = [false; 8];
            for (i, &a) in p.iter().enumerate() {
                if a < 0 || a as usize >= rank || seen[a as usize] {
                    return Err("bad perm");
                }
                seen[a as usize] = true;
                perm[i] = a as usize;
            }
        }
        None => {
            #[allow(clippy::needless_range_loop)]
            for i in 0..rank {
                perm[i] = rank - 1 - i;
            }
        }
    }

    let mut out_dims = Vec::with_capacity(rank);
    for &p in &perm[..rank] {
        out_dims.push(data.dims[p]);
    }
    let n = numel_of(&out_dims);
    let mut out_data = TensorData::alloc_like_dirty(data.dtype(), n, pool)?;
    let dst_bytes = out_data.as_bytes_mut().ok_or("bad dtype")?;
    transpose_bytes(src_bytes, &data.dims, &perm[..rank], &out_dims, dst_bytes, es);

    Ok(Tensor {
        dims: out_dims,
        data: out_data,
    })
}

fn slice_bytes(
    src: &[u8],
    in_dims: &[usize],
    starts: &[isize],
    steps: &[isize],
    out_dims: &[usize],
    out: &mut [u8],
    es: usize,
) {
    let n = numel_of(out_dims);
    if n == 0 {
        return;
    }
    let rank = in_dims.len();
    let mut in_strides = [0usize; 8];
    compute_strides_into(in_dims, &mut in_strides[..rank]);

    let mut step_strides = [0isize; 8];
    let mut soff = 0isize;
    for d in 0..rank {
        unsafe {
            let st = *steps.get_unchecked(d) * *in_strides.get_unchecked(d) as isize;
            *step_strides.get_unchecked_mut(d) = st;
            soff += *starts.get_unchecked(d) * *in_strides.get_unchecked(d) as isize;
        }
    }

    let contig_last = rank >= 1 && steps[rank - 1] == 1;
    let cursor_rank = if contig_last { rank - 1 } else { rank };
    let run_bytes = if contig_last { out_dims[rank - 1] * es } else { es };
    let outer = numel_of(&out_dims[..cursor_rank]);

    let mut cur = StridedCursor::new(&out_dims[..cursor_rank], &step_strides[..cursor_rank], soff);
    let mut dst = 0usize;
    for _ in 0..outer {
        unsafe { copy_bytes_unchecked(out, dst, src, (cur.off as usize) * es, run_bytes); }
        dst += run_bytes;
        cur.step();
    }
}

#[inline(never)]
fn op_slice(inputs: &[Option<&Tensor>], pool: &mut BufferPool) -> Result<Tensor, &'static str> {
    let data = req(inputs, 0)?;
    let starts_t = req(inputs, 1)?;
    let ends_t = req(inputs, 2)?;
    let axes_t = opt(inputs, 3);
    let steps_t = opt(inputs, 4);

    let es = data.data.elem_size().ok_or("bad dtype")?;
    let src_bytes = data.data.as_bytes().ok_or("bad dtype")?;

    let rank = data.rank();
    if rank > 8 {
        return Err("rank > 8");
    }
    let mut raw_starts = [0i64; 8];
    let mut raw_ends = [0i64; 8];
    let m = read_i64_into(starts_t, &mut raw_starts)?;
    if m > rank || read_i64_into(ends_t, &mut raw_ends)? != m {
        return Err("bad slice lens");
    }

    let mut axes = [0usize; 8];
    #[allow(clippy::needless_range_loop)]
    for i in 0..m { axes[i] = i; }
    if let Some(t) = axes_t {
        let mut raw = [0i64; 8];
        if read_i64_into(t, &mut raw)? != m {
            return Err("bad slice axes");
        }
        let mut seen_mask = 0u8;
        for i in 0..m {
            let ax = normalize_axis(unsafe { *raw.get_unchecked(i) }, rank)?;
            let bit = 1u8 << ax;
            if (seen_mask & bit) != 0 {
                return Err("duplicate axis");
            }
            seen_mask |= bit;
            unsafe { *axes.get_unchecked_mut(i) = ax; }
        }
    }

    let mut steps_in = [1i64; 8];
    if let Some(t) = steps_t {
        if read_i64_into(t, &mut steps_in)? != m {
            return Err("bad slice steps");
        }
    }

    let mut eff_starts = [0isize; 8];
    let mut eff_steps = [1isize; 8];
    let mut out_dims = data.dims.clone();

    for i in 0..m {
        let ax = unsafe { *axes.get_unchecked(i) };
        let step = unsafe { *steps_in.get_unchecked(i) };
        if step == 0 {
            return Err("zero step");
        }
        let dim = unsafe { *data.dims.get_unchecked(ax) } as i64;
        let mut s = unsafe { *raw_starts.get_unchecked(i) };
        let mut e = unsafe { *raw_ends.get_unchecked(i) };
        if s < 0 { s = s.saturating_add(dim); }
        if e < 0 { e = e.saturating_add(dim); }
        let (len, clamped_step): (usize, isize) = if step > 0 {
            s = clamp_i64(s, 0, dim);
            e = clamp_i64(e, 0, dim);
            if e > s {
                let ustep = if step > dim { dim as usize + 1 } else { step as usize };
                let l = (e as isize - s as isize - 1) as usize / ustep + 1;
                (l, if l <= 1 { 0 } else { ustep as isize })
            } else { (0, 0) }
        } else {
            s = clamp_i64(s, -1, dim - 1);
            e = clamp_i64(e, -1, dim - 1);
            if s > e {
                let ustep = if step < -dim { dim as usize + 1 } else { (-step) as usize };
                let l = (s as isize - e as isize - 1) as usize / ustep + 1;
                (l, if l <= 1 { 0 } else { -(ustep as isize) })
            } else { (0, 0) }
        };
        unsafe {
            *eff_starts.get_unchecked_mut(ax) = s as isize;
            *eff_steps.get_unchecked_mut(ax) = clamped_step;
            *out_dims.get_unchecked_mut(ax) = len;
        }
    }

    let n = checked_numel_of(&out_dims)?;
    let mut out_data = TensorData::alloc_like_dirty(data.dtype(), n, pool)?;
    let dst_bytes = out_data.as_bytes_mut().ok_or("bad dtype")?;
    slice_bytes(src_bytes, &data.dims, &eff_starts[..rank], &eff_steps[..rank], &out_dims, dst_bytes, es);

    Ok(Tensor {
        dims: out_dims,
        data: out_data,
    })
}

#[inline(never)]
fn op_concat(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let first = inputs.iter().flatten().copied().next().ok_or("missing input")?;
    let dtype = first.dtype();
    let es = first.data.elem_size().ok_or("bad dtype")?;
    let rank = first.rank();
    let axis = node.attr_int("axis").ok_or("missing axis")?;
    let ax = normalize_axis(axis, rank)?;

    let mut out_dims = first.dims.clone();
    let mut total_axis = 0usize;
    for t in inputs.iter().flatten().copied() {
        if t.rank() != rank || t.dtype() != dtype || t.data.as_bytes().is_none() {
            return Err("concat mismatch");
        }
        for d in 0..rank {
            if d != ax && t.dims[d] != first.dims[d] {
                return Err("concat mismatch");
            }
        }
        total_axis = total_axis.checked_add(t.dims[ax]).ok_or("shape overflow")?;
    }
    out_dims[ax] = total_axis;

    let outer = numel_of(&first.dims[..ax]);
    let inner = numel_of(&first.dims[ax + 1..]);
    let n = checked_numel_of(&out_dims)?;

    let mut out_data = TensorData::alloc_like_dirty(dtype, n, pool)?;
    let dst = out_data.as_bytes_mut().ok_or("bad dtype")?;
    let dst_row_stride = total_axis * inner * es;
    for o in 0..outer {
        let mut dst_off = o * dst_row_stride;
        for t in inputs.iter().flatten().copied() {
            let src = t.data.as_bytes().unwrap_or(&[]);
            let chunk = t.dims[ax] * inner * es;
            if chunk > 0 {
                unsafe { copy_bytes_unchecked(dst, dst_off, src, o * chunk, chunk); }
                dst_off += chunk;
            }
        }
    }

    Ok(Tensor {
        dims: out_dims,
        data: out_data,
    })
}

#[inline(never)]
pub fn compute_unsqueeze_dims(in_dims: &[usize], raw_axes: &[i64]) -> Result<Vec<usize>, &'static str> {
    let out_rank = in_dims.len() + raw_axes.len();
    let mut axes = Vec::with_capacity(raw_axes.len());
    for &a in raw_axes {
        axes.push(normalize_axis(a, out_rank)?);
    }
    insertion_sort_usize(&mut axes);
    for w in axes.windows(2) {
        if w[0] == w[1] {
            return Err("duplicate axis");
        }
    }

    let mut out_dims = Vec::with_capacity(out_rank);
    let mut in_i = 0usize;
    let mut ax_i = 0usize;
    for d in 0..out_rank {
        if ax_i < axes.len() && axes[ax_i] == d {
            out_dims.push(1);
            ax_i += 1;
        } else {
            out_dims.push(in_dims[in_i]);
            in_i += 1;
        }
    }
    Ok(out_dims)
}

#[inline(never)]
fn op_unsqueeze(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let data = req(inputs, 0)?;
    let mut ax_buf = [0i64; 8];
    let raw_axes: &[i64] = if let Some(t) = opt(inputs, 1) {
        let m = read_i64_into(t, &mut ax_buf)?;
        &ax_buf[..m]
    } else if let Some(a) = node.attr_ints("axes") {
        a
    } else {
        return Err("missing axes");
    };
    let out_dims = compute_unsqueeze_dims(&data.dims, raw_axes)?;
    Ok(Tensor {
        dims: out_dims,
        data: clone_tensor_data(&data.data, pool),
    })
}

fn gather_bytes(
    src: &[u8],
    outer: usize,
    axis_dim: usize,
    inner: usize,
    indices: &[usize],
    out: &mut [u8],
    es: usize,
) {
    let chunk = inner * es;
    let src_outer_stride = axis_dim * chunk;
    let dst_outer_stride = indices.len() * chunk;
    for o in 0..outer {
        let sb = o * src_outer_stride;
        let db = o * dst_outer_stride;
        for (k, &i) in indices.iter().enumerate() {
            unsafe { copy_bytes_unchecked(out, db + k * chunk, src, sb + i * chunk, chunk); }
        }
    }
}

#[inline(never)]
fn op_gather(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let data = req(inputs, 0)?;
    let indices = req(inputs, 1)?;
    let es = data.data.elem_size().ok_or("bad dtype")?;
    let src_bytes = data.data.as_bytes().ok_or("bad dtype")?;

    let axis = node.attr_int("axis").unwrap_or(0);
    let ax = normalize_axis(axis, data.rank())?;

    let outer = numel_of(&data.dims[..ax]);
    let axis_dim = data.dims[ax];
    let inner = numel_of(&data.dims[ax + 1..]);

    let raw_idx = indices.as_i64_cow()?;
    let mut norm_idx = Vec::with_capacity(raw_idx.len());
    for &i in raw_idx.iter() {
        let j = if i < 0 { i + axis_dim as i64 } else { i };
        if j < 0 || j as usize >= axis_dim {
            return Err("gather OOB");
        }
        norm_idx.push(j as usize);
    }

    let mut out_dims = Vec::with_capacity(data.rank() - 1 + indices.rank());
    out_dims.extend_from_slice(&data.dims[..ax]);
    out_dims.extend_from_slice(&indices.dims);
    out_dims.extend_from_slice(&data.dims[ax + 1..]);
    let n = checked_numel_of(&out_dims)?;

    let mut out_data = TensorData::alloc_like_dirty(data.dtype(), n, pool)?;
    let dst_bytes = out_data.as_bytes_mut().ok_or("bad dtype")?;
    gather_bytes(src_bytes, outer, axis_dim, inner, &norm_idx, dst_bytes, es);

    Ok(Tensor {
        dims: out_dims,
        data: out_data,
    })
}

fn expand_bytes(src: &[u8], src_dims: &[usize], out_dims: &[usize], out: &mut [u8], es: usize) {
    let n = numel_of(out_dims);
    if n == 0 {
        return;
    }
    if src_dims == out_dims {
        unsafe { copy_bytes_unchecked(out, 0, src, 0, n * es); }
        return;
    }
    let rank = out_dims.len();
    let mut b_strides = [0usize; 8];
    broadcast_strides_into(src_dims, out_dims, &mut b_strides[..rank]);
    let mut strides = [0isize; 8];
    for i in 0..rank {
        strides[i] = b_strides[i] as isize;
    }
    let mut cur = StridedCursor::new(out_dims, &strides[..rank], 0);
    for i in 0..n {
        unsafe { copy_elem_unchecked(out, i, src, cur.off as usize, es); }
        cur.step();
    }
}

#[inline(never)]
fn op_expand(inputs: &[Option<&Tensor>], pool: &mut BufferPool) -> Result<Tensor, &'static str> {
    let data = req(inputs, 0)?;
    let shape_t = req(inputs, 1)?;
    let es = data.data.elem_size().ok_or("bad dtype")?;
    let src_bytes = data.data.as_bytes().ok_or("bad dtype")?;

    let mut raw_shape = [0i64; 8];
    let rank = read_i64_into(shape_t, &mut raw_shape)?;
    let mut target = [0usize; 8];
    for i in 0..rank {
        if raw_shape[i] < 0 {
            return Err("negative dim");
        }
        target[i] = raw_shape[i] as usize;
    }
    let (out_dims, n) = broadcast_dims(&data.dims, &target[..rank])?;

    let mut out_data = TensorData::alloc_like_dirty(data.dtype(), n, pool)?;
    let dst_bytes = out_data.as_bytes_mut().ok_or("bad dtype")?;
    expand_bytes(src_bytes, &data.dims, &out_dims, dst_bytes, es);

    Ok(Tensor {
        dims: out_dims,
        data: out_data,
    })
}

fn int_range_len(start: i64, limit: i64, delta: i64) -> Result<usize, &'static str> {
    if delta == 0 {
        return Err("zero delta");
    }
    let len: u64 = if delta > 0 {
        if limit <= start { 0 } else { (limit.abs_diff(start) - 1) / (delta as u64) + 1 }
    } else if limit >= start {
        0
    } else {
        (start.abs_diff(limit) - 1) / delta.unsigned_abs() + 1
    };
    usize::try_from(len).map_err(|_| "range overflow")
}

#[inline(never)]
fn op_range(inputs: &[Option<&Tensor>], pool: &mut BufferPool) -> Result<Tensor, &'static str> {
    let start_t = req(inputs, 0)?;
    let limit_t = req(inputs, 1)?;
    let delta_t = req(inputs, 2)?;
    let dt = start_t.dtype();
    if dt != limit_t.dtype() || dt != delta_t.dtype() {
        return Err("dtype mismatch");
    }

    let is_int = matches!(dt, DataType::Int64 | DataType::Int32);
    if !is_int && !matches!(dt, DataType::Float | DataType::Double) {
        return Err("bad dtype");
    }

    let (sv_i, dv_i, sv_f, dv_f, n) = if is_int {
        let sv = read_as_i64(&start_t.data, 0).ok_or("empty")?;
        let lv = read_as_i64(&limit_t.data, 0).ok_or("empty")?;
        let dv = read_as_i64(&delta_t.data, 0).ok_or("empty")?;
        (sv, dv, 0.0, 0.0, int_range_len(sv, lv, dv)?)
    } else {
        let sv = read_as_f64(&start_t.data, 0);
        let lv = read_as_f64(&limit_t.data, 0);
        let dv = read_as_f64(&delta_t.data, 0);
        if !sv.is_finite() || !lv.is_finite() || !dv.is_finite() || dv == 0.0 {
            return Err("bad range");
        }
        let count_f = ceil_f64((lv - sv) / dv);
        if !count_f.is_finite() || count_f > (isize::MAX as f64) {
            return Err("range overflow");
        }
        (0, 0, sv, dv, if count_f <= 0.0 { 0 } else { count_f as usize })
    };

    let mut out = TensorData::alloc_like_dirty(dt, n, pool)?;
    for i in 0..n {
        if is_int {
            write_from_i64(&mut out, i, sv_i.wrapping_add((i as i64).wrapping_mul(dv_i)));
        } else {
            write_from_f64(&mut out, i, sv_f + (i as f64) * dv_f);
        }
    }
    Ok(Tensor { dims: vec![n], data: out })
}

#[inline(never)]
fn op_dequantize_linear(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    let s = req(inputs, 1)?;
    let zp = opt(inputs, 2);
    let ax = node.attr_int("axis").unwrap_or_else(|| if x.rank() <= 1 { 0 } else { 1 });
    let block_size = match node.attr_int("block_size") {
        Some(v) if v < 0 => return Err("bad block_size"),
        Some(0) | None => None,
        Some(v) => Some(v as usize),
    };
    crate::quant::dequantize_linear(x, s, zp, ax, block_size, pool)
}

#[inline(never)]
fn read_as_f64(data: &TensorData, i: usize) -> f64 {
    match data {
        TensorData::F32(v) => v[i] as f64,
        TensorData::F64(v) => v[i],
        TensorData::I64(v) => v[i] as f64,
        TensorData::I32(v) => v[i] as f64,
        TensorData::Bool(v) => if v[i] != 0 { 1.0 } else { 0.0 },
        TensorData::F16(v) => f16_to_f32(v[i]) as f64,
        TensorData::I8(v) => v[i] as f64,
        TensorData::I4(_) => 0.0,
    }
}

#[inline(never)]
fn write_from_f64(data: &mut TensorData, i: usize, val: f64) {
    match data {
        TensorData::F32(v) => v[i] = val as f32,
        TensorData::F64(v) => v[i] = val,
        TensorData::I64(v) => v[i] = val as i64,
        TensorData::I32(v) => v[i] = val as i32,
        TensorData::Bool(v) => v[i] = (val != 0.0) as u8,
        TensorData::F16(v) => v[i] = f32_to_f16(val as f32),
        TensorData::I8(v) => v[i] = val as i8,
        TensorData::I4(_) => {}
    }
}

#[inline(never)]
fn read_as_i64(data: &TensorData, i: usize) -> Option<i64> {
    match data {
        TensorData::I64(v) => Some(v[i]),
        TensorData::I32(v) => Some(v[i] as i64),
        TensorData::I8(v) => Some(v[i] as i64),
        TensorData::Bool(v) => Some(if v[i] != 0 { 1 } else { 0 }),
        _ => None,
    }
}

#[inline(never)]
fn write_from_i64(data: &mut TensorData, i: usize, val: i64) {
    match data {
        TensorData::I64(v) => v[i] = val,
        TensorData::I32(v) => v[i] = val as i32,
        TensorData::I8(v) => v[i] = val as i8,
        TensorData::Bool(v) => v[i] = (val != 0) as u8,
        _ => {}
    }
}

#[inline(never)]
fn op_cast(
    node: &NodeProto,
    inputs: &[Option<&Tensor>],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let x = req(inputs, 0)?;
    let to = node.attr_int("to").ok_or("missing to")?;
    let to_dtype = DataType::from_i32(to as i32)?;
    if to_dtype == DataType::Int4 || x.dtype() == DataType::Int4 {
        return Err("bad dtype");
    }

    if x.dtype() == to_dtype {
        return Ok(Tensor {
            dims: x.dims.clone(),
            data: clone_tensor_data(&x.data, pool),
        });
    }

    if let (TensorData::F16(v), DataType::Float) = (&x.data, to_dtype) {
        let mut out = pool.take_f32_dirty(v.len());
        for (d, &bits) in out.iter_mut().zip(v.iter()) {
            *d = f16_to_f32(bits);
        }
        return Ok(Tensor {
            dims: x.dims.clone(),
            data: TensorData::F32(out),
        });
    }

    let n = x.numel();
    let mut out_data = TensorData::alloc_like_dirty(to_dtype, n, pool)?;
    let is_int_src = matches!(
        x.dtype(),
        DataType::Int64 | DataType::Int32 | DataType::Int8 | DataType::Bool
    );
    let is_int_dst = matches!(
        to_dtype,
        DataType::Int64 | DataType::Int32 | DataType::Int8 | DataType::Bool
    );

    if is_int_src && is_int_dst {
        for i in 0..n {
            if let Some(v) = read_as_i64(&x.data, i) {
                write_from_i64(&mut out_data, i, v);
            }
        }
    } else {
        for i in 0..n {
            let v = read_as_f64(&x.data, i);
            write_from_f64(&mut out_data, i, v);
        }
    }

    Ok(Tensor {
        dims: x.dims.clone(),
        data: out_data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::AttrValue;

    fn node(op_type: &str) -> NodeProto {
        NodeProto {
            op_type: op_type.to_string(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            attrs: Vec::new(),
        }
    }

    fn attr_int(name: &str, i: i64) -> (String, AttrValue) {
        (name.to_string(), AttrValue::Int(i))
    }

    fn attr_float(name: &str, f: f32) -> (String, AttrValue) {
        (name.to_string(), AttrValue::Float(f))
    }

    fn attr_str(name: &str, s: &str) -> (String, AttrValue) {
        (name.to_string(), AttrValue::String(s.to_string()))
    }

    fn attr_ints(name: &str, ints: Vec<i64>) -> (String, AttrValue) {
        (name.to_string(), AttrValue::Ints(ints))
    }

    fn t_f32(dims: Vec<usize>, data: Vec<f32>) -> Tensor {
        Tensor { dims, data: TensorData::F32(data) }
    }

    fn t_i64(dims: Vec<usize>, data: Vec<i64>) -> Tensor {
        Tensor { dims, data: TensorData::I64(data) }
    }

    fn t_bool(dims: Vec<usize>, data: Vec<u8>) -> Tensor {
        Tensor { dims, data: TensorData::Bool(data) }
    }

    fn approx_eq(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!((x - y).abs() <= tol, "at index {i}: {x} vs {y} (tol {tol})");
        }
    }

    #[test]
    fn test_round_half_to_even() {
        let mut pool = BufferPool::new();
        let mut rng = Rng::new(1);
        let x = t_f32(vec![6], vec![0.5, 1.5, 2.5, -0.5, -1.5, -2.5]);
        let y = eval_op(&node("Round"), &[Some(&x)], &mut pool, &mut rng).unwrap();
        assert_eq!(y.f32_slice().unwrap(), &[0.0, 2.0, 2.0, 0.0, -2.0, -2.0]);
    }

    #[test]
    fn test_div_i64_truncates_toward_zero() {
        let mut pool = BufferPool::new();
        let mut rng = Rng::new(1);
        let a = t_i64(vec![4], vec![7, -7, 7, -7]);
        let b = t_i64(vec![4], vec![2, 2, -2, -2]);
        let y = eval_op(&node("Div"), &[Some(&a), Some(&b)], &mut pool, &mut rng).unwrap();
        assert_eq!(y.i64_slice().unwrap(), &[3, -3, -3, 3]);
    }

    #[test]
    fn test_slice_negative_steps_and_extreme_bounds() {
        let mut pool = BufferPool::new();
        let mut rng = Rng::new(1);
        let x = t_i64(vec![5], vec![10, 20, 30, 40, 50]);

        let starts = t_i64(vec![1], vec![i64::MAX]);
        let ends = t_i64(vec![1], vec![i64::MIN]);
        let axes = t_i64(vec![1], vec![0]);
        let steps = t_i64(vec![1], vec![-1]);
        let y = eval_op(
            &node("Slice"),
            &[Some(&x), Some(&starts), Some(&ends), Some(&axes), Some(&steps)],
            &mut pool,
            &mut rng,
        )
        .unwrap();
        assert_eq!(y.i64_slice().unwrap(), &[50, 40, 30, 20, 10]);

        let starts2 = t_i64(vec![1], vec![3]);
        let ends2 = t_i64(vec![1], vec![0]);
        let steps2 = t_i64(vec![1], vec![-2]);
        let y2 = eval_op(
            &node("Slice"),
            &[Some(&x), Some(&starts2), Some(&ends2), Some(&axes), Some(&steps2)],
            &mut pool,
            &mut rng,
        )
        .unwrap();
        assert_eq!(y2.i64_slice().unwrap(), &[40, 20]);

        let starts3 = t_i64(vec![1], vec![1]);
        let ends3 = t_i64(vec![1], vec![i64::MAX]);
        let y3 = eval_op(
            &node("Slice"),
            &[Some(&x), Some(&starts3), Some(&ends3)],
            &mut pool,
            &mut rng,
        )
        .unwrap();
        assert_eq!(y3.i64_slice().unwrap(), &[20, 30, 40, 50]);
    }

    #[test]
    fn test_pad_reflect() {
        let mut pool = BufferPool::new();
        let mut rng = Rng::new(1);
        let mut n = node("Pad");
        n.attrs.push(attr_str("mode", "reflect"));
        let x = t_f32(vec![1, 4], vec![1.0, 2.0, 3.0, 4.0]);
        let pads = t_i64(vec![4], vec![0, 2, 0, 2]);
        let y = eval_op(&n, &[Some(&x), Some(&pads)], &mut pool, &mut rng).unwrap();
        assert_eq!(y.dims, vec![1, 8]);
        assert_eq!(y.f32_slice().unwrap(), &[3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0]);
    }

    #[test]
    fn test_resize_nearest_floor_asymmetric() {
        let mut pool = BufferPool::new();
        let mut rng = Rng::new(1);
        let mut n = node("Resize");
        n.attrs.push(attr_str("mode", "nearest"));
        n.attrs.push(attr_str("nearest_mode", "floor"));
        n.attrs.push(attr_str("coordinate_transformation_mode", "asymmetric"));
        let x = t_f32(vec![1, 1, 3], vec![10.0, 20.0, 30.0]);
        let scales = t_f32(vec![3], vec![1.0, 1.0, 2.0]);
        let y = eval_op(&n, &[Some(&x), None, Some(&scales)], &mut pool, &mut rng).unwrap();
        assert_eq!(y.dims, vec![1, 1, 6]);
        assert_eq!(y.f32_slice().unwrap(), &[10.0, 10.0, 20.0, 20.0, 30.0, 30.0]);
    }

    #[test]
    fn test_layer_norm() {
        let mut pool = BufferPool::new();
        let mut rng = Rng::new(1);
        let mut n = node("LayerNormalization");
        n.attrs.push(attr_float("epsilon", 1e-5));
        let x = t_f32(vec![1, 4], vec![1.0, 2.0, 3.0, 4.0]);
        let scale = t_f32(vec![4], vec![1.0, 1.0, 1.0, 1.0]);
        let bias = t_f32(vec![4], vec![0.0, 0.0, 0.0, 0.0]);
        let y = eval_op(&n, &[Some(&x), Some(&scale), Some(&bias)], &mut pool, &mut rng).unwrap();
        let mean = 2.5f32;
        let var = 1.25f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        let expected: Vec<f32> = [1.0, 2.0, 3.0, 4.0].iter().map(|&v| (v - mean) * inv).collect();
        approx_eq(y.f32_slice().unwrap(), &expected, 1e-5);
    }

    #[test]
    fn test_softmax() {
        let mut pool = BufferPool::new();
        let mut rng = Rng::new(1);
        let x = t_f32(vec![1, 3], vec![1.0, 2.0, 3.0]);
        let y = eval_op(&node("Softmax"), &[Some(&x)], &mut pool, &mut rng).unwrap();
        let es: Vec<f32> = [1.0f32, 2.0, 3.0].iter().map(|v| (v - 3.0).exp()).collect();
        let s: f32 = es.iter().sum();
        let expected: Vec<f32> = es.iter().map(|v| v / s).collect();
        approx_eq(y.f32_slice().unwrap(), &expected, 1e-6);
    }

    #[test]
    fn test_reduce_mean_and_sum() {
        let mut pool = BufferPool::new();
        let mut rng = Rng::new(1);
        let x = t_f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let mut rm17 = node("ReduceMean");
        rm17.attrs.push(attr_ints("axes", vec![1]));
        rm17.attrs.push(attr_int("keepdims", 1));
        let y1 = eval_op(&rm17, &[Some(&x)], &mut pool, &mut rng).unwrap();
        assert_eq!(y1.dims, vec![2, 1]);
        approx_eq(y1.f32_slice().unwrap(), &[2.0, 5.0], 1e-6);

        let axes = t_i64(vec![1], vec![0]);
        let mut rs = node("ReduceSum");
        rs.attrs.push(attr_int("keepdims", 0));
        let y2 = eval_op(&rs, &[Some(&x), Some(&axes)], &mut pool, &mut rng).unwrap();
        assert_eq!(y2.dims, vec![3]);
        approx_eq(y2.f32_slice().unwrap(), &[5.0, 7.0, 9.0], 1e-6);
    }

    #[test]
    fn test_cumsum() {
        let mut pool = BufferPool::new();
        let mut rng = Rng::new(1);
        let x = t_i64(vec![2, 3], vec![1, 2, 3, 4, 5, 6]);
        let axis = t_i64(vec![], vec![1]);
        let y = eval_op(&node("CumSum"), &[Some(&x), Some(&axis)], &mut pool, &mut rng).unwrap();
        assert_eq!(y.i64_slice().unwrap(), &[1, 3, 6, 4, 9, 15]);
    }

    #[test]
    fn test_gather_expand_range_where() {
        let mut pool = BufferPool::new();
        let mut rng = Rng::new(1);

        let data = t_f32(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let idx = t_i64(vec![2], vec![-1, 0]);
        let mut gn = node("Gather");
        gn.attrs.push(attr_int("axis", 0));
        let g = eval_op(&gn, &[Some(&data), Some(&idx)], &mut pool, &mut rng).unwrap();
        assert_eq!(g.dims, vec![2, 2]);
        assert_eq!(g.f32_slice().unwrap(), &[5.0, 6.0, 1.0, 2.0]);

        let ex_in = t_f32(vec![1, 2], vec![7.0, 8.0]);
        let ex_shape = t_i64(vec![2], vec![3, 2]);
        let ex = eval_op(&node("Expand"), &[Some(&ex_in), Some(&ex_shape)], &mut pool, &mut rng).unwrap();
        assert_eq!(ex.dims, vec![3, 2]);
        assert_eq!(ex.f32_slice().unwrap(), &[7.0, 8.0, 7.0, 8.0, 7.0, 8.0]);

        let start = t_i64(vec![], vec![1]);
        let limit = t_i64(vec![], vec![7]);
        let delta = t_i64(vec![], vec![2]);
        let r = eval_op(&node("Range"), &[Some(&start), Some(&limit), Some(&delta)], &mut pool, &mut rng).unwrap();
        assert_eq!(r.i64_slice().unwrap(), &[1, 3, 5]);

        let cond = t_bool(vec![2, 2], vec![1, 0, 0, 1]);
        let wx = t_f32(vec![1], vec![10.0]);
        let wy = t_f32(vec![2], vec![1.0, 2.0]);
        let w = eval_op(&node("Where"), &[Some(&cond), Some(&wx), Some(&wy)], &mut pool, &mut rng).unwrap();
        assert_eq!(w.dims, vec![2, 2]);
        assert_eq!(w.f32_slice().unwrap(), &[10.0, 2.0, 1.0, 10.0]);
    }

    #[test]
    fn test_cast_f16_to_f32() {
        let mut pool = BufferPool::new();
        let mut rng = Rng::new(1);
        let x = Tensor {
            dims: vec![4],
            data: TensorData::F16(vec![0x0000, 0x3c00, 0xc000, 0x3800]),
        };
        let mut n = node("Cast");
        n.attrs.push(attr_int("to", 1));
        let y = eval_op(&n, &[Some(&x)], &mut pool, &mut rng).unwrap();
        assert_eq!(y.f32_slice().unwrap(), &[0.0, 1.0, -2.0, 0.5]);
    }

    #[test]
    fn test_slice_and_pad_and_range_edge_cases() {
        let mut pool = BufferPool::new();
        let mut rng = Rng::new(1);

        // Slice: more starts than tensor rank must error (not OOB)
        let x = t_i64(vec![3], vec![1, 2, 3]);
        let s_bad = t_i64(vec![2], vec![0, 0]);
        let e_bad = t_i64(vec![2], vec![2, 2]);
        assert!(eval_op(&node("Slice"), &[Some(&x), Some(&s_bad), Some(&e_bad)], &mut pool, &mut rng).is_err());

        // Slice: huge step > i32::MAX with 1 output element
        let s1 = t_i64(vec![1], vec![0]);
        let e1 = t_i64(vec![1], vec![3]);
        let ax1 = t_i64(vec![1], vec![0]);
        let st_huge = t_i64(vec![1], vec![i64::MAX]);
        let y_huge = eval_op(
            &node("Slice"),
            &[Some(&x), Some(&s1), Some(&e1), Some(&ax1), Some(&st_huge)],
            &mut pool,
            &mut rng,
        )
        .unwrap();
        assert_eq!(y_huge.i64_slice().unwrap(), &[1]);

        // Pad: reflect on empty dim with non-zero pad must error
        let mut pn = node("Pad");
        pn.attrs.push(attr_str("mode", "reflect"));
        let empty = t_f32(vec![1, 0], vec![]);
        let pads = t_i64(vec![4], vec![0, 1, 0, 1]);
        assert!(eval_op(&pn, &[Some(&empty), Some(&pads)], &mut pool, &mut rng).is_err());

        // Range: NaN/Inf delta must error
        let f0 = t_f32(vec![], vec![0.0]);
        let f10 = t_f32(vec![], vec![10.0]);
        let fnan = t_f32(vec![], vec![f32::NAN]);
        assert!(eval_op(&node("Range"), &[Some(&f0), Some(&f10), Some(&fnan)], &mut pool, &mut rng).is_err());

        // Pow(0.0, NaN) must be NaN, not +inf
        let p = eval_op(&node("Pow"), &[Some(&f0), Some(&fnan)], &mut pool, &mut rng).unwrap();
        assert!(p.f32_slice().unwrap()[0].is_nan());
    }
}
