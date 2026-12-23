use alloc::vec;
use alloc::vec::Vec;

pub use kitten_kernels::{
    add_bias_rows, add_scalar_inplace, col2im_1d_tile, conv_transpose1d_depthwise, dot_f32,
    gemm_f32, gemm_f32_strided, im2col_1d_tile, lstm_direction_f32,
};

use crate::tensor::{checked_numel_of as checked_numel, copy_slice, BufferPool, Tensor, TensorData};

const CONV_TILE_L: usize = 256;

fn apply_conv_bias(out: &mut [f32], n: usize, c_out: usize, l_out: usize, bias: Option<&[f32]>) {
    if let Some(b) = bias {
        let batch_stride = c_out * l_out;
        for ni in 0..n {
            let out_n = &mut out[ni * batch_stride..(ni + 1) * batch_stride];
            for (c, &bv) in b.iter().enumerate() {
                add_scalar_inplace(&mut out_n[c * l_out..(c + 1) * l_out], bv);
            }
        }
    }
}

/// ONNX `Gemm`: `Y = alpha * op(A) * op(B) + beta * C`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_op(
    a: &Tensor,
    b_dims: &[usize],
    b_data: &[f32],
    c: Option<&Tensor>,
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    if a.dims.len() != 2 || b_dims.len() != 2 {
        return Err("Gemm: not 2D");
    }
    let a_data = a.f32_slice()?;
    if b_data.len() != checked_numel(b_dims)? {
        return Err("Gemm: B len");
    }

    let (m, k) = if trans_a { (a.dims[1], a.dims[0]) } else { (a.dims[0], a.dims[1]) };
    let (k_b, n) = if trans_b { (b_dims[1], b_dims[0]) } else { (b_dims[0], b_dims[1]) };
    if k != k_b {
        return Err("Gemm: K mismatch");
    }

    let out_len = m.checked_mul(n).ok_or("Gemm: overflow")?;
    let mut out = pool.take_f32_dirty(out_len);

    if out_len > 0 {
        if alpha == 0.0 {
            out.fill(0.0);
        } else {
            if !trans_a {
                gemm_f32(m, n, k, a_data, b_data, trans_b, &mut out);
            } else {
                let mut a_t = pool.take_f32_dirty(m * k);
                for r in 0..k {
                    for col in 0..m {
                        a_t[col * k + r] = a_data[r * m + col];
                    }
                }
                gemm_f32(m, n, k, &a_t, b_data, trans_b, &mut out);
                pool.recycle_f32(a_t);
            }
            if alpha != 1.0 {
                for v in out.iter_mut() {
                    *v *= alpha;
                }
            }
        }
    }

    if let Some(c_tensor) = c {
        let c_data = c_tensor.f32_slice()?;
        let cd = c_tensor.dims.as_slice();
        let apply = beta != 0.0 && out_len > 0;
        match cd {
            [] | [1] | [1, 1] => {
                if apply { add_scalar_inplace(&mut out, beta * c_data[0]); }
            }
            [d0] | [1, d0] if *d0 == n => {
                if apply { add_bias_rows(&mut out, m, n, c_data, beta); }
            }
            [d0, 1] if *d0 == m => {
                if apply {
                    for i in 0..m {
                        add_scalar_inplace(&mut out[i * n..(i + 1) * n], beta * c_data[i]);
                    }
                }
            }
            [d0, d1] if *d0 == m && *d1 == n => {
                if apply {
                    for (dst, &src) in out.iter_mut().zip(c_data.iter()) {
                        *dst += beta * src;
                    }
                }
            }
            _ => {
                pool.recycle_f32(out);
                return Err("Gemm: bad C");
            }
        }
    }

    Ok(Tensor {
        dims: vec![m, n],
        data: TensorData::F32(out),
    })
}

/// Standard NumPy/ONNX `MatMul` supporting 1D/2D/3D/4D+ with broadcasting on batch dims.
pub fn matmul_f32(
    a: &Tensor,
    b_dims: &[usize],
    b_data: &[f32],
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    if a.dims.is_empty() || b_dims.is_empty() {
        return Err("MatMul: 0D");
    }
    let a_data = a.f32_slice()?;
    if b_data.len() != checked_numel(b_dims)? {
        return Err("MatMul: B len");
    }

    let a_rank = a.dims.len();
    let b_rank = b_dims.len();

    if a_rank == 1 && b_rank == 1 {
        if a.dims[0] != b_dims[0] {
            return Err("MatMul: K mismatch");
        }
        let mut out = pool.take_f32(1);
        out[0] = dot_f32(a_data, b_data);
        return Ok(Tensor {
            dims: Vec::new(),
            data: TensorData::F32(out),
        });
    }

    if a_rank >= 2 && b_rank <= 2 {
        let k = a.dims[a_rank - 1];
        if k != b_dims[0] {
            return Err("MatMul: K mismatch");
        }
        let n = if b_rank == 2 { b_dims[1] } else { 1 };
        let mut out_dims = a.dims[..a_rank - 1].to_vec();
        let m_total = checked_numel(&out_dims)?;
        if b_rank == 2 {
            out_dims.push(n);
        }
        let out_len = m_total.checked_mul(n).ok_or("MatMul: overflow")?;
        let mut out = pool.take_f32_dirty(out_len);
        gemm_f32(m_total, n, k, a_data, b_data, false, &mut out);
        return Ok(Tensor {
            dims: out_dims,
            data: TensorData::F32(out),
        });
    }

    let a_1d = [1, a.dims[0]];
    let (a_eff, a_drop_m): (&[usize], bool) = if a_rank == 1 {
        (&a_1d, true)
    } else {
        (&a.dims, false)
    };
    let ar = a_eff.len();
    let m = a_eff[ar - 2];
    let k = a_eff[ar - 1];
    let k_b = b_dims[b_rank - 2];
    let n = b_dims[b_rank - 1];
    if k != k_b {
        return Err("MatMul: K mismatch");
    }

    let a_batch = &a_eff[..ar - 2];
    let b_batch = &b_dims[..b_rank - 2];
    let out_batch = crate::tensor::broadcast_shape(a_batch, b_batch)?;
    let batch_rank = out_batch.len();
    if batch_rank > 8 {
        return Err("MatMul: rank > 8");
    }
    let mut a_b_strides = [0usize; 8];
    let mut b_b_strides = [0usize; 8];
    crate::tensor::broadcast_strides_into(a_batch, &out_batch, &mut a_b_strides[..batch_rank]);
    crate::tensor::broadcast_strides_into(b_batch, &out_batch, &mut b_b_strides[..batch_rank]);
    let a_mat_len = m * k;
    let b_mat_len = k * n;
    for i in 0..batch_rank {
        a_b_strides[i] *= a_mat_len;
        b_b_strides[i] *= b_mat_len;
    }

    let batch_count = checked_numel(&out_batch)?;
    let mut out_dims = out_batch.clone();
    if !a_drop_m {
        out_dims.push(m);
    }
    out_dims.push(n);
    let out_mat_stride = m.checked_mul(n).ok_or("MatMul: overflow")?;
    let out_len = batch_count
        .checked_mul(out_mat_stride)
        .ok_or("MatMul: overflow")?;
    if out_len == 0 || k == 0 {
        return Ok(Tensor {
            dims: out_dims,
            data: TensorData::F32(pool.take_f32(out_len)),
        });
    }
    let mut out = pool.take_f32_dirty(out_len);

    let mut idx = [0usize; 8];
    let mut a_off = 0usize;
    let mut b_off = 0usize;

    for bi in 0..batch_count {
        let o_off = bi * out_mat_stride;
        unsafe {
            gemm_f32(
                m,
                n,
                k,
                a_data.get_unchecked(a_off..a_off + a_mat_len),
                b_data.get_unchecked(b_off..b_off + b_mat_len),
                false,
                out.get_unchecked_mut(o_off..o_off + out_mat_stride),
            );

            for axis in (0..batch_rank).rev() {
                let ix = idx.get_unchecked_mut(axis);
                *ix += 1;
                if *ix < *out_batch.get_unchecked(axis) {
                    a_off += *a_b_strides.get_unchecked(axis);
                    b_off += *b_b_strides.get_unchecked(axis);
                    break;
                }
                let reset = *ix - 1;
                a_off -= reset * *a_b_strides.get_unchecked(axis);
                b_off -= reset * *b_b_strides.get_unchecked(axis);
                *ix = 0;
            }
        }
    }

    Ok(Tensor {
        dims: out_dims,
        data: TensorData::F32(out),
    })
}

/// 1D Convolution: `x [N, C_in, L_in]`, `w [C_out, C_in / group, K]`, optional `bias [C_out]`.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_f32(
    x: &Tensor,
    w_dims: &[usize],
    w_data: &[f32],
    bias: Option<&[f32]>,
    stride: usize,
    pad_left: usize,
    pad_right: usize,
    dilation: usize,
    group: usize,
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    if x.dims.len() != 3 || w_dims.len() != 3 {
        return Err("Conv1d: not 3D");
    }
    if group == 0 || stride == 0 || dilation == 0 {
        return Err("Conv1d: zero attr");
    }

    let x_data = x.f32_slice()?;
    let [n, c_in, l_in] = [x.dims[0], x.dims[1], x.dims[2]];
    let [c_out, c_in_g, k] = [w_dims[0], w_dims[1], w_dims[2]];
    if k == 0 || c_in % group != 0 || c_out % group != 0 || c_in / group != c_in_g {
        return Err("Conv1d: bad dims");
    }
    if w_data.len() != checked_numel(w_dims)? || bias.is_some_and(|b| b.len() != c_out) {
        return Err("Conv1d: len mismatch");
    }

    let eff_k = dilation
        .checked_mul(k - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or("Conv1d: overflow")?;
    let padded = l_in
        .checked_add(pad_left)
        .and_then(|v| v.checked_add(pad_right))
        .ok_or("Conv1d: overflow")?;
    if padded < eff_k {
        return Err("Conv1d: padded < kernel");
    }
    let l_out = (padded - eff_k) / stride + 1;

    let out_len = n
        .checked_mul(c_out)
        .and_then(|v| v.checked_mul(l_out))
        .ok_or("Conv1d: overflow")?;
    let mut out = pool.take_f32_dirty(out_len);
    if out_len > 0 {
        let x_batch_stride = c_in * l_in;
        let out_batch_stride = c_out * l_out;
        let c_out_g = c_out / group;

        if k == 1 && stride == 1 && pad_left == 0 && pad_right == 0 {
            let w_group_stride = c_out_g * c_in_g;
            for ni in 0..n {
                let x_n = &x_data[ni * x_batch_stride..(ni + 1) * x_batch_stride];
                let out_n = &mut out[ni * out_batch_stride..(ni + 1) * out_batch_stride];
                for g in 0..group {
                    let x_ng = &x_n[g * c_in_g * l_in..(g + 1) * c_in_g * l_in];
                    let w_g = &w_data[g * w_group_stride..(g + 1) * w_group_stride];
                    let out_ng = &mut out_n[g * c_out_g * l_out..(g + 1) * c_out_g * l_out];
                    gemm_f32(c_out_g, l_out, c_in_g, w_g, x_ng, false, out_ng);
                }
            }
        } else {
            let col_rows = c_in_g * k;
            let w_group_stride = c_out_g * col_rows;
            let tile_cap = CONV_TILE_L.min(l_out);
            let mut col = pool.take_f32_dirty(col_rows * tile_cap);
            for ni in 0..n {
                let x_n = &x_data[ni * x_batch_stride..(ni + 1) * x_batch_stride];
                let out_n = &mut out[ni * out_batch_stride..(ni + 1) * out_batch_stride];
                for g in 0..group {
                    let x_ng = &x_n[g * c_in_g * l_in..(g + 1) * c_in_g * l_in];
                    let w_g = &w_data[g * w_group_stride..(g + 1) * w_group_stride];
                    let out_ng = &mut out_n[g * c_out_g * l_out..(g + 1) * c_out_g * l_out];
                    let mut l_start = 0;
                    while l_start < l_out {
                        let tile_l = CONV_TILE_L.min(l_out - l_start);
                        let col_slice = &mut col[..col_rows * tile_l];
                        im2col_1d_tile(
                            x_ng, c_in_g, l_in, k, stride, pad_left, dilation, l_out, l_start,
                            tile_l, col_slice,
                        );
                        gemm_f32_strided(
                            c_out_g,
                            tile_l,
                            col_rows,
                            w_g,
                            col_slice,
                            false,
                            &mut out_ng[l_start..],
                            l_out,
                        );
                        l_start += tile_l;
                    }
                }
            }
            pool.recycle_f32(col);
        }
        apply_conv_bias(&mut out, n, c_out, l_out, bias);
    }

    Ok(Tensor {
        dims: vec![n, c_out, l_out],
        data: TensorData::F32(out),
    })
}

/// 1D Transposed Convolution:
/// `x [N, C_in, L_in]`, `w [C_in, C_out_per_group, K]`, optional `bias [C_out]`.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d_f32(
    x: &Tensor,
    w_dims: &[usize],
    w_data: &[f32],
    bias: Option<&[f32]>,
    stride: usize,
    pad_left: usize,
    pad_right: usize,
    dilation: usize,
    output_padding: usize,
    group: usize,
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    if x.dims.len() != 3 || w_dims.len() != 3 {
        return Err("ConvT1d: not 3D");
    }
    if group == 0 || stride == 0 || dilation == 0 {
        return Err("ConvT1d: zero attr");
    }

    let x_data = x.f32_slice()?;
    let [n, c_in, l_in] = [x.dims[0], x.dims[1], x.dims[2]];
    let [w_c_in, c_out_g, k] = [w_dims[0], w_dims[1], w_dims[2]];
    if k == 0 || l_in == 0 || c_in != w_c_in || c_in % group != 0 {
        return Err("ConvT1d: bad dims");
    }
    let c_out = c_out_g.checked_mul(group).ok_or("ConvT1d: overflow")?;
    if w_data.len() != checked_numel(w_dims)? || bias.is_some_and(|b| b.len() != c_out) {
        return Err("ConvT1d: len mismatch");
    }

    let total_out = stride
        .checked_mul(l_in - 1)
        .and_then(|v| v.checked_add(output_padding))
        .and_then(|v| v.checked_add(dilation * (k - 1) + 1))
        .ok_or("ConvT1d: overflow")?;
    let total_pad = pad_left.checked_add(pad_right).ok_or("ConvT1d: overflow")?;
    if total_out < total_pad {
        return Err("ConvT1d: out < pad");
    }
    let l_out = total_out - total_pad;

    let out_len = n
        .checked_mul(c_out)
        .and_then(|v| v.checked_mul(l_out))
        .ok_or("ConvT1d: overflow")?;
    let mut out = pool.take_f32(out_len);
    if out_len > 0 {
        if group == c_in && c_out_g == 1 {
            conv_transpose1d_depthwise(
                x_data, w_data, bias, n, c_in, l_in, k, l_out, stride, pad_left, dilation, &mut out,
            );
        } else {
            let x_batch_stride = c_in * l_in;
            let out_batch_stride = c_out * l_out;
            let c_in_g = c_in / group;
            let m = c_out_g * k;
            let tile_cap = CONV_TILE_L.min(l_in);
            let mut w_t = pool.take_f32_dirty(m * c_in_g);
            let mut x_tile = pool.take_f32_dirty(c_in_g * tile_cap);
            let mut col = pool.take_f32_dirty(m * tile_cap);

            for g in 0..group {
                let w_g = &w_data[g * c_in_g * m..(g + 1) * c_in_g * m];
                for r in 0..c_in_g {
                    for c in 0..m {
                        w_t[c * c_in_g + r] = w_g[r * m + c];
                    }
                }

                for ni in 0..n {
                    let x_ng = &x_data[ni * x_batch_stride + g * c_in_g * l_in
                        ..ni * x_batch_stride + (g + 1) * c_in_g * l_in];
                    let out_ng = &mut out[ni * out_batch_stride + g * c_out_g * l_out
                        ..ni * out_batch_stride + (g + 1) * c_out_g * l_out];
                    let mut l_start = 0;
                    while l_start < l_in {
                        let tile_l = CONV_TILE_L.min(l_in - l_start);
                        for c in 0..c_in_g {
                            copy_slice(
                                &mut x_tile[c * tile_l..(c + 1) * tile_l],
                                &x_ng[c * l_in + l_start..c * l_in + l_start + tile_l],
                            );
                        }
                        let col_slice = &mut col[..m * tile_l];
                        gemm_f32(m, tile_l, c_in_g, &w_t, &x_tile[..c_in_g * tile_l], false, col_slice);
                        col2im_1d_tile(
                            col_slice, c_out_g, k, l_in, l_start, tile_l, stride, pad_left,
                            dilation, l_out, out_ng,
                        );
                        l_start += tile_l;
                    }
                }
            }

            pool.recycle_f32(col);
            pool.recycle_f32(x_tile);
            pool.recycle_f32(w_t);
            apply_conv_bias(&mut out, n, c_out, l_out, bias);
        }
    }

    Ok(Tensor {
        dims: vec![n, c_out, l_out],
        data: TensorData::F32(out),
    })
}

fn check_lstm_init<'a>(
    t: Option<&'a Tensor>,
    expected: &[usize; 3],
) -> Result<Option<&'a [f32]>, &'static str> {
    match t {
        Some(tensor) => {
            if tensor.dims != *expected {
                return Err("LSTM: init dims");
            }
            Ok(Some(tensor.f32_slice()?))
        }
        None => Ok(None),
    }
}

/// ONNX Bidirectional LSTM (`direction = "bidirectional"`).
#[allow(clippy::too_many_arguments)]
pub fn lstm_bidirectional_f32(
    x: &Tensor,
    w_data: &[f32],
    r_data: &[f32],
    b_data: Option<&[f32]>,
    initial_h: Option<&Tensor>,
    initial_c: Option<&Tensor>,
    hidden_size: usize,
    pool: &mut BufferPool,
) -> Result<(Tensor, Tensor, Tensor), &'static str> {
    if x.dims.len() != 3 || hidden_size == 0 {
        return Err("LSTM: bad X or H");
    }
    let x_data = x.f32_slice()?;
    let [seq_len, batch_size, input_size] = [x.dims[0], x.dims[1], x.dims[2]];
    let h = hidden_size;
    let h4 = h.checked_mul(4).ok_or("LSTM: overflow")?;

    let w_dir_len = h4 * input_size;
    let r_dir_len = h4 * h;
    if w_data.len() != 2 * w_dir_len
        || r_data.len() != 2 * r_dir_len
        || b_data.is_some_and(|b| b.len() != 2 * 8 * h)
    {
        return Err("LSTM: len mismatch");
    }
    let expected_init = [2, batch_size, h];
    let init_h_slice = check_lstm_init(initial_h, &expected_init)?;
    let init_c_slice = check_lstm_init(initial_c, &expected_init)?;

    let tb = seq_len * batch_size;
    let y_len = seq_len * 2 * batch_size * h;
    let state_dir_len = batch_size * h;
    let mut y_buf = pool.take_f32_dirty(y_len);
    let mut yh_buf = pool.take_f32_dirty(2 * state_dir_len);
    let mut yc_buf = pool.take_f32_dirty(2 * state_dir_len);

    if batch_size == 0 || seq_len == 0 {
        if let Some(ih) = init_h_slice {
            copy_slice(&mut yh_buf, ih);
        } else {
            yh_buf.fill(0.0);
        }
        if let Some(ic) = init_c_slice {
            copy_slice(&mut yc_buf, ic);
        } else {
            yc_buf.fill(0.0);
        }
    } else {
        let mut gates = pool.take_f32_dirty(tb * h4);
        let mut rec = pool.take_f32_dirty(batch_size * h4);
        let mut h_state = pool.take_f32_dirty(state_dir_len);
        let mut c_state = pool.take_f32_dirty(state_dir_len);

        for dir in 0..2 {
            let w_dir = &w_data[dir * w_dir_len..(dir + 1) * w_dir_len];
            let r_dir = &r_data[dir * r_dir_len..(dir + 1) * r_dir_len];
            let b_dir = b_data.map(|b| &b[dir * 8 * h..(dir + 1) * 8 * h]);
            let ih = init_h_slice.map(|s| &s[dir * state_dir_len..(dir + 1) * state_dir_len]);
            let ic = init_c_slice.map(|s| &s[dir * state_dir_len..(dir + 1) * state_dir_len]);

            lstm_direction_f32(
                x_data,
                w_dir,
                r_dir,
                b_dir,
                ih,
                ic,
                seq_len,
                batch_size,
                input_size,
                h,
                dir,
                &mut gates,
                &mut rec,
                &mut h_state,
                &mut c_state,
                &mut y_buf,
                &mut yh_buf[dir * state_dir_len..(dir + 1) * state_dir_len],
                &mut yc_buf[dir * state_dir_len..(dir + 1) * state_dir_len],
            );
        }

        pool.recycle_f32(c_state);
        pool.recycle_f32(h_state);
        pool.recycle_f32(rec);
        pool.recycle_f32(gates);
    }

    Ok((
        Tensor {
            dims: vec![seq_len, 2, batch_size, h],
            data: TensorData::F32(y_buf),
        },
        Tensor {
            dims: vec![2, batch_size, h],
            data: TensorData::F32(yh_buf),
        },
        Tensor {
            dims: vec![2, batch_size, h],
            data: TensorData::F32(yc_buf),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn make_data(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_add(1);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
            })
            .collect()
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32, ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a - e).abs();
            assert!(
                diff <= tol,
                "{ctx}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
            );
        }
    }

    fn naive_gemm(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], trans_b: bool) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    let bv = if trans_b { b[j * k + p] } else { b[p * n + j] };
                    sum += a[i * k + p] * bv;
                }
                out[i * n + j] = sum;
            }
        }
        out
    }

    #[test]
    fn test_gemm_f32_sizes() {
        let cases = [
            (0, 5, 3),
            (5, 0, 3),
            (4, 6, 0),
            (1, 13, 17),
            (13, 1, 17),
            (5, 7, 9),
            (17, 25, 33),
            (67, 131, 140),
        ];
        for &(m, n, k) in &cases {
            let a = make_data(m * k, 11);
            let b = make_data(k * n, 23);
            for &trans_b in &[false, true] {
                let mut out = vec![999.0f32; m * n];
                gemm_f32(m, n, k, &a, &b, trans_b, &mut out);
                let expected = naive_gemm(m, n, k, &a, &b, trans_b);
                assert_close(&out, &expected, 1e-4, &format!("gemm {m}x{n}x{k} tb={trans_b}"));
            }
        }
    }

    #[test]
    fn test_gemm_op_variants() {
        let mut pool = BufferPool::new();
        let a = Tensor {
            dims: vec![5, 7],
            data: TensorData::F32(make_data(35, 1)),
        };
        let b_data = make_data(9 * 7, 2);
        let c = Tensor {
            dims: vec![9],
            data: TensorData::F32(make_data(9, 3)),
        };
        let y = gemm_op(&a, &[9, 7], &b_data, Some(&c), 1.0, 1.0, false, true, &mut pool)
            .expect("gemm_op");
        assert_eq!(y.dims, vec![5, 9]);
        let mut expected = naive_gemm(5, 9, 7, a.f32_slice().unwrap(), &b_data, true);
        let c_s = c.f32_slice().unwrap();
        for i in 0..5 {
            for j in 0..9 {
                expected[i * 9 + j] += c_s[j];
            }
        }
        assert_close(y.f32_slice().unwrap(), &expected, 1e-5, "gemm_op hot path");

        let c_col = Tensor {
            dims: vec![7, 1],
            data: TensorData::F32(make_data(7, 4)),
        };
        let y2 = gemm_op(&a, &[5, 4], &make_data(20, 5), Some(&c_col), 0.5, 2.0, true, false, &mut pool)
            .expect("gemm_op trans_a");
        assert_eq!(y2.dims, vec![7, 4]);
    }

    #[test]
    fn test_matmul_2d_3d_4d() {
        let mut pool = BufferPool::new();
        let a2 = Tensor { dims: vec![4, 6], data: TensorData::F32(make_data(24, 1)) };
        let b2 = make_data(6 * 5, 2);
        let r2 = matmul_f32(&a2, &[6, 5], &b2, &mut pool).unwrap();
        assert_eq!(r2.dims, vec![4, 5]);
        assert_close(r2.f32_slice().unwrap(), &naive_gemm(4, 5, 6, a2.f32_slice().unwrap(), &b2, false), 1e-5, "matmul 2d");

        let a3 = Tensor { dims: vec![2, 3, 6], data: TensorData::F32(make_data(36, 3)) };
        let r3 = matmul_f32(&a3, &[6, 5], &b2, &mut pool).unwrap();
        assert_eq!(r3.dims, vec![2, 3, 5]);
        assert_close(r3.f32_slice().unwrap(), &naive_gemm(6, 5, 6, a3.f32_slice().unwrap(), &b2, false), 1e-5, "matmul 3dx2d");

        let a4_data = make_data(2 * 3 * 4, 7);
        let b4_data = make_data(3 * 4 * 5, 8);
        let a4 = Tensor { dims: vec![2, 1, 3, 4], data: TensorData::F32(a4_data.clone()) };
        let r4 = matmul_f32(&a4, &[1, 3, 4, 5], &b4_data, &mut pool).unwrap();
        assert_eq!(r4.dims, vec![2, 3, 3, 5]);
        for b0 in 0..2 {
            for b1 in 0..3 {
                let a_slice = &a4_data[b0 * 12..(b0 + 1) * 12];
                let b_slice = &b4_data[b1 * 20..(b1 + 1) * 20];
                let exp = naive_gemm(3, 5, 4, a_slice, b_slice, false);
                let idx = (b0 * 3 + b1) * 15;
                assert_close(&r4.f32_slice().unwrap()[idx..idx + 15], &exp, 1e-5, "matmul 4d");
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn naive_conv1d(
        x: &[f32],
        n: usize,
        c_in: usize,
        l_in: usize,
        w: &[f32],
        c_out: usize,
        k: usize,
        bias: Option<&[f32]>,
        stride: usize,
        pad_left: usize,
        pad_right: usize,
        dilation: usize,
        group: usize,
    ) -> (Vec<usize>, Vec<f32>) {
        let l_out = (l_in + pad_left + pad_right - dilation * (k - 1) - 1) / stride + 1;
        let c_in_g = c_in / group;
        let c_out_g = c_out / group;
        let mut out = vec![0.0f32; n * c_out * l_out];
        for ni in 0..n {
            for g in 0..group {
                for co in 0..c_out_g {
                    let c_out_abs = g * c_out_g + co;
                    for lo in 0..l_out {
                        let mut acc = bias.map_or(0.0, |b| b[c_out_abs]);
                        for ci in 0..c_in_g {
                            let c_in_abs = g * c_in_g + ci;
                            for ki in 0..k {
                                let pos = (lo * stride + ki * dilation) as isize - pad_left as isize;
                                if pos >= 0 && (pos as usize) < l_in {
                                    let xv = x[(ni * c_in + c_in_abs) * l_in + pos as usize];
                                    let wv = w[(c_out_abs * c_in_g + ci) * k + ki];
                                    acc += xv * wv;
                                }
                            }
                        }
                        out[(ni * c_out + c_out_abs) * l_out + lo] = acc;
                    }
                }
            }
        }
        (vec![n, c_out, l_out], out)
    }

    #[test]
    fn test_conv1d_f32() {
        let mut pool = BufferPool::new();
        let configs = [
            (2, 6, 15, 8, 1, 1, 0, 0, 1, 1),
            (2, 4, 21, 5, 3, 2, 2, 2, 3, 1),
            (1, 3, 50, 10, 20, 5, 0, 0, 1, 1),
            (2, 6, 17, 9, 3, 1, 1, 1, 2, 3),
        ];
        for &(n, ci, li, co, k, s, pl, pr, d, g) in &configs {
            let x_data = make_data(n * ci * li, 31);
            let w_data = make_data(co * (ci / g) * k, 41);
            let bias = make_data(co, 51);
            let x = Tensor { dims: vec![n, ci, li], data: TensorData::F32(x_data.clone()) };
            let w_dims = [co, ci / g, k];
            let res = conv1d_f32(&x, &w_dims, &w_data, Some(&bias), s, pl, pr, d, g, &mut pool).unwrap();
            let (exp_dims, exp) = naive_conv1d(&x_data, n, ci, li, &w_data, co, k, Some(&bias), s, pl, pr, d, g);
            assert_eq!(res.dims, exp_dims);
            assert_close(res.f32_slice().unwrap(), &exp, 1e-4, &format!("conv1d k={k} s={s} d={d} g={g}"));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn naive_conv_transpose1d(
        x: &[f32],
        n: usize,
        c_in: usize,
        l_in: usize,
        w: &[f32],
        c_out_g: usize,
        k: usize,
        bias: Option<&[f32]>,
        stride: usize,
        pad_left: usize,
        pad_right: usize,
        dilation: usize,
        output_padding: usize,
        group: usize,
    ) -> (Vec<usize>, Vec<f32>) {
        let c_out = c_out_g * group;
        let c_in_g = c_in / group;
        let l_out = stride * (l_in - 1) + output_padding + dilation * (k - 1) + 1 - pad_left - pad_right;
        let mut out = vec![0.0f32; n * c_out * l_out];
        for ni in 0..n {
            for g in 0..group {
                for ci in 0..c_in_g {
                    let c_in_abs = g * c_in_g + ci;
                    for co in 0..c_out_g {
                        let c_out_abs = g * c_out_g + co;
                        for li in 0..l_in {
                            let xv = x[(ni * c_in + c_in_abs) * l_in + li];
                            for ki in 0..k {
                                let pos = (li * stride + ki * dilation) as isize - pad_left as isize;
                                if pos >= 0 && (pos as usize) < l_out {
                                    let wv = w[(c_in_abs * c_out_g + co) * k + ki];
                                    out[(ni * c_out + c_out_abs) * l_out + pos as usize] += xv * wv;
                                }
                            }
                        }
                    }
                }
            }
            if let Some(b) = bias {
                for c in 0..c_out {
                    for lo in 0..l_out {
                        out[(ni * c_out + c) * l_out + lo] += b[c];
                    }
                }
            }
        }
        (vec![n, c_out, l_out], out)
    }

    #[test]
    fn test_conv_transpose1d_f32() {
        let mut pool = BufferPool::new();
        let (n, ci, li, co_g, k, s, pl, pr, d, op, g) = (1, 8, 12, 6, 20, 10, 5, 5, 1, 0, 1);
        let x1_data = make_data(n * ci * li, 61);
        let w1_data = make_data(ci * co_g * k, 62);
        let b1 = make_data(co_g * g, 63);
        let x1 = Tensor { dims: vec![n, ci, li], data: TensorData::F32(x1_data.clone()) };
        let res1 = conv_transpose1d_f32(&x1, &[ci, co_g, k], &w1_data, Some(&b1), s, pl, pr, d, op, g, &mut pool).unwrap();
        let (exp_dims1, exp1) = naive_conv_transpose1d(&x1_data, n, ci, li, &w1_data, co_g, k, Some(&b1), s, pl, pr, d, op, g);
        assert_eq!(res1.dims, exp_dims1);
        assert_close(res1.f32_slice().unwrap(), &exp1, 1e-4, "conv_transpose1d g=1 k=20 s=10");

        let (n, ci, li, co_g, k, s, pl, pr, d, op, g) = (2, 12, 15, 1, 3, 2, 1, 1, 1, 1, 12);
        let x2_data = make_data(n * ci * li, 71);
        let w2_data = make_data(ci * co_g * k, 72);
        let b2 = make_data(co_g * g, 73);
        let x2 = Tensor { dims: vec![n, ci, li], data: TensorData::F32(x2_data.clone()) };
        let res2 = conv_transpose1d_f32(&x2, &[ci, co_g, k], &w2_data, Some(&b2), s, pl, pr, d, op, g, &mut pool).unwrap();
        let (exp_dims2, exp2) = naive_conv_transpose1d(&x2_data, n, ci, li, &w2_data, co_g, k, Some(&b2), s, pl, pr, d, op, g);
        assert_eq!(res2.dims, exp_dims2);
        assert_close(res2.f32_slice().unwrap(), &exp2, 1e-4, "conv_transpose1d depthwise");
    }

    #[test]
    fn test_lstm_bidirectional_f32() {
        let mut pool = BufferPool::new();
        let seq_len = 5;
        let batch = 2;
        let input_size = 7;
        let h = 6;
        let x_data = make_data(seq_len * batch * input_size, 81);
        let w_data = make_data(2 * 4 * h * input_size, 82);
        let r_data = make_data(2 * 4 * h * h, 83);
        let b_data = make_data(2 * 8 * h, 84);
        let ih_data = make_data(2 * batch * h, 85);
        let ic_data = make_data(2 * batch * h, 86);

        let x = Tensor { dims: vec![seq_len, batch, input_size], data: TensorData::F32(x_data.clone()) };
        let ih = Tensor { dims: vec![2, batch, h], data: TensorData::F32(ih_data.clone()) };
        let ic = Tensor { dims: vec![2, batch, h], data: TensorData::F32(ic_data.clone()) };

        let (y, yh, yc) = lstm_bidirectional_f32(
            &x,
            &w_data,
            &r_data,
            Some(&b_data),
            Some(&ih),
            Some(&ic),
            h,
            &mut pool,
        )
        .unwrap();

        let h4 = 4 * h;
        let mut exp_y = vec![0.0f32; seq_len * 2 * batch * h];
        let mut exp_yh = vec![0.0f32; 2 * batch * h];
        let mut exp_yc = vec![0.0f32; 2 * batch * h];
        for dir in 0..2 {
            let mut cur_h = ih_data[dir * batch * h..(dir + 1) * batch * h].to_vec();
            let mut cur_c = ic_data[dir * batch * h..(dir + 1) * batch * h].to_vec();
            let w_dir = &w_data[dir * h4 * input_size..(dir + 1) * h4 * input_size];
            let r_dir = &r_data[dir * h4 * h..(dir + 1) * h4 * h];
            let b_dir = &b_data[dir * 8 * h..(dir + 1) * 8 * h];
            for step in 0..seq_len {
                let t = if dir == 0 { step } else { seq_len - 1 - step };
                for bi in 0..batch {
                    let x_t = &x_data[(t * batch + bi) * input_size..(t * batch + bi + 1) * input_size];
                    let h_prev = &cur_h[bi * h..(bi + 1) * h];
                    let mut gates = vec![0.0f32; h4];
                    for g in 0..h4 {
                        let mut sum = b_dir[g] + b_dir[h4 + g];
                        for i in 0..input_size {
                            sum += x_t[i] * w_dir[g * input_size + i];
                        }
                        for k in 0..h {
                            sum += h_prev[k] * r_dir[g * h + k];
                        }
                        gates[g] = sum;
                    }
                    for j in 0..h {
                        let ig = sigmoid(gates[j]);
                        let og = sigmoid(gates[h + j]);
                        let fg = sigmoid(gates[2 * h + j]);
                        let gg = gates[3 * h + j].tanh();
                        let cn = fg * cur_c[bi * h + j] + ig * gg;
                        cur_c[bi * h + j] = cn;
                        cur_h[bi * h + j] = og * cn.tanh();
                        exp_y[((t * 2 + dir) * batch + bi) * h + j] = cur_h[bi * h + j];
                    }
                }
            }
            exp_yh[dir * batch * h..(dir + 1) * batch * h].copy_from_slice(&cur_h);
            exp_yc[dir * batch * h..(dir + 1) * batch * h].copy_from_slice(&cur_c);
        }

        assert_eq!(y.dims, vec![seq_len, 2, batch, h]);
        assert_eq!(yh.dims, vec![2, batch, h]);
        assert_eq!(yc.dims, vec![2, batch, h]);
        assert_close(y.f32_slice().unwrap(), &exp_y, 1e-5, "lstm Y");
        assert_close(yh.f32_slice().unwrap(), &exp_yh, 1e-5, "lstm Y_h");
        assert_close(yc.f32_slice().unwrap(), &exp_yc, 1e-5, "lstm Y_c");
    }
}
