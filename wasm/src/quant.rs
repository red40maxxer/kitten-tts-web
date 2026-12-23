use alloc::borrow::Cow;
use alloc::vec::Vec;

use kitten_kernels::{
    dequant_i4_blocked_cols_f16, dequant_i4_lut_f16, dequant_i4_scalar, dequant_i4_vec,
    dequant_i8_scalar, dequant_i8_vec,
};

use crate::tensor::{
    f16_to_f32, f32_to_f16, normalize_axis, numel_of, unpack_i4, BufferPool, Tensor, TensorData,
};

#[derive(Debug, Clone)]
pub enum QuantData {
    I4(Vec<u8>),
    I8(Vec<i8>),
}

#[derive(Debug, Clone)]
pub enum ScaleData {
    F16(Vec<u16>),
    F32(Vec<f32>),
}

#[derive(Debug, Clone)]
pub struct QuantWeight {
    pub dims: Vec<usize>,
    pub data: QuantData,
    pub scales: ScaleData,
    pub scale_dims: Vec<usize>,
    pub zero_points: Option<Vec<i8>>,
    pub axis: usize,
    pub block_size: Option<usize>,
}

impl ScaleData {
    fn as_f32_cow(&self) -> Cow<'_, [f32]> {
        match self {
            ScaleData::F32(v) => Cow::Borrowed(v.as_slice()),
            ScaleData::F16(v) => Cow::Owned(v.iter().map(|&b| f16_to_f32(b)).collect()),
        }
    }

    fn len(&self) -> usize {
        match self {
            ScaleData::F32(v) => v.len(),
            ScaleData::F16(v) => v.len(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dequant_blocked_region(
    data: &QuantData,
    data_base: usize,
    dst: &mut [f32],
    scales: &ScaleData,
    s_base: usize,
    zp: Option<&[i8]>,
    outer: usize,
    axis_dim: usize,
    inner: usize,
    bs: usize,
) -> bool {
    let blocks = axis_dim.div_ceil(bs);
    unsafe {
        if inner == 1 {
            if let (QuantData::I4(bytes), ScaleData::F16(s_f16)) = (data, scales) {
                for o in 0..outer {
                    let s_off = s_base + o * blocks;
                    let o_off = o * axis_dim;
                    for b in 0..blocks {
                        let d_start = b * bs;
                        let len = bs.min(axis_dim - d_start);
                        let out = dst.get_unchecked_mut(o_off + d_start..o_off + d_start + len);
                        let z = zp.map_or(0i8, |v| *v.get_unchecked(s_off + b));
                        dequant_i4_lut_f16(
                            bytes,
                            data_base + o_off + d_start,
                            out,
                            *s_f16.get_unchecked(s_off + b),
                            z,
                        );
                    }
                }
                return true;
            }
            let scales_f = scales.as_f32_cow();
            for o in 0..outer {
                let s_off = s_base + o * blocks;
                let o_off = o * axis_dim;
                for b in 0..blocks {
                    let d_start = b * bs;
                    let len = bs.min(axis_dim - d_start);
                    let out = dst.get_unchecked_mut(o_off + d_start..o_off + d_start + len);
                    let s = *scales_f.get_unchecked(s_off + b);
                    let z = zp.map_or(0.0, |v| *v.get_unchecked(s_off + b) as f32);
                    let elem_base = data_base + o_off + d_start;
                    match data {
                        QuantData::I4(bytes) => dequant_i4_scalar(bytes, elem_base, out, s, z),
                        QuantData::I8(vals) => {
                            dequant_i8_scalar(vals.get_unchecked(elem_base..elem_base + len), out, s, z)
                        }
                    }
                }
            }
        } else {
            if let (QuantData::I4(bytes), ScaleData::F16(s_f16)) = (data, scales) {
                for o in 0..outer {
                    for b in 0..blocks {
                        let sb = s_base + (o * blocks + b) * inner;
                        let s_row = s_f16.get_unchecked(sb..sb + inner);
                        let z_row = zp.map(|v| v.get_unchecked(sb..sb + inner));
                        let d_start = b * bs;
                        let len_d = bs.min(axis_dim - d_start);
                        let row_off = (o * axis_dim + d_start) * inner;
                        let out = dst.get_unchecked_mut(row_off..row_off + len_d * inner);
                        dequant_i4_blocked_cols_f16(
                            bytes,
                            data_base + row_off,
                            out,
                            s_row,
                            z_row,
                            len_d,
                            inner,
                        );
                    }
                }
                return true;
            }
            let scales_f = scales.as_f32_cow();
            for o in 0..outer {
                for b in 0..blocks {
                    let sb = s_base + (o * blocks + b) * inner;
                    let s_row = scales_f.get_unchecked(sb..sb + inner);
                    let z_row = zp.map(|v| v.get_unchecked(sb..sb + inner));
                    let d_start = b * bs;
                    let d_end = (d_start + bs).min(axis_dim);
                    for d in d_start..d_end {
                        let row_off = (o * axis_dim + d) * inner;
                        let out = dst.get_unchecked_mut(row_off..row_off + inner);
                        let elem_base = data_base + row_off;
                        match data {
                            QuantData::I4(bytes) => {
                                dequant_i4_vec(bytes, elem_base, out, s_row, z_row)
                            }
                            QuantData::I8(vals) => dequant_i8_vec(
                                vals.get_unchecked(elem_base..elem_base + inner),
                                out,
                                s_row,
                                z_row,
                            ),
                        }
                    }
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn dequant_per_axis_region(
    data: &QuantData,
    data_base: usize,
    dst: &mut [f32],
    scales: &ScaleData,
    s_off: usize,
    s_len: usize,
    zp: Option<&[i8]>,
    outer: usize,
    axis_dim: usize,
    inner: usize,
) -> bool {
    unsafe {
        if s_len == 1 {
            if let (QuantData::I4(bytes), ScaleData::F16(s_f16)) = (data, scales) {
                let z = zp.map_or(0i8, |v| *v.get_unchecked(0));
                dequant_i4_lut_f16(bytes, data_base, dst, *s_f16.get_unchecked(s_off), z);
                return true;
            }
            let scales_f = scales.as_f32_cow();
            let s = *scales_f.get_unchecked(s_off);
            let z = zp.map_or(0.0, |v| *v.get_unchecked(0) as f32);
            match data {
                QuantData::I4(bytes) => dequant_i4_scalar(bytes, data_base, dst, s, z),
                QuantData::I8(vals) => {
                    dequant_i8_scalar(vals.get_unchecked(data_base..data_base + dst.len()), dst, s, z)
                }
            }
        } else if inner == 1 {
            let scales_f = scales.as_f32_cow();
            let s_slice = scales_f.get_unchecked(s_off..s_off + s_len);
            for o in 0..outer {
                let o_off = o * axis_dim;
                let out = dst.get_unchecked_mut(o_off..o_off + axis_dim);
                let elem_base = data_base + o_off;
                match data {
                    QuantData::I4(bytes) => dequant_i4_vec(bytes, elem_base, out, s_slice, zp),
                    QuantData::I8(vals) => dequant_i8_vec(
                        vals.get_unchecked(elem_base..elem_base + axis_dim),
                        out,
                        s_slice,
                        zp,
                    ),
                }
            }
        } else {
            if let (QuantData::I4(bytes), ScaleData::F16(s_f16)) = (data, scales) {
                for o in 0..outer {
                    for d in 0..axis_dim {
                        let row_off = (o * axis_dim + d) * inner;
                        let out = dst.get_unchecked_mut(row_off..row_off + inner);
                        let z = zp.map_or(0i8, |v| *v.get_unchecked(d));
                        dequant_i4_lut_f16(
                            bytes,
                            data_base + row_off,
                            out,
                            *s_f16.get_unchecked(s_off + d),
                            z,
                        );
                    }
                }
                return true;
            }
            let scales_f = scales.as_f32_cow();
            for o in 0..outer {
                for d in 0..axis_dim {
                    let row_off = (o * axis_dim + d) * inner;
                    let out = dst.get_unchecked_mut(row_off..row_off + inner);
                    let s = *scales_f.get_unchecked(s_off + d);
                    let z = zp.map_or(0.0, |v| *v.get_unchecked(d) as f32);
                    let elem_base = data_base + row_off;
                    match data {
                        QuantData::I4(bytes) => dequant_i4_scalar(bytes, elem_base, out, s, z),
                        QuantData::I8(vals) => dequant_i8_scalar(
                            vals.get_unchecked(elem_base..elem_base + inner),
                            out,
                            s,
                            z,
                        ),
                    }
                }
            }
        }
    }
    false
}

fn extract_zero_points(zp: &Tensor, expected_numel: usize) -> Result<Vec<i8>, &'static str> {
    let vals = match &zp.data {
        TensorData::I8(v) => v.clone(),
        TensorData::I4(bytes) => {
            let n = zp.numel();
            (0..n).map(|i| unpack_i4(bytes[i >> 1], i & 1)).collect()
        }
        _ => return Err("bad zp dtype"),
    };
    if vals.len() != expected_numel {
        return Err("zp len mismatch");
    }
    Ok(vals)
}

fn validate_quant_params(
    x: &Tensor,
    scale: &Tensor,
    zp: Option<&Tensor>,
    axis: i64,
    block_size: Option<usize>,
) -> Result<usize, &'static str> {
    if x.rank() == 0 {
        return Err("quant rank 0");
    }
    let axis = normalize_axis(axis, x.rank())?;
    let x_numel = x.numel();
    let data_ok = match &x.data {
        TensorData::I4(v) => v.len() == x_numel.div_ceil(2),
        TensorData::I8(v) => v.len() == x_numel,
        _ => return Err("bad quant dtype"),
    };
    if !data_ok {
        return Err("quant len mismatch");
    }

    let s_len = match &scale.data {
        TensorData::F16(v) => v.len(),
        TensorData::F32(v) => v.len(),
        _ => return Err("bad scale dtype"),
    };
    if s_len != scale.numel() {
        return Err("scale len mismatch");
    }

    if let Some(bs) = block_size {
        if bs == 0 || scale.rank() != x.rank() {
            return Err("bad block_size or rank");
        }
        for i in 0..x.rank() {
            let expected = if i == axis { x.dims[i].div_ceil(bs) } else { x.dims[i] };
            if scale.dims[i] != expected {
                return Err("bad scale dims");
            }
        }
        if let Some(zp_t) = zp {
            if zp_t.dims != scale.dims {
                return Err("bad zp dims");
            }
        }
    } else {
        let valid = (scale.rank() == 0 && s_len == 1)
            || (scale.rank() == 1 && (s_len == 1 || s_len == x.dims[axis]));
        if !valid {
            return Err("bad scale shape");
        }
        if let Some(zp_t) = zp {
            let z_valid = (zp_t.rank() == 0 && zp_t.numel() == 1)
                || (zp_t.rank() == 1 && zp_t.numel() == s_len);
            if !z_valid {
                return Err("bad zp shape");
            }
        }
    }
    Ok(axis)
}

impl QuantWeight {
    pub fn from_tensors_owned(
        x: Tensor,
        scale: Tensor,
        zp: Option<Tensor>,
        axis: i64,
        block_size: Option<usize>,
    ) -> Result<Self, &'static str> {
        let axis = validate_quant_params(&x, &scale, zp.as_ref(), axis, block_size)?;
        let scales = match scale.data {
            TensorData::F16(v) => ScaleData::F16(v),
            TensorData::F32(v) => ScaleData::F32(v),
            _ => return Err("bad scale dtype"),
        };
        let zero_points = match zp {
            Some(zp_t) => match zp_t.data {
                TensorData::I8(v) => {
                    if v.len() != scales.len() { return Err("zp len mismatch"); }
                    Some(v)
                }
                _ => Some(extract_zero_points(&zp_t, scales.len())?),
            },
            None => None,
        };
        let data = match x.data {
            TensorData::I4(v) => QuantData::I4(v),
            TensorData::I8(v) => QuantData::I8(v),
            _ => return Err("bad quant dtype"),
        };
        Ok(Self {
            dims: x.dims,
            data,
            scales,
            scale_dims: scale.dims,
            zero_points,
            axis,
            block_size,
        })
    }

    pub fn from_tensors(
        x: &Tensor,
        scale: &Tensor,
        zp: Option<&Tensor>,
        axis: i64,
        block_size: Option<usize>,
    ) -> Result<Self, &'static str> {
        Self::from_tensors_owned(x.clone(), scale.clone(), zp.cloned(), axis, block_size)
    }

    #[inline]
    pub fn numel(&self) -> usize {
        numel_of(&self.dims)
    }

    fn effective_zp(&self) -> Option<&[i8]> {
        self.zero_points
            .as_deref()
            .filter(|z| z.iter().any(|&v| v != 0))
    }

    pub fn dequantize_into_slice(&self, dst: &mut [f32]) {
        let total = self.numel();
        debug_assert_eq!(dst.len(), total);
        if total == 0 {
            return;
        }
        let zp = self.effective_zp();
        let outer = numel_of(&self.dims[..self.axis]);
        let axis_dim = self.dims[self.axis];
        let inner = numel_of(&self.dims[self.axis + 1..]);

        let used_lut = match self.block_size {
            Some(bs) => dequant_blocked_region(
                &self.data, 0, dst, &self.scales, 0, zp, outer, axis_dim, inner, bs,
            ),
            None => dequant_per_axis_region(
                &self.data, 0, dst, &self.scales, 0, self.scales.len(), zp, outer, axis_dim, inner,
            ),
        };
        if !used_lut && matches!(self.scales, ScaleData::F16(_)) {
            for v in dst.iter_mut() {
                *v = f16_to_f32(f32_to_f16(*v));
            }
        }
    }

    #[cfg(test)]
    pub fn dequantize_into(&self, dst: &mut Vec<f32>) {
        let total = self.numel();
        if dst.len() < total {
            dst.resize(total, 0.0);
        } else {
            dst.truncate(total);
        }
        self.dequantize_into_slice(dst);
    }

    pub fn dequantize_to_tensor(&self, pool: &mut BufferPool) -> Tensor {
        let mut dst = pool.take_f32_dirty(self.numel());
        self.dequantize_into_slice(&mut dst);
        Tensor {
            dims: self.dims.clone(),
            data: TensorData::F32(dst),
        }
    }

    pub fn gather_axis0_into_slice(
        &self,
        indices: &[i64],
        dst: &mut [f32],
    ) -> Result<Vec<usize>, &'static str> {
        let rows = self.dims[0] as i64;
        let row_size = numel_of(&self.dims[1..]);
        let total = indices
            .len()
            .checked_mul(row_size)
            .ok_or("gather overflow")?;
        if dst.len() != total {
            return Err("gather len mismatch");
        }

        let mut out_dims = Vec::with_capacity(self.dims.len());
        out_dims.push(indices.len());
        out_dims.extend_from_slice(&self.dims[1..]);
        if total == 0 {
            return Ok(out_dims);
        }

        let zp = self.effective_zp();
        let mut used_lut = true;

        for (i, &raw_idx) in indices.iter().enumerate() {
            let idx = if raw_idx < 0 { raw_idx + rows } else { raw_idx };
            if idx < 0 || idx >= rows {
                return Err("gather OOB");
            }
            let r = idx as usize;
            let data_base = r * row_size;
            let out_row = &mut dst[i * row_size..(i + 1) * row_size];

            if let Some(bs) = self.block_size {
                let (sb, outer, ax_dim, inner, eff_bs) = if self.axis == 0 {
                    ((r / bs) * row_size, 1, 1, row_size, 1)
                } else {
                    let srs = numel_of(&self.scale_dims[1..]);
                    (
                        r * srs,
                        numel_of(&self.dims[1..self.axis]),
                        self.dims[self.axis],
                        numel_of(&self.dims[self.axis + 1..]),
                        bs,
                    )
                };
                used_lut &= dequant_blocked_region(
                    &self.data,
                    data_base,
                    out_row,
                    &self.scales,
                    sb,
                    zp,
                    outer,
                    ax_dim,
                    inner,
                    eff_bs,
                );
            } else {
                let (sb, slen, outer, ax_dim, inner) = if self.scales.len() == 1 || self.axis == 0 {
                    let si = if self.scales.len() == 1 { 0 } else { r };
                    (si, 1, 1, 1, row_size)
                } else {
                    (
                        0,
                        self.scales.len(),
                        numel_of(&self.dims[1..self.axis]),
                        self.dims[self.axis],
                        numel_of(&self.dims[self.axis + 1..]),
                    )
                };
                used_lut &= dequant_per_axis_region(
                    &self.data,
                    data_base,
                    out_row,
                    &self.scales,
                    sb,
                    slen,
                    zp.map(|v| &v[sb..sb + slen]),
                    outer,
                    ax_dim,
                    inner,
                );
            }
        }

        if !used_lut && matches!(self.scales, ScaleData::F16(_)) {
            for v in dst.iter_mut() {
                *v = f16_to_f32(f32_to_f16(*v));
            }
        }

        Ok(out_dims)
    }

    #[cfg(test)]
    pub fn gather_axis0_into(
        &self,
        indices: &[i64],
        dst: &mut Vec<f32>,
    ) -> Result<Vec<usize>, &'static str> {
        let row_size = numel_of(&self.dims[1..]);
        let total = indices
            .len()
            .checked_mul(row_size)
            .ok_or("gather overflow")?;
        if dst.len() < total {
            dst.resize(total, 0.0);
        } else {
            dst.truncate(total);
        }
        self.gather_axis0_into_slice(indices, dst)
    }

    pub fn gather_axis0(
        &self,
        indices: &Tensor,
        pool: &mut BufferPool,
    ) -> Result<Tensor, &'static str> {
        let idx_vec = indices.as_i64_cow()?;
        let row_size = numel_of(&self.dims[1..]);
        let total = idx_vec
            .len()
            .checked_mul(row_size)
            .ok_or("gather overflow")?;
        let mut dst = pool.take_f32_dirty(total);
        if let Err(e) = self.gather_axis0_into_slice(&idx_vec, &mut dst) {
            pool.recycle_f32(dst);
            return Err(e);
        }
        let mut out_dims = Vec::with_capacity(indices.dims.len() + self.dims.len() - 1);
        out_dims.extend_from_slice(&indices.dims);
        out_dims.extend_from_slice(&self.dims[1..]);
        Ok(Tensor {
            dims: out_dims,
            data: TensorData::F32(dst),
        })
    }
}

pub fn dequantize_linear(
    x: &Tensor,
    scale: &Tensor,
    zp: Option<&Tensor>,
    axis: i64,
    block_size: Option<usize>,
    pool: &mut BufferPool,
) -> Result<Tensor, &'static str> {
    let qw = QuantWeight::from_tensors(x, scale, zp, axis, block_size)?;
    Ok(qw.dequantize_to_tensor(pool))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_i4(vals: &[i8]) -> Vec<u8> {
        let mut out = vec![0u8; vals.len().div_ceil(2)];
        for (i, &v) in vals.iter().enumerate() {
            let nib = (v as u8) & 0x0F;
            out[i >> 1] |= nib << ((i & 1) * 4);
        }
        out
    }

    fn f32_to_f16_simple(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 31) as u16) << 15;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x03FF;
        if x == 0.0 {
            sign
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    }

    #[test]
    fn blocked_i4_all_axes_and_odd_row_start() {
        let vals: Vec<i8> = (0..30).map(|i| ((i % 15) as i8) - 7).collect();
        let x = Tensor {
            dims: vec![2, 3, 5],
            data: TensorData::I4(pack_i4(&vals)),
        };

        for axis in 0..3 {
            let mut s_dims = x.dims.clone();
            s_dims[axis] = x.dims[axis].div_ceil(2);
            let s_f32: Vec<f32> = (0..numel_of(&s_dims))
                .map(|i| ((i % 4) + 1) as f32 * 0.25)
                .collect();
            let s_f16: Vec<u16> = s_f32.iter().map(|&v| f32_to_f16_simple(v)).collect();
            let scale = Tensor {
                dims: s_dims.clone(),
                data: TensorData::F16(s_f16),
            };

            let mut pool = BufferPool::new();
            let out = dequantize_linear(&x, &scale, None, axis as i64, Some(2), &mut pool).unwrap();
            assert_eq!(out.dims, x.dims);
            let out_s = out.f32_slice().unwrap();

            for i0 in 0..2 {
                for i1 in 0..3 {
                    for i2 in 0..5 {
                        let idx = (i0 * 3 + i1) * 5 + i2;
                        let si = [i0, i1, i2];
                        let s_idx = (if axis == 0 { si[0] / 2 } else { si[0] } * s_dims[1]
                            + if axis == 1 { si[1] / 2 } else { si[1] })
                            * s_dims[2]
                            + if axis == 2 { si[2] / 2 } else { si[2] };
                        assert_eq!(out_s[idx], vals[idx] as f32 * s_f32[s_idx]);
                    }
                }
            }
        }
    }

    #[test]
    fn blocked_i4_with_zero_points() {
        let vals = vec![-8i8, -1, 0, 3, 7, -4];
        let x = Tensor {
            dims: vec![2, 3],
            data: TensorData::I4(pack_i4(&vals)),
        };
        let scale = Tensor {
            dims: vec![2, 2],
            data: TensorData::F32(vec![0.5, 2.0, 1.0, 0.25]),
        };
        let zp = Tensor {
            dims: vec![2, 2],
            data: TensorData::I4(pack_i4(&[-2, 1, 0, -1])),
        };
        let mut pool = BufferPool::new();
        let out = dequantize_linear(&x, &scale, Some(&zp), 1, Some(2), &mut pool).unwrap();
        let expected = vec![
            (-8 - (-2)) as f32 * 0.5,
            (-1 - (-2)) as f32 * 0.5,
            (0 - 1) as f32 * 2.0,
            3.0,
            7.0,
            (-4 - (-1)) as f32 * 0.25,
        ];
        assert_eq!(out.f32_slice().unwrap(), expected.as_slice());
    }

    #[test]
    fn per_axis_i8_with_zero_points() {
        let vals = vec![10i8, -20, 30, 40, -50, 60];
        let x = Tensor {
            dims: vec![2, 3],
            data: TensorData::I8(vals.clone()),
        };
        let s0 = Tensor {
            dims: vec![2],
            data: TensorData::F32(vec![0.5, 2.0]),
        };
        let z0 = Tensor {
            dims: vec![2],
            data: TensorData::I8(vec![2, -10]),
        };
        let mut pool = BufferPool::new();
        let out0 = dequantize_linear(&x, &s0, Some(&z0), 0, None, &mut pool).unwrap();
        assert_eq!(
            out0.f32_slice().unwrap(),
            &[4.0, -11.0, 14.0, 100.0, -80.0, 140.0]
        );

        let s1 = Tensor {
            dims: vec![3],
            data: TensorData::F32(vec![0.5, 1.0, 2.0]),
        };
        let z1 = Tensor {
            dims: vec![3],
            data: TensorData::I8(vec![0, 5, -5]),
        };
        let out1 = dequantize_linear(&x, &s1, Some(&z1), 1, None, &mut pool).unwrap();
        assert_eq!(
            out1.f32_slice().unwrap(),
            &[5.0, -25.0, 70.0, 20.0, -55.0, 130.0]
        );
    }

    #[test]
    fn gather_axis0_blocked_and_per_axis() {
        let vals: Vec<i8> = (0..15).map(|i| (i % 7) as i8 - 3).collect();
        let x = Tensor {
            dims: vec![5, 3],
            data: TensorData::I4(pack_i4(&vals)),
        };
        let scale = Tensor {
            dims: vec![5, 2],
            data: TensorData::F32((0..10).map(|i| (i + 1) as f32 * 0.5).collect()),
        };
        let qw = QuantWeight::from_tensors(&x, &scale, None, 1, Some(2)).unwrap();
        let mut pool = BufferPool::new();
        let full = qw.dequantize_to_tensor(&mut pool);
        let full_s = full.f32_slice().unwrap();

        let indices = Tensor {
            dims: vec![1, 3],
            data: TensorData::I64(vec![-1, 0, 3]),
        };
        let gathered = qw.gather_axis0(&indices, &mut pool).unwrap();
        assert_eq!(gathered.dims, vec![1, 3, 3]);
        let g = gathered.f32_slice().unwrap();
        assert_eq!(&g[0..3], &full_s[12..15]);
        assert_eq!(&g[3..6], &full_s[0..3]);
        assert_eq!(&g[6..9], &full_s[9..12]);

        let s_ax0 = Tensor {
            dims: vec![3, 3],
            data: TensorData::F32((0..9).map(|i| (i + 1) as f32 * 0.25).collect()),
        };
        let qw0 = QuantWeight::from_tensors(&x, &s_ax0, None, 0, Some(2)).unwrap();
        let full0 = qw0.dequantize_to_tensor(&mut pool);
        let g0 = qw0.gather_axis0(&indices, &mut pool).unwrap();
        assert_eq!(&g0.f32_slice().unwrap()[0..3], &full0.f32_slice().unwrap()[12..15]);
        assert_eq!(&g0.f32_slice().unwrap()[3..6], &full0.f32_slice().unwrap()[0..3]);
        assert_eq!(&g0.f32_slice().unwrap()[6..9], &full0.f32_slice().unwrap()[9..12]);

        let bad = Tensor {
            dims: vec![1],
            data: TensorData::I64(vec![5]),
        };
        assert!(qw.gather_axis0(&bad, &mut pool).is_err());

        let xi8 = Tensor {
            dims: vec![4, 2],
            data: TensorData::I8(vec![1, 2, 3, 4, 5, 6, 7, 8]),
        };
        let si8 = Tensor {
            dims: vec![4],
            data: TensorData::F32(vec![1.0, 2.0, 0.5, 4.0]),
        };
        let qwi8 = QuantWeight::from_tensors(&xi8, &si8, None, 0, None).unwrap();
        let gi8 = qwi8
            .gather_axis0(
                &Tensor {
                    dims: vec![2],
                    data: TensorData::I64(vec![-2, 1]),
                },
                &mut pool,
            )
            .unwrap();
        assert_eq!(gi8.dims, vec![2, 2]);
        assert_eq!(gi8.f32_slice().unwrap(), &[2.5, 3.0, 6.0, 8.0]);
    }

    #[test]
    fn f16_scale_rounds_output_to_f16() {
        let x = Tensor {
            dims: vec![2],
            data: TensorData::I4(pack_i4(&[3, -3])),
        };
        let scale = Tensor {
            dims: vec![1],
            data: TensorData::F16(vec![0x354b]),
        };
        let mut pool = BufferPool::new();
        let out = dequantize_linear(&x, &scale, None, 0, None, &mut pool).unwrap();
        assert_eq!(out.f32_slice().unwrap(), &[0.9921875, -0.9921875]);
    }

    #[test]
    fn dequantize_into_reuses_buffer_safely() {
        let x1 = Tensor { dims: vec![4], data: TensorData::I8(vec![1, 2, 3, 4]) };
        let s1 = Tensor { dims: vec![1], data: TensorData::F32(vec![2.0]) };
        let qw1 = QuantWeight::from_tensors(&x1, &s1, None, 0, None).unwrap();

        let x2 = Tensor { dims: vec![2], data: TensorData::I8(vec![5, -6]) };
        let qw2 = QuantWeight::from_tensors(&x2, &s1, None, 0, None).unwrap();

        let mut buf = Vec::with_capacity(8);
        qw1.dequantize_into(&mut buf);
        assert_eq!(buf, vec![2.0, 4.0, 6.0, 8.0]);
        qw2.dequantize_into(&mut buf);
        assert_eq!(buf, vec![10.0, -12.0]);
        qw1.dequantize_into(&mut buf);
        assert_eq!(buf, vec![2.0, 4.0, 6.0, 8.0]);
    }
}
