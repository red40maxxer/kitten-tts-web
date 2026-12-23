use alloc::vec;
use alloc::vec::Vec;

pub use kitten_kernels::{f16_to_f32, f32_to_f16};
use kitten_kernels::fill_f32;

use crate::proto::{DataType, TensorProto};

const MIN_BUCKET_SHIFT: u32 = 6; // 64 f32 elements
const MIN_POOL_CAP: usize = 1 << MIN_BUCKET_SHIFT;
const NUM_BUCKETS: usize = 15; // up to 1 << 20 elements (4 MB)
const MAX_POOL_CAP: usize = 1 << (MIN_BUCKET_SHIFT as usize + NUM_BUCKETS - 1);
const LARGE_BUCKET_IDX: usize = 10; // 65,536 f32 elements (256 KB)
const HUGE_BUCKET_IDX: usize = 12; // 262,144 f32 elements (1 MB)
const MAX_SMALL_BUCKET: usize = 8;
const MAX_LARGE_BUCKET: usize = 2;
const MAX_HUGE_BUCKET: usize = 1;

#[derive(Debug, Clone)]
pub enum TensorData {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    Bool(Vec<u8>),
    F16(Vec<u16>),
    I8(Vec<i8>),
    I4(Vec<u8>),
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: TensorData,
}

pub struct BufferPool {
    buckets: Vec<Vec<Vec<f32>>>,
}

impl Default for BufferPool {
    fn default() -> Self {
        Self::new()
    }
}

impl BufferPool {
    pub fn new() -> Self {
        Self {
            buckets: (0..NUM_BUCKETS).map(|_| Vec::new()).collect(),
        }
    }

    fn take_bucket(min_cap: usize) -> Option<usize> {
        if min_cap < MIN_POOL_CAP {
            return None;
        }
        let pow2 = min_cap.checked_next_power_of_two()?;
        let idx = pow2.trailing_zeros().checked_sub(MIN_BUCKET_SHIFT)? as usize;
        (idx < NUM_BUCKETS).then_some(idx)
    }

    fn recycle_bucket(cap: usize) -> Option<usize> {
        if !(MIN_POOL_CAP..=MAX_POOL_CAP).contains(&cap) {
            return None;
        }
        let shift = (usize::BITS - 1) - cap.leading_zeros();
        let idx = shift.checked_sub(MIN_BUCKET_SHIFT)? as usize;
        (idx < NUM_BUCKETS).then_some(idx)
    }

    fn take_f32_inner(&mut self, len: usize, cap_hint: usize, zero: bool) -> Vec<f32> {
        if cap_hint == 0 {
            return Vec::new();
        }
        if let Some(idx) = Self::take_bucket(cap_hint) {
            let mut buf = if let Some(mut b) = self.buckets[idx].pop() {
                unsafe { b.set_len(len); }
                if zero && len > 0 {
                    fill_f32(&mut b, 0.0);
                }
                b
            } else {
                let mut b = vec![0.0; MIN_POOL_CAP << idx];
                b.truncate(len);
                b
            };
            if len == 0 {
                buf.clear();
            }
            return buf;
        }
        if len == 0 {
            let mut b = vec![0.0; cap_hint];
            b.clear();
            b
        } else {
            vec![0.0; len]
        }
    }

    pub fn take_f32(&mut self, len: usize) -> Vec<f32> {
        self.take_f32_inner(len, len, true)
    }

    /// Returns a buffer of length `len` whose existing contents are unspecified (for full overwrite).
    pub fn take_f32_dirty(&mut self, len: usize) -> Vec<f32> {
        self.take_f32_inner(len, len, false)
    }

    #[cfg(test)]
    pub fn take_f32_empty(&mut self, min_cap: usize) -> Vec<f32> {
        self.take_f32_inner(0, min_cap, false)
    }

    pub fn recycle_f32(&mut self, mut buf: Vec<f32>) {
        // Only pool power-of-two buffers (all allocated via BufferPool with full capacity initialized).
        let cap = buf.capacity();
        if !cap.is_power_of_two() {
            return;
        }
        if let Some(idx) = Self::recycle_bucket(cap) {
            let bucket = &mut self.buckets[idx];
            let max_keep = if idx >= HUGE_BUCKET_IDX {
                MAX_HUGE_BUCKET
            } else if idx >= LARGE_BUCKET_IDX {
                MAX_LARGE_BUCKET
            } else {
                MAX_SMALL_BUCKET
            };
            if bucket.len() < max_keep {
                buf.clear();
                bucket.push(buf);
            }
        }
    }

    pub fn recycle_tensor(&mut self, t: Tensor) {
        if let TensorData::F32(buf) = t.data {
            self.recycle_f32(buf);
        }
    }

    #[cfg(test)]
    pub fn clear(&mut self) {
        for bucket in &mut self.buckets {
            bucket.clear();
        }
    }
}

pub(crate) fn copy_slice<T: Copy>(dst: &mut [T], src: &[T]) {
    debug_assert_eq!(dst.len(), src.len());
    unsafe {
        core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), src.len().min(dst.len()));
    }
}

#[inline(never)]
pub fn checked_numel_of(dims: &[usize]) -> Result<usize, &'static str> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or("shape overflow")
}

fn check_byte_len(tp: &TensorProto, expected: usize) -> Result<(), &'static str> {
    if tp.raw_data.len() != expected {
        return Err("byte len mismatch");
    }
    Ok(())
}

impl TensorData {
    #[inline]
    pub fn dtype(&self) -> DataType {
        match self {
            Self::F32(_) => DataType::Float,
            Self::F64(_) => DataType::Double,
            Self::I64(_) => DataType::Int64,
            Self::I32(_) => DataType::Int32,
            Self::Bool(_) => DataType::Bool,
            Self::F16(_) => DataType::Float16,
            Self::I8(_) => DataType::Int8,
            Self::I4(_) => DataType::Int4,
        }
    }

    #[inline(never)]
    pub fn elem_size(&self) -> Option<usize> {
        match self {
            Self::Bool(_) | Self::I8(_) => Some(1),
            Self::F16(_) => Some(2),
            Self::F32(_) | Self::I32(_) => Some(4),
            Self::F64(_) | Self::I64(_) => Some(8),
            Self::I4(_) => None,
        }
    }

    #[inline(never)]
    pub fn as_bytes(&self) -> Option<&[u8]> {
        unsafe {
            match self {
                Self::F32(v) => Some(core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)),
                Self::F64(v) => Some(core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8)),
                Self::I64(v) => Some(core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8)),
                Self::I32(v) => Some(core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)),
                Self::Bool(v) => Some(v.as_slice()),
                Self::F16(v) => Some(core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2)),
                Self::I8(v) => Some(core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len())),
                Self::I4(_) => None,
            }
        }
    }

    #[inline(never)]
    pub fn as_bytes_mut(&mut self) -> Option<&mut [u8]> {
        unsafe {
            match self {
                Self::F32(v) => Some(core::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4)),
                Self::F64(v) => Some(core::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 8)),
                Self::I64(v) => Some(core::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 8)),
                Self::I32(v) => Some(core::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4)),
                Self::Bool(v) => Some(v.as_mut_slice()),
                Self::F16(v) => Some(core::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 2)),
                Self::I8(v) => Some(core::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len())),
                Self::I4(_) => None,
            }
        }
    }

    #[inline(never)]
    pub fn alloc_unpooled(dtype: DataType, len: usize) -> Result<Self, &'static str> {
        match dtype {
            DataType::Float => Ok(Self::F32(vec![0.0; len])),
            DataType::Double => Ok(Self::F64(vec![0.0; len])),
            DataType::Int64 => Ok(Self::I64(vec![0; len])),
            DataType::Int32 => Ok(Self::I32(vec![0; len])),
            DataType::Bool => Ok(Self::Bool(vec![0; len])),
            DataType::Float16 => Ok(Self::F16(vec![0; len])),
            DataType::Int8 => Ok(Self::I8(vec![0; len])),
            DataType::Int4 => Err("bad I4 alloc"),
        }
    }

    #[inline(never)]
    pub fn alloc_like(dtype: DataType, len: usize, pool: &mut BufferPool) -> Result<Self, &'static str> {
        if dtype == DataType::Float {
            Ok(Self::F32(pool.take_f32(len)))
        } else {
            Self::alloc_unpooled(dtype, len)
        }
    }

    #[inline(never)]
    pub fn alloc_like_dirty(dtype: DataType, len: usize, pool: &mut BufferPool) -> Result<Self, &'static str> {
        if dtype == DataType::Float {
            Ok(Self::F32(pool.take_f32_dirty(len)))
        } else {
            Self::alloc_unpooled(dtype, len)
        }
    }
}

impl Tensor {
    pub fn from_proto_owned(tp: TensorProto) -> Result<Self, &'static str> {
        let numel = checked_numel_of(&tp.dims)?;
        match tp.data_type {
            DataType::Int4 => {
                check_byte_len(&tp, numel.div_ceil(2))?;
                Ok(Self {
                    dims: tp.dims,
                    data: TensorData::I4(tp.raw_data),
                })
            }
            DataType::Bool => {
                check_byte_len(&tp, numel)?;
                Ok(Self {
                    dims: tp.dims,
                    data: TensorData::Bool(tp.raw_data),
                })
            }
            DataType::Int8 => {
                check_byte_len(&tp, numel)?;
                let mut raw = core::mem::ManuallyDrop::new(tp.raw_data);
                let vals = unsafe { Vec::from_raw_parts(raw.as_mut_ptr() as *mut i8, raw.len(), raw.capacity()) };
                Ok(Self {
                    dims: tp.dims,
                    data: TensorData::I8(vals),
                })
            }
            _ => Self::from_proto(&tp),
        }
    }

    pub fn from_proto(tp: &TensorProto) -> Result<Self, &'static str> {
        let numel = checked_numel_of(&tp.dims)?;
        let raw = &tp.raw_data;
        let data = if tp.data_type == DataType::Int4 {
            check_byte_len(tp, numel.div_ceil(2))?;
            TensorData::I4(raw.clone())
        } else {
            let mut out = TensorData::alloc_unpooled(tp.data_type, numel)?;
            let es = out.elem_size().ok_or("bad dtype")?;
            let expected = numel.checked_mul(es).ok_or("len overflow")?;
            check_byte_len(tp, expected)?;
            #[cfg(target_endian = "little")]
            {
                if let Some(dst) = out.as_bytes_mut() {
                    copy_slice(dst, raw);
                }
            }
            #[cfg(not(target_endian = "little"))]
            {
                match &mut out {
                    TensorData::F32(v) => for (d, c) in v.iter_mut().zip(raw.chunks_exact(4)) { *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]); },
                    TensorData::F64(v) => for (d, c) in v.iter_mut().zip(raw.chunks_exact(8)) { *d = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]); },
                    TensorData::I64(v) => for (d, c) in v.iter_mut().zip(raw.chunks_exact(8)) { *d = i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]); },
                    TensorData::I32(v) => for (d, c) in v.iter_mut().zip(raw.chunks_exact(4)) { *d = i32::from_le_bytes([c[0], c[1], c[2], c[3]]); },
                    TensorData::Bool(v) => v.copy_from_slice(raw),
                    TensorData::F16(v) => for (d, c) in v.iter_mut().zip(raw.chunks_exact(2)) { *d = u16::from_le_bytes([c[0], c[1]]); },
                    TensorData::I8(v) => for (d, &b) in v.iter_mut().zip(raw) { *d = b as i8; },
                    TensorData::I4(_) => {}
                }
            }
            out
        };
        Ok(Self {
            dims: tp.dims.clone(),
            data,
        })
    }

    #[inline]
    pub fn numel(&self) -> usize {
        numel_of(&self.dims)
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    #[inline]
    pub fn dtype(&self) -> DataType {
        self.data.dtype()
    }

    pub fn f32_slice(&self) -> Result<&[f32], &'static str> {
        match &self.data {
            TensorData::F32(v) => Ok(v),
            _ => Err("not F32"),
        }
    }

    pub fn f64_slice(&self) -> Result<&[f64], &'static str> {
        match &self.data {
            TensorData::F64(v) => Ok(v),
            _ => Err("not F64"),
        }
    }

    pub fn i64_slice(&self) -> Result<&[i64], &'static str> {
        match &self.data {
            TensorData::I64(v) => Ok(v),
            _ => Err("not I64"),
        }
    }

    pub fn i32_slice(&self) -> Result<&[i32], &'static str> {
        match &self.data {
            TensorData::I32(v) => Ok(v),
            _ => Err("not I32"),
        }
    }

    pub fn bool_slice(&self) -> Result<&[u8], &'static str> {
        match &self.data {
            TensorData::Bool(v) => Ok(v),
            _ => Err("not Bool"),
        }
    }

    pub fn f16_slice(&self) -> Result<&[u16], &'static str> {
        match &self.data {
            TensorData::F16(v) => Ok(v),
            _ => Err("not F16"),
        }
    }

    pub fn i8_slice(&self) -> Result<&[i8], &'static str> {
        match &self.data {
            TensorData::I8(v) => Ok(v),
            _ => Err("not I8"),
        }
    }

    pub fn as_i64_cow(&self) -> Result<alloc::borrow::Cow<'_, [i64]>, &'static str> {
        match &self.data {
            TensorData::I64(v) => Ok(alloc::borrow::Cow::Borrowed(v.as_slice())),
            TensorData::I32(v) => Ok(alloc::borrow::Cow::Owned(v.iter().map(|&x| x as i64).collect())),
            _ => Err("not int tensor"),
        }
    }

    pub fn to_i64_vec(&self) -> Result<Vec<i64>, &'static str> {
        match &self.data {
            TensorData::I64(v) => Ok(v.clone()),
            TensorData::I32(v) => Ok(v.iter().map(|&x| x as i64).collect()),
            _ => Err("not int tensor"),
        }
    }

    pub fn into_f32_vec(self) -> Result<Vec<f32>, &'static str> {
        match self.data {
            TensorData::F32(v) => Ok(v),
            _ => Err("not F32"),
        }
    }
}

/// Unpacks a signed two's-complement INT4 value in [-8, 7] (low nibble first: even index).
#[inline]
pub fn unpack_i4(byte: u8, idx_mod_2: usize) -> i8 {
    let nibble = (byte >> ((idx_mod_2 & 1) * 4)) & 0x0F;
    ((nibble as i8) << 4) >> 4
}

#[inline]
pub fn numel_of(dims: &[usize]) -> usize {
    dims.iter().copied().product()
}

pub fn compute_strides_into(dims: &[usize], out: &mut [usize]) {
    let rank = dims.len();
    if rank == 0 {
        return;
    }
    out[rank - 1] = 1;
    for i in (0..rank - 1).rev() {
        out[i] = out[i + 1] * dims[i + 1];
    }
}

pub fn compute_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    compute_strides_into(dims, &mut strides);
    strides
}

pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, &'static str> {
    let rank = a.len().max(b.len());
    let mut out = vec![0usize; rank];
    for i in 0..rank {
        let da = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
        let db = if i < b.len() { b[b.len() - 1 - i] } else { 1 };
        let d = if da == db || db == 1 {
            da
        } else if da == 1 {
            db
        } else {
            return Err("broadcast mismatch");
        };
        out[rank - 1 - i] = d;
    }
    Ok(out)
}

pub fn broadcast_strides_into(src_dims: &[usize], out_dims: &[usize], out_strides: &mut [usize]) {
    let out_rank = out_dims.len();
    for s in out_strides[..out_rank].iter_mut() {
        *s = 0;
    }
    let offset = out_rank.saturating_sub(src_dims.len());
    let mut stride = 1usize;
    for i in (0..src_dims.len()).rev() {
        let d = src_dims[i];
        if d == out_dims[offset + i] && d != 1 {
            out_strides[offset + i] = stride;
        }
        stride *= d;
    }
}

pub fn broadcast_strides(src_dims: &[usize], out_dims: &[usize]) -> Vec<usize> {
    let mut out_strides = vec![0usize; out_dims.len()];
    broadcast_strides_into(src_dims, out_dims, &mut out_strides);
    out_strides
}

pub fn normalize_axis(axis: i64, rank: usize) -> Result<usize, &'static str> {
    let a = if axis < 0 { axis + rank as i64 } else { axis };
    if a < 0 || a >= rank as i64 {
        return Err("bad axis");
    }
    Ok(a as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_edge_cases() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC100), -2.5);
        assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14));
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
        assert!(f16_to_f32(0xFE01).is_nan());
    }

    #[test]
    fn unpack_i4_twos_complement() {
        assert_eq!(unpack_i4(0x78, 0), -8);
        assert_eq!(unpack_i4(0x78, 1), 7);
        assert_eq!(unpack_i4(0x0F, 0), -1);
        assert_eq!(unpack_i4(0x0F, 1), 0);
        for v in -8i8..=7 {
            let nib = (v as u8) & 0x0F;
            assert_eq!(unpack_i4(nib, 0), v);
            assert_eq!(unpack_i4(nib << 4, 1), v);
        }
    }

    #[test]
    fn broadcasting_and_helpers() {
        assert_eq!(numel_of(&[]), 1);
        assert_eq!(numel_of(&[2, 3, 4]), 24);
        assert_eq!(compute_strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert_eq!(broadcast_shape(&[3, 1], &[2, 1, 4]).unwrap(), vec![2, 3, 4]);
        assert!(broadcast_shape(&[2, 3], &[2, 4]).is_err());
        assert_eq!(broadcast_strides(&[3, 1], &[2, 3, 4]), vec![0, 1, 0]);
        assert_eq!(normalize_axis(-1, 3).unwrap(), 2);
        assert_eq!(normalize_axis(0, 3).unwrap(), 0);
        assert!(normalize_axis(-4, 3).is_err());
        assert!(normalize_axis(3, 3).is_err());
    }

    #[test]
    fn buffer_pool_reuse() {
        let mut pool = BufferPool::new();
        let tiny = pool.take_f32(16);
        assert_eq!(tiny.len(), 16);
        pool.recycle_f32(tiny);
        assert!(pool.buckets.iter().all(|b| b.is_empty()));
        let mut a = pool.take_f32(100);
        assert_eq!(a.len(), 100);
        assert!(a.capacity() >= 128);
        a[0] = 42.0;
        let ptr = a.as_ptr();
        pool.recycle_f32(a);
        let b = pool.take_f32(100);
        assert_eq!(b.as_ptr(), ptr);
        assert!(b.iter().all(|&x| x == 0.0));
        pool.recycle_tensor(Tensor {
            dims: vec![100],
            data: TensorData::F32(b),
        });
        let c = pool.take_f32_empty(80);
        assert_eq!(c.len(), 0);
        assert_eq!(c.as_ptr(), ptr);
        pool.clear();
        assert!(pool.buckets.iter().all(|b| b.is_empty()));
    }

    #[test]
    fn tensor_from_proto_and_accessors() {
        let tp = TensorProto {
            name: "w".into(),
            dims: vec![3],
            data_type: DataType::Int4,
            raw_data: vec![0x87, 0x0F],
        };
        let t = Tensor::from_proto(&tp).unwrap();
        assert_eq!(t.dtype(), DataType::Int4);
        assert_eq!(t.numel(), 3);
        assert_eq!(t.rank(), 1);
        assert!(t.f32_slice().is_err());

        let bad = TensorProto {
            name: "bad".into(),
            dims: vec![2, 2],
            data_type: DataType::Float,
            raw_data: vec![0; 12],
        };
        assert!(Tensor::from_proto(&bad).is_err());

        let i32_t = Tensor::from_proto(&TensorProto {
            name: "idx".into(),
            dims: vec![2],
            data_type: DataType::Int32,
            raw_data: [1i32, -2].iter().flat_map(|v| v.to_le_bytes()).collect(),
        })
        .unwrap();
        assert_eq!(i32_t.to_i64_vec().unwrap(), vec![1, -2]);
    }
}
