#![cfg_attr(all(target_arch = "wasm32", not(test)), no_std)]

extern crate alloc;

use alloc::vec::Vec;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::*;

struct GemmScratch {
    pack_a: Vec<f32>,
    pack_b: Vec<f32>,
}

impl GemmScratch {
    const fn new() -> Self {
        Self {
            pack_a: Vec::new(),
            pack_b: Vec::new(),
        }
    }
}

#[cfg(all(target_arch = "wasm32", not(test)))]
mod tls {
    use super::GemmScratch;
    use core::cell::{RefCell, UnsafeCell};

    struct SyncCell(UnsafeCell<RefCell<GemmScratch>>);
    unsafe impl Sync for SyncCell {}

    static SCRATCH: SyncCell = SyncCell(UnsafeCell::new(RefCell::new(GemmScratch::new())));

    pub fn with_scratch<R>(f: impl FnOnce(&mut GemmScratch) -> R) -> R {
        let cell = unsafe { &*SCRATCH.0.get() };
        f(&mut cell.borrow_mut())
    }
}

#[cfg(not(all(target_arch = "wasm32", not(test))))]
mod tls {
    use super::GemmScratch;
    use core::cell::RefCell;

    std::thread_local! {
        static SCRATCH: RefCell<GemmScratch> = const { RefCell::new(GemmScratch::new()) };
    }

    pub fn with_scratch<R>(f: impl FnOnce(&mut GemmScratch) -> R) -> R {
        SCRATCH.with(|cell| f(&mut cell.borrow_mut()))
    }
}

#[inline]
pub fn fill_f32(dst: &mut [f32], val: f32) {
    if dst.is_empty() {
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let v = f32x4_splat(val);
        let len = dst.len();
        let ptr = dst.as_mut_ptr();
        let mut i = 0;
        while i + 8 <= len {
            v128_store(ptr.add(i) as *mut v128, v);
            v128_store(ptr.add(i + 4) as *mut v128, v);
            i += 8;
        }
        while i + 4 <= len {
            v128_store(ptr.add(i) as *mut v128, v);
            i += 4;
        }
        while i < len {
            *ptr.add(i) = val;
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    dst.fill(val);
}

#[inline]
pub fn add_slice_inplace(dst: &mut [f32], src: &[f32]) {
    let len = dst.len().min(src.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut i = 0;
        while i + 4 <= len {
            let d = v128_load(dp.add(i) as *const v128);
            let s = v128_load(sp.add(i) as *const v128);
            v128_store(dp.add(i) as *mut v128, f32x4_add(d, s));
            i += 4;
        }
        while i < len {
            *dp.add(i) += *sp.add(i);
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for (d, &s) in dst[..len].iter_mut().zip(&src[..len]) {
        *d += s;
    }
}

#[inline]
pub fn add_scalar_inplace(dst: &mut [f32], val: f32) {
    if val == 0.0 || dst.is_empty() {
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let v = f32x4_splat(val);
        let len = dst.len();
        let ptr = dst.as_mut_ptr();
        let mut i = 0;
        while i + 4 <= len {
            let cur = v128_load(ptr.add(i) as *const v128);
            v128_store(ptr.add(i) as *mut v128, f32x4_add(cur, v));
            i += 4;
        }
        while i < len {
            *ptr.add(i) += val;
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for x in dst.iter_mut() {
            *x += val;
        }
    }
}

#[inline]
pub fn add_bias_rows(out: &mut [f32], m: usize, n: usize, bias: &[f32], beta: f32) {
    if beta == 1.0 {
        for row in out.chunks_exact_mut(n).take(m) {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            unsafe {
                let rp = row.as_mut_ptr();
                let bp = bias.as_ptr();
                let mut j = 0;
                while j + 4 <= n {
                    let cur = v128_load(rp.add(j) as *const v128);
                    let bv = v128_load(bp.add(j) as *const v128);
                    v128_store(rp.add(j) as *mut v128, f32x4_add(cur, bv));
                    j += 4;
                }
                while j < n {
                    *rp.add(j) += *bp.add(j);
                    j += 1;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            for (dst, &b) in row.iter_mut().zip(bias.iter()) {
                *dst += b;
            }
        }
    } else {
        for row in out.chunks_exact_mut(n).take(m) {
            for (dst, &b) in row.iter_mut().zip(bias.iter()) {
                *dst += beta * b;
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn hsum_v128(v: v128) -> f32 {
    let hi = i32x4_shuffle::<2, 3, 0, 1>(v, v);
    let s1 = f32x4_add(v, hi);
    let hi2 = i32x4_shuffle::<1, 0, 3, 2>(s1, s1);
    f32x4_extract_lane::<0>(f32x4_add(s1, hi2))
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0 = f32x4_splat(0.0);
        let mut acc1 = f32x4_splat(0.0);
        let mut i = 0;
        while i + 8 <= len {
            let av0 = v128_load(ap.add(i) as *const v128);
            let bv0 = v128_load(bp.add(i) as *const v128);
            let av1 = v128_load(ap.add(i + 4) as *const v128);
            let bv1 = v128_load(bp.add(i + 4) as *const v128);
            acc0 = f32x4_add(acc0, f32x4_mul(av0, bv0));
            acc1 = f32x4_add(acc1, f32x4_mul(av1, bv1));
            i += 8;
        }
        let mut sum = hsum_v128(f32x4_add(acc0, acc1));
        while i < len {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut i = 0;
        while i + 4 <= len {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
            i += 4;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        while i < len {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
}

/// Fast GEMV for `m == 1`: `out[n] = a[k] * op(B)[k, n]`.
pub fn gemv_f32(n: usize, k: usize, a: &[f32], b: &[f32], trans_b: bool, out: &mut [f32]) {
    if trans_b {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            let mut j = 0;
            while j + 4 <= n {
                let b0 = bp.add(j * k);
                let b1 = bp.add((j + 1) * k);
                let b2 = bp.add((j + 2) * k);
                let b3 = bp.add((j + 3) * k);
                let mut acc0 = f32x4_splat(0.0);
                let mut acc1 = f32x4_splat(0.0);
                let mut acc2 = f32x4_splat(0.0);
                let mut acc3 = f32x4_splat(0.0);
                let mut p = 0;
                while p + 4 <= k {
                    let av = v128_load(ap.add(p) as *const v128);
                    acc0 = f32x4_add(acc0, f32x4_mul(av, v128_load(b0.add(p) as *const v128)));
                    acc1 = f32x4_add(acc1, f32x4_mul(av, v128_load(b1.add(p) as *const v128)));
                    acc2 = f32x4_add(acc2, f32x4_mul(av, v128_load(b2.add(p) as *const v128)));
                    acc3 = f32x4_add(acc3, f32x4_mul(av, v128_load(b3.add(p) as *const v128)));
                    p += 4;
                }
                let mut s0 = hsum_v128(acc0);
                let mut s1 = hsum_v128(acc1);
                let mut s2 = hsum_v128(acc2);
                let mut s3 = hsum_v128(acc3);
                while p < k {
                    let av = *ap.add(p);
                    s0 += av * *b0.add(p);
                    s1 += av * *b1.add(p);
                    s2 += av * *b2.add(p);
                    s3 += av * *b3.add(p);
                    p += 1;
                }
                let op = out.as_mut_ptr();
                *op.add(j) = s0;
                *op.add(j + 1) = s1;
                *op.add(j + 2) = s2;
                *op.add(j + 3) = s3;
                j += 4;
            }
            while j < n {
                out[j] = dot_f32(&a[..k], &b[j * k..(j + 1) * k]);
                j += 1;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let mut j = 0;
            while j + 4 <= n {
                let b0 = &b[j * k..(j + 1) * k];
                let b1 = &b[(j + 1) * k..(j + 2) * k];
                let b2 = &b[(j + 2) * k..(j + 3) * k];
                let b3 = &b[(j + 3) * k..(j + 4) * k];
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                let mut s3 = 0.0f32;
                let mut p = 0;
                while p + 4 <= k {
                    let a0 = a[p];
                    let a1 = a[p + 1];
                    let a2 = a[p + 2];
                    let a3 = a[p + 3];
                    s0 += a0 * b0[p] + a1 * b0[p + 1] + a2 * b0[p + 2] + a3 * b0[p + 3];
                    s1 += a0 * b1[p] + a1 * b1[p + 1] + a2 * b1[p + 2] + a3 * b1[p + 3];
                    s2 += a0 * b2[p] + a1 * b2[p + 1] + a2 * b2[p + 2] + a3 * b2[p + 3];
                    s3 += a0 * b3[p] + a1 * b3[p + 1] + a2 * b3[p + 2] + a3 * b3[p + 3];
                    p += 4;
                }
                while p < k {
                    let av = a[p];
                    s0 += av * b0[p];
                    s1 += av * b1[p];
                    s2 += av * b2[p];
                    s3 += av * b3[p];
                    p += 1;
                }
                out[j] = s0;
                out[j + 1] = s1;
                out[j + 2] = s2;
                out[j + 3] = s3;
                j += 4;
            }
            while j < n {
                out[j] = dot_f32(&a[..k], &b[j * k..(j + 1) * k]);
                j += 1;
            }
        }
    } else {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            const KC_GEMV: usize = 256;
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            let op = out.as_mut_ptr();

            let mut pc = 0;
            while pc < k {
                let kc = (k - pc).min(KC_GEMV);
                let first = pc == 0;
                let mut j = 0;
                while j + 8 <= n {
                    let mut c0 = if first { f32x4_splat(0.0) } else { v128_load(op.add(j) as *const v128) };
                    let mut c1 = if first { f32x4_splat(0.0) } else { v128_load(op.add(j + 4) as *const v128) };
                    for p in 0..kc {
                        let av = f32x4_splat(*ap.add(pc + p));
                        let row = bp.add((pc + p) * n + j);
                        c0 = f32x4_add(c0, f32x4_mul(av, v128_load(row as *const v128)));
                        c1 = f32x4_add(c1, f32x4_mul(av, v128_load(row.add(4) as *const v128)));
                    }
                    v128_store(op.add(j) as *mut v128, c0);
                    v128_store(op.add(j + 4) as *mut v128, c1);
                    j += 8;
                }
                while j + 4 <= n {
                    let mut c0 = if first { f32x4_splat(0.0) } else { v128_load(op.add(j) as *const v128) };
                    for p in 0..kc {
                        let av = f32x4_splat(*ap.add(pc + p));
                        let row = bp.add((pc + p) * n + j);
                        c0 = f32x4_add(c0, f32x4_mul(av, v128_load(row as *const v128)));
                    }
                    v128_store(op.add(j) as *mut v128, c0);
                    j += 4;
                }
                while j < n {
                    let mut s = if first { 0.0 } else { *op.add(j) };
                    for p in 0..kc {
                        s += *ap.add(pc + p) * *bp.add((pc + p) * n + j);
                    }
                    *op.add(j) = s;
                    j += 1;
                }
                pc += kc;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            out[..n].fill(0.0);
            let mut p = 0;
            while p + 4 <= k {
                let a0 = a[p];
                let a1 = a[p + 1];
                let a2 = a[p + 2];
                let a3 = a[p + 3];
                let r0 = &b[p * n..(p + 1) * n];
                let r1 = &b[(p + 1) * n..(p + 2) * n];
                let r2 = &b[(p + 2) * n..(p + 3) * n];
                let r3 = &b[(p + 3) * n..(p + 4) * n];
                for j in 0..n {
                    out[j] += a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j];
                }
                p += 4;
            }
            while p < k {
                let av = a[p];
                let r = &b[p * n..(p + 1) * n];
                for j in 0..n {
                    out[j] += av * r[j];
                }
                p += 1;
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn pack_a_panel(
    m_start: usize,
    mc: usize,
    k_start: usize,
    kc: usize,
    k_stride: usize,
    mr: usize,
    a: &[f32],
    pack: &mut Vec<f32>,
) {
    let strips = mc.div_ceil(mr);
    pack.resize(strips * kc * mr, 0.0);
    let ap = a.as_ptr();
    let pp = pack.as_mut_ptr();
    let mut dst_base = 0;
    let mut ir = 0;
    while ir < mc {
        let rows = (mc - ir).min(mr);
        unsafe {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if mr == 4 && rows == 4 {
                let r0p = ap.add((m_start + ir) * k_stride + k_start);
                let r1p = r0p.add(k_stride);
                let r2p = r1p.add(k_stride);
                let r3p = r2p.add(k_stride);
                let mut p = 0;
                while p + 4 <= kc {
                    let r0 = v128_load(r0p.add(p) as *const v128);
                    let r1 = v128_load(r1p.add(p) as *const v128);
                    let r2 = v128_load(r2p.add(p) as *const v128);
                    let r3 = v128_load(r3p.add(p) as *const v128);
                    let t0 = i32x4_shuffle::<0, 4, 1, 5>(r0, r1);
                    let t1 = i32x4_shuffle::<2, 6, 3, 7>(r0, r1);
                    let t2 = i32x4_shuffle::<0, 4, 1, 5>(r2, r3);
                    let t3 = i32x4_shuffle::<2, 6, 3, 7>(r2, r3);
                    let dp = pp.add(dst_base + p * 4);
                    v128_store(dp as *mut v128, i32x4_shuffle::<0, 1, 4, 5>(t0, t2));
                    v128_store(dp.add(4) as *mut v128, i32x4_shuffle::<2, 3, 6, 7>(t0, t2));
                    v128_store(dp.add(8) as *mut v128, i32x4_shuffle::<0, 1, 4, 5>(t1, t3));
                    v128_store(dp.add(12) as *mut v128, i32x4_shuffle::<2, 3, 6, 7>(t1, t3));
                    p += 4;
                }
                while p < kc {
                    let dp = pp.add(dst_base + p * 4);
                    *dp = *r0p.add(p);
                    *dp.add(1) = *r1p.add(p);
                    *dp.add(2) = *r2p.add(p);
                    *dp.add(3) = *r3p.add(p);
                    p += 1;
                }
                dst_base += kc * mr;
                ir += mr;
                continue;
            }
            for p in 0..kc {
                let col = k_start + p;
                let dp = pp.add(dst_base + p * mr);
                for r in 0..rows {
                    *dp.add(r) = *ap.add((m_start + ir + r) * k_stride + col);
                }
                for r in rows..mr {
                    *dp.add(r) = 0.0;
                }
            }
        }
        dst_base += kc * mr;
        ir += mr;
    }
}

#[inline]
unsafe fn copy_f32(dst: *mut f32, src: *const f32, len: usize) {
    core::ptr::copy_nonoverlapping(src, dst, len);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn pack_b_panel(
    k_start: usize,
    kc: usize,
    n_start: usize,
    nc: usize,
    n_dim: usize,
    k_dim: usize,
    nr: usize,
    trans_b: bool,
    b: &[f32],
    pack: &mut Vec<f32>,
) {
    let strips = nc.div_ceil(nr);
    pack.resize(strips * kc * nr, 0.0);
    let bp = b.as_ptr();
    let pp = pack.as_mut_ptr();
    let mut dst_base = 0;
    let mut jr = 0;
    while jr < nc {
        let cols = (nc - jr).min(nr);
        unsafe {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if nr == 8 && cols == 8 {
                if !trans_b {
                    for p in 0..kc {
                        let sp = bp.add((k_start + p) * n_dim + (n_start + jr));
                        let dp = pp.add(dst_base + p * 8);
                        v128_store(dp as *mut v128, v128_load(sp as *const v128));
                        v128_store(dp.add(4) as *mut v128, v128_load(sp.add(4) as *const v128));
                    }
                } else {
                    let b_col_base = n_start + jr;
                    let mut p = 0;
                    while p + 4 <= kc {
                        let col = k_start + p;
                        let dp = pp.add(dst_base + p * 8);
                        for half in 0..2 {
                            let rb = b_col_base + half * 4;
                            let r0 = v128_load(bp.add(rb * k_dim + col) as *const v128);
                            let r1 = v128_load(bp.add((rb + 1) * k_dim + col) as *const v128);
                            let r2 = v128_load(bp.add((rb + 2) * k_dim + col) as *const v128);
                            let r3 = v128_load(bp.add((rb + 3) * k_dim + col) as *const v128);
                            let t0 = i32x4_shuffle::<0, 4, 1, 5>(r0, r1);
                            let t1 = i32x4_shuffle::<2, 6, 3, 7>(r0, r1);
                            let t2 = i32x4_shuffle::<0, 4, 1, 5>(r2, r3);
                            let t3 = i32x4_shuffle::<2, 6, 3, 7>(r2, r3);
                            let ho = half * 4;
                            v128_store(dp.add(ho) as *mut v128, i32x4_shuffle::<0, 1, 4, 5>(t0, t2));
                            v128_store(dp.add(8 + ho) as *mut v128, i32x4_shuffle::<2, 3, 6, 7>(t0, t2));
                            v128_store(dp.add(16 + ho) as *mut v128, i32x4_shuffle::<0, 1, 4, 5>(t1, t3));
                            v128_store(dp.add(24 + ho) as *mut v128, i32x4_shuffle::<2, 3, 6, 7>(t1, t3));
                        }
                        p += 4;
                    }
                    while p < kc {
                        let dp = pp.add(dst_base + p * 8);
                        let col = k_start + p;
                        for c in 0..8 {
                            *dp.add(c) = *bp.add((b_col_base + c) * k_dim + col);
                        }
                        p += 1;
                    }
                }
                dst_base += kc * nr;
                jr += nr;
                continue;
            }
            for p in 0..kc {
                let dp = pp.add(dst_base + p * nr);
                if !trans_b {
                    copy_f32(dp, bp.add((k_start + p) * n_dim + (n_start + jr)), cols);
                } else {
                    let col = k_start + p;
                    for c in 0..cols {
                        *dp.add(c) = *bp.add((n_start + jr + c) * k_dim + col);
                    }
                }
                if cols < nr {
                    for c in cols..nr {
                        *dp.add(c) = 0.0;
                    }
                }
            }
        }
        dst_base += kc * nr;
        jr += nr;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn microkernel_4x8_simd(
    kc: usize,
    mut ap: *const f32,
    mut bp: *const f32,
    out_ptr: *mut f32,
    ldc: usize,
    add_to_out: bool,
    rows: usize,
    cols: usize,
) {
    let mut c00 = f32x4_splat(0.0);
    let mut c01 = f32x4_splat(0.0);
    let mut c10 = f32x4_splat(0.0);
    let mut c11 = f32x4_splat(0.0);
    let mut c20 = f32x4_splat(0.0);
    let mut c21 = f32x4_splat(0.0);
    let mut c30 = f32x4_splat(0.0);
    let mut c31 = f32x4_splat(0.0);

    macro_rules! k_step {
        ($ao:expr, $bo:expr) => {{
            let b0 = v128_load(bp.add($bo) as *const v128);
            let b1 = v128_load(bp.add($bo + 4) as *const v128);
            let a0 = v128_load32_splat(ap.add($ao) as *const u32);
            c00 = f32x4_add(c00, f32x4_mul(a0, b0));
            c01 = f32x4_add(c01, f32x4_mul(a0, b1));
            let a1 = v128_load32_splat(ap.add($ao + 1) as *const u32);
            c10 = f32x4_add(c10, f32x4_mul(a1, b0));
            c11 = f32x4_add(c11, f32x4_mul(a1, b1));
            let a2 = v128_load32_splat(ap.add($ao + 2) as *const u32);
            c20 = f32x4_add(c20, f32x4_mul(a2, b0));
            c21 = f32x4_add(c21, f32x4_mul(a2, b1));
            let a3 = v128_load32_splat(ap.add($ao + 3) as *const u32);
            c30 = f32x4_add(c30, f32x4_mul(a3, b0));
            c31 = f32x4_add(c31, f32x4_mul(a3, b1));
        }};
    }

    let mut p = 0;
    while p + 4 <= kc {
        k_step!(0, 0);
        k_step!(4, 8);
        k_step!(8, 16);
        k_step!(12, 24);
        ap = ap.add(16);
        bp = bp.add(32);
        p += 4;
    }
    while p < kc {
        k_step!(0, 0);
        ap = ap.add(4);
        bp = bp.add(8);
        p += 1;
    }

    if rows == 4 && cols == 8 {
        if add_to_out {
            let r0 = out_ptr;
            v128_store(r0 as *mut v128, f32x4_add(v128_load(r0 as *const v128), c00));
            v128_store(r0.add(4) as *mut v128, f32x4_add(v128_load(r0.add(4) as *const v128), c01));
            let r1 = out_ptr.add(ldc);
            v128_store(r1 as *mut v128, f32x4_add(v128_load(r1 as *const v128), c10));
            v128_store(r1.add(4) as *mut v128, f32x4_add(v128_load(r1.add(4) as *const v128), c11));
            let r2 = out_ptr.add(2 * ldc);
            v128_store(r2 as *mut v128, f32x4_add(v128_load(r2 as *const v128), c20));
            v128_store(r2.add(4) as *mut v128, f32x4_add(v128_load(r2.add(4) as *const v128), c21));
            let r3 = out_ptr.add(3 * ldc);
            v128_store(r3 as *mut v128, f32x4_add(v128_load(r3 as *const v128), c30));
            v128_store(r3.add(4) as *mut v128, f32x4_add(v128_load(r3.add(4) as *const v128), c31));
        } else {
            let r0 = out_ptr;
            v128_store(r0 as *mut v128, c00);
            v128_store(r0.add(4) as *mut v128, c01);
            let r1 = out_ptr.add(ldc);
            v128_store(r1 as *mut v128, c10);
            v128_store(r1.add(4) as *mut v128, c11);
            let r2 = out_ptr.add(2 * ldc);
            v128_store(r2 as *mut v128, c20);
            v128_store(r2.add(4) as *mut v128, c21);
            let r3 = out_ptr.add(3 * ldc);
            v128_store(r3 as *mut v128, c30);
            v128_store(r3.add(4) as *mut v128, c31);
        }
    } else {
        let mut tmp = [0.0f32; 32];
        let tp = tmp.as_mut_ptr();
        v128_store(tp as *mut v128, c00);
        v128_store(tp.add(4) as *mut v128, c01);
        v128_store(tp.add(8) as *mut v128, c10);
        v128_store(tp.add(12) as *mut v128, c11);
        v128_store(tp.add(16) as *mut v128, c20);
        v128_store(tp.add(20) as *mut v128, c21);
        v128_store(tp.add(24) as *mut v128, c30);
        v128_store(tp.add(28) as *mut v128, c31);
        for r in 0..rows {
            let row_ptr = out_ptr.add(r * ldc);
            let src_base = r * 8;
            if add_to_out {
                for c in 0..cols {
                    *row_ptr.add(c) += tmp[src_base + c];
                }
            } else {
                for c in 0..cols {
                    *row_ptr.add(c) = tmp[src_base + c];
                }
            }
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn microkernel_4x4_scalar(
    kc: usize,
    ap: &[f32],
    bp: &[f32],
    out: &mut [f32],
    out_offset: usize,
    ldc: usize,
    add_to_out: bool,
    rows: usize,
    cols: usize,
) {
    let mut c = [[0.0f32; 4]; 4];
    for p in 0..kc {
        let a_off = p * 4;
        let b_off = p * 4;
        let b0 = bp[b_off];
        let b1 = bp[b_off + 1];
        let b2 = bp[b_off + 2];
        let b3 = bp[b_off + 3];
        for r in 0..4 {
            let ar = ap[a_off + r];
            c[r][0] += ar * b0;
            c[r][1] += ar * b1;
            c[r][2] += ar * b2;
            c[r][3] += ar * b3;
        }
    }
    if add_to_out {
        for (r, cr) in c.iter().enumerate().take(rows) {
            let base = out_offset + r * ldc;
            for (col, &cv) in cr.iter().enumerate().take(cols) {
                out[base + col] += cv;
            }
        }
    } else {
        for (r, cr) in c.iter().enumerate().take(rows) {
            let base = out_offset + r * ldc;
            out[base..base + cols].copy_from_slice(&cr[..cols]);
        }
    }
}

#[inline]
pub fn gemm_f32(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    trans_b: bool,
    out: &mut [f32],
) {
    gemm_f32_strided(m, n, k, a, b, trans_b, out, n);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32_strided(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    trans_b: bool,
    out: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    debug_assert!(ldc >= n);
    debug_assert!(out.len() >= (m - 1) * ldc + n);
    if k == 0 {
        if ldc == n {
            fill_f32(&mut out[..m * n], 0.0);
        } else {
            for r in 0..m {
                fill_f32(&mut out[r * ldc..r * ldc + n], 0.0);
            }
        }
        return;
    }
    debug_assert!(a.len() >= m * k);
    debug_assert!(b.len() >= k * n);

    if m == 1 {
        gemv_f32(n, k, a, b, trans_b, out);
        return;
    }
    if n == 1 {
        if ldc == 1 {
            gemv_f32(m, k, b, a, true, out);
        } else {
            for i in 0..m {
                out[i * ldc] = dot_f32(&a[i * k..(i + 1) * k], &b[..k]);
            }
        }
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        const MR: usize = 4;
        const NR: usize = 8;
        const MC: usize = 64;
        const NC: usize = 256;
        const KC: usize = 128;

        tls::with_scratch(|scratch| {
            let GemmScratch { pack_a, pack_b } = scratch;
            let mut pc = 0;
            while pc < k {
                let kc = (k - pc).min(KC);
                let add_to_out = pc > 0;
                let mut jc = 0;
                while jc < n {
                    let nc = (n - jc).min(NC);
                    pack_b_panel(pc, kc, jc, nc, n, k, NR, trans_b, b, pack_b);
                    let mut ic = 0;
                    while ic < m {
                        let mc = (m - ic).min(MC);
                        pack_a_panel(ic, mc, pc, kc, k, MR, a, pack_a);
                        let mut jr = 0;
                        while jr < nc {
                            let cols = (nc - jr).min(NR);
                            let bp_offset = (jr / NR) * kc * NR;
                            let mut ir = 0;
                            while ir < mc {
                                let rows = (mc - ir).min(MR);
                                let ap_offset = (ir / MR) * kc * MR;
                                unsafe {
                                    let ap = pack_a.as_ptr().add(ap_offset);
                                    let bp = pack_b.as_ptr().add(bp_offset);
                                    let out_ptr = out.as_mut_ptr().add((ic + ir) * ldc + (jc + jr));
                                    microkernel_4x8_simd(
                                        kc,
                                        ap,
                                        bp,
                                        out_ptr,
                                        ldc,
                                        add_to_out,
                                        rows,
                                        cols,
                                    );
                                }
                                ir += MR;
                            }
                            jr += NR;
                        }
                        ic += mc;
                    }
                    jc += nc;
                }
                pc += kc;
            }
        });
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        const MR: usize = 4;
        const NR: usize = 4;
        const MC: usize = 64;
        const NC: usize = 64;
        const KC: usize = 128;

        tls::with_scratch(|scratch| {
            let GemmScratch { pack_a, pack_b } = scratch;
            let mut pc = 0;
            while pc < k {
                let kc = (k - pc).min(KC);
                let add_to_out = pc > 0;
                let mut jc = 0;
                while jc < n {
                    let nc = (n - jc).min(NC);
                    pack_b_panel(pc, kc, jc, nc, n, k, NR, trans_b, b, pack_b);
                    let mut ic = 0;
                    while ic < m {
                        let mc = (m - ic).min(MC);
                        pack_a_panel(ic, mc, pc, kc, k, MR, a, pack_a);
                        let mut jr = 0;
                        while jr < nc {
                            let cols = (nc - jr).min(NR);
                            let bp_offset = (jr / NR) * kc * NR;
                            let bp_slice = &pack_b[bp_offset..bp_offset + kc * NR];
                            let mut ir = 0;
                            while ir < mc {
                                let rows = (mc - ir).min(MR);
                                let ap_offset = (ir / MR) * kc * MR;
                                let ap_slice = &pack_a[ap_offset..ap_offset + kc * MR];
                                let out_offset = (ic + ir) * ldc + (jc + jr);
                                microkernel_4x4_scalar(
                                    kc,
                                    ap_slice,
                                    bp_slice,
                                    out,
                                    out_offset,
                                    ldc,
                                    add_to_out,
                                    rows,
                                    cols,
                                );
                                ir += MR;
                            }
                            jr += NR;
                        }
                        ic += mc;
                    }
                    jc += nc;
                }
                pc += kc;
            }
        });
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn im2col_1d_tile(
    x: &[f32],
    c_in: usize,
    l_in: usize,
    k: usize,
    stride: usize,
    pad_left: usize,
    dilation: usize,
    l_out: usize,
    l_start: usize,
    tile_l: usize,
    col: &mut [f32],
) {
    let l_end_tile = l_start + tile_l;
    for c in 0..c_in {
        let x_c = &x[c * l_in..(c + 1) * l_in];
        for ki in 0..k {
            let offset = ki * dilation;
            let dst = &mut col[(c * k + ki) * tile_l..(c * k + ki + 1) * tile_l];
            let out_start_g = if offset < pad_left {
                (pad_left - offset).div_ceil(stride)
            } else {
                0
            };
            let max_num = (l_in + pad_left).saturating_sub(offset);
            let out_end_g = if max_num == 0 {
                0
            } else {
                l_out.min(max_num.div_ceil(stride))
            };
            let lo_s = out_start_g.max(l_start);
            let lo_e = out_end_g.min(l_end_tile);

            if lo_s >= lo_e {
                fill_f32(dst, 0.0);
                continue;
            }
            let ts = lo_s - l_start;
            let te = lo_e - l_start;
            if ts > 0 {
                fill_f32(&mut dst[..ts], 0.0);
            }
            let in_start = lo_s * stride + offset - pad_left;
            if stride == 1 {
                let count = te - ts;
                unsafe { copy_f32(dst.as_mut_ptr().add(ts), x_c.as_ptr().add(in_start), count); }
            } else {
                let mut l_pos = in_start;
                for d in &mut dst[ts..te] {
                    *d = x_c[l_pos];
                    l_pos += stride;
                }
            }
            if te < tile_l {
                fill_f32(&mut dst[te..], 0.0);
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn im2col_1d(
    x: &[f32],
    c_in: usize,
    l_in: usize,
    k: usize,
    stride: usize,
    pad_left: usize,
    dilation: usize,
    l_out: usize,
    col: &mut [f32],
) {
    im2col_1d_tile(x, c_in, l_in, k, stride, pad_left, dilation, l_out, 0, l_out, col);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn col2im_1d_tile(
    col: &[f32],
    c_out: usize,
    k: usize,
    l_in: usize,
    l_start: usize,
    tile_l: usize,
    stride: usize,
    pad_left: usize,
    dilation: usize,
    l_out: usize,
    out: &mut [f32],
) {
    let l_end_tile = l_start + tile_l;
    for c in 0..c_out {
        let out_c = &mut out[c * l_out..(c + 1) * l_out];
        for ki in 0..k {
            let offset = ki * dilation;
            let col_row = &col[(c * k + ki) * tile_l..(c * k + ki + 1) * tile_l];
            let l_s_g = if offset < pad_left {
                (pad_left - offset).div_ceil(stride)
            } else {
                0
            };
            let max_num = (l_out + pad_left).saturating_sub(offset);
            let l_e_g = if max_num == 0 {
                0
            } else {
                l_in.min(max_num.div_ceil(stride))
            };
            let lo_s = l_s_g.max(l_start);
            let lo_e = l_e_g.min(l_end_tile);
            if lo_s >= lo_e {
                continue;
            }
            let ts = lo_s - l_start;
            let te = lo_e - l_start;
            let mut pos = lo_s * stride + offset - pad_left;
            if stride == 1 {
                add_slice_inplace(&mut out_c[pos..pos + (te - ts)], &col_row[ts..te]);
            } else {
                for &v in &col_row[ts..te] {
                    out_c[pos] += v;
                    pos += stride;
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn col2im_1d(
    col: &[f32],
    c_out: usize,
    k: usize,
    l_in: usize,
    stride: usize,
    pad_left: usize,
    dilation: usize,
    l_out: usize,
    out: &mut [f32],
) {
    col2im_1d_tile(col, c_out, k, l_in, 0, l_in, stride, pad_left, dilation, l_out, out);
}

#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn ct_depthwise_edge(
    x_nc: &[f32],
    w_c: &[f32],
    out_nc: &mut [f32],
    start: usize,
    end: usize,
    stride: usize,
    pad_left: usize,
    dilation: usize,
    l_out: usize,
) {
    for li in start..end {
        let xv = x_nc[li];
        let base = li * stride;
        for (ki, &wv) in w_c.iter().enumerate() {
            let pos = (base + ki * dilation) as isize - pad_left as isize;
            if pos >= 0 && (pos as usize) < l_out {
                out_nc[pos as usize] += xv * wv;
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d_depthwise(
    x_data: &[f32],
    w_data: &[f32],
    bias: Option<&[f32]>,
    n: usize,
    c_in: usize,
    l_in: usize,
    k: usize,
    l_out: usize,
    stride: usize,
    pad_left: usize,
    dilation: usize,
    out: &mut [f32],
) {
    let max_k_off = (k - 1) * dilation;
    let safe_start = if pad_left == 0 { 0 } else { pad_left.div_ceil(stride) };
    let safe_max_base = (l_out + pad_left).saturating_sub(max_k_off);
    let safe_end = if safe_max_base == 0 { 0 } else { l_in.min(safe_max_base.div_ceil(stride)) };

    for ni in 0..n {
        for c in 0..c_in {
            let x_nc = &x_data[(ni * c_in + c) * l_in..(ni * c_in + c + 1) * l_in];
            let w_c = &w_data[c * k..(c + 1) * k];
            let out_nc = &mut out[(ni * c_in + c) * l_out..(ni * c_in + c + 1) * l_out];
            if let Some(b) = bias {
                out_nc.fill(b[c]);
            }

            let split_start = safe_start.min(l_in);
            let split_end = safe_end.max(split_start).min(l_in);

            if split_start > 0 {
                ct_depthwise_edge(x_nc, w_c, out_nc, 0, split_start, stride, pad_left, dilation, l_out);
            }
            #[allow(clippy::needless_range_loop)]
            for li in split_start..split_end {
                let xv = x_nc[li];
                let base = li * stride - pad_left;
                for (ki, &wv) in w_c.iter().enumerate() {
                    out_nc[base + ki * dilation] += xv * wv;
                }
            }
            if split_end < l_in {
                ct_depthwise_edge(x_nc, w_c, out_nc, split_end, l_in, stride, pad_left, dilation, l_out);
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[cold]
#[inline(never)]
unsafe fn sin_cos_fixup_v128(x: v128, mut res: v128, cos_offset: i32) -> v128 {
    let mut arr = [0.0f32; 4];
    let mut out_arr = [0.0f32; 4];
    v128_store(arr.as_mut_ptr() as *mut v128, x);
    v128_store(out_arr.as_mut_ptr() as *mut v128, res);
    for k in 0..4 {
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(arr[k].abs() <= 32768.0) {
            out_arr[k] = sin_cos_scalar(arr[k], cos_offset);
        }
    }
    res = v128_load(out_arr.as_ptr() as *const v128);
    res
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn sin_cos_v128(x: v128, cos_offset: i32) -> v128 {
    let kf = f32x4_nearest(f32x4_mul(x, f32x4_splat(core::f32::consts::FRAC_2_PI)));
    let mut r = f32x4_sub(x, f32x4_mul(kf, f32x4_splat(1.5703125)));
    r = f32x4_sub(r, f32x4_mul(kf, f32x4_splat(4.837_513e-4)));
    r = f32x4_sub(r, f32x4_mul(kf, f32x4_splat(7.549_79e-8)));
    let r2 = f32x4_mul(r, r);

    let mut sp = f32x4_splat(2.7557319e-6);
    sp = f32x4_add(f32x4_mul(sp, r2), f32x4_splat(-1.984127e-4));
    sp = f32x4_add(f32x4_mul(sp, r2), f32x4_splat(8.333334e-3));
    sp = f32x4_add(f32x4_mul(sp, r2), f32x4_splat(-1.6666667e-1));
    sp = f32x4_add(r, f32x4_mul(r, f32x4_mul(r2, sp)));

    let mut cp = f32x4_splat(2.4801587e-5);
    cp = f32x4_add(f32x4_mul(cp, r2), f32x4_splat(-1.3888889e-3));
    cp = f32x4_add(f32x4_mul(cp, r2), f32x4_splat(4.1666668e-2));
    cp = f32x4_add(f32x4_mul(cp, r2), f32x4_splat(-0.5));
    cp = f32x4_add(f32x4_splat(1.0), f32x4_mul(r2, cp));

    let q = i32x4_add(i32x4_trunc_sat_f32x4(kf), i32x4_splat(cos_offset));
    let swap = i32x4_ne(v128_and(q, i32x4_splat(1)), i32x4_splat(0));
    let val = v128_bitselect(cp, sp, swap);
    let sign = i32x4_shl(v128_and(q, i32x4_splat(2)), 30);
    let res = v128_xor(val, sign);

    let ok = f32x4_le(f32x4_abs(x), f32x4_splat(32768.0));
    if !i32x4_all_true(ok) {
        return sin_cos_fixup_v128(x, res, cos_offset);
    }
    res
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
unsafe fn sin_cos_slice_f32(cos_offset: i32, sp: *const f32, op_ptr: *mut f32, len: usize) {
    let mut i = 0;
    while i + 4 <= len {
        v128_store(op_ptr.add(i) as *mut v128, sin_cos_v128(v128_load(sp.add(i) as *const v128), cos_offset));
        i += 4;
    }
    while i < len {
        *op_ptr.add(i) = sin_cos_scalar(*sp.add(i), cos_offset);
        i += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn sqrt_f32(x: f32) -> f32 { f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x))) }
#[cfg(not(all(target_arch = "wasm32", not(test))))]
#[inline]
pub fn sqrt_f32(x: f32) -> f32 { x.sqrt() }
#[cfg(all(target_arch = "wasm32", not(test), not(target_feature = "simd128")))]
#[inline]
pub fn sqrt_f32(x: f32) -> f32 { sqrt_f64(x as f64) as f32 }

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn floor_f32(x: f32) -> f32 { f32x4_extract_lane::<0>(f32x4_floor(f32x4_splat(x))) }
#[cfg(not(all(target_arch = "wasm32", not(test))))]
#[inline]
pub fn floor_f32(x: f32) -> f32 { x.floor() }
#[cfg(all(target_arch = "wasm32", not(test), not(target_feature = "simd128")))]
#[inline]
pub fn floor_f32(x: f32) -> f32 { floor_f64(x as f64) as f32 }

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn round_f32(x: f32) -> f32 { f32x4_extract_lane::<0>(f32x4_nearest(f32x4_splat(x))) }
#[cfg(not(all(target_arch = "wasm32", not(test))))]
#[inline]
pub fn round_f32(x: f32) -> f32 { x.round_ties_even() }
#[cfg(all(target_arch = "wasm32", not(test), not(target_feature = "simd128")))]
#[inline]
pub fn round_f32(x: f32) -> f32 { round_f64(x as f64) as f32 }

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn sqrt_f64(x: f64) -> f64 { f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(x))) }
#[cfg(not(all(target_arch = "wasm32", not(test))))]
#[inline]
pub fn sqrt_f64(x: f64) -> f64 { x.sqrt() }
#[cfg(all(target_arch = "wasm32", not(test), not(target_feature = "simd128")))]
pub fn sqrt_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 { return f64::NAN; }
    if x == 0.0 || x == f64::INFINITY { return x; }
    let mut y = f64::from_bits((x.to_bits() >> 1) + (0x3ff0_0000_0000_0000 >> 1));
    for _ in 0..6 {
        y = 0.5 * (y + x / y);
    }
    y
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn floor_f64(x: f64) -> f64 { f64x2_extract_lane::<0>(f64x2_floor(f64x2_splat(x))) }
#[cfg(not(all(target_arch = "wasm32", not(test))))]
#[inline]
pub fn floor_f64(x: f64) -> f64 { x.floor() }
#[cfg(all(target_arch = "wasm32", not(test), not(target_feature = "simd128")))]
pub fn floor_f64(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= 4_503_599_627_370_496.0 { return x; }
    let t = (x as i64) as f64;
    if x < t { t - 1.0 } else { t }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn ceil_f64(x: f64) -> f64 { f64x2_extract_lane::<0>(f64x2_ceil(f64x2_splat(x))) }
#[cfg(not(all(target_arch = "wasm32", not(test))))]
#[inline]
pub fn ceil_f64(x: f64) -> f64 { x.ceil() }
#[cfg(all(target_arch = "wasm32", not(test), not(target_feature = "simd128")))]
pub fn ceil_f64(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= 4_503_599_627_370_496.0 { return x; }
    let t = (x as i64) as f64;
    if x > t { t + 1.0 } else { t }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn round_f64(x: f64) -> f64 { f64x2_extract_lane::<0>(f64x2_nearest(f64x2_splat(x))) }
#[cfg(not(all(target_arch = "wasm32", not(test))))]
#[inline]
pub fn round_f64(x: f64) -> f64 { x.round_ties_even() }
#[cfg(all(target_arch = "wasm32", not(test), not(target_feature = "simd128")))]
pub fn round_f64(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= 4_503_599_627_370_496.0 { return x; }
    let f = floor_f64(x);
    let d = x - f;
    if d > 0.5 || (d == 0.5 && ((f as i64) & 1) != 0) { f + 1.0 } else { f }
}

#[inline]
pub fn ln_scalar(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    let mut vx = x;
    let mut e = 0i32;
    if vx < 1.1754944e-38 {
        vx *= 8_388_608.0;
        e -= 23;
    }
    let bits = vx.to_bits();
    e += ((bits >> 23) as i32) - 127;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    if m >= core::f32::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let m64 = m as f64;
    let u = (m64 - 1.0) / (m64 + 1.0);
    let u2 = u * u;
    let ln_m = 2.0 * u * (1.0 + u2 * (1.0 / 3.0 + u2 * (1.0 / 5.0 + u2 * (1.0 / 7.0 + u2 * (1.0 / 9.0)))));
    (e as f64 * core::f64::consts::LN_2 + ln_m) as f32
}

#[inline(never)]
pub fn atan_scalar(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let ax = x.abs() as f64;
    if ax == f64::INFINITY {
        return core::f32::consts::FRAC_PI_2.copysign(x);
    }
    let (t, base, sign) = if ax > 2.414213562373095 {
        (1.0 / ax, core::f64::consts::FRAC_PI_2, -1.0)
    } else if ax > 0.41421356237309503 {
        ((ax - 1.0) / (ax + 1.0), core::f64::consts::FRAC_PI_4, 1.0)
    } else {
        (ax, 0.0, 1.0)
    };
    let t2 = t * t;
    let p = t * (1.0 + t2 * (-1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (-1.0 / 7.0 + t2 * (1.0 / 9.0 + t2 * (-1.0 / 11.0 + t2 * (1.0 / 13.0)))))));
    ((base + sign * p) as f32).copysign(x)
}

#[inline]
pub fn sin_and_cos_scalar(x: f32) -> (f32, f32) {
    if !x.is_finite() {
        return (f32::NAN, f32::NAN);
    }
    let k = round_f64(x as f64 * core::f64::consts::FRAC_2_PI);
    let r = (x as f64 - k * core::f64::consts::FRAC_PI_2) as f32;
    let r2 = r * r;
    let s_poly = r + r * r2 * (-1.6666667e-1 + r2 * (8.333334e-3 + r2 * (-1.984127e-4 + r2 * 2.7557319e-6)));
    let c_poly = 1.0 + r2 * (-0.5 + r2 * (4.1666668e-2 + r2 * (-1.3888889e-3 + r2 * 2.4801587e-5)));
    let q = k as i64 as i32;
    let (s0, c0) = match q & 3 {
        0 => (s_poly, c_poly),
        1 => (c_poly, -s_poly),
        2 => (-s_poly, -c_poly),
        _ => (-c_poly, s_poly),
    };
    (s0, c0)
}

#[inline(never)]
pub fn sin_cos_scalar(x: f32, cos_offset: i32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    let k = round_f64(x as f64 * core::f64::consts::FRAC_2_PI);
    let r = (x as f64 - k * core::f64::consts::FRAC_PI_2) as f32;
    let r2 = r * r;
    let q = (k as i64 as i32).wrapping_add(cos_offset);
    let val = if (q & 1) != 0 {
        1.0 + r2 * (-0.5 + r2 * (4.1666668e-2 + r2 * (-1.3888889e-3 + r2 * 2.4801587e-5)))
    } else {
        r + r * r2 * (-1.6666667e-1 + r2 * (8.333334e-3 + r2 * (-1.984127e-4 + r2 * 2.7557319e-6)))
    };
    if (q & 2) != 0 { -val } else { val }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
unsafe fn exp_f32x4(x: v128) -> v128 {
    let xc = f32x4_min(f32x4_max(x, f32x4_splat(-87.33654)), f32x4_splat(88.37625));
    let kf = f32x4_nearest(f32x4_mul(xc, f32x4_splat(core::f32::consts::LOG2_E)));
    let r = f32x4_sub(
        f32x4_sub(xc, f32x4_mul(kf, f32x4_splat(0.693_145_75))),
        f32x4_mul(kf, f32x4_splat(1.428_606_8e-6)),
    );
    let mut p = f32x4_splat(1.984127e-4);
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.3888889e-3));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(8.333334e-3));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(4.1666668e-2));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.6666667e-1));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(0.5));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0));

    let ki = i32x4_trunc_sat_f32x4(kf);
    let scale = i32x4_shl(i32x4_add(ki, i32x4_splat(127)), 23);
    let mut res = f32x4_mul(p, scale);
    res = v128_and(res, f32x4_ge(x, f32x4_splat(-87.33654)));
    res = v128_bitselect(f32x4_splat(f32::INFINITY), res, f32x4_gt(x, f32x4_splat(88.37625)));
    v128_bitselect(x, res, f32x4_ne(x, x))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
unsafe fn exp_slice_f32(sp: *const f32, op_ptr: *mut f32, len: usize) {
    let mut i = 0;
    while i + 4 <= len {
        v128_store(op_ptr.add(i) as *mut v128, exp_f32x4(v128_load(sp.add(i) as *const v128)));
        i += 4;
    }
    while i < len {
        *op_ptr.add(i) = exp_scalar(*sp.add(i));
        i += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
unsafe fn sigmoid_slice_f32(sp: *const f32, op_ptr: *mut f32, len: usize) {
    let one = f32x4_splat(1.0);
    let mut i = 0;
    while i + 4 <= len {
        let x = v128_load(sp.add(i) as *const v128);
        let y = f32x4_div(one, f32x4_add(one, exp_f32x4(f32x4_neg(x))));
        v128_store(op_ptr.add(i) as *mut v128, y);
        i += 4;
    }
    while i < len {
        *op_ptr.add(i) = sigmoid(*sp.add(i));
        i += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
unsafe fn tanh_slice_f32(sp: *const f32, op_ptr: *mut f32, len: usize) {
    let two = f32x4_splat(2.0);
    let one = f32x4_splat(1.0);
    let thr = f32x4_splat(0.25);
    let sign_mask = i32x4_splat(i32::MIN);
    let mut i = 0;
    while i + 4 <= len {
        let x = v128_load(sp.add(i) as *const v128);
        let ax = f32x4_abs(x);
        let e2x = exp_f32x4(f32x4_mul(ax, two));
        let large = f32x4_sub(one, f32x4_div(two, f32x4_add(e2x, one)));
        let x2 = f32x4_mul(ax, ax);
        let mut small = f32x4_splat(62.0 / 2835.0);
        small = f32x4_add(f32x4_mul(small, x2), f32x4_splat(-17.0 / 315.0));
        small = f32x4_add(f32x4_mul(small, x2), f32x4_splat(2.0 / 15.0));
        small = f32x4_add(f32x4_mul(small, x2), f32x4_splat(-1.0 / 3.0));
        small = f32x4_add(ax, f32x4_mul(ax, f32x4_mul(x2, small)));
        let mag = v128_bitselect(small, large, f32x4_lt(ax, thr));
        v128_store(op_ptr.add(i) as *mut v128, v128_xor(mag, v128_and(x, sign_mask)));
        i += 4;
    }
    while i < len {
        *op_ptr.add(i) = tanh_scalar(*sp.add(i));
        i += 1;
    }
}

#[inline]
pub fn exp_scalar(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x > 88.37625 {
        return f32::INFINITY;
    }
    if x < -87.33654 {
        return 0.0;
    }
    let kf = round_f32(x * core::f32::consts::LOG2_E);
    let r = (x - kf * 0.693_145_75_f32) - kf * 1.428_606_8e-6_f32;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.6666667e-1 + r * (4.1666668e-2 + r * (8.333334e-3 + r * (1.3888889e-3 + r * 1.984127e-4))))));
    let ki = kf as i32;
    let scale = f32::from_bits(((ki + 127) as u32) << 23);
    p * scale
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp_scalar(-x))
}

#[inline]
fn tanh_scalar(x: f32) -> f32 {
    let ax = x.abs();
    let mag = if ax < 0.25 {
        let x2 = ax * ax;
        ax * (1.0 + x2 * (-1.0 / 3.0 + x2 * (2.0 / 15.0 + x2 * (-17.0 / 315.0 + x2 * (62.0 / 2835.0)))))
    } else {
        1.0 - 2.0 / (exp_scalar(2.0 * ax) + 1.0)
    };
    mag.copysign(x)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn lstm_direction_f32(
    x_data: &[f32],
    w_dir: &[f32],
    r_dir: &[f32],
    b_dir: Option<&[f32]>,
    init_h: Option<&[f32]>,
    init_c: Option<&[f32]>,
    seq_len: usize,
    batch_size: usize,
    input_size: usize,
    h: usize,
    dir: usize,
    gates: &mut [f32],
    rec: &mut [f32],
    h_state: &mut [f32],
    c_state: &mut [f32],
    y_buf: &mut [f32],
    yh_out: &mut [f32],
    yc_out: &mut [f32],
) {
    let h4 = h * 4;
    let tb = seq_len * batch_size;
    gemm_f32(tb, h4, input_size, x_data, w_dir, true, gates);

    if let Some(b) = b_dir {
        let wb = &b[..h4];
        let rb = &b[h4..];
        for row in gates.chunks_exact_mut(h4) {
            for j in 0..h4 {
                row[j] += wb[j] + rb[j];
            }
        }
    }

    if let Some(ih) = init_h {
        unsafe { copy_f32(h_state.as_mut_ptr(), ih.as_ptr(), h_state.len()); }
    } else {
        fill_f32(h_state, 0.0);
    }
    if let Some(ic) = init_c {
        unsafe { copy_f32(c_state.as_mut_ptr(), ic.as_ptr(), c_state.len()); }
    } else {
        fill_f32(c_state, 0.0);
    }

    for step in 0..seq_len {
        let t = if dir == 0 { step } else { seq_len - 1 - step };
        gemm_f32(batch_size, h4, h, h_state, r_dir, true, rec);

        let x_gates_t = &gates[t * batch_size * h4..(t + 1) * batch_size * h4];
        for bi in 0..batch_size {
            unsafe {
                let xg = x_gates_t.as_ptr().add(bi * h4);
                let rg = rec.as_mut_ptr().add(bi * h4);
                let hb = h_state.as_mut_ptr().add(bi * h);
                let cb = c_state.as_mut_ptr().add(bi * h);

                bin_same_raw(0, xg, rg, rg, h4);
                unary_f32_raw(4, rg, rg, 3 * h);
                unary_f32_raw(3, rg.add(3 * h), rg.add(3 * h), h);

                let mut j = 0;
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                while j + 4 <= h {
                    let ig = v128_load(rg.add(j) as *const v128);
                    let fg = v128_load(rg.add(2 * h + j) as *const v128);
                    let gg = v128_load(rg.add(3 * h + j) as *const v128);
                    let c_new = f32x4_add(
                        f32x4_mul(fg, v128_load(cb.add(j) as *const v128)),
                        f32x4_mul(ig, gg),
                    );
                    v128_store(cb.add(j) as *mut v128, c_new);
                    j += 4;
                }
                while j < h {
                    *cb.add(j) = *rg.add(2 * h + j) * *cb.add(j) + *rg.add(j) * *rg.add(3 * h + j);
                    j += 1;
                }

                unary_f32_raw(3, cb, hb, h);
                bin_same_raw(2, hb, rg.add(h), hb, h);

                let y_off = ((t * 2 + dir) * batch_size + bi) * h;
                copy_f32(y_buf.as_mut_ptr().add(y_off), hb, h);
            }
        }
    }

    unsafe {
        copy_f32(yh_out.as_mut_ptr(), h_state.as_ptr(), h_state.len());
        copy_f32(yc_out.as_mut_ptr(), c_state.as_ptr(), c_state.len());
    }
}

/// # Safety
/// `ap`, `bp`, `op` must be valid for `len` floats. `op` may alias `ap` or `bp`.
#[inline(never)]
pub unsafe fn bin_same_raw(op: u8, ap: *const f32, bp: *const f32, op_ptr: *mut f32, len: usize) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut i = 0;
        macro_rules! bin_loop {
            ($f:ident) => {
                while i + 4 <= len {
                    v128_store(op_ptr.add(i) as *mut v128, $f(v128_load(ap.add(i) as *const v128), v128_load(bp.add(i) as *const v128)));
                    i += 4;
                }
            };
        }
        match op {
            0 => bin_loop!(f32x4_add),
            1 => bin_loop!(f32x4_sub),
            2 => bin_loop!(f32x4_mul),
            _ => bin_loop!(f32x4_div),
        }
        while i < len {
            let (x, y) = (*ap.add(i), *bp.add(i));
            *op_ptr.add(i) = match op { 0 => x + y, 1 => x - y, 2 => x * y, _ => x / y };
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for i in 0..len {
        let (x, y) = (*ap.add(i), *bp.add(i));
        *op_ptr.add(i) = match op { 0 => x + y, 1 => x - y, 2 => x * y, _ => x / y };
    }
}

/// # Safety
/// `vp` and `op_ptr` must be valid for `len` floats. `op_ptr` may alias `vp`.
#[inline(never)]
pub unsafe fn bin_scalar_raw(op: u8, vp: *const f32, s: f32, rhs_scalar: bool, op_ptr: *mut f32, len: usize) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let vs = f32x4_splat(s);
        let mut i = 0;
        macro_rules! bs4 {
            ($f:ident, rhs) => {
                while i + 4 <= len {
                    v128_store(op_ptr.add(i) as *mut v128, $f(v128_load(vp.add(i) as *const v128), vs));
                    i += 4;
                }
            };
            ($f:ident, lhs) => {
                while i + 4 <= len {
                    v128_store(op_ptr.add(i) as *mut v128, $f(vs, v128_load(vp.add(i) as *const v128)));
                    i += 4;
                }
            };
        }
        match op {
            0 => bs4!(f32x4_add, rhs),
            2 => bs4!(f32x4_mul, rhs),
            1 if rhs_scalar => bs4!(f32x4_sub, rhs),
            1 => bs4!(f32x4_sub, lhs),
            _ if rhs_scalar => bs4!(f32x4_div, rhs),
            _ => bs4!(f32x4_div, lhs),
        }
        while i < len {
            let x = *vp.add(i);
            *op_ptr.add(i) = match op {
                0 => x + s,
                2 => x * s,
                1 if rhs_scalar => x - s,
                1 => s - x,
                _ if rhs_scalar => x / s,
                _ => s / x,
            };
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for i in 0..len {
        let x = *vp.add(i);
        *op_ptr.add(i) = match op {
            0 => x + s,
            2 => x * s,
            1 if rhs_scalar => x - s,
            1 => s - x,
            _ if rhs_scalar => x / s,
            _ => s / x,
        };
    }
}

#[inline]
pub fn bin_same_f32(op: u8, a: &[f32], b: &[f32], out: &mut [f32]) {
    let len = out.len().min(a.len()).min(b.len());
    unsafe { bin_same_raw(op, a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), len); }
}

#[inline]
pub fn bin_scalar_f32(op: u8, vec: &[f32], s: f32, rhs_scalar: bool, out: &mut [f32]) {
    let len = out.len().min(vec.len());
    unsafe { bin_scalar_raw(op, vec.as_ptr(), s, rhs_scalar, out.as_mut_ptr(), len); }
}

/// # Safety
/// `sp` and `op_ptr` must be valid for `len` floats. `op_ptr` may alias `sp`.
#[inline(never)]
pub unsafe fn leaky_relu_raw(sp: *const f32, alpha: f32, op_ptr: *mut f32, len: usize) {
    let mut i = 0;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let va = f32x4_splat(alpha);
        let vz = f32x4_splat(0.0);
        while i + 4 <= len {
            let x = v128_load(sp.add(i) as *const v128);
            let neg = f32x4_mul(x, va);
            let mask = f32x4_ge(x, vz);
            v128_store(op_ptr.add(i) as *mut v128, v128_bitselect(x, neg, mask));
            i += 4;
        }
    }
    while i < len {
        let v = *sp.add(i);
        *op_ptr.add(i) = if v >= 0.0 { v } else { alpha * v };
        i += 1;
    }
}

#[inline]
pub fn leaky_relu_f32(src: &[f32], alpha: f32, out: &mut [f32]) {
    let len = out.len().min(src.len());
    unsafe { leaky_relu_raw(src.as_ptr(), alpha, out.as_mut_ptr(), len); }
}

/// Unary f32 op: 0=Sin, 1=Cos, 2=Exp, 3=Tanh, 4=Sigmoid, 5=Sqrt, 6=Recip, 7=Floor, 8=Round, 9=Atan.
/// # Safety
/// `sp` and `op_ptr` must be valid for `len` floats. `op_ptr` may alias `sp`.
#[inline(never)]
pub unsafe fn unary_f32_raw(op: u8, sp: *const f32, op_ptr: *mut f32, len: usize) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        match op {
            0 | 1 => { sin_cos_slice_f32(op as i32, sp, op_ptr, len); return; }
            2 => { exp_slice_f32(sp, op_ptr, len); return; }
            3 => { tanh_slice_f32(sp, op_ptr, len); return; }
            4 => { sigmoid_slice_f32(sp, op_ptr, len); return; }
            _ => {}
        }
    }
    let mut i = 0;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let one = f32x4_splat(1.0);
        match op {
            5 => while i + 4 <= len { v128_store(op_ptr.add(i) as *mut v128, f32x4_sqrt(v128_load(sp.add(i) as *const v128))); i += 4; },
            6 => while i + 4 <= len { v128_store(op_ptr.add(i) as *mut v128, f32x4_div(one, v128_load(sp.add(i) as *const v128))); i += 4; },
            7 => while i + 4 <= len { v128_store(op_ptr.add(i) as *mut v128, f32x4_floor(v128_load(sp.add(i) as *const v128))); i += 4; },
            8 => while i + 4 <= len { v128_store(op_ptr.add(i) as *mut v128, f32x4_nearest(v128_load(sp.add(i) as *const v128))); i += 4; },
            _ => {}
        }
    }
    while i < len {
        let x = *sp.add(i);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            *op_ptr.add(i) = match op {
                0 => sin_cos_scalar(x, 0),
                1 => sin_cos_scalar(x, 1),
                2 => exp_scalar(x),
                3 => tanh_scalar(x),
                4 => sigmoid(x),
                5 => sqrt_f32(x),
                6 => 1.0 / x,
                7 => floor_f32(x),
                8 => round_f32(x),
                _ => atan_scalar(x),
            };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            *op_ptr.add(i) = match op {
                5 => sqrt_f32(x),
                6 => 1.0 / x,
                7 => floor_f32(x),
                8 => round_f32(x),
                _ => atan_scalar(x),
            };
        }
        i += 1;
    }
}

#[inline(never)]
pub fn pow_f32_scalar(u: f32, e: f32) -> f32 {
    if e == 0.0 {
        return 1.0;
    }
    if e == 1.0 {
        return u;
    }
    if e == 2.0 {
        return u * u;
    }
    if e == 0.5 {
        return sqrt_f32(u);
    }
    if e.is_nan() || u.is_nan() {
        return f32::NAN;
    }
    if u == 0.0 {
        return if e > 0.0 { 0.0 } else { f32::INFINITY };
    }
    if u > 0.0 {
        return exp_scalar(e * ln_scalar(u));
    }
    if e.is_finite() && (e as i64 as f32) == e {
        let p = exp_scalar(e * ln_scalar(-u));
        return if ((e as i64) & 1) != 0 { -p } else { p };
    }
    f32::NAN
}

/// # Safety
/// `sp` and `op_ptr` must be valid for `len` floats. `op_ptr` may alias `sp`.
#[inline(never)]
pub unsafe fn pow_scalar_raw(sp: *const f32, e: f32, op_ptr: *mut f32, len: usize) {
    let mut i = 0;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let one = f32x4_splat(1.0);
        if e == 2.0 || e == 0.5 || e == -0.5 || e == 3.0 || e == -1.0 {
            while i + 4 <= len {
                let x = v128_load(sp.add(i) as *const v128);
                let res = if e == 2.0 {
                    f32x4_mul(x, x)
                } else if e == 0.5 {
                    f32x4_sqrt(x)
                } else if e == -0.5 {
                    f32x4_div(one, f32x4_sqrt(x))
                } else if e == 3.0 {
                    f32x4_mul(f32x4_mul(x, x), x)
                } else {
                    f32x4_div(one, x)
                };
                v128_store(op_ptr.add(i) as *mut v128, res);
                i += 4;
            }
        }
    }
    while i < len {
        *op_ptr.add(i) = pow_f32_scalar(*sp.add(i), e);
        i += 1;
    }
}

#[inline(never)]
pub fn sum_f32_to_f64(src: &[f32]) -> f64 {
    let len = src.len();
    let sp = src.as_ptr();
    let mut i = 0;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let mut acc0 = f64x2_splat(0.0);
        let mut acc1 = f64x2_splat(0.0);
        while i + 4 <= len {
            let v = v128_load(sp.add(i) as *const v128);
            acc0 = f64x2_add(acc0, f64x2_promote_low_f32x4(v));
            acc1 = f64x2_add(acc1, f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 0, 1>(v, v)));
            i += 4;
        }
        let s = f64x2_add(acc0, acc1);
        let mut sum = f64x2_extract_lane::<0>(s) + f64x2_extract_lane::<1>(s);
        while i < len {
            sum += *sp.add(i) as f64;
            i += 1;
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut sum = 0.0f64;
        while i < len {
            sum += unsafe { *sp.add(i) } as f64;
            i += 1;
        }
        sum
    }
}

#[inline(never)]
pub fn layer_norm_row_f32(x: &[f32], scale: &[f32], bias: Option<&[f32]>, out: &mut [f32], eps: f64) {
    let n = x.len();
    let inv_n = 1.0 / n as f64;
    let xp = x.as_ptr();
    let sp = scale.as_ptr();
    let op = out.as_mut_ptr();

    let mean = sum_f32_to_f64(x) * inv_n;
    let mean_f = mean as f32;
    let mut i = 0;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let mut var_sum = unsafe {
        let vm = f64x2_splat(mean);
        let mut acc0 = f64x2_splat(0.0);
        let mut acc1 = f64x2_splat(0.0);
        while i + 4 <= n {
            let v = v128_load(xp.add(i) as *const v128);
            let d0 = f64x2_sub(f64x2_promote_low_f32x4(v), vm);
            let d1 = f64x2_sub(f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 0, 1>(v, v)), vm);
            acc0 = f64x2_add(acc0, f64x2_mul(d0, d0));
            acc1 = f64x2_add(acc1, f64x2_mul(d1, d1));
            i += 4;
        }
        let s = f64x2_add(acc0, acc1);
        f64x2_extract_lane::<0>(s) + f64x2_extract_lane::<1>(s)
    };
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let mut var_sum = 0.0f64;

    while i < n {
        let d = unsafe { *xp.add(i) } as f64 - mean;
        var_sum += d * d;
        i += 1;
    }

    let inv_std = (1.0 / sqrt_f64(var_sum * inv_n + eps)) as f32;
    let mut j = 0;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        let vm = f32x4_splat(mean_f);
        let vi = f32x4_splat(inv_std);
        if let Some(b) = bias {
            let bp = b.as_ptr();
            while j + 4 <= n {
                let xv = v128_load(xp.add(j) as *const v128);
                let sv = v128_load(sp.add(j) as *const v128);
                let bv = v128_load(bp.add(j) as *const v128);
                let y = f32x4_add(f32x4_mul(f32x4_mul(f32x4_sub(xv, vm), vi), sv), bv);
                v128_store(op.add(j) as *mut v128, y);
                j += 4;
            }
        } else {
            while j + 4 <= n {
                let xv = v128_load(xp.add(j) as *const v128);
                let sv = v128_load(sp.add(j) as *const v128);
                let y = f32x4_mul(f32x4_mul(f32x4_sub(xv, vm), vi), sv);
                v128_store(op.add(j) as *mut v128, y);
                j += 4;
            }
        }
    }
    while j < n {
        unsafe {
            let mut y = (*xp.add(j) - mean_f) * inv_std * *sp.add(j);
            if let Some(b) = bias {
                y += *b.get_unchecked(j);
            }
            *op.add(j) = y;
        }
        j += 1;
    }
}

#[inline(never)]
pub fn softmax_row_f32(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut m = f32::NEG_INFINITY;
    for &v in src {
        if v > m { m = v; }
    }
    let mut i = 0;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let mut sum = unsafe {
        let vm = f32x4_splat(m);
        let mut acc = f32x4_splat(0.0);
        while i + 4 <= n {
            let e = exp_f32x4(f32x4_sub(v128_load(sp.add(i) as *const v128), vm));
            v128_store(dp.add(i) as *mut v128, e);
            acc = f32x4_add(acc, e);
            i += 4;
        }
        hsum_v128(acc)
    };
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let mut sum = 0.0f32;
    while i < n {
        let e = exp_scalar(unsafe { *sp.add(i) } - m);
        unsafe { *dp.add(i) = e; }
        sum += e;
        i += 1;
    }
    let inv = 1.0 / sum;
    unsafe { bin_scalar_raw(2, dp, inv, true, dp, n); }
}

/// Converts IEEE 754 binary16 bits to binary32, preserving subnormals, +/-0, +/-inf, and NaN.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        sign | (((exp as u32) + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Converts binary32 to IEEE 754 binary16 with round-to-nearest-even.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let round = 1u32 << (shift - 1);
        let half_m = (m + round - 1 + ((m >> shift) & 1)) >> shift;
        return sign | half_m as u16;
    }
    let round = 0x0000_0fff + ((mant >> 13) & 1);
    let rounded = (mant + round) >> 13;
    if rounded >= 0x0400 {
        let next_exp = half_exp + 1;
        if next_exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((next_exp as u16) << 10)
        }
    } else {
        sign | ((half_exp as u16) << 10) | (rounded as u16)
    }
}

#[inline]
fn unpack_i4(byte: u8, idx_mod_2: usize) -> i8 {
    let nibble = (byte >> ((idx_mod_2 & 1) * 4)) & 0x0F;
    ((nibble as i8) << 4) >> 4
}

#[inline]
fn decode_i4_pair(byte: u8) -> (f32, f32) {
    let lo = (((byte & 0x0F) as i8) << 4) >> 4;
    let hi = (byte as i8) >> 4;
    (lo as f32, hi as f32)
}

#[inline]
fn dequant_i4_with_lut(bytes: &[u8], base: usize, out: &mut [f32], lut: &[f32; 16]) {
    let len = out.len();
    if len == 0 {
        return;
    }
    unsafe {
        let bp = bytes.as_ptr();
        let op = out.as_mut_ptr();
        let mut pos = 0;
        if (base & 1) == 1 {
            let nib = (*bp.add(base >> 1) >> 4) as usize;
            *op = *lut.get_unchecked(nib);
            pos = 1;
        }
        let byte_start = (base + pos) >> 1;
        let pairs = (len - pos) >> 1;
        let mut i = 0;
        while i + 4 <= pairs {
            let b0 = *bp.add(byte_start + i);
            let b1 = *bp.add(byte_start + i + 1);
            let b2 = *bp.add(byte_start + i + 2);
            let b3 = *bp.add(byte_start + i + 3);
            let dp = op.add(pos + i * 2);
            *dp = *lut.get_unchecked((b0 & 0x0F) as usize);
            *dp.add(1) = *lut.get_unchecked((b0 >> 4) as usize);
            *dp.add(2) = *lut.get_unchecked((b1 & 0x0F) as usize);
            *dp.add(3) = *lut.get_unchecked((b1 >> 4) as usize);
            *dp.add(4) = *lut.get_unchecked((b2 & 0x0F) as usize);
            *dp.add(5) = *lut.get_unchecked((b2 >> 4) as usize);
            *dp.add(6) = *lut.get_unchecked((b3 & 0x0F) as usize);
            *dp.add(7) = *lut.get_unchecked((b3 >> 4) as usize);
            i += 4;
        }
        while i < pairs {
            let b = *bp.add(byte_start + i);
            *op.add(pos + i * 2) = *lut.get_unchecked((b & 0x0F) as usize);
            *op.add(pos + i * 2 + 1) = *lut.get_unchecked((b >> 4) as usize);
            i += 1;
        }
        let rem = pos + pairs * 2;
        if rem < len {
            let idx = base + rem;
            let nib = ((*bp.add(idx >> 1)) >> ((idx & 1) * 4)) & 0x0F;
            *op.add(rem) = *lut.get_unchecked(nib as usize);
        }
    }
}

#[inline]
fn fill_lut_f16(s_f16: u16, zv: i8, lut: &mut [f32; 16]) {
    let s = f16_to_f32(s_f16);
    let z = zv as f32;
    for nib in 0..16u8 {
        let q = (((nib as i8) << 4) >> 4) as f32;
        lut[nib as usize] = f16_to_f32(f32_to_f16((q - z) * s));
    }
}

#[inline(never)]
pub fn dequant_i4_lut_f16(bytes: &[u8], base: usize, out: &mut [f32], s_f16: u16, zv: i8) {
    let mut lut = [0.0f32; 16];
    fill_lut_f16(s_f16, zv, &mut lut);
    dequant_i4_with_lut(bytes, base, out, &lut);
}

#[inline(never)]
pub fn dequant_i4_scalar(bytes: &[u8], base: usize, out: &mut [f32], s: f32, zv: f32) {
    let mut lut = [0.0f32; 16];
    for nib in 0..16u8 {
        let q = (((nib as i8) << 4) >> 4) as f32;
        lut[nib as usize] = (q - zv) * s;
    }
    dequant_i4_with_lut(bytes, base, out, &lut);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn dequant_i4_blocked_cols_f16(
    bytes: &[u8],
    data_base: usize,
    dst: &mut [f32],
    s_f16: &[u16],
    zp: Option<&[i8]>,
    len_d: usize,
    inner: usize,
) {
    if len_d == 0 || inner == 0 {
        return;
    }
    unsafe {
        let bp = bytes.as_ptr();
        let op = dst.as_mut_ptr();
        let sp = s_f16.as_ptr();
        let mut j = 0;
        let mut luts = [[0.0f32; 16]; 8];
        while j < inner {
            let cols = (inner - j).min(8);
            #[allow(clippy::needless_range_loop)]
            for c in 0..cols {
                fill_lut_f16(*sp.add(j + c), zp.map_or(0, |v| *v.as_ptr().add(j + c)), &mut luts[c]);
            }
            for d in 0..len_d {
                let row_off = d * inner + j;
                let idx_base = data_base + row_off;
                for c in 0..cols {
                    let idx = idx_base + c;
                    let nib = ((*bp.add(idx >> 1)) >> ((idx & 1) * 4)) & 0x0F;
                    *op.add(row_off + c) = *luts.get_unchecked(c).get_unchecked(nib as usize);
                }
            }
            j += cols;
        }
    }
}

#[inline(never)]
pub fn dequant_i4_vec(
    bytes: &[u8],
    base: usize,
    out: &mut [f32],
    scales: &[f32],
    zp: Option<&[i8]>,
) {
    let len = out.len();
    if len == 0 {
        return;
    }
    unsafe {
        let bp = bytes.as_ptr();
        let op = out.as_mut_ptr();
        let sp = scales.as_ptr();
        let mut pos = 0;
        if (base & 1) == 1 {
            let q = unpack_i4(*bp.add(base >> 1), 1) as f32;
            let z = zp.map_or(0.0, |v| *v.as_ptr() as f32);
            *op = (q - z) * *sp;
            pos = 1;
        }
        let byte_start = (base + pos) >> 1;
        let pairs = (len - pos) >> 1;
        for i in 0..pairs {
            let (lo, hi) = decode_i4_pair(*bp.add(byte_start + i));
            let j = pos + i * 2;
            let (z0, z1) = match zp {
                Some(zv) => (*zv.as_ptr().add(j) as f32, *zv.as_ptr().add(j + 1) as f32),
                None => (0.0, 0.0),
            };
            *op.add(j) = (lo - z0) * *sp.add(j);
            *op.add(j + 1) = (hi - z1) * *sp.add(j + 1);
        }
        let rem = pos + pairs * 2;
        if rem < len {
            let idx = base + rem;
            let q = unpack_i4(*bp.add(idx >> 1), idx & 1) as f32;
            let z = zp.map_or(0.0, |v| *v.as_ptr().add(rem) as f32);
            *op.add(rem) = (q - z) * *sp.add(rem);
        }
    }
}

#[inline(never)]
pub fn dequant_i8_scalar(src: &[i8], out: &mut [f32], s: f32, zv: f32) {
    for (d, &q) in out.iter_mut().zip(src) {
        *d = (q as f32 - zv) * s;
    }
}

#[inline(never)]
pub fn dequant_i8_vec(src: &[i8], out: &mut [f32], scales: &[f32], zp: Option<&[i8]>) {
    for i in 0..out.len() {
        unsafe {
            let z = zp.map_or(0.0, |v| *v.get_unchecked(i) as f32);
            *out.get_unchecked_mut(i) = (*src.get_unchecked(i) as f32 - z) * *scales.get_unchecked(i);
        }
    }
}
