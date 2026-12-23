use core::alloc::{GlobalAlloc, Layout};
use core::arch::wasm32::{memory_grow, memory_size};
use core::cell::UnsafeCell;

const IN_USE: usize = 1;
const MIN_BLK: usize = 32;
const PAGE_SIZE: usize = 65_536;
const NUM_BINS: usize = 8;

#[inline]
const fn checked_align_up(v: usize, a: usize) -> Option<usize> {
    let add = match v.checked_add(a - 1) {
        Some(x) => x,
        None => return None,
    };
    Some(add & !(a - 1))
}

#[inline]
const fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

#[inline]
fn bin_of(sz: usize) -> usize {
    if sz <= 64 { 0 }
    else if sz <= 256 { 1 }
    else if sz <= 1024 { 2 }
    else if sz <= 4096 { 3 }
    else if sz <= 16_384 { 4 }
    else if sz <= 65_536 { 5 }
    else if sz <= 262_144 { 6 }
    else { 7 }
}

#[inline]
unsafe fn header_at(blk: usize) -> *mut usize {
    blk as *mut usize
}

#[inline]
unsafe fn footer_at(blk: usize, sz: usize) -> *mut usize {
    (blk + sz - 4) as *mut usize
}

#[inline]
unsafe fn next_ptr(blk: usize) -> *mut usize {
    (blk + 4) as *mut usize
}

#[inline]
unsafe fn prev_ptr(blk: usize) -> *mut usize {
    (blk + 8) as *mut usize
}

#[inline]
unsafe fn write_tags(blk: usize, sz: usize, flag: usize) {
    let tag = sz | flag;
    *header_at(blk) = tag;
    *footer_at(blk, sz) = tag;
}

struct Inner {
    heap_start: usize,
    heap_end: usize,
    bins: [usize; NUM_BINS],
}

impl Inner {
    const fn new() -> Self {
        Self {
            heap_start: 0,
            heap_end: 0,
            bins: [0; NUM_BINS],
        }
    }

    #[inline(never)]
    unsafe fn grow_pages(&mut self, min_bytes: usize) -> Option<(usize, usize)> {
        if self.heap_start == 0 {
            let cur = memory_size(0) * PAGE_SIZE;
            self.heap_start = cur;
            self.heap_end = cur;
        }
        let pages = min_bytes.div_ceil(PAGE_SIZE).max(1);
        let bytes = pages.checked_mul(PAGE_SIZE)?;
        let prev = memory_grow(0, pages);
        if prev == usize::MAX {
            return None;
        }
        let start = prev.checked_mul(PAGE_SIZE)?;
        self.heap_end = start.checked_add(bytes)?;
        Some((start, bytes))
    }

    #[inline]
    unsafe fn unlink(&mut self, blk: usize, sz: usize) {
        let b = bin_of(sz);
        let prev = *prev_ptr(blk);
        let next = *next_ptr(blk);
        if prev != 0 {
            *next_ptr(prev) = next;
        } else {
            self.bins[b] = next;
        }
        if next != 0 {
            *prev_ptr(next) = prev;
        }
    }

    #[inline]
    unsafe fn insert_free(&mut self, blk: usize, sz: usize) {
        let b = bin_of(sz);
        let head = self.bins[b];
        *prev_ptr(blk) = 0;
        *next_ptr(blk) = head;
        if head != 0 {
            *prev_ptr(head) = blk;
        }
        self.bins[b] = blk;
    }

    #[inline]
    unsafe fn free_block_coalesced(&mut self, mut blk: usize, mut sz: usize) {
        if blk > self.heap_start {
            let prev_tag = *((blk - 4) as *const usize);
            if (prev_tag & IN_USE) == 0 {
                let prev_blk = blk - prev_tag;
                self.unlink(prev_blk, prev_tag);
                blk = prev_blk;
                sz += prev_tag;
            }
        }
        let next_blk = blk + sz;
        if next_blk < self.heap_end {
            let next_tag = *header_at(next_blk);
            if (next_tag & IN_USE) == 0 {
                self.unlink(next_blk, next_tag);
                sz += next_tag;
            }
        }
        write_tags(blk, sz, 0);
        self.insert_free(blk, sz);
    }

    unsafe fn finish_alloc(&mut self, blk: usize, total_sz: usize, size: usize, align: usize) -> *mut u8 {
        let uptr = align_up(blk + 8, align);
        let used = align_up(uptr + size + 4 - blk, 16).max(MIN_BLK);
        if total_sz - used >= MIN_BLK {
            write_tags(blk, used, IN_USE);
            let rem_blk = blk + used;
            let rem_sz = total_sz - used;
            write_tags(rem_blk, rem_sz, 0);
            self.insert_free(rem_blk, rem_sz);
        } else {
            write_tags(blk, total_sz, IN_USE);
        }
        *((uptr - 4) as *mut usize) = blk;
        uptr as *mut u8
    }

    #[inline(never)]
    unsafe fn fit_end(blk: usize, align: usize, size_plus_4: usize) -> Option<usize> {
        blk.checked_add(8)
            .and_then(|v| checked_align_up(v, align))
            .and_then(|u| u.checked_add(size_plus_4))
    }

    #[inline(never)]
    unsafe fn alloc_impl(&mut self, layout: Layout) -> *mut u8 {
        let size = layout.size().max(1);
        let align = layout.align().max(8);
        let Some(size_plus_4) = size.checked_add(4) else {
            return core::ptr::null_mut();
        };
        let Some(min_need_raw) = size.checked_add(12).and_then(|v| checked_align_up(v, 16)) else {
            return core::ptr::null_mut();
        };
        let min_need = min_need_raw.max(MIN_BLK);

        for b in bin_of(min_need)..NUM_BINS {
            let mut cur = self.bins[b];
            if b < 5 {
                while cur != 0 {
                    let bsz = *header_at(cur) & !IN_USE;
                    if let Some(end) = Self::fit_end(cur, align, size_plus_4) {
                        if end <= cur + bsz {
                            self.unlink(cur, bsz);
                            return self.finish_alloc(cur, bsz, size, align);
                        }
                    }
                    cur = *next_ptr(cur);
                }
            } else {
                let mut best = 0usize;
                let mut best_sz = usize::MAX;
                let mut steps = 0usize;
                while cur != 0 && steps < 32 {
                    let bsz = *header_at(cur) & !IN_USE;
                    if bsz < best_sz {
                        if let Some(end) = Self::fit_end(cur, align, size_plus_4) {
                            if end <= cur + bsz {
                                best = cur;
                                best_sz = bsz;
                                if bsz <= min_need + 64 {
                                    break;
                                }
                            }
                        }
                    }
                    cur = *next_ptr(cur);
                    steps += 1;
                }
                if best != 0 {
                    self.unlink(best, best_sz);
                    return self.finish_alloc(best, best_sz, size, align);
                }
            }
        }

        let tail = if self.heap_end > self.heap_start {
            let prev_tag = *((self.heap_end - 4) as *const usize);
            if (prev_tag & IN_USE) == 0 {
                let tail_blk = self.heap_end - prev_tag;
                Some((tail_blk, prev_tag))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((tail_blk, tail_sz)) = tail {
            let Some(end) = Self::fit_end(tail_blk, align, size_plus_4) else {
                return core::ptr::null_mut();
            };
            let Some(need_total_raw) = checked_align_up(end - tail_blk, 16) else {
                return core::ptr::null_mut();
            };
            let need_total = need_total_raw.max(MIN_BLK);
            self.unlink(tail_blk, tail_sz);
            if tail_sz >= need_total {
                return self.finish_alloc(tail_blk, tail_sz, size, align);
            }
            let extra = need_total - tail_sz;
            if let Some((_, added)) = self.grow_pages(extra) {
                return self.finish_alloc(tail_blk, tail_sz + added, size, align);
            }
            self.insert_free(tail_blk, tail_sz);
            return core::ptr::null_mut();
        }

        let probe_align = if align > 16 { align } else { 0 };
        let Some(grow_req) = size_plus_4
            .checked_add(8)
            .and_then(|v| v.checked_add(probe_align))
            .and_then(|v| checked_align_up(v, 16))
        else {
            return core::ptr::null_mut();
        };
        let Some((blk, bsz)) = self.grow_pages(grow_req.max(MIN_BLK)) else {
            return core::ptr::null_mut();
        };
        self.finish_alloc(blk, bsz, size, align)
    }

    #[inline(never)]
    unsafe fn trim_in_place(&mut self, blk: usize, tot: usize, need: usize) {
        if tot - need >= MIN_BLK {
            write_tags(blk, need, IN_USE);
            self.free_block_coalesced(blk + need, tot - need);
        } else {
            write_tags(blk, tot, IN_USE);
        }
    }

    #[inline(never)]
    unsafe fn realloc_impl(&mut self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ptr.is_null() {
            let Ok(new_layout) = Layout::from_size_align(new_size, layout.align()) else {
                return core::ptr::null_mut();
            };
            return self.alloc_impl(new_layout);
        }
        let uptr = ptr as usize;
        let blk = *((uptr - 4) as *const usize);
        let sz = *header_at(blk) & !IN_USE;
        let req_size = new_size.max(1);
        let Some(need_raw) = (uptr - blk)
            .checked_add(req_size)
            .and_then(|v| v.checked_add(4))
            .and_then(|v| checked_align_up(v, 16))
        else {
            return core::ptr::null_mut();
        };
        let need = need_raw.max(MIN_BLK);

        if need <= sz {
            self.trim_in_place(blk, sz, need);
            return ptr;
        }

        let next_blk = blk + sz;
        if next_blk < self.heap_end {
            let next_tag = *header_at(next_blk);
            if (next_tag & IN_USE) == 0 {
                if sz + next_tag >= need {
                    self.unlink(next_blk, next_tag);
                    self.trim_in_place(blk, sz + next_tag, need);
                    return ptr;
                } else if next_blk + next_tag == self.heap_end {
                    self.unlink(next_blk, next_tag);
                    if let Some((_, added)) = self.grow_pages(need - sz - next_tag) {
                        self.trim_in_place(blk, sz + next_tag + added, need);
                        return ptr;
                    }
                    self.insert_free(next_blk, next_tag);
                }
            }
        } else if next_blk == self.heap_end {
            if let Some((_, added)) = self.grow_pages(need - sz) {
                self.trim_in_place(blk, sz + added, need);
                return ptr;
            }
        }

        let Ok(new_layout) = Layout::from_size_align(new_size, layout.align()) else {
            return core::ptr::null_mut();
        };
        let new_ptr = self.alloc_impl(new_layout);
        if !new_ptr.is_null() {
            core::ptr::copy_nonoverlapping(ptr, new_ptr, layout.size().min(new_size));
            self.free_block_coalesced(blk, sz);
        }
        new_ptr
    }
}

pub struct WasmAlloc(UnsafeCell<Inner>);
unsafe impl Sync for WasmAlloc {}

impl WasmAlloc {
    pub const fn new() -> Self {
        Self(UnsafeCell::new(Inner::new()))
    }
}

unsafe impl GlobalAlloc for WasmAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        (*self.0.get()).alloc_impl(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
        if !ptr.is_null() {
            let blk = *((ptr as usize - 4) as *const usize);
            let sz = *header_at(blk) & !IN_USE;
            (*self.0.get()).free_block_coalesced(blk, sz);
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        (*self.0.get()).realloc_impl(ptr, layout, new_size)
    }
}
