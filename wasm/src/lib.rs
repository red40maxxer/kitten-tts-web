#![cfg_attr(all(target_arch = "wasm32", not(test)), no_std)]

extern crate alloc;

use alloc::alloc::{alloc as rust_alloc, dealloc as rust_dealloc, Layout};
use alloc::vec::Vec;

#[cfg(all(target_arch = "wasm32", not(test)))]
mod alloc_wasm;

#[cfg(all(target_arch = "wasm32", not(test)))]
#[global_allocator]
static ALLOC: alloc_wasm::WasmAlloc = alloc_wasm::WasmAlloc::new();

#[cfg(all(target_arch = "wasm32", not(test)))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

pub mod graph;
pub mod kernels;
pub mod ops;
pub mod proto;
pub mod quant;
pub mod tensor;

pub use graph::Model;

struct ModelSession {
    model: Model,
    output_names_utf8: Vec<u8>,
    waveform: Vec<f32>,
    durations: Vec<i64>,
}

struct GlobalState {
    last_error: Vec<u8>,
    sessions: Vec<Option<ModelSession>>,
}

impl GlobalState {
    const fn new() -> Self {
        Self {
            last_error: Vec::new(),
            sessions: Vec::new(),
        }
    }
}

#[cfg(all(target_arch = "wasm32", not(test)))]
mod state {
    use super::GlobalState;
    use core::cell::{RefCell, UnsafeCell};

    struct SyncState(UnsafeCell<RefCell<GlobalState>>);
    unsafe impl Sync for SyncState {}

    static STATE: SyncState = SyncState(UnsafeCell::new(RefCell::new(GlobalState::new())));

    pub fn with_state<R>(f: impl FnOnce(&mut GlobalState) -> R) -> R {
        let cell = unsafe { &*STATE.0.get() };
        f(&mut cell.borrow_mut())
    }
}

#[cfg(not(all(target_arch = "wasm32", not(test))))]
mod state {
    use super::GlobalState;
    use core::cell::RefCell;

    std::thread_local! {
        static STATE: RefCell<GlobalState> = const { RefCell::new(GlobalState::new()) };
    }

    pub fn with_state<R>(f: impl FnOnce(&mut GlobalState) -> R) -> R {
        STATE.with(|cell| f(&mut cell.borrow_mut()))
    }
}

fn set_last_error(msg: &str) {
    state::with_state(|st| {
        st.last_error.clear();
        st.last_error.extend_from_slice(msg.as_bytes());
    });
}

fn clear_last_error() {
    state::with_state(|st| st.last_error.clear());
}

unsafe fn slice_from_raw<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], &'static str> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err("null pointer");
    }
    if !(ptr as usize).is_multiple_of(core::mem::align_of::<T>()) {
        return Err("misaligned pointer");
    }
    Ok(core::slice::from_raw_parts(ptr, len))
}

#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return core::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(len, 8) else {
        return core::ptr::null_mut();
    };
    unsafe { rust_alloc(layout) }
}

/// # Safety
/// `ptr` must have been returned by `alloc(len)` and not yet freed (or be null / `len == 0`).
#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 8) {
        rust_dealloc(ptr, layout);
    }
}

/// # Safety
/// `ptr` must be valid for reads of `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn load_model(ptr: *const u8, len: usize) -> u32 {
    clear_last_error();
    let bytes = match slice_from_raw(ptr, len) {
        Ok(b) if !b.is_empty() => b,
        Ok(_) => {
            set_last_error("load_model: empty buffer");
            return 0;
        }
        Err(e) => {
            set_last_error(e);
            return 0;
        }
    };

    let model = match Model::from_bytes(bytes) {
        Ok(m) => m,
        Err(e) => {
            set_last_error(e);
            return 0;
        }
    };

    let mut output_names_utf8 = Vec::new();
    for (i, name) in model.output_names().iter().enumerate() {
        if i > 0 {
            output_names_utf8.push(b'\n');
        }
        output_names_utf8.extend_from_slice(name.as_bytes());
    }
    let session = ModelSession {
        model,
        output_names_utf8,
        waveform: Vec::new(),
        durations: Vec::new(),
    };

    state::with_state(|st| {
        if let Some(idx) = st.sessions.iter().position(Option::is_none) {
            st.sessions[idx] = Some(session);
            (idx + 1) as u32
        } else {
            st.sessions.push(Some(session));
            st.sessions.len() as u32
        }
    })
}

#[no_mangle]
pub extern "C" fn free_model(handle: u32) {
    if handle == 0 {
        return;
    }
    state::with_state(|st| {
        if let Some(slot) = st.sessions.get_mut((handle - 1) as usize) {
            *slot = None;
        }
    });
}

/// # Safety
/// `ids_ptr` (resp. `style_ptr`) must be valid for reads of `ids_len` `i64`s (resp. `style_len` `f32`s).
#[no_mangle]
pub unsafe extern "C" fn run_model(
    handle: u32,
    ids_ptr: *const i64,
    ids_len: usize,
    style_ptr: *const f32,
    style_len: usize,
    speed: f32,
    seed_lo: u32,
    seed_hi: u32,
) -> i32 {
    clear_last_error();
    if handle == 0 {
        set_last_error("run_model: invalid handle 0");
        return -1;
    }

    let ids = match slice_from_raw(ids_ptr, ids_len) {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    let style = match slice_from_raw(style_ptr, style_len) {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };

    let seed = (seed_lo as u64) | ((seed_hi as u64) << 32);

    let res = state::with_state(|st| {
        let Some(Some(session)) = st.sessions.get_mut((handle - 1) as usize) else {
            return Err("run_model: unknown model handle");
        };

        let prev_wav = core::mem::take(&mut session.waveform);
        session.model.recycle_f32(prev_wav);
        session.durations.clear();

        match session.model.run(ids, style, speed, seed) {
            Ok((wav, dur)) => {
                session.waveform = wav;
                session.durations = dur;
                Ok(())
            }
            Err(e) => Err(e),
        }
    });
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

#[inline(never)]
fn session_ptr_len(handle: u32, kind: u8) -> (usize, usize) {
    if handle == 0 {
        return (0, 0);
    }
    state::with_state(|st| {
        let Some(Some(s)) = st.sessions.get((handle - 1) as usize) else {
            return (0, 0);
        };
        match kind {
            0 => (if s.waveform.is_empty() { 0 } else { s.waveform.as_ptr() as usize }, s.waveform.len()),
            1 => (if s.durations.is_empty() { 0 } else { s.durations.as_ptr() as usize }, s.durations.len()),
            _ => (if s.output_names_utf8.is_empty() { 0 } else { s.output_names_utf8.as_ptr() as usize }, s.output_names_utf8.len()),
        }
    })
}

#[no_mangle]
pub extern "C" fn get_waveform_ptr(handle: u32) -> *const f32 {
    session_ptr_len(handle, 0).0 as *const f32
}

#[no_mangle]
pub extern "C" fn get_waveform_len(handle: u32) -> usize {
    session_ptr_len(handle, 0).1
}

#[no_mangle]
pub extern "C" fn get_durations_ptr(handle: u32) -> *const i64 {
    session_ptr_len(handle, 1).0 as *const i64
}

#[no_mangle]
pub extern "C" fn get_durations_len(handle: u32) -> usize {
    session_ptr_len(handle, 1).1
}

#[no_mangle]
pub extern "C" fn get_output_names_ptr(handle: u32) -> *const u8 {
    session_ptr_len(handle, 2).0 as *const u8
}

#[no_mangle]
pub extern "C" fn get_output_names_len(handle: u32) -> usize {
    session_ptr_len(handle, 2).1
}

#[no_mangle]
pub extern "C" fn get_last_error_ptr() -> *const u8 {
    state::with_state(|st| {
        if st.last_error.is_empty() { core::ptr::null() } else { st.last_error.as_ptr() }
    })
}

#[no_mangle]
pub extern "C" fn get_last_error_len() -> usize {
    state::with_state(|st| st.last_error.len())
}
