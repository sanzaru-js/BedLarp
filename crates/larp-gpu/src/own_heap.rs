//! The heap our own code allocates from in builds without diagnostics: mimalloc (MIT), or
//! Windows' own with `LARP_MIMALLOC=0`. Our threads make and free many small blocks a frame.
//! Both heaps are in one executable and the switch is read once, at the first allocation of
//! the process.
//!
//! Ported from ByBogdy/victory-bogdy 58b24c9 (GPL-3.0; `crates/bogdy-gpu/src/own_heap.rs`,
//! `LARP_MIMALLOC`, its beta18 and V1.2), which credits the idea to HotScarlett as Darner
//! carries it (codefloe TrustNo1/Darner, GPL-3.0). Bogdy's note: a synthetic test was 3x
//! faster than Windows' heap; frames a second were never measured with it alone.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use mimalloc::MiMalloc;

struct Switched;

/// 0: not asked yet; 1: Windows' heap; 2: mimalloc. Never changes once it is not 0: a block goes
/// back to the heap it came from.
static MODE: AtomicU8 = AtomicU8::new(0);

/// Whether mimalloc is wanted (unless the environment says `0`). Allocates nothing: it runs inside the allocator.
#[cold]
fn asked() -> bool {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    let mut value = [0u16; 4];
    // SAFETY: a wide string ending in 0 and a buffer of the length given.
    let len = unsafe {
        GetEnvironmentVariableW(windows_sys::w!("LARP_MIMALLOC"), value.as_mut_ptr(), 4)
    };
    !(len == 1 && value[0] == u16::from(b'0'))
}

#[inline]
fn mimalloc() -> bool {
    match MODE.load(Relaxed) {
        0 => {
            let mode = if asked() { 2 } else { 1 };
            // (Two threads' first allocations must agree.)
            MODE.compare_exchange(0, mode, Relaxed, Relaxed)
                .map_or_else(|first| first, |_| mode)
                == 2
        }
        mode => mode == 2,
    }
}

// SAFETY: every call goes to one heap unchanged, the same one for the whole run.
unsafe impl GlobalAlloc for Switched {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        unsafe {
            if mimalloc() {
                MiMalloc.alloc(layout)
            } else {
                System.alloc(layout)
            }
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        unsafe {
            if mimalloc() {
                MiMalloc.alloc_zeroed(layout)
            } else {
                System.alloc_zeroed(layout)
            }
        }
    }

    #[inline]
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, passed on; the block is this heap's ([`MODE`]).
        unsafe {
            if mimalloc() {
                MiMalloc.dealloc(at, layout);
            } else {
                System.dealloc(at, layout);
            }
        }
    }

    #[inline]
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's contract, passed on; the block is this heap's ([`MODE`]).
        unsafe {
            if mimalloc() {
                MiMalloc.realloc(at, layout, size)
            } else {
                System.realloc(at, layout, size)
            }
        }
    }
}

#[global_allocator]
static HEAP: Switched = Switched;

#[cfg(test)]
mod tests {
    use super::*;

    /// Blocks made on one thread, grown, checked and freed on another.
    fn churn(heap: &'static (dyn GlobalAlloc + Sync), threads: usize, rounds: usize) {
        std::thread::scope(|scope| {
            for t in 0..threads {
                let (send, take) = std::sync::mpsc::sync_channel::<Vec<(usize, Layout, u8)>>(8);
                scope.spawn(move || {
                    for r in 0..rounds {
                        let made = (0..64usize).map(|i| {
                            let bytes = 16 + (r * 37 + i * 101 + t * 13) % 1500;
                            let layout = Layout::from_size_align(bytes, 16).expect("a layout");
                            let mark = (r + i + t) as u8;
                            // SAFETY: a block of that layout, written whole.
                            let at = unsafe {
                                let at = heap.alloc(layout);
                                assert!(!at.is_null());
                                at.write_bytes(mark, bytes);
                                at
                            };
                            (at as usize, layout, mark)
                        });
                        send.send(made.collect()).expect("taken");
                    }
                });
                scope.spawn(move || {
                    for (at, layout, mark) in take.into_iter().flatten() {
                        let at = at as *mut u8;
                        // SAFETY: the block made above, nobody else's now.
                        unsafe {
                            let grown = heap.realloc(at, layout, layout.size() * 2);
                            assert!(!grown.is_null());
                            assert_eq!(grown.read(), mark);
                            assert_eq!(grown.add(layout.size() - 1).read(), mark);
                            let layout = Layout::from_size_align_unchecked(layout.size() * 2, 16);
                            heap.dealloc(grown, layout);
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn should_keep_blocks_whole_when_freed_on_another_thread() {
        churn(&MiMalloc, 4, 200);
        churn(&HEAP, 4, 200);
    }

    #[test]
    fn should_use_mimalloc_unless_turned_off() {
        assert!(std::env::var_os("LARP_MIMALLOC").is_some() || mimalloc());
    }

    /// The two heaps under the same work (run with --ignored, optimized).
    #[test]
    #[ignore]
    fn compares_the_heaps() {
        for _ in 0..3 {
            for (name, heap) in [
                ("windows", &System as &'static (dyn GlobalAlloc + Sync)),
                ("mimalloc", &MiMalloc),
            ] {
                let began = std::time::Instant::now();
                churn(heap, 6, 20_000);
                println!("{name}: {:?}", began.elapsed());
            }
        }
    }
}
