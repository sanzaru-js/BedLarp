// SPDX-License-Identifier: GPL-3.0-or-later
//! The driver's compiler crashing inside a pipeline's creation on a worker
//! is caught (`LARP_COMPILER_GUARD=0`: not).
//!
//! Ported from ReVIctory's compiler crash guard (github.com/ReTerryDavis/ReVIctory,
//! commit 9540d94, `crates/victory-gpu/src/pipeline/make.rs` `guard_start`,
//! `compiler_crashed`, `watch`, `lost`, and `known.rs`'s bad list;
//! GPL-3.0-or-later, as larp), adapted to larp's workers (`super::make`) and
//! blobs (`super::blobs`).
//!
//! AMD's compiler (`amdxc64.dll`) on an RX 9070 XT reads address 0x8 at
//! `amdxc64.dll+0x861b9f` making the pipeline of compute program
//! c1eee35dbc50a9ef, and the whole process died with it. A vectored handler
//! sees the access violation first: on a worker thread inside the host's
//! creation of a pipeline ([`entering`], around the create call in
//! `super::blobs::pipeline`), at an address in the first 64 KB, it notes
//! where, signals the watcher and puts the worker to sleep for good. No
//! allocation, no lock, no file there: the crash may have been under any of
//! them. The watcher ([`lost`]) says which pipeline it was, names it in
//! [`BAD_FILE`] beside the pipeline blobs, has it stand as not made (its
//! draws and dispatches are dropped, as for one left out), gives the worker's
//! place in the counts back and starts another worker in its place
//! (`super::make::worker_lost`).
//!
//! A pipeline is named in the file by its blob's name (`super::blobs::name`:
//! a hash of all its host description holds, the translated code and root
//! signature included), so a change to the translation or a replaced shader
//! makes it anew, and with a fingerprint of the host's adapter and driver
//! version, so a new driver tries it again. Named and matching, it is not
//! created again in later runs: its creation fails at once
//! ([`crashed_before`]), and its draws and dispatches are dropped.

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::make::Pending;

/// The list of the pipelines the driver's compiler crashed on, in the
/// pipeline cache's folder (`super::blobs::dir`). One line each:
/// `<blob name> fp=<16 hex digits> <what for a reader>`; `#` begins a
/// comment. A line with another fingerprint (another driver or card) does
/// not apply; a line without one applies always. Deleting a line tries that
/// pipeline again.
pub(crate) const BAD_FILE: &str = "compiler-crashes.txt";

/// Whether the driver's compiler crashing is caught, and the list read
/// (`LARP_COMPILER_GUARD=0`: neither).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_COMPILER_GUARD").is_none_or(|v| v != "0"))
}

/// Worker indices the guard tells apart (`super::make`'s workers are 32 at most).
pub(super) const SLOTS: usize = 32;

/// Per worker: its compile crashed (set by the handler), where, and at
/// which instruction.
static CRASHED: [AtomicBool; SLOTS] = [const { AtomicBool::new(false) }; SLOTS];
static FAULT_ADDR: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static FAULT_RIP: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
/// Per worker: the pipeline it makes ([`making`]; null: none). The worker
/// holds it for the whole making, so a worker put to sleep keeps it alive.
static JOBS: [AtomicPtr<Pending>; SLOTS] = [const { AtomicPtr::new(std::ptr::null_mut()) }; SLOTS];
/// Per worker: the blob name of the creation it is in ([`entering`]).
static NAMES: [Mutex<String>; SLOTS] = [const { Mutex::new(String::new()) }; SLOTS];
/// The event the handler signals (a Win32 handle; 0: the guard is not up).
static EVENT: AtomicUsize = AtomicUsize::new(0);
/// Workers lost to the driver's compiler in this run.
pub(super) static CAUGHT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This worker's index (`usize::MAX`: not a worker).
    static SLOT: Cell<usize> = const { Cell::new(usize::MAX) };
    /// Whether this thread is inside the host's creation of a pipeline.
    static IN_DRIVER: Cell<bool> = const { Cell::new(false) };
}

/// The calling thread is worker `slot` ([`SLOTS`]).
pub(super) fn worker(slot: usize) {
    if on() && slot < SLOTS {
        SLOT.set(slot);
    }
}

/// Worker `slot` makes `p` now, or nothing (`None`).
pub(super) fn making(slot: usize, p: Option<&Arc<Pending>>) {
    if let Some(job) = JOBS.get(slot).filter(|_| on()) {
        job.store(
            p.map_or(std::ptr::null_mut(), |p| Arc::as_ptr(p).cast_mut()),
            Ordering::Release,
        );
    }
}

/// The calling thread enters the host's creation of the pipeline whose
/// blob is named `name` (`super::blobs::pipeline`); [`left`] when it returns.
pub(super) fn entering(name: &str) {
    let slot = SLOT.get();
    if slot >= SLOTS {
        return;
    }
    {
        let mut kept = NAMES[slot].lock().unwrap_or_else(|e| e.into_inner());
        kept.clear();
        kept.push_str(name);
    }
    IN_DRIVER.set(true);
}

/// The calling thread is out of the host's creation ([`entering`]).
pub(super) fn left() {
    if SLOT.get() < SLOTS {
        IN_DRIVER.set(false);
    }
}

/// Installs the handler and starts the watcher, once (before the workers
/// start: `super::make::workers`).
pub(super) fn start() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    use windows_sys::Win32::System::Threading::CreateEventW;
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !on() {
        tracing::info!(
            "the driver's compiler crashing on a worker is not caught (LARP_COMPILER_GUARD=0)"
        );
        return;
    }
    ONCE.call_once(|| {
        // SAFETY: an unnamed auto-reset event, no security attributes.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            tracing::warn!("no event for the driver's compiler crashes: they are not caught");
            return;
        }
        EVENT.store(event as usize, Ordering::Release);
        let spawned = std::thread::Builder::new().name("larp-compiler-guard".into()).spawn(watch);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the driver's compiler crashes: they are not caught");
            return;
        }
        // SAFETY: a handler that lives as long as the process, and reads
        // only the exception it is given and this module's atomics.
        unsafe {
            AddVectoredExceptionHandler(1, Some(compiler_crashed));
        }
        tracing::info!("the driver's compiler crashing on a worker is caught (LARP_COMPILER_GUARD=0: not)");
    });
}

/// The handler: a worker inside the host's creation of a pipeline read or
/// wrote one of the first pages. See the module's text.
unsafe extern "system" fn compiler_crashed(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, HANDLE};
    use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_CONTINUE_SEARCH;
    use windows_sys::Win32::System::Threading::{SetEvent, Sleep};
    // SAFETY: the system passes a live record.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || record.NumberParameters < 2
        || record.ExceptionInformation[1] >= 0x10000
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if !IN_DRIVER.try_with(Cell::get).unwrap_or(false) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let slot = SLOT.try_with(Cell::get).unwrap_or(usize::MAX);
    if slot >= SLOTS {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let event = EVENT.load(Ordering::Acquire);
    if event == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let _ = IN_DRIVER.try_with(|c| c.set(false));
    FAULT_ADDR[slot].store(record.ExceptionInformation[1] as u64, Ordering::Relaxed);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the system passes a live context.
    FAULT_RIP[slot].store(unsafe { (*(*info).ContextRecord).Rip }, Ordering::Relaxed);
    CRASHED[slot].store(true, Ordering::Release);
    // SAFETY: the event lives as long as the process.
    unsafe { SetEvent(event as HANDLE) };
    loop {
        // SAFETY: a plain sleep.
        unsafe { Sleep(u32::MAX - 1) };
    }
}

/// The thread that deals with the workers the compiler crashed under.
fn watch() {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::{INFINITE, WaitForSingleObject};
    let event = EVENT.load(Ordering::Acquire);
    loop {
        // SAFETY: the event lives as long as the process.
        unsafe { WaitForSingleObject(event as HANDLE, INFINITE) };
        for slot in 0..SLOTS {
            if CRASHED[slot].swap(false, Ordering::AcqRel) {
                lost(slot);
            }
        }
    }
}

/// Worker `slot` is asleep for good inside the driver's compiler: says so,
/// lists the pipeline, and has `super::make` give its place to another.
fn lost(slot: usize) {
    CAUGHT.fetch_add(1, Ordering::Relaxed);
    let ptr = JOBS[slot].swap(std::ptr::null_mut(), Ordering::AcqRel);
    let p = (!ptr.is_null()).then(|| {
        // SAFETY: the sleeping worker holds its `Arc` for good ([`making`]);
        // this one is a count of our own.
        unsafe {
            Arc::increment_strong_count(ptr);
            Arc::from_raw(ptr.cast_const())
        }
    });
    let name = NAMES[slot]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let address = FAULT_ADDR[slot].load(Ordering::Relaxed);
    let rip = FAULT_RIP[slot].load(Ordering::Relaxed);
    let at = module_offset(rip);
    let key = p.as_ref().map_or("?", |p| p.key()).to_owned();
    let shaders = p.as_ref().map_or_else(|| "?".to_owned(), |p| p.hashes());
    tracing::warn!(
        worker = slot,
        pipeline = %key,
        shaders = %shaders,
        blob = %name,
        address = %format_args!("{address:#x}"),
        at = %at,
        "pipeline: the driver's compiler crashed making it on a worker; the worker sleeps for good, another takes \
         its place, and the pipeline is left out (its draws or dispatches dropped), now and in later runs with this \
         driver ({BAD_FILE} in the pipeline cache; LARP_COMPILER_GUARD=0 turns the guard off)"
    );
    if !name.is_empty() {
        let new = bad(|names| names.insert(name.clone()));
        ANY.store(true, Ordering::Release);
        if new {
            record(
                &name,
                &format!("pipeline {key} shaders {shaders} address {address:#x} at {at}"),
            );
        }
    }
    super::make::worker_lost(slot, p);
}

/// `module.dll+0x…` for `rip`, or the bare address.
fn module_offset(rip: u64) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // SAFETY: a lookup by address; the module is not held.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            rip as usize as *const u16,
            &mut module,
        )
    };
    if found == 0 || module.is_null() {
        return format!("{rip:#x}");
    }
    let mut path = [0u16; 260];
    // SAFETY: the buffer's own length.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&path[..len.min(path.len())]);
    let file = path.rsplit(['\\', '/']).next().unwrap_or("?");
    format!("{file}+{:#x}", rip.wrapping_sub(module as u64))
}

/// The blob names of the pipelines the driver's compiler crashed on, with
/// this host's fingerprint ([`BAD_FILE`]), read once.
static BAD: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
/// Whether [`BAD`] names any.
static ANY: AtomicBool = AtomicBool::new(false);

fn bad<R>(f: impl FnOnce(&mut HashSet<String>) -> R) -> R {
    let set = BAD.get_or_init(|| {
        let text = super::blobs::dir()
            .and_then(|d| std::fs::read_to_string(d.join(BAD_FILE)).ok())
            .unwrap_or_default();
        let fingerprint = fingerprint();
        let names = parse(&text, &fingerprint);
        if !names.is_empty() {
            ANY.store(true, Ordering::Release);
            tracing::info!(
                count = names.len(),
                fingerprint,
                "pipelines the driver's compiler crashed on in earlier runs are not made ({BAD_FILE} in the pipeline \
                 cache; deleting a line tries that one again)"
            );
        }
        Mutex::new(names)
    });
    f(&mut set.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Whether the driver's compiler crashed on the pipeline whose blob is named
/// `name` in this or an earlier run (with this driver): it is not created.
pub(super) fn crashed_before(name: &str) -> bool {
    if !on() {
        return false;
    }
    // Read on first use; with no entry, no lock after that.
    if BAD.get().is_none() {
        bad(|_| ());
    }
    ANY.load(Ordering::Acquire) && bad(|names| names.contains(name))
}

/// What a line of [`BAD_FILE`] applies with: the host's card and driver
/// version, 16 hex digits.
fn fingerprint() -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"larp compiler guard\0");
    if let Some(host) = crate::host::host() {
        if let Some((vendor, device)) = host.adapter_ids() {
            h.update(&vendor.to_le_bytes());
            h.update(&device.to_le_bytes());
        }
        if let Some(umd) = host.driver_umd() {
            h.update(&umd.to_le_bytes());
        }
    }
    h.finalize().to_hex()[..16].to_owned()
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The names in `text` ([`BAD_FILE`]) that apply with `fingerprint`.
fn parse(text: &str, fingerprint: &str) -> HashSet<String> {
    let mut names = HashSet::new();
    for line in text.lines() {
        let line = line.trim_start();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(name) = parts.next() else { continue };
        let applies = match parts.next().and_then(|p| p.strip_prefix("fp=")) {
            Some(fp) if is_hex(fp, 16) => fp.eq_ignore_ascii_case(fingerprint),
            _ => true,
        };
        if applies {
            names.insert(name.to_ascii_lowercase());
        }
    }
    names
}

/// Appends `name` to [`BAD_FILE`], with this host's fingerprint and `what`.
fn record(name: &str, what: &str) {
    use std::io::Write;
    let Some(dir) = super::blobs::dir() else {
        return;
    };
    let path = dir.join(BAD_FILE);
    let new = !path.exists();
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path);
    let written = file.and_then(|mut f| {
        if new {
            writeln!(
                f,
                "# Pipelines the driver's compiler crashed on (larp, LARP_COMPILER_GUARD): not made again while fp= \
                 matches this card and driver. Delete a line to try that pipeline again."
            )?;
        }
        writeln!(f, "{name} fp={} {what}", fingerprint())
    });
    match written {
        Ok(()) => {
            tracing::info!(file = %path.display(), "pipeline: named in the list of the driver's compiler crashes")
        }
        Err(e) => {
            tracing::warn!(error = %e, file = %path.display(), "pipeline: the list of the driver's compiler crashes is not written")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_list_applies_with_its_fingerprint_or_none() {
        let text = "# comment\n\
                    \n\
                    aaaa0000aaaa0000aaaa0000aaaa0000 fp=0123456789abcdef pipeline x\n\
                    bbbb0000bbbb0000bbbb0000bbbb0000 fp=fedcba9876543210 pipeline y\n\
                    CCCC0000CCCC0000CCCC0000CCCC0000 written by hand\n\
                    dddd0000dddd0000dddd0000dddd0000\n";
        let names = parse(text, "0123456789abcdef");
        assert!(names.contains("aaaa0000aaaa0000aaaa0000aaaa0000"));
        assert!(!names.contains("bbbb0000bbbb0000bbbb0000bbbb0000"));
        assert!(names.contains("cccc0000cccc0000cccc0000cccc0000"));
        assert!(names.contains("dddd0000dddd0000dddd0000dddd0000"));
        assert_eq!(names.len(), 3);
    }
}
