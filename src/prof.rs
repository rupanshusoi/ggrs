//! A minimal sampling profiler, for working on the port itself.
//!
//! `GGS_PROF=<file>` samples the program counter at 1 kHz of CPU time and
//! writes a flat profile (symbol, share of the samples) to `<file>` when the
//! program exits.  Machine code produced by the rule-set JIT is reported under
//! the names registered with [`register`].  `perf` does the same job better;
//! this exists for machines where it is not available.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const MAX: usize = 1 << 20;
static SAMPLES: [AtomicUsize; MAX] = [const { AtomicUsize::new(0) }; MAX];
static COUNT: AtomicUsize = AtomicUsize::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static REGIONS: Mutex<Vec<(usize, usize, String)>> = Mutex::new(Vec::new());

extern "C" fn on_prof(_sig: libc::c_int, _info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    let uc = uc as *const libc::ucontext_t;
    let pc = unsafe { (*uc).uc_mcontext.gregs[libc::REG_RIP as usize] } as usize;
    let i = COUNT.fetch_add(1, Ordering::Relaxed);
    if i < MAX {
        SAMPLES[i].store(pc, Ordering::Relaxed);
    }
}

/// True while a profile is being recorded.
pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Starts sampling if `GGS_PROF` is set.
pub fn start() {
    if std::env::var_os("GGS_PROF").is_none() {
        return;
    }
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_prof as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGPROF, &sa, std::ptr::null_mut());
        let tick = libc::timeval { tv_sec: 0, tv_usec: 1000 };
        let timer = libc::itimerval { it_interval: tick, it_value: tick };
        libc::setitimer(libc::ITIMER_PROF, &timer, std::ptr::null_mut());
    }
    ACTIVE.store(true, Ordering::Relaxed);
}

/// Names a range of generated machine code.
pub fn register(name: &str, start: usize, len: usize) {
    if active() {
        REGIONS.lock().unwrap().push((start, start + len, name.to_string()));
    }
}

/// Stops sampling and writes the report.
pub fn finish() {
    if !active() {
        return;
    }
    ACTIVE.store(false, Ordering::Relaxed);
    unsafe {
        let zero = libc::timeval { tv_sec: 0, tv_usec: 0 };
        let timer = libc::itimerval { it_interval: zero, it_value: zero };
        libc::setitimer(libc::ITIMER_PROF, &timer, std::ptr::null_mut());
    }
    let Some(path) = std::env::var_os("GGS_PROF") else { return };
    let n = COUNT.load(Ordering::Relaxed).min(MAX);
    let exe = std::env::current_exe().ok().and_then(|p| p.to_str().map(str::to_string)).unwrap_or_default();
    // (start, end, file offset, path) of every mapping.
    let mut maps: Vec<(usize, usize, usize, String)> = Vec::new();
    for line in std::fs::read_to_string("/proc/self/maps").unwrap_or_default().lines() {
        let mut parts = line.split_whitespace();
        let (Some(range), Some(_perms), Some(offset)) = (parts.next(), parts.next(), parts.next()) else { continue };
        let name = parts.nth(2).unwrap_or("").to_string();
        let Some((a, b)) = range.split_once('-') else { continue };
        let (Ok(a), Ok(b), Ok(o)) =
            (usize::from_str_radix(a, 16), usize::from_str_radix(b, 16), usize::from_str_radix(offset, 16))
        else {
            continue;
        };
        maps.push((a, b, o, name));
    }
    let base = maps.iter().filter(|m| m.3 == exe).map(|m| m.0 - m.2).min().unwrap_or(0);
    // Symbols of the executable, sorted by address.
    let mut symbols: Vec<(usize, String)> = Vec::new();
    if let Ok(out) = std::process::Command::new("nm").args(["-n", "--defined-only", "-C", &exe]).output() {
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let mut parts = line.splitn(3, ' ');
            let (Some(addr), Some(kind), Some(name)) = (parts.next(), parts.next(), parts.next()) else { continue };
            if !matches!(kind, "t" | "T" | "w" | "W") {
                continue;
            }
            if let Ok(addr) = usize::from_str_radix(addr, 16) {
                symbols.push((addr, name.to_string()));
            }
        }
    }
    if let Some(raw) = std::env::var_os("GGS_PROF_RAW") {
        // Addresses within the executable, for `objdump`.
        let mut hist: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for sample in SAMPLES.iter().take(n) {
            let pc = sample.load(Ordering::Relaxed);
            if maps.iter().any(|m| m.0 <= pc && pc < m.1 && m.3 == exe) {
                *hist.entry(pc - base).or_insert(0) += 1;
            }
        }
        let mut rows: Vec<(usize, usize)> = hist.into_iter().collect();
        rows.sort();
        let text: String = rows.iter().map(|(a, c)| format!("{a:x} {c}\n")).collect();
        let _ = std::fs::write(&raw, text);
        // And the offsets within shared libraries, in a file beside it.
        let mut hist: std::collections::HashMap<(String, usize), usize> = std::collections::HashMap::new();
        for sample in SAMPLES.iter().take(n) {
            let pc = sample.load(Ordering::Relaxed);
            if let Some(m) = maps.iter().find(|m| m.0 <= pc && pc < m.1 && m.3 != exe && m.3.starts_with('/')) {
                *hist.entry((m.3.clone(), pc - m.0 + m.2)).or_insert(0) += 1;
            }
        }
        let mut rows: Vec<((String, usize), usize)> = hist.into_iter().collect();
        rows.sort();
        let text: String = rows.iter().map(|((file, a), c)| format!("{file} {a:x} {c}\n")).collect();
        let mut libraries = raw.clone();
        libraries.push(".libs");
        let _ = std::fs::write(libraries, text);
    }
    let regions = REGIONS.lock().unwrap();
    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for sample in SAMPLES.iter().take(n) {
        let pc = sample.load(Ordering::Relaxed);
        let name = if let Some(r) = regions.iter().rev().find(|r| r.0 <= pc && pc < r.1) {
            format!("jit:{}", r.2)
        } else if let Some(m) = maps.iter().find(|m| m.0 <= pc && pc < m.1) {
            if m.3 == exe {
                let addr = pc - base;
                match symbols.partition_point(|s| s.0 <= addr) {
                    0 => format!("exe+{addr:#x}"),
                    i => symbols[i - 1].1.clone(),
                }
            } else if m.3.is_empty() {
                "[anonymous mapping]".to_string()
            } else {
                // A shared library: the dynamic linker knows its exported names.
                let library = m.3.rsplit('/').next().unwrap_or("?");
                let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
                if unsafe { libc::dladdr(pc as *const libc::c_void, &mut info) } != 0 && !info.dli_sname.is_null() {
                    let symbol = unsafe { std::ffi::CStr::from_ptr(info.dli_sname) };
                    format!("{library}:{}", symbol.to_string_lossy())
                } else {
                    library.to_string()
                }
            }
        } else {
            "[unknown]".to_string()
        };
        *counts.entry(name).or_insert(0) += 1;
    }
    let mut rows: Vec<(String, usize)> = counts.into_iter().collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut text = format!("{n} samples\n");
    for (name, count) in rows.iter().take(80) {
        text.push_str(&format!("{:6.2}%  {}\n", 100.0 * *count as f64 / n.max(1) as f64, name));
    }
    let _ = std::fs::write(path, text);
}
