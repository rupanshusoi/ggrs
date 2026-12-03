//! Several searches at once: `:nproc` and `:workers`.
//!
//! With `:nproc n`, search `i` of `n` takes the seeds `seed + i*stride`,
//! `seed + (i + n)*stride`, ... and all of them stop when one reaches the
//! target cost.  The results are combined like the original's
//! `reduce-stochastic-result`.

use super::compile::INF_COST;
use super::heap::OutsideAlloc;
use super::search::{FinishFlag, Keys, Outcome, Search, prepare};
use crate::interp::{Interp, LResult};
use crate::number::Num;
use crate::value::*;

/// Proposals a search makes before the next one gets its turn.
const QUANTUM: u64 = 256;

/// `merge-cost-history`: merge two time-ordered lists of (time, cost), keeping strict improvements.
fn merge_cost_history(a: Vec<(i64, Val)>, b: Vec<(i64, Val)>) -> Vec<(i64, Val)> {
    let mut out: Vec<(i64, Val)> = Vec::new();
    let (mut a, mut b) = (a.into_iter().peekable(), b.into_iter().peekable());
    loop {
        // The original takes from the second list on equal times.
        let take_b = match (a.peek(), b.peek()) {
            (None, None) => break,
            (None, Some(_)) => true,
            (Some(_), None) => false,
            (Some(x), Some(y)) => x.0 >= y.0,
        };
        let next = if take_b { b.next() } else { a.next() }.unwrap();
        let improves = match out.last() {
            None => cost_less(&next.1, &Val::int(INF_COST)),
            Some(best) => cost_less(&next.1, &best.1),
        };
        if improves {
            out.push(next);
        }
    }
    out
}

fn cost_less(a: &Val, b: &Val) -> bool {
    match (a.to_num(), b.to_num()) {
        (Some(x), Some(y)) => x.lt(&y),
        _ => false,
    }
}

fn history_seed(run: &[Val]) -> Num {
    run.get(1).and_then(|v| v.to_num()).unwrap_or(Num::Fix(0))
}

/// `reduce-stochastic-result`
pub fn reduce(a: Outcome, b: Outcome) -> Outcome {
    let first_is_better = cost_less(&a.best_cost, &b.best_cost);
    let (best_term, best_cost) = if first_is_better { (a.best_term, a.best_cost) } else { (b.best_term, b.best_cost) };
    let cost_history = match (a.cost_history, b.cost_history) {
        (Some(x), y) => Some(merge_cost_history(x, y.unwrap_or_default())),
        (None, _) => None,
    };
    let full_history = match (a.full_history, b.full_history) {
        (Some(mut x), y) => {
            x.extend(y.unwrap_or_default());
            // A stable sort, like SBCL's merge sort of lists.
            x.sort_by(|p, q| history_seed(p).num_cmp(&history_seed(q)).unwrap_or(std::cmp::Ordering::Equal));
            Some(x)
        }
        (None, _) => None,
    };
    Outcome {
        best_term,
        best_cost,
        n_accepted: a.n_accepted + b.n_accepted,
        n_restart: a.n_restart + b.n_restart,
        cost_history,
        full_history,
    }
}

/// One of the `n` searches of `:nproc n`.
fn search_number(
    it: &mut Interp,
    term: &Val,
    rule_set: &Val,
    cost: &Val,
    keys: &Keys,
    default_restart: Option<i64>,
    i: i64,
    n: i64,
    flag: FinishFlag,
) -> LResult<Search> {
    // The first call compiles the rule set; the others find it compiled.
    let (rules, mut params) = prepare(it, rule_set, cost, keys, default_restart)?;
    params.seed = params.seed.add(&Num::Fix(i).mul(&params.stride));
    params.stride = Num::Fix(n).mul(&params.stride);
    Search::new(it, term, rules, params, flag)
}

/// `:nproc n` with n > 1.
///
/// The original runs the searches in threads.  Here each one runs in a
/// process forked from this one, which sees everything the program has
/// defined, and prints its result for this process to read; they share the
/// flag that stops them all.  A search whose result does not arrive (it
/// signalled an error, or found a term that cannot be read back) is run
/// again here, so that it behaves as it would have on its own.  Without
/// `fork`, or with `GGS_FORK=0`, the searches take turns in this process.
pub fn search_in_parallel(
    it: &mut Interp,
    term: &Val,
    rule_set: &Val,
    cost: &Val,
    a: &[Raw],
    nproc: &Num,
) -> LResult<Val> {
    let _outside = OutsideAlloc::enter();
    let keys = Keys::new(&a[3..]);
    let n = match nproc.to_i64() {
        Some(n) if nproc.is_integer() => n,
        _ => return Err(it.type_error(Val::from_num(nproc.clone()).raw(), "FIXNUM")),
    };
    let budget_given = keys.get("TARGET-COST").is_some() || keys.get("MAX-TIME").is_some();
    let default_restart = if budget_given { None } else { Some(64) };

    // Compile the rule set here, before anything else runs: the original
    // compiles in the main thread only.
    prepare(it, rule_set, cost, &keys, default_restart)?;

    let mut outcomes: Vec<Option<Outcome>> = (0..n).map(|_| None).collect();
    // What a forked search prints only arrives if it goes to the output of
    // the process.
    let verbose = keys.get("VERBOSE").is_some_and(|v| v != NIL);
    #[cfg(unix)]
    if forking::enabled() && !(verbose && !crate::builtins::io::standard_output_is_stdout(it)) {
        forking::run(it, term, rule_set, cost, &keys, default_restart, n, &mut outcomes);
    }

    // Whatever is left takes turns on this thread.
    let flag = FinishFlag::new();
    let mut searches = Vec::new();
    for i in 0..n {
        if outcomes[i as usize].is_none() {
            searches.push((i, search_number(it, term, rule_set, cost, &keys, default_restart, i, n, flag.clone())?));
        }
    }
    loop {
        let mut running = false;
        for (_, search) in searches.iter_mut() {
            if !search.is_done() {
                running |= !search.run(it, QUANTUM)?;
            }
        }
        if !running {
            break;
        }
    }
    for (i, search) in searches {
        outcomes[i as usize] = Some(search.finish());
    }
    let outcome = outcomes.into_iter().flatten().reduce(reduce).expect("nproc is at least 2");
    let values = outcome.to_values();
    Ok(it.set_values(values))
}

/// May the searches of `:nproc` run in forked processes?
static FORK_ALLOWED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Allow or forbid running the searches of `:nproc` in forked processes.  The
/// `ggs` program allows it; for a program that embeds the library it is off
/// until the program says that forking is safe for it, and the searches take
/// turns in one process until then.
pub fn allow_fork(on: bool) {
    FORK_ALLOWED.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(unix)]
mod forking {
    use super::*;
    use std::sync::atomic::AtomicBool;

    /// Forking is only safe while no other thread of the process can hold a
    /// lock (of the allocator, say) that the child would then wait for
    /// forever: a program that embeds the library has to say so.
    pub fn enabled() -> bool {
        super::FORK_ALLOWED.load(std::sync::atomic::Ordering::Relaxed)
            && !matches!(std::env::var("GGS_FORK").as_deref(), Ok("0") | Ok(""))
    }

    /// A page shared with the processes forked from this one.
    struct SharedPage(*mut libc::c_void);

    impl SharedPage {
        fn new() -> Option<SharedPage> {
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    4096,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if p == libc::MAP_FAILED { None } else { Some(SharedPage(p)) }
        }
    }

    impl Drop for SharedPage {
        fn drop(&mut self) {
            unsafe { libc::munmap(self.0, 4096) };
        }
    }

    /// What a child process writes: the values of its search as text, or
    /// nothing at all if the parent has to run the search itself.
    fn child(it: &mut Interp, search: LResult<Search>) -> String {
        let outcome = search.and_then(|mut s| {
            s.run(it, u64::MAX)?;
            Ok(s.finish())
        });
        let Ok(outcome) = outcome else {
            return String::new();
        };
        let values = Val::list(&outcome.to_values());
        let text = crate::printer::prin1_to_string(&values);
        // Only what reads back as the same thing is worth sending.
        match crate::reader::read_all(&text) {
            Ok(forms) if forms.len() == 1 && forms[0].equal(&values) => text,
            _ => String::new(),
        }
    }

    fn read_to_end(fd: libc::c_int) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf = [0u8; 65536];
        loop {
            let n = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
            if n > 0 {
                out.extend_from_slice(&buf[..n as usize]);
            } else if n == 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                return out;
            }
        }
    }

    fn write_all(fd: libc::c_int, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            let n = unsafe { libc::write(fd, bytes.as_ptr() as *const libc::c_void, bytes.len()) };
            if n > 0 {
                bytes = &bytes[n as usize..];
            } else if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                return;
            }
        }
    }

    /// Run as many of the `n` searches as possible in forked processes,
    /// filling in the outcomes that arrive.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        it: &mut Interp,
        term: &Val,
        rule_set: &Val,
        cost: &Val,
        keys: &Keys,
        default_restart: Option<i64>,
        n: i64,
        outcomes: &mut [Option<Outcome>],
    ) {
        let Some(page) = SharedPage::new() else { return };
        let flag = page.0 as *const AtomicBool;
        // Output buffered so far must not be written by the children too.
        crate::builtins::io::flush_all(it);

        let mut children: Vec<(i64, libc::pid_t, libc::c_int)> = Vec::new();
        for i in 0..n {
            let mut fds = [0 as libc::c_int; 2];
            if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
                break;
            }
            let pid = unsafe { libc::fork() };
            if pid < 0 {
                unsafe {
                    libc::close(fds[0]);
                    libc::close(fds[1]);
                }
                break;
            }
            if pid == 0 {
                unsafe {
                    libc::close(fds[0]);
                    for (_, _, fd) in &children {
                        libc::close(*fd);
                    }
                }
                let search = search_number(it, term, rule_set, cost, keys, default_restart, i, n, unsafe { FinishFlag::at(flag) });
                let text = child(it, search);
                write_all(fds[1], text.as_bytes());
                crate::builtins::io::flush_all(it);
                unsafe { libc::_exit(0) };
            }
            unsafe { libc::close(fds[1]) };
            children.push((i, pid, fds[0]));
        }

        for (i, pid, fd) in children {
            let bytes = read_to_end(fd);
            let mut status = 0;
            unsafe {
                libc::close(fd);
                while libc::waitpid(pid, &mut status, 0) < 0
                    && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
                {}
            }
            let clean = libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0;
            let Ok(text) = String::from_utf8(bytes) else { continue };
            if !clean || text.is_empty() {
                continue;
            }
            if let Ok(forms) = crate::reader::read_all(&text)
                && forms.len() == 1
                && let Ok(values) = crate::builtins::list_to_vec(it, forms[0].raw())
            {
                outcomes[i as usize] = Outcome::from_values(&values);
            }
        }
    }
}

/// `:workers`: the searches run in other processes that speak the worker
/// protocol.  That part is written in Lisp (`%search-with-workers`).
pub fn search_with_workers(it: &mut Interp, term: &Val, rule_set: &Val, cost: &Val, a: &[Raw]) -> LResult<Val> {
    let args = Val::list_from(a[3..].iter().map(|r| Val::from_borrowed(*r)));
    let f = it.function_value(crate::symbol::Symbol::intern("%SEARCH-WITH-WORKERS"))?;
    it.apply_mv(&f, &[term.clone(), rule_set.clone(), cost.clone(), args])
}

/// `(%reduce-stochastic-result a b)`: `reduce-stochastic-result` on two lists
/// of the three values of a search.
fn p_reduce(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let mut outcomes = Vec::new();
    for r in a {
        let values = crate::builtins::list_to_vec(it, *r)?;
        match Outcome::from_values(&values) {
            Some(o) => outcomes.push(o),
            None => return Err(it.type_error(*r, "LIST")),
        }
    }
    let b = outcomes.pop().expect("two arguments");
    let a = outcomes.pop().expect("two arguments");
    Ok(Val::list(&reduce(a, b).to_values()))
}

pub fn install(it: &mut Interp) {
    it.define_native("%REDUCE-STOCHASTIC-RESULT", |it, a| {
        if a.len() != 2 {
            return Err(it.program_error(format!("invalid number of arguments: {} (calling REDUCE-STOCHASTIC-RESULT)", a.len())));
        }
        p_reduce(it, a)
    });
}
