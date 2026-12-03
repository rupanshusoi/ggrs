//! Streams, printing and reading.

use super::*;
use crate::interp::{Interp, LResult, MANY, Prim};
use crate::symbol::syms;
use std::cell::{Cell, RefCell};
use std::io::Write;
use std::rc::Rc;

pub enum StreamKind {
    Stdout,
    Stderr,
    StringOut(RefCell<String>),
    Broadcast(Vec<Val>),
    /// Text and read position.
    StringIn(RefCell<(String, usize)>),
    /// Text read from standard input but not consumed yet.
    Stdin(RefCell<String>),
    /// The standard input of a child process.
    PipeOut(RefCell<Option<std::process::ChildStdin>>),
    /// The standard output of a child process, and text read but not consumed yet.
    PipeIn(RefCell<Option<std::io::BufReader<std::process::ChildStdout>>>, RefCell<String>),
    /// A pretty-printing stream: what is written is laid out, then goes to its target.
    Pretty(RefCell<crate::pprint::Pretty>),
    /// A file that `open` opened for output, until it is closed.
    FileOut(RefCell<Option<std::io::BufWriter<std::fs::File>>>),
}

pub struct Stream {
    pub kind: StreamKind,
    pub col: Cell<usize>,
}

fn new_stream(kind: StreamKind) -> Val {
    Val::any(Rc::new(Stream { kind, col: Cell::new(0) }), "STREAM")
}

pub fn make_pretty_stream(pretty: crate::pprint::Pretty) -> Val {
    new_stream(StreamKind::Pretty(RefCell::new(pretty)))
}

/// The column a stream is at; a pretty stream does not know.
pub fn stream_column(s: &Stream) -> Option<usize> {
    match s.kind {
        StreamKind::Pretty(_) => None,
        _ => Some(s.col.get()),
    }
}

pub fn make_string_output_stream() -> Val {
    new_stream(StreamKind::StringOut(RefCell::new(String::new())))
}

pub fn take_string_output(stream: &Val) -> String {
    match stream.as_any::<Stream>() {
        Some(s) => match &s.kind {
            StreamKind::StringOut(buf) => std::mem::take(&mut *buf.borrow_mut()),
            _ => String::new(),
        },
        None => String::new(),
    }
}

pub fn install_streams(it: &mut Interp) {
    let out = new_stream(StreamKind::Stdout);
    let err = new_stream(StreamKind::Stderr);
    let inp = new_stream(StreamKind::Stdin(RefCell::new(String::new())));
    it.defvar("*STANDARD-OUTPUT*", out.clone());
    it.defvar("*TERMINAL-IO*", out.clone());
    it.defvar("*TRACE-OUTPUT*", out.clone());
    it.defvar("*DEBUG-IO*", out.clone());
    it.defvar("*QUERY-IO*", out);
    it.defvar("*ERROR-OUTPUT*", err);
    it.defvar("*STANDARD-INPUT*", inp);
}

pub fn write_stream(s: &Stream, text: &str) {
    if text.is_empty() {
        return;
    }
    match &s.kind {
        StreamKind::Stdout => {
            let _ = std::io::stdout().write_all(text.as_bytes());
        }
        StreamKind::Stderr => {
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().write_all(text.as_bytes());
        }
        StreamKind::StringOut(buf) => buf.borrow_mut().push_str(text),
        StreamKind::Broadcast(targets) => {
            for t in targets {
                if let Some(ts) = t.as_any::<Stream>() {
                    write_stream(&ts, text);
                }
            }
        }
        StreamKind::PipeOut(pipe) => {
            if let Some(pipe) = pipe.borrow_mut().as_mut() {
                let _ = pipe.write_all(text.as_bytes());
            }
        }
        StreamKind::FileOut(file) => {
            if let Some(file) = file.borrow_mut().as_mut() {
                let _ = file.write_all(text.as_bytes());
            }
        }
        StreamKind::Pretty(pretty) => {
            pretty.borrow_mut().write_str(text);
            return;
        }
        StreamKind::StringIn(_) | StreamKind::Stdin(_) | StreamKind::PipeIn(..) => {}
    }
    match text.rfind('\n') {
        Some(i) => s.col.set(text[i + 1..].chars().count()),
        None => s.col.set(s.col.get() + text.chars().count()),
    }
}

fn flush_stream(s: &Stream) {
    match &s.kind {
        StreamKind::Stdout => {
            let _ = std::io::stdout().flush();
        }
        StreamKind::Stderr => {
            let _ = std::io::stderr().flush();
        }
        StreamKind::Broadcast(targets) => {
            for t in targets {
                if let Some(ts) = t.as_any::<Stream>() {
                    flush_stream(&ts);
                }
            }
        }
        StreamKind::PipeOut(pipe) => {
            if let Some(pipe) = pipe.borrow_mut().as_mut() {
                let _ = pipe.flush();
            }
        }
        StreamKind::FileOut(file) => {
            if let Some(file) = file.borrow_mut().as_mut() {
                let _ = file.flush();
            }
        }
        _ => {}
    }
}

/// `(open path &key direction if-exists if-does-not-exist)`: a stream that
/// reads the text of a file or writes one.
fn p_open(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let name = string_designator(it, a[0])?;
    let path = expand_path(&name);
    let key = |name: &str| key_arg(a, 1, Symbol::keyword(name));
    let is = |r: Option<Raw>, name: &str| r == Some(symbol_raw(Symbol::keyword(name)));
    let file_error = |it: &mut Interp, what: String| {
        let e = it.err("FILE-ERROR", what);
        Err(e)
    };
    let direction = key("DIRECTION");
    if direction.is_none() || is(direction, "INPUT") {
        return match std::fs::read(&path) {
            Ok(bytes) => {
                let text = String::from_utf8_lossy(&bytes).into_owned();
                Ok(new_stream(StreamKind::StringIn(RefCell::new((text, 0)))))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if key("IF-DOES-NOT-EXIST") == Some(NIL) {
                    Ok(Val::NIL)
                } else {
                    file_error(it, format!("The file {name:?} does not exist: No such file or directory"))
                }
            }
            Err(e) => file_error(it, format!("Failed to open {name:?}: {e}")),
        };
    }
    if !is(direction, "OUTPUT") {
        return Err(it.error("OPEN: the :DIRECTION is to be :INPUT or :OUTPUT"));
    }
    let exists = std::path::Path::new(&path).exists();
    let mut options = std::fs::OpenOptions::new();
    options.write(true);
    if exists {
        let if_exists = key("IF-EXISTS");
        if if_exists == Some(NIL) {
            return Ok(Val::NIL);
        } else if is(if_exists, "APPEND") {
            options.append(true);
        } else if if_exists.is_none() || is(if_exists, "ERROR") {
            return file_error(it, format!("The file {name:?} already exists"));
        } else {
            // :supersede, :overwrite, :rename, :rename-and-delete, :new-version
            options.truncate(true);
        }
    } else {
        let if_missing = key("IF-DOES-NOT-EXIST");
        if if_missing == Some(NIL) {
            return Ok(Val::NIL);
        } else if is(if_missing, "ERROR") {
            return file_error(it, format!("The file {name:?} does not exist: No such file or directory"));
        }
        options.create(true);
    }
    match options.open(&path) {
        Ok(file) => Ok(new_stream(StreamKind::FileOut(RefCell::new(Some(std::io::BufWriter::new(file)))))),
        Err(e) => file_error(it, format!("Failed to open {name:?}: {e}")),
    }
}

/// `(close stream)`: what was written to a file is in it from now on.
fn p_close(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let Some(s) = v(a[0]).as_any::<Stream>() else {
        return Err(it.type_error(a[0], "STREAM"));
    };
    match &s.kind {
        StreamKind::FileOut(file) => {
            if let Some(mut file) = file.borrow_mut().take() {
                let _ = file.flush();
            }
        }
        StreamKind::PipeOut(pipe) => drop(pipe.borrow_mut().take()),
        StreamKind::PipeIn(pipe, _) => drop(pipe.borrow_mut().take()),
        _ => flush_stream(&s),
    }
    Ok(Val::t())
}

/// Does `*standard-output*` write to the standard output of the process?
pub fn standard_output_is_stdout(it: &mut Interp) -> bool {
    let s = it.cell(syms().standard_output).value.clone();
    s.as_any::<Stream>().is_some_and(|s| matches!(s.kind, StreamKind::Stdout))
}

pub fn flush_all(_: &mut Interp) {
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
}

/// The stream designated by an optional argument: NIL and T mean `default`.
fn stream_arg(it: &mut Interp, r: Option<Raw>, default: Symbol) -> LResult<Rc<Stream>> {
    let designated = match r {
        Some(r) if r != NIL && r != Val::t().raw() => v(r),
        _ => it.cell(default).value.clone(),
    };
    match designated.as_any::<Stream>() {
        Some(s) => Ok(s),
        None => Err(it.type_error(designated.raw(), "STREAM")),
    }
}

fn out_arg(it: &mut Interp, a: &[Raw], i: usize) -> LResult<Rc<Stream>> {
    stream_arg(it, a.get(i).copied(), syms().standard_output)
}

/// Like `stream_arg`, but the stream as a Lisp object.
fn stream_object(it: &mut Interp, r: Option<Raw>) -> LResult<Val> {
    let designated = match r {
        Some(r) if r != NIL && r != Val::t().raw() => v(r),
        _ => it.cell(syms().standard_output).value.clone(),
    };
    match designated.as_any::<Stream>() {
        Some(_) => Ok(designated),
        None => Err(it.type_error(designated.raw(), "STREAM")),
    }
}

/// `write` and `write-to-string`: print with the printer variables that the
/// keyword arguments from `start` on name bound.
fn write_with_keys(it: &mut Interp, stream: &Val, a: &[Raw], start: usize) -> LResult<()> {
    const VARIABLES: &[(&str, &str)] = &[
        ("ESCAPE", "*PRINT-ESCAPE*"),
        ("PRETTY", "*PRINT-PRETTY*"),
        ("RIGHT-MARGIN", "*PRINT-RIGHT-MARGIN*"),
        ("MISER-WIDTH", "*PRINT-MISER-WIDTH*"),
        ("LENGTH", "*PRINT-LENGTH*"),
        ("LEVEL", "*PRINT-LEVEL*"),
        ("READABLY", "*PRINT-READABLY*"),
    ];
    let mut saved = Vec::new();
    for (key, variable) in VARIABLES {
        if let Some(value) = key_arg(a, start, Symbol::keyword(key)) {
            let variable = Symbol::intern(variable);
            saved.push((variable, std::mem::replace(&mut it.cell(variable).value, v(value))));
        }
    }
    let r = crate::pprint::output_object(it, stream, &v(a[0]));
    for (variable, old) in saved.into_iter().rev() {
        it.cell(variable).value = old;
    }
    r
}

fn newline_kind(it: &mut Interp, r: Raw) -> LResult<crate::pprint::Newline> {
    use crate::pprint::Newline;
    let name = if is_symbol(r) { raw_symbol(r).name() } else { "" };
    Ok(match name {
        "LINEAR" => Newline::Linear,
        "FILL" => Newline::Fill,
        "MISER" => Newline::Miser,
        "MANDATORY" => Newline::Mandatory,
        _ => return Err(it.type_error(r, "(MEMBER :LINEAR :MISER :FILL :MANDATORY)")),
    })
}

/// `pprint-fill`, `pprint-linear` and `pprint-tabular`: (stream list &optional colon? atsign? tabsize)
fn pprint_list(it: &mut Interp, a: &[Raw], kind: crate::pprint::Newline, tabular: bool) -> LResult<Val> {
    let stream = stream_object(it, Some(a[0]))?;
    let parens = a.get(2).is_none_or(|c| *c != NIL);
    let tab = if tabular { Some(a.get(4).and_then(|n| v(*n).as_fixnum()).unwrap_or(16).max(0) as usize) } else { None };
    crate::pprint::pprint_list(it, &stream, &v(a[1]), parens, kind, tab)?;
    Ok(Val::NIL)
}

pub fn write_to_designator(it: &mut Interp, var: Symbol, text: &str, flush: bool) -> LResult<()> {
    let s = stream_arg(it, None, var)?;
    write_stream(&s, text);
    if flush {
        flush_stream(&s);
    }
    Ok(())
}

/// Write to `*standard-output*`.
pub fn write_out(it: &mut Interp, text: &str) -> LResult<()> {
    write_to_designator(it, syms().standard_output, text, false)
}

fn p_format(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let args: Vec<Val> = a[2..].iter().map(|r| v(*r)).collect();
    let control = match payload(a[1]) {
        Some(Payload::Str(s)) => s.as_str(),
        _ => return Err(it.type_error(a[1], "STRING")),
    };
    if a[0] == NIL {
        return Ok(Val::string(super::format::format_to_string(it, control, &args)?));
    }
    let stream = stream_object(it, Some(a[0]))?;
    super::format::format_stream(it, &stream, control, &args)?;
    Ok(Val::NIL)
}

/// Read one form from an input stream; `None` at end of input.
/// Another line from the source of an interactive input stream.
fn read_more(s: &Stream, line: &mut String) -> std::io::Result<usize> {
    use std::io::BufRead;
    match &s.kind {
        StreamKind::Stdin(_) => std::io::stdin().read_line(line),
        StreamKind::PipeIn(pipe, _) => match pipe.borrow_mut().as_mut() {
            Some(pipe) => pipe.read_line(line),
            None => Ok(0),
        },
        _ => Ok(0),
    }
}

fn read_form(it: &mut Interp, s: &Stream) -> LResult<Option<Val>> {
    match &s.kind {
        StreamKind::StringIn(state) => {
            let (text, pos) = state.borrow().clone();
            let mut reader = crate::reader::Reader::new(&text[pos..]);
            match reader.read() {
                Ok(Some(form)) => {
                    // `read` takes the whitespace character after the form, too.
                    let end = pos + reader.position();
                    let after = text[end..].chars().next().filter(|c| c.is_whitespace()).map_or(0, char::len_utf8);
                    state.borrow_mut().1 = end + after;
                    Ok(Some(form))
                }
                Ok(None) => Ok(None),
                Err(e) => Err(it.err("READER-ERROR", e.message)),
            }
        }
        StreamKind::Stdin(_) | StreamKind::PipeIn(..) => loop {
            let buf = match &s.kind {
                StreamKind::Stdin(buf) => buf,
                StreamKind::PipeIn(_, buf) => buf,
                _ => unreachable!(),
            };
            let text = buf.borrow().clone();
            let mut reader = crate::reader::Reader::new(&text);
            match reader.read() {
                Ok(Some(form)) => {
                    let rest = &text[reader.position()..];
                    let after = rest.chars().next().filter(|c| c.is_whitespace()).map_or(0, char::len_utf8);
                    *buf.borrow_mut() = rest[after..].to_string();
                    return Ok(Some(form));
                }
                Ok(None) | Err(crate::reader::ReadError { incomplete: true, .. }) => {
                    let mut line = String::new();
                    match read_more(s, &mut line) {
                        Ok(0) | Err(_) => {
                            if text.trim().is_empty() {
                                return Ok(None);
                            }
                            return Err(it.err("END-OF-FILE", "end of file in the middle of a form"));
                        }
                        Ok(_) => buf.borrow_mut().push_str(&line),
                    }
                }
                Err(e) => {
                    buf.borrow_mut().clear();
                    return Err(it.err("READER-ERROR", e.message));
                }
            }
        },
        _ => Err(it.error("not an input stream")),
    }
}

/// The next character of an input stream, taken or only looked at; `None` at
/// the end of the input.
fn next_char(it: &mut Interp, s: &Stream, take: bool) -> LResult<Option<char>> {
    match &s.kind {
        StreamKind::StringIn(state) => {
            let mut st = state.borrow_mut();
            let c = st.0[st.1..].chars().next();
            if take && let Some(c) = c {
                st.1 += c.len_utf8();
            }
            Ok(c)
        }
        StreamKind::Stdin(buf) | StreamKind::PipeIn(_, buf) => {
            if buf.borrow().is_empty() {
                let mut line = String::new();
                if let Ok(n) = read_more(s, &mut line)
                    && n > 0
                {
                    buf.borrow_mut().push_str(&line);
                }
            }
            let mut pending = buf.borrow_mut();
            let c = pending.chars().next();
            if take && let Some(c) = c {
                pending.drain(..c.len_utf8());
            }
            Ok(c)
        }
        _ => Err(it.error("not an input stream")),
    }
}

/// `read-char` and `peek-char`: (&optional stream eof-error-p eof-value recursive-p)
fn read_char(it: &mut Interp, a: &[Raw], take: bool) -> LResult<Val> {
    let s = stream_arg(it, a.first().copied(), Symbol::intern("*STANDARD-INPUT*"))?;
    let eof_error = a.len() < 2 || a[1] != NIL;
    match next_char(it, &s, take)? {
        Some(c) => Ok(Val::char(c)),
        None if eof_error => Err(it.err("END-OF-FILE", "end of file")),
        None => Ok(if a.len() > 2 { v(a[2]) } else { Val::NIL }),
    }
}

fn p_read(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let s = stream_arg(it, a.first().copied(), Symbol::intern("*STANDARD-INPUT*"))?;
    let eof_error = a.len() < 2 || a[1] != NIL;
    match read_form(it, &s)? {
        Some(form) => Ok(form),
        None if eof_error => Err(it.err("END-OF-FILE", "end of file")),
        None => Ok(if a.len() > 2 { v(a[2]) } else { Val::NIL }),
    }
}

fn p_read_line(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let s = stream_arg(it, a.first().copied(), Symbol::intern("*STANDARD-INPUT*"))?;
    let eof_error = a.len() < 2 || a[1] != NIL;
    let line = match &s.kind {
        StreamKind::StringIn(state) => {
            let mut st = state.borrow_mut();
            if st.1 >= st.0.len() {
                None
            } else {
                let rest = &st.0[st.1..];
                let (line, used) = match rest.find('\n') {
                    Some(i) => (rest[..i].to_string(), i + 1),
                    None => (rest.to_string(), rest.len()),
                };
                st.1 += used;
                Some(line)
            }
        }
        StreamKind::Stdin(buf) | StreamKind::PipeIn(_, buf) => {
            let mut pending = std::mem::take(&mut *buf.borrow_mut());
            if !pending.contains('\n') {
                let mut more = String::new();
                let _ = read_more(&s, &mut more);
                pending.push_str(&more);
            }
            if pending.is_empty() {
                None
            } else {
                match pending.find('\n') {
                    Some(i) => {
                        *buf.borrow_mut() = pending[i + 1..].to_string();
                        Some(pending[..i].to_string())
                    }
                    None => Some(pending),
                }
            }
        }
        _ => return Err(it.error("not an input stream")),
    };
    match line {
        Some(l) => Ok(it.values2(Val::string(l), Val::NIL)),
        None if eof_error => Err(it.err("END-OF-FILE", "end of file")),
        None => {
            let eof = if a.len() > 2 { v(a[2]) } else { Val::NIL };
            Ok(it.values2(eof, Val::t()))
        }
    }
}

fn expand_path(path: &str) -> String {
    if let Some(rest) = path.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return format!("{home}/{rest}");
    }
    path.to_string()
}

fn p_load(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let path = expand_path(&string_designator(it, a[0])?);
    let truename = Symbol::intern("*LOAD-TRUENAME*");
    let pathname = Symbol::intern("*LOAD-PATHNAME*");
    let full = std::fs::canonicalize(&path).map(|p| p.to_string_lossy().into_owned()).unwrap_or(path.clone());
    let old_t = std::mem::replace(&mut it.cell(truename).value, Val::string(full.clone()));
    let old_p = std::mem::replace(&mut it.cell(pathname).value, Val::string(full));
    let r = it.load_file(&path);
    it.cell(truename).value = old_t;
    it.cell(pathname).value = old_p;
    r
}

// ----- child processes: the part of UIOP that `:workers` needs

/// What `uiop:launch-program` returns.
pub struct ProcessInfo {
    child: RefCell<std::process::Child>,
    input: Val,
    output: Val,
}

fn process_arg(it: &mut Interp, r: Raw) -> LResult<Rc<ProcessInfo>> {
    match v(r).as_any::<ProcessInfo>() {
        Some(p) => Ok(p),
        None => Err(it.type_error(r, "PROCESS-INFO")),
    }
}

/// `(uiop:launch-program command &key input output error-output)`: start a
/// program without waiting for it.  `:stream` connects a stream of the
/// process to this one, T shares ours, NIL is the null device.
fn p_launch_program(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    use std::process::{Command, Stdio};
    let command = v(a[0]);
    let mut cmd = if command.is_cons() {
        let mut words = Vec::new();
        for word in command.iter() {
            words.push(string_of(it, word.raw())?.to_string());
        }
        let mut cmd = Command::new(&words[0]);
        cmd.args(&words[1..]);
        cmd
    } else {
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c").arg(string_of(it, a[0])?);
        cmd
    };
    let stream = Val::keyword("STREAM").raw();
    let mode = |it: &mut Interp, key: &str| -> LResult<(Stdio, bool)> {
        let spec = key_arg(a, 1, Symbol::keyword(key)).unwrap_or(NIL);
        if spec == stream {
            Ok((Stdio::piped(), true))
        } else if spec == NIL {
            Ok((Stdio::null(), false))
        } else if spec == Val::t().raw() || spec == Val::keyword("INTERACTIVE").raw() {
            Ok((Stdio::inherit(), false))
        } else {
            Err(it.error(format!("LAUNCH-PROGRAM: unsupported :{} {}", key, crate::printer::raw_to_string(spec, true))))
        }
    };
    let (stdin, piped_in) = mode(it, "INPUT")?;
    let (stdout, piped_out) = mode(it, "OUTPUT")?;
    let (stderr, _) = mode(it, "ERROR-OUTPUT")?;
    cmd.stdin(stdin).stdout(stdout).stderr(stderr);
    flush_all(it);
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => return Err(it.error(format!("LAUNCH-PROGRAM: cannot run {}: {}", crate::printer::raw_to_string(a[0], true), e))),
    };
    let input = match (piped_in, child.stdin.take()) {
        (true, Some(pipe)) => new_stream(StreamKind::PipeOut(RefCell::new(Some(pipe)))),
        _ => Val::NIL,
    };
    let output = match (piped_out, child.stdout.take()) {
        (true, Some(pipe)) => {
            new_stream(StreamKind::PipeIn(RefCell::new(Some(std::io::BufReader::new(pipe))), RefCell::new(String::new())))
        }
        _ => Val::NIL,
    };
    Ok(Val::any(Rc::new(ProcessInfo { child: RefCell::new(child), input, output }), "PROCESS-INFO"))
}

fn close_process_streams(p: &ProcessInfo) {
    for stream in [&p.input, &p.output] {
        if let Some(s) = stream.as_any::<Stream>() {
            match &s.kind {
                StreamKind::PipeOut(pipe) => drop(pipe.borrow_mut().take()),
                StreamKind::PipeIn(pipe, _) => drop(pipe.borrow_mut().take()),
                _ => {}
            }
        }
    }
}

/// `(uiop:wait-process process)`: its exit code.
fn p_wait_process(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let p = process_arg(it, a[0])?;
    let status = p.child.borrow_mut().wait();
    match status {
        Ok(status) => Ok(match status.code() {
            Some(code) => Val::fixnum(code as i64),
            None => {
                #[cfg(unix)]
                {
                    use std::os::unix::process::ExitStatusExt;
                    // UIOP's convention for a process killed by a signal.
                    Val::fixnum(128 + status.signal().unwrap_or(0) as i64)
                }
                #[cfg(not(unix))]
                {
                    Val::NIL
                }
            }
        }),
        Err(e) => Err(it.error(format!("WAIT-PROCESS: {e}"))),
    }
}

pub static PRIMS: &[Prim] = &[
    prim!("LAUNCH-PROGRAM", 1, MANY, p_launch_program),
    prim!("PROCESS-INFO-INPUT", 1, 1, |it, a| Ok(process_arg(it, a[0])?.input.clone())),
    prim!("PROCESS-INFO-OUTPUT", 1, 1, |it, a| Ok(process_arg(it, a[0])?.output.clone())),
    prim!("PROCESS-INFO-PID", 1, 1, |it, a| Ok(Val::fixnum(process_arg(it, a[0])?.child.borrow().id() as i64))),
    prim!("PROCESS-ALIVE-P", 1, 1, |it, a| {
        let p = process_arg(it, a[0])?;
        let alive = matches!(p.child.borrow_mut().try_wait(), Ok(None));
        ok_bool(alive)
    }),
    prim!("WAIT-PROCESS", 1, 1, p_wait_process),
    prim!("TERMINATE-PROCESS", 1, MANY, |it, a| {
        let p = process_arg(it, a[0])?;
        let _ = p.child.borrow_mut().kill();
        Ok(Val::NIL)
    }),
    prim!("CLOSE-STREAMS", 1, 1, |it, a| {
        let p = process_arg(it, a[0])?;
        close_process_streams(&p);
        Ok(Val::NIL)
    }),
    prim!("FORMAT", 2, MANY, p_format),
    prim!("PRIN1", 1, 2, |it, a| {
        let stream = stream_object(it, a.get(1).copied())?;
        crate::pprint::print(it, &stream, &v(a[0]), true)?;
        Ok(v(a[0]))
    }),
    prim!("PRINC", 1, 2, |it, a| {
        let stream = stream_object(it, a.get(1).copied())?;
        crate::pprint::print(it, &stream, &v(a[0]), false)?;
        Ok(v(a[0]))
    }),
    prim!("PRINT", 1, 2, |it, a| {
        let stream = stream_object(it, a.get(1).copied())?;
        let s = out_arg(it, a, 1)?;
        write_stream(&s, "\n");
        crate::pprint::print(it, &stream, &v(a[0]), true)?;
        write_stream(&s, " ");
        Ok(v(a[0]))
    }),
    prim!("PPRINT", 1, 2, |it, a| {
        let stream = stream_object(it, a.get(1).copied())?;
        let s = out_arg(it, a, 1)?;
        write_stream(&s, "\n");
        let pretty = Symbol::intern("*PRINT-PRETTY*");
        crate::pprint::with_variable(it, pretty, Val::t(), |it| crate::pprint::print(it, &stream, &v(a[0]), true))?;
        Ok(it.set_values(vec![]))
    }),
    prim!("WRITE", 1, MANY, |it, a| {
        let stream = stream_object(it, key_arg(a, 1, kws().stream))?;
        write_with_keys(it, &stream, a, 1)?;
        Ok(v(a[0]))
    }),
    prim!("PPRINT-NEWLINE", 1, 2, |it, a| {
        let kind = newline_kind(it, a[0])?;
        let stream = stream_object(it, a.get(1).copied())?;
        crate::pprint::pprint_newline(it, &stream, kind);
        Ok(Val::NIL)
    }),
    prim!("PPRINT-INDENT", 2, 3, |it, a| {
        let current = is_symbol(a[0]) && raw_symbol(a[0]).name() == "CURRENT";
        let amount = v(a[1]).to_num().map(|n| n.to_f64().trunc() as i64).unwrap_or(0);
        let stream = stream_object(it, a.get(2).copied())?;
        crate::pprint::pprint_indent(it, &stream, current, amount);
        Ok(Val::NIL)
    }),
    prim!("PPRINT-TAB", 3, 4, |it, a| {
        let kind = if is_symbol(a[0]) { raw_symbol(a[0]).name() } else { "" };
        let (section, relative) = match kind {
            "LINE" => (false, false),
            "LINE-RELATIVE" => (false, true),
            "SECTION" => (true, false),
            "SECTION-RELATIVE" => (true, true),
            _ => return Err(it.type_error(a[0], "(MEMBER :LINE :SECTION :LINE-RELATIVE :SECTION-RELATIVE)")),
        };
        let colnum = v(a[1]).as_fixnum().unwrap_or(0).max(0) as usize;
        let colinc = v(a[2]).as_fixnum().unwrap_or(0).max(0) as usize;
        let stream = stream_object(it, a.get(3).copied())?;
        crate::pprint::pprint_tab(it, &stream, section, relative, colnum, colinc);
        Ok(Val::NIL)
    }),
    prim!("PPRINT-FILL", 2, 4, |it, a| pprint_list(it, a, crate::pprint::Newline::Fill, false)),
    prim!("PPRINT-LINEAR", 2, 4, |it, a| pprint_list(it, a, crate::pprint::Newline::Linear, false)),
    prim!("PPRINT-TABULAR", 2, 5, |it, a| pprint_list(it, a, crate::pprint::Newline::Fill, true)),
    prim!("TERPRI", 0, 1, |it, a| {
        let s = out_arg(it, a, 0)?;
        write_stream(&s, "\n");
        Ok(Val::NIL)
    }),
    prim!("FRESH-LINE", 0, 1, |it, a| {
        let s = out_arg(it, a, 0)?;
        if stream_column(&s) != Some(0) {
            write_stream(&s, "\n");
            return Ok(Val::t());
        }
        Ok(Val::NIL)
    }),
    prim!("WRITE-STRING", 1, MANY, |it, a| {
        let s = out_arg(it, a, 1)?;
        write_stream(&s, string_of(it, a[0])?);
        Ok(v(a[0]))
    }),
    prim!("WRITE-LINE", 1, MANY, |it, a| {
        let s = out_arg(it, a, 1)?;
        write_stream(&s, string_of(it, a[0])?);
        write_stream(&s, "\n");
        Ok(v(a[0]))
    }),
    prim!("WRITE-CHAR", 1, 2, |it, a| {
        let s = out_arg(it, a, 1)?;
        match v(a[0]).as_char() {
            Some(c) => write_stream(&s, &c.to_string()),
            None => return Err(it.type_error(a[0], "CHARACTER")),
        }
        Ok(v(a[0]))
    }),
    prim!("FINISH-OUTPUT", 0, 1, |it, a| {
        let s = out_arg(it, a, 0)?;
        flush_stream(&s);
        Ok(Val::NIL)
    }),
    prim!("FORCE-OUTPUT", 0, 1, |it, a| {
        let s = out_arg(it, a, 0)?;
        flush_stream(&s);
        Ok(Val::NIL)
    }),
    prim!("CLEAR-OUTPUT", 0, 1, |_, _| Ok(Val::NIL)),
    // What the user typed after a prompt ended the line.
    prim!("%RESET-OUTPUT-COLUMN", 0, 1, |it, a| {
        let s = out_arg(it, a, 0)?;
        s.col.set(0);
        Ok(Val::NIL)
    }),
    prim!("PRIN1-TO-STRING", 1, 1, |it, a| Ok(Val::string(crate::pprint::to_string(it, &v(a[0]), true)?))),
    prim!("PRINC-TO-STRING", 1, 1, |it, a| Ok(Val::string(crate::pprint::to_string(it, &v(a[0]), false)?))),
    prim!("WRITE-TO-STRING", 1, MANY, |it, a| {
        let stream = make_string_output_stream();
        write_with_keys(it, &stream, a, 1)?;
        Ok(Val::string(take_string_output(&stream)))
    }),
    prim!("MAKE-STRING-OUTPUT-STREAM", 0, MANY, |_, _| Ok(make_string_output_stream())),
    prim!("GET-OUTPUT-STREAM-STRING", 1, 1, |_, a| Ok(Val::string(take_string_output(&v(a[0]))))),
    prim!("MAKE-STRING-INPUT-STREAM", 1, 3, |it, a| {
        let text = string_of(it, a[0])?.to_string();
        Ok(new_stream(StreamKind::StringIn(RefCell::new((text, 0)))))
    }),
    prim!("MAKE-BROADCAST-STREAM", 0, MANY, |_, a| Ok(new_stream(StreamKind::Broadcast(a.iter().map(|r| v(*r)).collect())))),
    prim!(pure "STREAMP", 1, 1, |_, a| ok_bool(v(a[0]).as_any::<Stream>().is_some())),
    prim!("READ", 0, 4, p_read),
    prim!("READ-LINE", 0, 4, p_read_line),
    prim!("READ-CHAR", 0, 4, |it, a| read_char(it, a, true)),
    prim!("PEEK-CHAR", 0, 5, |it, a| {
        // (peek-char &optional peek-type stream ...): only a peek-type of NIL.
        let rest = if a.is_empty() { a } else { &a[1..] };
        read_char(it, rest, false)
    }),
    prim!("UNREAD-CHAR", 1, 2, |it, a| {
        let s = stream_arg(it, a.get(1).copied(), Symbol::intern("*STANDARD-INPUT*"))?;
        let Some(c) = v(a[0]).as_char() else {
            return Err(it.type_error(a[0], "CHARACTER"));
        };
        match &s.kind {
            StreamKind::StringIn(state) => {
                let mut st = state.borrow_mut();
                st.1 = st.1.saturating_sub(c.len_utf8());
            }
            StreamKind::Stdin(buf) | StreamKind::PipeIn(_, buf) => buf.borrow_mut().insert(0, c),
            _ => return Err(it.error("not an input stream")),
        }
        Ok(Val::NIL)
    }),
    prim!("READ-FROM-STRING", 1, MANY, |it, a| {
        let text = string_of(it, a[0])?;
        let mut reader = crate::reader::Reader::new(text);
        match reader.read() {
            Ok(Some(form)) => {
                let pos = text[..reader.position()].chars().count();
                Ok(it.values2(form, Val::fixnum(pos as i64)))
            }
            Ok(None) => Err(it.err("END-OF-FILE", "end of file in READ-FROM-STRING")),
            Err(e) => Err(it.err("READER-ERROR", e.message)),
        }
    }),
    prim!("LOAD", 1, MANY, p_load),
    prim!(pure "MERGE-PATHNAMES", 1, 2, |it, a| {
        let name = string_designator(it, a[0])?;
        if a.len() < 2 || a[1] == NIL || name.starts_with('/') {
            return Ok(Val::string(name));
        }
        let base = string_designator(it, a[1])?;
        let dir = match base.rfind('/') {
            Some(i) => &base[..=i],
            None => "",
        };
        Ok(Val::string(format!("{dir}{name}")))
    }),
    prim!(pure "NAMESTRING", 1, 1, |it, a| Ok(Val::string(string_designator(it, a[0])?))),
    prim!("PROBE-FILE", 1, 1, |it, a| {
        let path = expand_path(&string_designator(it, a[0])?);
        Ok(if std::path::Path::new(&path).exists() { Val::string(path) } else { Val::NIL })
    }),
    // uiop:getenv and sb-ext:posix-getenv: the value of an environment
    // variable, or NIL.
    prim!("OPEN", 1, MANY, p_open),
    prim!("CLOSE", 1, MANY, p_close),
    prim!("GETENV", 1, 1, getenv),
    prim!("POSIX-GETENV", 1, 1, getenv),
];

fn getenv(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let name = string_designator(it, a[0])?;
    Ok(match std::env::var(&name) {
        Ok(value) => Val::string(value),
        Err(_) => Val::NIL,
    })
}
