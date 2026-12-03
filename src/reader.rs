//! S-expression reader for the subset of Common Lisp syntax the textual
//! interface needs.  Symbols are upcased as with the standard readtable and
//! package prefixes are dropped (see `symbol.rs`).

use crate::number::parse_number;
use crate::symbol::{Symbol, package, syms};
use crate::value::{ListBuilder, Val};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct ReadError {
    pub message: String,
    pub position: usize,
    /// True when the input ended inside a form (a REPL can ask for more input).
    pub incomplete: bool,
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "read error at offset {}: {}", self.position, self.message)
    }
}

pub struct Reader<'a> {
    src: &'a [u8],
    text: &'a str,
    pos: usize,
    labels: HashMap<u64, Val>,
}

type R<T> = Result<T, ReadError>;

fn is_whitespace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0c)
}

fn is_terminating(c: u8) -> bool {
    is_whitespace(c) || matches!(c, b'(' | b')' | b'\'' | b'`' | b',' | b';' | b'"')
}

impl<'a> Reader<'a> {
    pub fn new(text: &'a str) -> Reader<'a> {
        Reader { src: text.as_bytes(), text, pos: 0, labels: HashMap::new() }
    }
    pub fn position(&self) -> usize {
        self.pos
    }
    fn err<T>(&self, message: impl Into<String>) -> R<T> {
        Err(ReadError { message: message.into(), position: self.pos, incomplete: false })
    }
    fn eof<T>(&self, what: &str) -> R<T> {
        Err(ReadError { message: format!("end of input {what}"), position: self.pos, incomplete: true })
    }
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn skip_ws(&mut self) -> R<()> {
        loop {
            match self.peek() {
                Some(c) if is_whitespace(c) => self.pos += 1,
                Some(b';') => {
                    while let Some(c) = self.peek() {
                        if c == b'\n' {
                            break;
                        }
                        self.pos += 1;
                    }
                }
                Some(b'#') if self.src.get(self.pos + 1) == Some(&b'|') => {
                    self.pos += 2;
                    let mut depth = 1;
                    while depth > 0 {
                        match (self.peek(), self.src.get(self.pos + 1)) {
                            (Some(b'|'), Some(b'#')) => {
                                depth -= 1;
                                self.pos += 2;
                            }
                            (Some(b'#'), Some(b'|')) => {
                                depth += 1;
                                self.pos += 2;
                            }
                            (Some(_), _) => self.pos += 1,
                            (None, _) => return self.eof("inside #| comment"),
                        }
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    /// Read the next form; `Ok(None)` at end of input.
    pub fn read(&mut self) -> R<Option<Val>> {
        loop {
            self.skip_ws()?;
            if self.peek().is_none() {
                return Ok(None);
            }
            // A form may read as nothing (`#+nil x`), in which case keep going.
            if let Some(v) = self.read_form()? {
                return Ok(Some(v));
            }
        }
    }

    fn read_required(&mut self, what: &str) -> R<Val> {
        loop {
            self.skip_ws()?;
            if self.peek().is_none() {
                return self.eof(what);
            }
            if let Some(v) = self.read_form()? {
                return Ok(v);
            }
        }
    }

    fn wrap(&mut self, head: Symbol, what: &str) -> R<Option<Val>> {
        let form = self.read_required(what)?;
        Ok(Some(Val::list(&[Val::sym(head), form])))
    }

    /// Read one form.  Returns `Ok(None)` when the syntax produced no object.
    fn read_form(&mut self) -> R<Option<Val>> {
        let c = match self.peek() {
            Some(c) => c,
            None => return self.eof("while reading a form"),
        };
        match c {
            b'(' => {
                self.pos += 1;
                self.read_list().map(Some)
            }
            b')' => self.err("unmatched close parenthesis"),
            b'\'' => {
                self.pos += 1;
                self.wrap(syms().quote, "after '")
            }
            b'`' => {
                self.pos += 1;
                self.wrap(syms().backquote, "after `")
            }
            b',' => {
                self.pos += 1;
                if self.peek() == Some(b'@') {
                    self.pos += 1;
                    self.wrap(syms().unquote_splicing, "after ,@")
                } else {
                    self.wrap(syms().unquote, "after ,")
                }
            }
            b'"' => {
                self.pos += 1;
                self.read_string().map(Some)
            }
            b'#' => self.read_dispatch(),
            _ => self.read_token().map(Some),
        }
    }

    fn read_list(&mut self) -> R<Val> {
        let mut b = ListBuilder::new();
        loop {
            self.skip_ws()?;
            match self.peek() {
                None => return self.eof("inside a list"),
                Some(b')') => {
                    self.pos += 1;
                    return Ok(b.finish());
                }
                Some(b'.')
                    if self.src.get(self.pos + 1).is_none_or(|c| is_terminating(*c)) && !b.is_empty() =>
                {
                    self.pos += 1;
                    let tail = self.read_required("after dot")?;
                    self.skip_ws()?;
                    if self.peek() != Some(b')') {
                        return if self.peek().is_none() {
                            self.eof("inside a dotted list")
                        } else {
                            self.err("more than one object follows . in list")
                        };
                    }
                    self.pos += 1;
                    return Ok(b.finish_with(tail));
                }
                Some(_) => {
                    if let Some(v) = self.read_form()? {
                        b.push(v);
                    }
                }
            }
        }
    }

    fn read_string(&mut self) -> R<Val> {
        let mut out = Vec::new();
        loop {
            match self.peek() {
                None => return self.eof("inside a string"),
                Some(b'"') => {
                    self.pos += 1;
                    break;
                }
                Some(b'\\') => {
                    self.pos += 1;
                    match self.peek() {
                        None => return self.eof("inside a string"),
                        Some(c) => {
                            out.push(c);
                            self.pos += 1;
                        }
                    }
                }
                Some(c) => {
                    out.push(c);
                    self.pos += 1;
                }
            }
        }
        Ok(Val::string(String::from_utf8_lossy(&out).into_owned()))
    }

    fn read_dispatch(&mut self) -> R<Option<Val>> {
        let start = self.pos;
        self.pos += 1;
        // optional numeric argument
        let mut num: Option<u64> = None;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                num = Some(num.unwrap_or(0) * 10 + (c - b'0') as u64);
                self.pos += 1;
            } else {
                break;
            }
        }
        let c = match self.peek() {
            Some(c) => c,
            None => return self.eof("after #"),
        };
        self.pos += 1;
        match c {
            b'\'' => self.wrap(syms().function, "after #'"),
            b'(' => {
                let list = self.read_list()?;
                Ok(Some(Val::vector(list.to_vec())))
            }
            b':' => {
                let (name, _) = self.token_text()?;
                Ok(Some(Val::sym(Symbol::uninterned(&name))))
            }
            b'\\' => {
                // character: take one char, then any following constituent chars form a name
                let rest = &self.text[self.pos..];
                let first = match rest.chars().next() {
                    Some(c) => c,
                    None => return self.eof("after #\\"),
                };
                self.pos += first.len_utf8();
                let name_start = self.pos;
                while let Some(c) = self.peek() {
                    if is_terminating(c) {
                        break;
                    }
                    self.pos += 1;
                }
                let extra = &self.text[name_start..self.pos];
                if extra.is_empty() {
                    return Ok(Some(Val::char(first)));
                }
                let name = format!("{first}{extra}").to_ascii_uppercase();
                let ch = match name.as_str() {
                    "SPACE" => ' ',
                    "NEWLINE" | "LINEFEED" => '\n',
                    "TAB" => '\t',
                    "RETURN" => '\r',
                    "NUL" | "NULL" => '\0',
                    "BACKSPACE" => '\u{8}',
                    "PAGE" => '\u{c}',
                    "RUBOUT" | "DELETE" => '\u{7f}',
                    "ESCAPE" | "ESC" => '\u{1b}',
                    _ => return self.err(format!("unrecognized character name: {name}")),
                };
                Ok(Some(Val::char(ch)))
            }
            b'+' | b'-' => {
                let feature = self.read_required("after #+")?;
                let present = feature_p(&feature);
                let form_start = self.pos;
                let form = self.read_required("after feature expression")?;
                let _ = form_start;
                if present == (c == b'+') { Ok(Some(form)) } else { Ok(None) }
            }
            b'=' => {
                let label = num.unwrap_or(0);
                let form = self.read_required("after #n=")?;
                self.labels.insert(label, form.clone());
                Ok(Some(form))
            }
            b'#' => match self.labels.get(&num.unwrap_or(0)) {
                Some(v) => Ok(Some(v.clone())),
                None => self.err("reference to undefined label"),
            },
            b'.' => self.err("#. (read-time evaluation) is not supported"),
            b'<' => self.err("unreadable object #<...>"),
            _ => {
                self.pos = start;
                self.err(format!("unsupported dispatch macro character #{}", c as char))
            }
        }
    }

    /// Read a token; returns the text with case folded and whether any character was escaped.
    fn token_text(&mut self) -> R<(String, bool)> {
        let mut out = String::new();
        let mut escaped = false;
        let mut in_bars = false;
        loop {
            let rest = &self.text[self.pos..];
            let c = match rest.chars().next() {
                Some(c) => c,
                None => {
                    if in_bars {
                        return self.eof("inside |...|");
                    }
                    break;
                }
            };
            if in_bars {
                self.pos += c.len_utf8();
                if c == '|' {
                    in_bars = false;
                } else if c == '\\' {
                    match self.text[self.pos..].chars().next() {
                        Some(n) => {
                            out.push(n);
                            self.pos += n.len_utf8();
                        }
                        None => return self.eof("after \\"),
                    }
                } else {
                    out.push(c);
                }
                continue;
            }
            if c.is_ascii() && is_terminating(c as u8) {
                break;
            }
            self.pos += c.len_utf8();
            match c {
                '|' => {
                    in_bars = true;
                    escaped = true;
                }
                '\\' => {
                    escaped = true;
                    match self.text[self.pos..].chars().next() {
                        Some(n) => {
                            out.push(n);
                            self.pos += n.len_utf8();
                        }
                        None => return self.eof("after \\"),
                    }
                }
                _ => out.extend(c.to_uppercase()),
            }
        }
        Ok((out, escaped))
    }

    fn read_token(&mut self) -> R<Val> {
        let start = self.pos;
        let (text, escaped) = self.token_text()?;
        if text.is_empty() && !escaped {
            self.pos = start;
            return self.err("unexpected character");
        }
        if !escaped {
            if let Some(n) = parse_number(&text) {
                return Ok(Val::from_num(n));
            }
            if text.chars().all(|c| c == '.') {
                return self.err("dot context error");
            }
        }
        // Package prefix: everything up to the last run of colons.  A token that
        // *starts* with a colon is a keyword.
        if let Some(stripped) = text.strip_prefix(':') {
            return Ok(Val::keyword(stripped));
        }
        if !escaped {
            if let Some(idx) = text.rfind(':') {
                let name = &text[idx + 1..];
                let pkg = text[..idx].trim_end_matches(':');
                if pkg == "KEYWORD" {
                    return Ok(Val::keyword(name));
                }
                let id = package::resolve(pkg, package::current());
                let symbol = package::intern(id, name);
                if id == package::BASE {
                    crate::pprint::note_qualified(pkg, symbol);
                }
                return Ok(Val::sym(symbol));
            }
        }
        Ok(Val::sym(package::intern(package::current(), &text)))
    }
}

/// `*features*` of this implementation.
fn feature_p(expr: &Val) -> bool {
    if let Some(s) = expr.as_symbol() {
        return matches!(s.name(), "GGS-RUST" | "RUST-GGS" | "X86-64" | "64-BIT" | "COMMON-LISP" | "ANSI-CL");
    }
    if expr.is_cons() {
        let head = expr.car();
        let args = expr.cdr();
        return match head.as_symbol().map(|s| s.name()) {
            Some("OR") => args.iter().any(|a| feature_p(&a)),
            Some("AND") => args.iter().all(|a| feature_p(&a)),
            Some("NOT") => !feature_p(&args.car()),
            _ => false,
        };
    }
    false
}

/// Read every form in `text`.
pub fn read_all(text: &str) -> Result<Vec<Val>, ReadError> {
    let mut r = Reader::new(text);
    let mut out = Vec::new();
    while let Some(v) = r.read()? {
        out.push(v);
    }
    Ok(out)
}

/// Read exactly one form.
pub fn read_one(text: &str) -> Result<Val, ReadError> {
    let mut r = Reader::new(text);
    match r.read()? {
        Some(v) => Ok(v),
        None => Err(ReadError { message: "end of input".into(), position: text.len(), incomplete: true }),
    }
}
