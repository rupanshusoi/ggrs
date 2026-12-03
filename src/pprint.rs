//! The pretty printer: a port of SBCL's (`src/code/pprint.lisp`), so that what
//! is printed with `*print-pretty*` on -- which is the default -- breaks into
//! lines exactly where SBCL breaks it.
//!
//! The first half is the engine: a stream that buffers text together with a
//! queue of layout operations (conditional newlines, indentations, the starts
//! and ends of logical blocks, tabs) and decides line by line which newlines
//! to take.  The second half prints objects through it: lists are laid out by
//! the function SBCL's initial pprint dispatch table picks for them.

use crate::builtins::io::{Stream, StreamKind, make_pretty_stream, write_stream};
use crate::interp::{Interp, LResult, Unwind};
use crate::printer;
use crate::symbol::{Symbol, package, syms};
use crate::value::*;
use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

// ------------------------------------------------------------------ the engine

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Newline {
    Linear,
    Fill,
    Miser,
    Literal,
    Mandatory,
}

#[derive(Clone)]
enum OpKind {
    /// `section_end` is the next newline at this depth or above, once there is one.
    Newline { kind: Newline, depth: usize, section_end: Option<u64> },
    Indentation { current: bool, amount: i64 },
    BlockStart { depth: usize, section_end: Option<u64>, block_end: Option<u64>, prefix: Option<Rc<str>> },
    BlockEnd,
    Tab { section: bool, relative: bool, colnum: usize, colinc: usize },
}

struct Op {
    /// Where in the output the operation stands: a buffer index plus `buffer_offset`.
    posn: i64,
    kind: OpKind,
}

#[derive(Clone, Default)]
struct Block {
    start_column: usize,
    section_column: usize,
    per_line_prefix_end: usize,
    prefix_length: usize,
    section_start_line: usize,
}

pub struct Pretty {
    target: Rc<Stream>,
    line_length: usize,
    miser_width: Option<usize>,
    /// Text that is not written yet.
    buffer: Vec<char>,
    /// Indexes of spaces in `buffer` that stay even at the end of a line.
    significant_spaces: Vec<usize>,
    /// How much text has left the buffer: a position minus this is a buffer index.
    buffer_offset: i64,
    /// The column of the first character of the buffer.
    buffer_start_column: usize,
    line_number: usize,
    /// The logical blocks that are really broken into lines, innermost last.
    blocks: Vec<Block>,
    /// What every new line of the innermost block starts with.
    prefix: Vec<char>,
    queue: VecDeque<Op>,
    /// The number of the operation at the front of the queue.
    first_id: u64,
    /// The block starts that have no end yet, with their suffixes.
    pending: Vec<(u64, Rc<str>)>,
    /// How many tabs are in the queue.
    tabs: usize,
}

impl Pretty {
    pub fn new(target: Rc<Stream>, start_column: usize, line_length: usize, miser_width: Option<usize>) -> Pretty {
        Pretty {
            target,
            line_length,
            miser_width,
            buffer: Vec::with_capacity(128),
            significant_spaces: Vec::new(),
            buffer_offset: 0,
            buffer_start_column: start_column,
            line_number: 0,
            blocks: vec![Block::default()],
            prefix: Vec::new(),
            queue: VecDeque::new(),
            first_id: 0,
            pending: Vec::new(),
            tabs: 0,
        }
    }

    fn posn_index(&self, posn: i64) -> usize {
        (posn - self.buffer_offset).max(0) as usize
    }

    fn posn_column(&self, posn: i64) -> usize {
        self.index_column(self.posn_index(posn))
    }

    fn block(&self) -> &Block {
        self.blocks.last().unwrap()
    }

    /// `pretty-sout`: text, whose line ends are literal newlines.
    pub fn write_str(&mut self, text: &str) {
        let mut rest = text;
        while let Some(i) = rest.find('\n') {
            self.buffer.extend(rest[..i].chars());
            self.enqueue_newline(Newline::Literal);
            rest = &rest[i + 1..];
        }
        self.buffer.extend(rest.chars());
    }

    /// The space written last has to stay if a line ends after it.
    pub fn note_significant_space(&mut self) {
        if !self.buffer.is_empty() {
            self.significant_spaces.push(self.buffer.len() - 1);
        }
    }

    fn enqueue(&mut self, kind: OpKind) -> u64 {
        if let OpKind::Tab { .. } = kind {
            self.tabs += 1;
        }
        let posn = self.buffer.len() as i64 + self.buffer_offset;
        self.queue.push_back(Op { posn, kind });
        self.first_id + self.queue.len() as u64 - 1
    }

    fn pop_front(&mut self) {
        if let Some(op) = self.queue.pop_front() {
            if let OpKind::Tab { .. } = op.kind {
                self.tabs -= 1;
            }
            self.first_id += 1;
        }
    }

    pub fn newline(&mut self, kind: Newline) {
        self.enqueue_newline(kind);
    }

    fn enqueue_newline(&mut self, kind: Newline) {
        let depth = self.pending.len();
        let id = self.enqueue(OpKind::Newline { kind, depth, section_end: None });
        let first = self.first_id;
        for (i, op) in self.queue.iter_mut().enumerate() {
            if first + i as u64 == id {
                continue;
            }
            match &mut op.kind {
                OpKind::Newline { depth: d, section_end, .. } | OpKind::BlockStart { depth: d, section_end, .. }
                    if section_end.is_none() && depth <= *d =>
                {
                    *section_end = Some(id);
                }
                _ => {}
            }
        }
        self.maybe_output(matches!(kind, Newline::Literal | Newline::Mandatory));
    }

    pub fn indent(&mut self, current: bool, amount: i64) {
        self.enqueue(OpKind::Indentation { current, amount });
    }

    pub fn tab(&mut self, section: bool, relative: bool, colnum: usize, colinc: usize) {
        self.enqueue(OpKind::Tab { section, relative, colnum, colinc });
    }

    pub fn start_block(&mut self, prefix: Option<&str>, per_line: bool, suffix: &str) {
        if let Some(p) = prefix {
            self.write_str(p);
        }
        let depth = self.pending.len();
        let prefix = if per_line { prefix.map(Rc::from) } else { None };
        let id = self.enqueue(OpKind::BlockStart { depth, section_end: None, block_end: None, prefix });
        self.pending.push((id, Rc::from(suffix)));
    }

    pub fn end_block(&mut self) {
        let Some((start, suffix)) = self.pending.pop() else {
            return;
        };
        let end = self.enqueue(OpKind::BlockEnd);
        self.write_str(&suffix);
        if start >= self.first_id
            && let Some(op) = self.queue.get_mut((start - self.first_id) as usize)
            && let OpKind::BlockStart { block_end, .. } = &mut op.kind
        {
            *block_end = Some(end);
        }
    }

    fn tab_size(kind: &OpKind, section_start: usize, column: usize) -> usize {
        let OpKind::Tab { section, relative, colnum, colinc } = *kind else {
            return 0;
        };
        let origin = if section { section_start } else { 0 };
        let position = column.saturating_sub(origin);
        if relative {
            let mut colnum = colnum;
            if colinc > 1 {
                let rem = (position + colnum) % colinc;
                if rem != 0 {
                    colnum += colinc - rem;
                }
            }
            colnum
        } else if position < colnum {
            colnum - position
        } else if colinc == 0 {
            0
        } else {
            colinc - (position - colnum) % colinc
        }
    }

    fn index_column(&self, index: usize) -> usize {
        let mut column = self.buffer_start_column;
        if self.tabs > 0 {
            let mut section_start = self.block().section_column;
            let end_posn = index as i64 + self.buffer_offset;
            for op in &self.queue {
                if op.posn >= end_posn {
                    break;
                }
                match op.kind {
                    OpKind::Tab { .. } => {
                        column += Self::tab_size(&op.kind, section_start, column + self.posn_index(op.posn));
                    }
                    OpKind::Newline { .. } | OpKind::BlockStart { .. } => {
                        section_start = column + self.posn_index(op.posn);
                    }
                    _ => {}
                }
            }
        }
        column + index
    }

    /// Put the spaces of the tabs up to operation `through` into the buffer.
    fn expand_tabs(&mut self, through: Option<u64>) {
        if self.tabs == 0 {
            return;
        }
        let mut insertions: Vec<(usize, usize)> = Vec::new();
        let mut additional = 0;
        let mut column = self.buffer_start_column;
        let mut section_start = self.block().section_column;
        for (i, op) in self.queue.iter().enumerate() {
            match op.kind {
                OpKind::Tab { .. } => {
                    let index = self.posn_index(op.posn);
                    let size = Self::tab_size(&op.kind, section_start, column + index);
                    if size != 0 {
                        insertions.push((index, size));
                        additional += size;
                        column += size;
                    }
                }
                OpKind::Newline { .. } | OpKind::BlockStart { .. } => {
                    section_start = column + self.posn_index(op.posn);
                }
                _ => {}
            }
            if Some(self.first_id + i as u64) == through {
                break;
            }
        }
        if insertions.is_empty() {
            return;
        }
        let mut buffer = Vec::with_capacity(self.buffer.len() + additional);
        let mut from = 0;
        for (index, size) in insertions {
            let index = index.min(self.buffer.len());
            buffer.extend_from_slice(&self.buffer[from..index]);
            buffer.extend(std::iter::repeat_n(' ', size));
            from = index;
        }
        buffer.extend_from_slice(&self.buffer[from..]);
        self.buffer = buffer;
        self.buffer_offset -= additional as i64;
    }

    fn misering(&self) -> bool {
        match self.miser_width {
            Some(w) => self.line_length as i64 - self.block().start_column as i64 <= w as i64,
            None => false,
        }
    }

    /// Does the text up to operation `until` fit on the line?  `None`: not known yet.
    fn fits_on_line(&self, until: Option<u64>, force_newlines: bool) -> Option<bool> {
        let available = self.line_length;
        if let Some(id) = until {
            let posn = match self.queue.get(id.saturating_sub(self.first_id) as usize) {
                Some(op) => op.posn,
                None => self.buffer.len() as i64 + self.buffer_offset,
            };
            Some(self.posn_column(posn) <= available)
        } else if force_newlines {
            Some(false)
        } else if self.index_column(self.buffer.len()) > available {
            Some(false)
        } else {
            None
        }
    }

    fn set_indentation(&mut self, column: usize) {
        let block = self.blocks.last_mut().unwrap();
        let current = block.prefix_length;
        let column = column.max(block.per_line_prefix_end);
        if self.prefix.len() < column {
            self.prefix.resize(column, ' ');
        }
        if column > current {
            self.prefix[current..column].fill(' ');
        }
        block.prefix_length = column;
    }

    fn really_start_block(&mut self, column: usize, prefix: Option<Rc<str>>) {
        let previous = self.block().clone();
        self.blocks.push(Block {
            start_column: column,
            section_column: column,
            per_line_prefix_end: previous.per_line_prefix_end,
            prefix_length: previous.prefix_length,
            section_start_line: self.line_number,
        });
        self.set_indentation(column);
        if let Some(prefix) = prefix {
            let chars: Vec<char> = prefix.chars().collect();
            self.blocks.last_mut().unwrap().per_line_prefix_end = column;
            let start = column.saturating_sub(chars.len());
            if self.prefix.len() < column {
                self.prefix.resize(column, ' ');
            }
            let n = column - start;
            self.prefix[start..column].copy_from_slice(&chars[chars.len() - n..]);
        }
    }

    fn really_end_block(&mut self) {
        if self.blocks.len() < 2 {
            return;
        }
        let old = self.blocks.pop().unwrap();
        let new_indent = self.block().prefix_length;
        if new_indent > old.prefix_length {
            if self.prefix.len() < new_indent {
                self.prefix.resize(new_indent, ' ');
            }
            self.prefix[old.prefix_length..new_indent].fill(' ');
        }
    }

    /// Write the line that ends at the newline at `posn`, and start the next one.
    fn output_line(&mut self, kind: Newline, posn: i64) {
        let literal = kind == Newline::Literal;
        let consume = self.posn_index(posn).min(self.buffer.len());
        let print = if literal {
            consume
        } else {
            let mut end = consume;
            while end > 0 && self.buffer[end - 1] == ' ' && !self.significant_spaces.contains(&(end - 1)) {
                end -= 1;
            }
            end
        };
        let mut text: String = self.buffer[..print].iter().collect();
        text.push('\n');
        write_stream(&self.target, &text);
        self.line_number += 1;
        self.buffer_start_column = 0;
        let line_number = self.line_number;
        let block = self.blocks.last_mut().unwrap();
        let prefix_len = if literal { block.per_line_prefix_end } else { block.prefix_length };
        let shift = consume as i64 - prefix_len as i64;
        if self.prefix.len() < prefix_len {
            self.prefix.resize(prefix_len, ' ');
        }
        let mut buffer = Vec::with_capacity(prefix_len + self.buffer.len() - consume + 32);
        buffer.extend_from_slice(&self.prefix[..prefix_len]);
        buffer.extend_from_slice(&self.buffer[consume..]);
        self.buffer = buffer;
        self.buffer_offset += shift;
        if !self.significant_spaces.is_empty() {
            self.significant_spaces =
                self.significant_spaces.iter().filter_map(|x| usize::try_from(*x as i64 - shift).ok()).collect();
        }
        if !literal {
            block.section_column = prefix_len;
            block.section_start_line = line_number;
        }
    }

    /// Decide what can be decided, and write the lines that are complete.
    fn maybe_output(&mut self, force_newlines: bool) -> bool {
        let mut output_anything = false;
        while let Some((posn, next)) = self.queue.front().map(|op| (op.posn, op.kind.clone())) {
            match next {
                OpKind::Newline { kind, section_end, .. } => {
                    let wanted = match kind {
                        Newline::Literal | Newline::Mandatory | Newline::Linear => true,
                        Newline::Miser => self.misering(),
                        Newline::Fill => {
                            if self.misering() || self.line_number > self.block().section_start_line {
                                true
                            } else {
                                match self.fits_on_line(section_end, force_newlines) {
                                    Some(fits) => !fits,
                                    None => break,
                                }
                            }
                        }
                    };
                    if wanted {
                        output_anything = true;
                        self.output_line(kind, posn);
                    }
                }
                OpKind::Indentation { current, amount } => {
                    if !self.misering() {
                        let base = if current { self.posn_column(posn) } else { self.block().start_column };
                        self.set_indentation((base as i64 + amount).max(0) as usize);
                    }
                }
                OpKind::BlockStart { section_end, block_end, prefix, .. } => {
                    match (self.fits_on_line(section_end, force_newlines), block_end) {
                        // The whole block fits: it is just text.
                        (Some(true), Some(end)) => {
                            self.expand_tabs(Some(end));
                            while self.first_id <= end && !self.queue.is_empty() {
                                self.pop_front();
                            }
                            continue;
                        }
                        (Some(false), _) => {
                            let column = self.posn_column(posn);
                            self.really_start_block(column, prefix);
                        }
                        _ => break,
                    }
                }
                OpKind::BlockEnd => self.really_end_block(),
                OpKind::Tab { .. } => self.expand_tabs(Some(self.first_id)),
            }
            self.pop_front();
        }
        output_anything
    }

    /// `force-pretty-output`: everything that is left goes to the target.
    pub fn force_output(&mut self) {
        self.maybe_output(false);
        self.expand_tabs(None);
        let text: String = self.buffer.iter().collect();
        write_stream(&self.target, &text);
        self.buffer_start_column += self.buffer.len();
        self.buffer_offset += self.buffer.len() as i64;
        self.buffer.clear();
        self.significant_spaces.clear();
        while !self.queue.is_empty() {
            self.pop_front();
        }
    }
}

// ------------------------------------------------- which lists are call forms

// In SBCL a symbol names a function only in the packages that see it:
// `flatten` is alexandria's function in a package that uses ALEXANDRIA and
// just a symbol elsewhere.  Here the packages of the implementation are one
// namespace, so what a program sees is approximated by what it did: which
// packages its own packages use, which package it is in, and which symbols it
// wrote with a package prefix.

/// The packages of the table of `pprint_table.rs` whose functions every
/// program sees: COMMON-LISP.
const ALWAYS: u8 = 1;
/// The packages a program used, as a mask.
static USED: AtomicU8 = AtomicU8::new(ALWAYS);
/// Is the base namespace standing for COMMON-LISP-USER at the moment?
static IN_CL_USER: AtomicBool = AtomicBool::new(true);

/// The bit of a package in the masks of `pprint_table.rs`.
fn package_bit(name: &str) -> u8 {
    match name {
        "COMMON-LISP" | "CL" => 1,
        "GGS" | "GGS/COMMON" | "GGS/EQSAT" | "GGS/STOCHASTIC" => 2,
        "ALEXANDRIA" => 4,
        "SERAPEUM" => 8,
        "UIOP" | "UIOP/DRIVER" => 16,
        "GGS/UTIL" => 32,
        "SB-EXT" | "SB-ALIEN" | "SB-DEBUG" | "SB-GRAY" | "SB-PROFILE" => 64,
        _ => 0,
    }
}

/// A program uses the package `name`: SBCL knows its exported functions as
/// functions from then on.
pub fn note_package_use(name: &str) {
    USED.fetch_or(package_bit(name), Ordering::Relaxed);
}

thread_local! {
    /// The symbols a program wrote with a package prefix, and those packages.
    static QUALIFIED: std::cell::RefCell<HashMap<Symbol, u8>> = std::cell::RefCell::new(HashMap::new());
}

/// The reader read `symbol` as `package:name`.
pub fn note_qualified(package: &str, symbol: Symbol) {
    let bit = package_bit(package);
    if bit != 0 {
        QUALIFIED.with(|q| *q.borrow_mut().entry(symbol).or_insert(0) |= bit);
    }
}

/// A program imports `symbol` from the package `from`: if SBCL has a function
/// of that name there, the symbol names it from then on.
pub fn note_import(it: &mut Interp, from: &str, symbol: Symbol) {
    let bit = package_bit(from);
    if let Some(entry) = DISPATCH.with(|d| d.get(&symbol).copied())
        && entry.groups & bit != 0
    {
        it.user_fbound.entry(symbol).or_insert(entry.style);
    }
}

/// `in-package` went to a package of the base called `name`.
pub fn note_in_package(name: &str) {
    IN_CL_USER.store(matches!(name, "COMMON-LISP-USER" | "CL-USER"), Ordering::Relaxed);
}

pub fn in_cl_user() -> bool {
    IN_CL_USER.load(Ordering::Relaxed)
}

pub fn set_in_cl_user(on: bool) {
    IN_CL_USER.store(on, Ordering::Relaxed);
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Magic {
    Lambda,
    Declare,
    Block,
    Flet,
    Quote,
    Backquote(&'static str),
    If,
    Let,
    Progn,
    Progv,
    Setq,
    Tagbody,
    Case,
    Typecase,
    Defun,
    Defmethod,
    Defpackage,
    DestructuringBind,
    Do,
    Dolist,
    Loop,
    Prog2,
    Prog,
}

#[derive(Copy, Clone)]
struct Entry {
    magic: Option<Magic>,
    groups: u8,
    style: i8,
}

const MAGIC_FORMS: &[(&[&str], Magic)] = &[
    (&["LAMBDA"], Magic::Lambda),
    (&["DECLARE", "DECLAIM"], Magic::Declare),
    (
        &[
            "BLOCK",
            "CATCH",
            "RETURN-FROM",
            "THROW",
            "EVAL-WHEN",
            "MULTIPLE-VALUE-CALL",
            "MULTIPLE-VALUE-PROG1",
            "UNWIND-PROTECT",
        ],
        Magic::Block,
    ),
    (&["FLET", "LABELS", "MACROLET"], Magic::Flet),
    (&["FUNCTION", "QUOTE"], Magic::Quote),
    (&["%BACKQUOTE"], Magic::Backquote("`")),
    (&["%UNQUOTE"], Magic::Backquote(",")),
    (&["%UNQUOTE-SPLICING"], Magic::Backquote(",@")),
    (&["IF"], Magic::If),
    (&["LET", "LET*", "SYMBOL-MACROLET"], Magic::Let),
    (&["LOCALLY", "PROGN"], Magic::Progn),
    (&["PROGV"], Magic::Progv),
    (&["SETQ", "PSETQ", "SETF", "PSETF"], Magic::Setq),
    (&["TAGBODY"], Magic::Tagbody),
    (&["CASE", "CCASE", "ECASE"], Magic::Case),
    (&["CTYPECASE", "ETYPECASE", "TYPECASE"], Magic::Typecase),
    (&["DEFCONSTANT", "DEFPARAMETER", "DEFSTRUCT", "DEFVAR"], Magic::Block),
    (&["DEFINE-MODIFY-MACRO", "DEFINE-SETF-EXPANDER", "DEFMACRO", "DEFSETF", "DEFTYPE", "DEFUN"], Magic::Defun),
    (&["DEFMETHOD"], Magic::Defmethod),
    (&["DEFPACKAGE"], Magic::Defpackage),
    (&["DESTRUCTURING-BIND"], Magic::DestructuringBind),
    (&["DO", "DO*"], Magic::Do),
    (&["DO-ALL-SYMBOLS", "DO-EXTERNAL-SYMBOLS", "DO-SYMBOLS", "DOLIST", "DOTIMES"], Magic::Dolist),
    (&["LOOP"], Magic::Loop),
    (&["MULTIPLE-VALUE-BIND", "PROG2"], Magic::Prog2),
    (&["MULTIPLE-VALUE-SETQ", "PROG1", "PPRINT-LOGICAL-BLOCK", "PRINT-UNREADABLE-OBJECT"], Magic::Block),
    (&["PROG", "PROG*"], Magic::Prog),
    (&["STEP", "TIME"], Magic::Progn),
    (&["UNLESS", "WHEN"], Magic::Block),
    (
        &[
            "WITH-COMPILATION-UNIT",
            "WITH-SIMPLE-RESTART",
            "WITH-HASH-TABLE-ITERATOR",
            "WITH-PACKAGE-ITERATOR",
            "WITH-INPUT-FROM-STRING",
            "WITH-OUTPUT-TO-STRING",
            "WITH-OPEN-FILE",
            "WITH-OPEN-STREAM",
        ],
        Magic::Block,
    ),
    (&["WITH-STANDARD-IO-SYNTAX"], Magic::Progn),
];

/// The loop keywords that start a line of their own.
const LOOP_CLAUSES: &[&str] = &[
    "AND", "WITH", "FOR", "INITIALLY", "FINALLY", "DO", "DOING", "COLLECT", "COLLECTING", "APPEND", "APPENDING",
    "NCONC", "NCONCING", "COUNT", "COUNTING", "SUM", "SUMMING", "MAXIMIZE", "MAXIMIZING", "MINIMIZE", "MINIMIZING",
    "IF", "WHEN", "UNLESS", "END", "WHILE", "UNTIL", "REPEAT", "ALWAYS", "NEVER", "THEREIS",
];

#[derive(Copy, Clone)]
struct PSyms {
    print_pretty: Symbol,
    print_escape: Symbol,
    print_right_margin: Symbol,
    print_miser_width: Symbol,
    print_length: Symbol,
    print_level: Symbol,
    print_readably: Symbol,
    kw_in: Symbol,
    format_control: Symbol,
    format_arguments: Symbol,
}

thread_local! {
    static PSYMS: PSyms = PSyms {
        print_pretty: Symbol::intern("*PRINT-PRETTY*"),
        print_escape: Symbol::intern("*PRINT-ESCAPE*"),
        print_right_margin: Symbol::intern("*PRINT-RIGHT-MARGIN*"),
        print_miser_width: Symbol::intern("*PRINT-MISER-WIDTH*"),
        print_length: Symbol::intern("*PRINT-LENGTH*"),
        print_level: Symbol::intern("*PRINT-LEVEL*"),
        print_readably: Symbol::intern("*PRINT-READABLY*"),
        kw_in: Symbol::keyword("IN"),
        format_control: Symbol::intern("FORMAT-CONTROL"),
        format_arguments: Symbol::intern("FORMAT-ARGUMENTS"),
    };
    static DISPATCH: HashMap<Symbol, Entry> = dispatch_table();
    /// How many lists deep the printer is, for `*print-level*`.
    static LEVEL: Cell<usize> = const { Cell::new(0) };
    /// Is `(quote x)` printed as `'x`?  Not inside `declare`.
    static SUGAR: Cell<bool> = const { Cell::new(true) };
}

fn psyms() -> PSyms {
    PSYMS.with(|p| *p)
}

fn dispatch_table() -> HashMap<Symbol, Entry> {
    let mut table = HashMap::new();
    package::in_base(|| {
        for (name, groups, style) in crate::pprint_table::CALL_FORMS {
            table.insert(Symbol::intern(name), Entry { magic: None, groups: *groups, style: *style });
        }
        for (names, magic) in MAGIC_FORMS {
            for name in *names {
                table.entry(Symbol::intern(name)).or_insert(Entry { magic: None, groups: 0, style: -1 }).magic = Some(*magic);
            }
        }
    });
    table
}

/// How SBCL would lay out a list that starts with `s`: by one of the special
/// functions of its dispatch table, as the call of a function or macro (the
/// number is where the macro's `&body` is, or -1), or as plain data.
fn lookup(it: &Interp, s: Symbol) -> (Option<Magic>, Option<i8>) {
    let entry = DISPATCH.with(|d| d.get(&s).copied());
    if let Some(Entry { magic: Some(m), .. }) = entry {
        return (Some(m), None);
    }
    if let Some(style) = it.user_fbound.get(&s) {
        return (None, Some(*style));
    }
    let mut visible = USED.load(Ordering::Relaxed);
    if package::current() == package::BASE {
        // COMMON-LISP-USER uses some packages of SBCL; otherwise this is GGS-USER.
        visible |= if in_cl_user() { 64 } else { 2 };
    }
    visible |= QUALIFIED.with(|q| q.borrow().get(&s).copied().unwrap_or(0));
    match entry {
        Some(e) if e.groups & visible != 0 => (None, Some(e.style)),
        _ => (None, None),
    }
}

/// A symbol as SBCL's `print-symbol-with-prefix` writes it: as seen from a
/// package that it is not accessible in.
pub fn symbol_with_prefix(s: Symbol) -> String {
    let name = printer::without_prefix(s);
    if s.is_keyword() || !s.is_interned() {
        return printer::raw_to_string(Val::sym(s).raw(), true);
    }
    let home = s.package();
    if home == package::BASE {
        let entry = DISPATCH.with(|d| d.get(&s).copied());
        return match entry {
            Some(e) if e.groups & 1 != 0 => format!("COMMON-LISP:{name}"),
            _ if in_cl_user() => format!("COMMON-LISP-USER::{name}"),
            _ => format!("GGS-USER::{name}"),
        };
    }
    let external = matches!(package::find_symbol(home, s.name()), Some((_, package::Status::External)));
    format!("{}{}{}", package::name(home), if external { ":" } else { "::" }, name)
}

/// `macro-indentation`: how many arguments of a macro with this lambda list
/// stand before its `&body`, if it has one.
pub fn macro_indentation(lambda_list: &Val) -> Option<i8> {
    let w = syms();
    let mut n = 0i8;
    let mut cur = lambda_list.raw();
    loop {
        if !is_cons(cur) {
            return if cur == NIL { None } else { Some(n) };
        }
        let head = raw_car(cur);
        if is_symbol(head) && raw_symbol(head) == w.body {
            return Some(n);
        }
        if !(is_symbol(head) && raw_symbol(head) == w.optional) {
            n = n.saturating_add(1);
        }
        cur = raw_cdr(cur);
    }
}

// --------------------------------------------------------- printing on streams

fn stream_of(it: &mut Interp, stream: &Val) -> LResult<Rc<Stream>> {
    match stream.as_any::<Stream>() {
        Some(s) => Ok(s),
        None => Err(it.type_error(stream.raw(), "STREAM")),
    }
}

fn is_pretty(st: &Stream) -> bool {
    matches!(st.kind, StreamKind::Pretty(_))
}

fn engine<R>(st: &Stream, f: impl FnOnce(&mut Pretty) -> R) -> Option<R> {
    match &st.kind {
        StreamKind::Pretty(p) => Some(f(&mut p.borrow_mut())),
        _ => None,
    }
}

/// Run `f` with a pretty stream for `stream`: `stream` itself if it is one.
pub fn with_pretty_stream(
    it: &mut Interp,
    stream: &Val,
    f: impl FnOnce(&mut Interp, &Val) -> LResult<()>,
) -> LResult<()> {
    let st = stream_of(it, stream)?;
    if is_pretty(&st) {
        return f(it, stream);
    }
    let p = psyms();
    let margin = match it.cell(p.print_right_margin).value.as_fixnum() {
        Some(n) if n >= 0 => n as usize,
        _ => 80,
    };
    let miser = it.cell(p.print_miser_width).value.as_fixnum().map(|n| n.max(0) as usize);
    let start = st.col.get();
    let pretty = make_pretty_stream(Pretty::new(st, start, margin, miser));
    f(it, &pretty)?;
    if let Some(ps) = pretty.as_any::<Stream>() {
        engine(&ps, |p| p.force_output());
    }
    Ok(())
}

pub fn start_logical_block(stream: &Val, prefix: &str, per_line: bool, suffix: &str) {
    if let Some(st) = stream.as_any::<Stream>() {
        engine(&st, |p| p.start_block(Some(prefix), per_line, suffix));
    }
}

pub fn end_logical_block(stream: &Val) {
    if let Some(st) = stream.as_any::<Stream>() {
        engine(&st, |p| p.end_block());
    }
}

/// `descend-into`: one list deeper, unless `*print-level*` is reached.
pub fn enter_level(it: &mut Interp) -> bool {
    let p = psyms();
    if let Some(limit) = it.cell(p.print_level).value.as_fixnum()
        && !it.cell(p.print_readably).value.truthy()
        && LEVEL.with(|l| l.get()) as i64 >= limit
    {
        return false;
    }
    LEVEL.with(|l| l.set(l.get() + 1));
    true
}

pub fn leave_level() {
    LEVEL.with(|l| l.set(l.get().saturating_sub(1)));
}

fn pretty_on(it: &mut Interp) -> bool {
    it.cell(psyms().print_pretty).value.truthy()
}

/// `pprint-newline`; nothing happens on a stream that is not a pretty stream.
pub fn pprint_newline(it: &mut Interp, stream: &Val, kind: Newline) {
    if pretty_on(it)
        && let Some(st) = stream.as_any::<Stream>()
    {
        engine(&st, |p| p.newline(kind));
    }
}

pub fn pprint_indent(it: &mut Interp, stream: &Val, current: bool, amount: i64) {
    if pretty_on(it)
        && let Some(st) = stream.as_any::<Stream>()
    {
        engine(&st, |p| p.indent(current, amount));
    }
}

pub fn pprint_tab(it: &mut Interp, stream: &Val, section: bool, relative: bool, colnum: usize, colinc: usize) {
    if pretty_on(it)
        && let Some(st) = stream.as_any::<Stream>()
    {
        engine(&st, |p| p.tab(section, relative, colnum, colinc));
    }
}

/// Run `f` with `*print-escape*` bound to `escape`.
pub fn with_escape<R>(it: &mut Interp, escape: bool, f: impl FnOnce(&mut Interp) -> R) -> R {
    with_variable(it, psyms().print_escape, if escape { Val::t() } else { Val::NIL }, f)
}

pub fn with_variable<R>(it: &mut Interp, variable: Symbol, value: Val, f: impl FnOnce(&mut Interp) -> R) -> R {
    let old = std::mem::replace(&mut it.cell(variable).value, value);
    let r = f(it);
    it.cell(variable).value = old;
    r
}

/// Is this an object that the pretty printer lays out?
fn has_layout(r: Raw) -> bool {
    if is_cons(r) {
        return true;
    }
    match payload(r) {
        Some(Payload::Vector(_)) => true,
        Some(Payload::Any(rc, _)) => rc.is::<crate::builtins::structs::StructInstance>(),
        _ => false,
    }
}

fn is_condition(r: Raw) -> bool {
    matches!(payload(r), Some(Payload::Cond(_)))
}

/// `output-object`: print `obj` as `*print-escape*` and `*print-pretty*` say.
pub fn output_object(it: &mut Interp, stream: &Val, obj: &Val) -> LResult<()> {
    let p = psyms();
    let escape = it.cell(p.print_escape).value.truthy();
    let r = obj.raw();
    let layout = has_layout(r);
    if !layout && (escape || !is_condition(r)) {
        let st = stream_of(it, stream)?;
        write_flat(&st, r, escape);
        return Ok(());
    }
    if !layout {
        return print_condition(it, stream, obj);
    }
    if !pretty_on(it) {
        let st = stream_of(it, stream)?;
        let text = printer::without_sugar(|| printer::raw_to_string(r, escape));
        write_stream(&st, &text);
        return Ok(());
    }
    with_pretty_stream(it, stream, |it, pretty| {
        let mut cx = Cx::new(it, pretty)?;
        cx.write(r)
    })
}

fn write_flat(st: &Stream, r: Raw, escape: bool) {
    write_stream(st, &printer::raw_to_string(r, escape));
    if escape && is_char(r) && char_value(r) == ' ' {
        engine(st, |p| p.note_significant_space());
    }
}

/// Print `obj` with `*print-escape*` bound to `escape`: `prin1` or `princ`.
pub fn print(it: &mut Interp, stream: &Val, obj: &Val, escape: bool) -> LResult<()> {
    let r = obj.raw();
    if !has_layout(r) && (escape || !is_condition(r)) {
        let st = stream_of(it, stream)?;
        write_flat(&st, r, escape);
        return Ok(());
    }
    with_escape(it, escape, |it| output_object(it, stream, obj))
}

/// `prin1-to-string` and `princ-to-string`.
pub fn to_string(it: &mut Interp, obj: &Val, escape: bool) -> LResult<String> {
    let r = obj.raw();
    if !has_layout(r) && (escape || !is_condition(r)) {
        return Ok(printer::raw_to_string(r, escape));
    }
    let stream = crate::builtins::io::make_string_output_stream();
    print(it, &stream, obj, escape)?;
    Ok(crate::builtins::io::take_string_output(&stream))
}

/// A condition printed for people: its report writes to the stream itself, so
/// that what it prints is laid out where it ends up.
fn print_condition(it: &mut Interp, stream: &Val, cond: &Val) -> LResult<()> {
    let st = stream_of(it, stream)?;
    let Some(Payload::Cond(c)) = cond.payload() else {
        write_stream(&st, &printer::princ_to_string(cond));
        return Ok(());
    };
    if let Some(report) = crate::builtins::control::condition_report(it, c.ctype) {
        return match report.as_str() {
            Some(s) => {
                write_stream(&st, s);
                Ok(())
            }
            None => it.apply(&report, &[cond.clone(), stream.clone()]).map(|_| ()),
        };
    }
    let p = psyms();
    let slot = |name: Symbol| c.slots.borrow().iter().find(|(n, _)| *n == name).map(|(_, x)| x.clone());
    if let Some(control) = slot(p.format_control)
        && let Some(text) = control.as_str()
    {
        let args = slot(p.format_arguments).map(|a| a.to_vec()).unwrap_or_default();
        return crate::builtins::format::format_stream(it, stream, text, &args);
    }
    write_stream(&st, &c.message.borrow());
    Ok(())
}

// ------------------------------------------------------------ laying out lists

/// How the body of a logical block ends early.
enum Exit {
    /// The list is exhausted, or `*print-length*` is reached.
    Done,
    Unwind(Unwind),
}

impl From<Unwind> for Exit {
    fn from(u: Unwind) -> Exit {
        Exit::Unwind(u)
    }
}

type B<T> = Result<T, Exit>;

/// The list a logical block prints, for `pprint-pop`.
struct Pop {
    list: Raw,
    count: usize,
}

impl Pop {
    fn exhausted(&self) -> bool {
        self.list == NIL
    }

    /// `pprint-exit-if-list-exhausted`
    fn more(&self) -> B<()> {
        if self.list == NIL { Err(Exit::Done) } else { Ok(()) }
    }

    /// `pprint-pop`
    fn pop(&mut self, cx: &mut Cx) -> B<Raw> {
        if !is_cons(self.list) && self.list != NIL {
            cx.out(". ");
            cx.write(self.list)?;
            return Err(Exit::Done);
        }
        if cx.length == Some(self.count) {
            cx.out("...");
            return Err(Exit::Done);
        }
        self.count += 1;
        if self.list == NIL {
            return Ok(NIL);
        }
        let x = raw_car(self.list);
        self.list = raw_cdr(self.list);
        Ok(x)
    }

    /// `pprint-pop` in a block without a list: only `*print-length*` counts.
    fn count(&mut self, cx: &mut Cx) -> B<()> {
        if cx.length == Some(self.count) {
            cx.out("...");
            return Err(Exit::Done);
        }
        self.count += 1;
        Ok(())
    }
}

struct Cx<'a> {
    it: &'a mut Interp,
    /// The pretty stream, as the object Lisp code gets.
    stream: Val,
    st: Rc<Stream>,
    escape: bool,
    length: Option<usize>,
}

impl<'a> Cx<'a> {
    fn new(it: &'a mut Interp, stream: &Val) -> LResult<Cx<'a>> {
        let p = psyms();
        let st = stream_of(it, stream)?;
        let escape = it.cell(p.print_escape).value.truthy();
        let readably = it.cell(p.print_readably).value.truthy();
        let length = match it.cell(p.print_length).value.as_fixnum() {
            Some(n) if !readably => Some(n.max(0) as usize),
            _ => None,
        };
        Ok(Cx { it, stream: stream.clone(), st, escape, length })
    }

    fn out(&mut self, text: &str) {
        engine(&self.st, |p| p.write_str(text));
    }

    fn newline(&mut self, kind: Newline) {
        engine(&self.st, |p| p.newline(kind));
    }

    fn indent_block(&mut self, amount: i64) {
        engine(&self.st, |p| p.indent(false, amount));
    }

    fn indent_current(&mut self, amount: i64) {
        engine(&self.st, |p| p.indent(true, amount));
    }

    /// `pprint-logical-block` around a list: what is not a list is just printed.
    fn block(&mut self, list: Raw, prefix: &str, suffix: &str, body: impl FnOnce(&mut Cx, &mut Pop) -> B<()>) -> LResult<()> {
        if !is_cons(list) && list != NIL {
            return self.write(list);
        }
        self.block_of(list, prefix, suffix, body)
    }

    fn block_of(&mut self, list: Raw, prefix: &str, suffix: &str, body: impl FnOnce(&mut Cx, &mut Pop) -> B<()>) -> LResult<()> {
        if !enter_level(self.it) {
            self.out("#");
            return Ok(());
        }
        engine(&self.st, |p| p.start_block(Some(prefix), false, suffix));
        let mut pop = Pop { list, count: 0 };
        let r = body(self, &mut pop);
        engine(&self.st, |p| p.end_block());
        leave_level();
        match r {
            Err(Exit::Unwind(u)) => Err(u),
            _ => Ok(()),
        }
    }

    /// Lay a list out by a format control, as SBCL's own functions do.
    fn format(&mut self, control: &str, list: Raw) -> LResult<()> {
        crate::builtins::format::format_stream(self.it, &self.stream, control, &[Val::from_borrowed(list)])
    }

    fn write(&mut self, r: Raw) -> LResult<()> {
        if is_cons(r) {
            return self.cons(r);
        }
        match payload(r) {
            Some(Payload::Vector(items)) => {
                let items: Vec<Val> = items.borrow().clone();
                self.block_of(NIL, "#(", ")", |cx, pop| {
                    for (i, item) in items.iter().enumerate() {
                        if i != 0 {
                            cx.out(" ");
                            cx.newline(Newline::Fill);
                        }
                        pop.count(cx)?;
                        cx.write(item.raw())?;
                    }
                    Ok(())
                })
            }
            Some(Payload::Any(rc, _)) if rc.is::<crate::builtins::structs::StructInstance>() => {
                let Some(instance) = crate::builtins::structs::instance(r) else {
                    return Ok(());
                };
                let name = printer::raw_to_string(Val::sym(instance.info.name).raw(), self.escape);
                let slots: Vec<(Symbol, Val)> =
                    instance.info.slots.iter().copied().zip(instance.slots.borrow().iter().cloned()).collect();
                self.block_of(NIL, "#S(", ")", |cx, pop| {
                    cx.out(&name);
                    if slots.is_empty() {
                        return Ok(());
                    }
                    cx.out(" ");
                    cx.newline(Newline::Linear);
                    let last = slots.len() - 1;
                    for (i, (slot, value)) in slots.iter().enumerate() {
                        pop.count(cx)?;
                        cx.out(":");
                        cx.out(slot.name());
                        cx.out(" ");
                        cx.newline(Newline::Miser);
                        cx.write(value.raw())?;
                        if i != last {
                            cx.out(" ");
                            cx.newline(Newline::Linear);
                        }
                    }
                    Ok(())
                })
            }
            Some(Payload::Cond(_)) if !self.escape => print_condition(self.it, &self.stream.clone(), &Val::from_borrowed(r)),
            _ => {
                write_flat(&self.st, r, self.escape);
                Ok(())
            }
        }
    }

    fn cons(&mut self, r: Raw) -> LResult<()> {
        let head = raw_car(r);
        if is_symbol(head) {
            match lookup(self.it, raw_symbol(head)) {
                (Some(magic), _) => return self.magic(magic, r),
                (None, Some(style)) => return self.call_form(r, style),
                _ => {}
            }
        }
        self.fill(r, true)
    }

    /// `pprint-fill`
    fn fill(&mut self, list: Raw, parens: bool) -> LResult<()> {
        self.separated(list, parens, Newline::Fill, None)
    }

    /// `pprint-linear`
    fn linear(&mut self, list: Raw, parens: bool) -> LResult<()> {
        self.separated(list, parens, Newline::Linear, None)
    }

    /// `pprint-fill`, `pprint-linear` and `pprint-tabular`
    fn separated(&mut self, list: Raw, parens: bool, kind: Newline, tab: Option<usize>) -> LResult<()> {
        let (prefix, suffix) = if parens { ("(", ")") } else { ("", "") };
        self.block(list, prefix, suffix, |cx, pop| {
            pop.more()?;
            loop {
                let x = pop.pop(cx)?;
                cx.write(x)?;
                pop.more()?;
                cx.out(" ");
                if let Some(size) = tab {
                    engine(&cx.st, |p| p.tab(true, true, 0, size));
                }
                cx.newline(kind);
            }
        })
    }

    /// `pprint-fun-call`: "~:<~^~W~^ ~:_~:I~@{~W~^ ~:_~}~:>"
    fn fun_call(&mut self, list: Raw, between: Newline) -> LResult<()> {
        self.block(list, "(", ")", |cx, pop| {
            pop.more()?;
            let head = pop.pop(cx)?;
            cx.write(head)?;
            pop.more()?;
            cx.out(" ");
            cx.newline(Newline::Fill);
            cx.indent_current(0);
            while !pop.exhausted() {
                let x = pop.pop(cx)?;
                cx.write(x)?;
                pop.more()?;
                cx.out(" ");
                cx.newline(between);
            }
            Ok(())
        })
    }

    /// `pprint-call-form`: a macro with a `&body` gets its body indented by one
    /// and every form of it on a line of its own.
    fn call_form(&mut self, list: Raw, style: i8) -> LResult<()> {
        if style < 0 {
            return self.fun_call(list, Newline::Fill);
        }
        self.block(list, "(", ")", |cx, pop| {
            let head = pop.pop(cx)?;
            cx.write(head)?;
            pop.more()?;
            cx.out(" ");
            for indent in 0..style {
                if indent != 0 {
                    cx.indent_block(3);
                    cx.newline(Newline::Mandatory);
                }
                let x = pop.pop(cx)?;
                cx.write(x)?;
                pop.more()?;
            }
            cx.indent_block(1);
            cx.newline(Newline::Mandatory);
            loop {
                let x = pop.pop(cx)?;
                cx.write(x)?;
                pop.more()?;
                cx.newline(Newline::Mandatory);
            }
        })
    }

    /// `pprint-tagbody-guts`
    fn tagbody_guts(&mut self, pop: &mut Pop) -> B<()> {
        loop {
            pop.more()?;
            self.out(" ");
            let x = pop.pop(self)?;
            self.indent_block(if is_cons(x) { 1 } else { 0 });
            self.newline(Newline::Linear);
            self.write(x)?;
        }
    }

    /// `pprint-lambda-list`
    fn lambda_list(&mut self, list: Raw) -> LResult<()> {
        #[derive(Copy, Clone, PartialEq)]
        enum State {
            Required,
            Optional,
            Key,
        }
        let w = syms();
        self.block(list, "(", ")", |cx, pop| {
            let mut state = State::Required;
            let mut first = true;
            loop {
                pop.more()?;
                if !first {
                    cx.out(" ");
                }
                let arg = pop.pop(cx)?;
                let keyword = if is_symbol(arg) { Some(raw_symbol(arg)) } else { None };
                if keyword == Some(w.optional) || keyword == Some(w.aux) {
                    state = State::Optional;
                    cx.newline(Newline::Linear);
                } else if keyword == Some(w.rest) || keyword == Some(w.body) {
                    state = State::Required;
                    cx.newline(Newline::Linear);
                } else if keyword == Some(w.key) {
                    state = State::Key;
                    cx.newline(Newline::Linear);
                } else {
                    cx.newline(Newline::Fill);
                }
                match state {
                    State::Required => cx.linear(arg, true)?,
                    State::Optional | State::Key => cx.block(arg, "(", ")", |cx, pop| {
                        pop.more()?;
                        let x = pop.pop(cx)?;
                        if state == State::Key {
                            cx.fill(x, true)?;
                        } else {
                            cx.write(x)?;
                        }
                        loop {
                            pop.more()?;
                            cx.out(" ");
                            cx.newline(Newline::Linear);
                            let x = pop.pop(cx)?;
                            cx.write(x)?;
                        }
                    })?,
                }
                first = false;
            }
        })
    }

    fn magic(&mut self, magic: Magic, list: Raw) -> LResult<()> {
        let rest = raw_cdr(list);
        match magic {
            Magic::Lambda => self.format("~:<~^~W~^~3I ~:_~/pprint-lambda-list/~1I~@{ ~_~W~}~:>", list),
            Magic::Declare => {
                let old = SUGAR.with(|s| s.replace(false));
                let r = self.fun_call(list, Newline::Mandatory);
                SUGAR.with(|s| s.set(old));
                r
            }
            Magic::Block => self.format("~:<~^~W~^~3I ~:_~W~1I~@{ ~_~W~}~:>", list),
            Magic::Flet => {
                // Not the function names (flet foo :in bar).
                let third = if is_cons(rest) && is_cons(raw_cdr(rest)) { Some(raw_car(raw_cdr(rest))) } else { None };
                match third {
                    Some(x) if !(is_symbol(x) && raw_symbol(x) == psyms().kw_in) => self.format(
                        "~:<~^~W~^ ~@_~:<~@{~:<~^~W~^~3I ~:_~/pprint-lambda-list/~1I~:@_~@{~W~^ ~_~}~:>~^ ~_~}~:>~1I~@:_~@{~W~^ ~_~}~:>",
                        list,
                    ),
                    _ => self.block(list, "(", ")", |cx, pop| {
                        pop.more()?;
                        let x = pop.pop(cx)?;
                        cx.write(x)?;
                        loop {
                            pop.more()?;
                            cx.out(" ");
                            let x = pop.pop(cx)?;
                            cx.write(x)?;
                        }
                    }),
                }
            }
            Magic::Quote => {
                if is_cons(rest) && raw_cdr(rest) == NIL && SUGAR.with(|s| s.get()) {
                    let function = raw_symbol(raw_car(list)) == syms().function;
                    self.out(if function { "#'" } else { "'" });
                    return self.write(raw_car(rest));
                }
                self.fill(list, true)
            }
            Magic::Backquote(sigil) => {
                if is_cons(rest) && raw_cdr(rest) == NIL {
                    self.out(sigil);
                    return self.write(raw_car(rest));
                }
                self.fill(list, true)
            }
            Magic::If => self.format("~:<~^~W~^ ~:I~W~^ ~:@_~@{~W~^ ~:@_~}~:>", list),
            Magic::Let => {
                self.format("~:<~^~W~^ ~@_~:<~@{~:<~^~W~@{ ~_~W~}~:>~^ ~_~}~:>~1I~^~:@_~@{~W~^ ~_~}~:>", list)
            }
            Magic::Progn => self.linear(list, true),
            Magic::Progv => self.format("~:<~^~W~^~3I ~_~W~^ ~_~W~^~1I~@{ ~_~W~}~:>", list),
            Magic::Prog2 => self.format("~:<~^~W~^~3I ~:_~W~^ ~_~W~^~1I~@{ ~_~W~}~:>", list),
            Magic::Setq => self.block(list, "(", ")", |cx, pop| {
                pop.more()?;
                let x = pop.pop(cx)?;
                cx.write(x)?;
                pop.more()?;
                cx.out(" ");
                if !is_cons(rest) && rest != NIL {
                    cx.out(". ");
                }
                cx.newline(Newline::Miser);
                cx.block(rest, "", "", |cx, pop| {
                    loop {
                        cx.indent_block(2);
                        let x = pop.pop(cx)?;
                        cx.write(x)?;
                        pop.more()?;
                        cx.out(" ");
                        cx.newline(Newline::Fill);
                        cx.indent_block(0);
                        let x = pop.pop(cx)?;
                        cx.write(x)?;
                        pop.more()?;
                        cx.out(" ");
                        cx.newline(Newline::Mandatory);
                    }
                })?;
                Ok(())
            }),
            Magic::Tagbody => self.block(list, "(", ")", |cx, pop| {
                pop.more()?;
                let x = pop.pop(cx)?;
                cx.write(x)?;
                cx.tagbody_guts(pop)
            }),
            Magic::Case => {
                self.format("~:<~^~W~^ ~3I~:_~W~1I~@{ ~_~:<~^~:/pprint-fill/~^~@{ ~_~W~}~:>~}~:>", list)
            }
            Magic::Typecase => self.format("~:<~^~W~^ ~3I~:_~W~1I~@{ ~_~:<~^~W~^~@{ ~_~W~}~:>~}~:>", list),
            Magic::Defun => self.format("~:<~^~W~^ ~@_~:I~W~^ ~:_~/pprint-lambda-list/~1I~@{ ~_~W~}~:>", list),
            Magic::Defmethod => {
                let third_is_list = is_cons(rest) && is_cons(raw_cdr(rest)) && is_cons(raw_car(raw_cdr(rest)));
                if third_is_list {
                    self.format("~:<~^~W~^ ~@_~:I~W~^ ~:_~/pprint-lambda-list/~1I~@{ ~_~W~}~:>", list)
                } else {
                    self.format("~:<~^~W~^ ~@_~:I~W~^ ~W~^ ~:_~/pprint-lambda-list/~1I~@{ ~_~W~}~:>", list)
                }
            }
            Magic::Defpackage => {
                self.format("~:<~W~^ ~3I~:_~W~^~1I~@{~:@_~:<~^~W~^ ~:I~@_~@{~W~^ ~_~}~:>~}~:>", list)
            }
            Magic::DestructuringBind => {
                self.format("~:<~^~W~^~3I ~_~:/pprint-lambda-list/~^ ~_~W~^~1I~@{ ~_~W~}~:>", list)
            }
            Magic::Do => self.block(list, "(", ")", |cx, pop| {
                pop.more()?;
                let x = pop.pop(cx)?;
                cx.write(x)?;
                pop.more()?;
                cx.out(" ");
                cx.indent_current(0);
                let bindings = pop.pop(cx)?;
                cx.format("~:<~@{~:<~^~W~^ ~@_~:I~W~@{ ~_~W~}~:>~^~:@_~}~:>", bindings)?;
                pop.more()?;
                cx.out(" ");
                cx.newline(Newline::Linear);
                let end = pop.pop(cx)?;
                cx.linear(end, true)?;
                cx.tagbody_guts(pop)
            }),
            Magic::Dolist => self.block(list, "(", ")", |cx, pop| {
                pop.more()?;
                let x = pop.pop(cx)?;
                cx.write(x)?;
                pop.more()?;
                cx.indent_block(3);
                cx.out(" ");
                cx.newline(Newline::Fill);
                let spec = pop.pop(cx)?;
                cx.format("~:<~^~W~^ ~:_~:I~W~@{ ~_~W~}~:>", spec)?;
                cx.tagbody_guts(pop)
            }),
            Magic::Prog => self.block(list, "(", ")", |cx, pop| {
                pop.more()?;
                let x = pop.pop(cx)?;
                cx.write(x)?;
                pop.more()?;
                cx.out(" ");
                cx.newline(Newline::Miser);
                let bindings = pop.pop(cx)?;
                cx.fill(bindings, true)?;
                cx.tagbody_guts(pop)
            }),
            Magic::Loop => {
                if !is_cons(rest) || is_cons(raw_car(rest)) {
                    return self.fun_call(list, Newline::Mandatory);
                }
                self.block(list, "(", ")", |cx, pop| {
                    let x = pop.pop(cx)?;
                    cx.write(x)?;
                    pop.more()?;
                    cx.out(" ");
                    cx.indent_current(0);
                    let x = pop.pop(cx)?;
                    cx.write(x)?;
                    pop.more()?;
                    cx.out(" ");
                    loop {
                        let thing = pop.pop(cx)?;
                        if is_symbol(thing) && LOOP_CLAUSES.contains(&raw_symbol(thing).name()) {
                            cx.newline(Newline::Mandatory);
                        }
                        cx.write(thing)?;
                        pop.more()?;
                        cx.out(" ");
                    }
                })
            }
        }
    }
}

/// `pprint-fill`, `pprint-linear` and `pprint-tabular` as functions on a stream.
pub fn pprint_list(it: &mut Interp, stream: &Val, list: &Val, parens: bool, kind: Newline, tab: Option<usize>) -> LResult<()> {
    with_pretty_stream(it, stream, |it, pretty| {
        let mut cx = Cx::new(it, pretty)?;
        cx.separated(list.raw(), parens, kind, tab)
    })
}

pub fn pprint_lambda_list(it: &mut Interp, stream: &Val, list: &Val) -> LResult<()> {
    with_pretty_stream(it, stream, |it, pretty| {
        let mut cx = Cx::new(it, pretty)?;
        cx.lambda_list(list.raw())
    })
}
