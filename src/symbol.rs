//! Symbols.
//!
//! Symbols are interned process-wide and never freed, so a symbol is a plain
//! pointer that can be compared and shared across threads.
//!
//! # Packages
//!
//! Everything the implementation defines lives in one namespace, the *base*:
//! it stands for `COMMON-LISP`, `COMMON-LISP-USER`, the packages of ggs and
//! those of the libraries ggs is written with, so `ggs/util:var-p`, `cl:car`
//! and a bare `car` typed in `CL-USER` all read as the same symbols.  A
//! package a program defines (`defpackage`, `uiop:define-package`) is a
//! namespace of its own that inherits every symbol of the base, the way a
//! package that uses those packages would inherit their exports; see
//! [`package`].
//!
//! The mutable state of a symbol (value, function, property list) is *not*
//! stored here but in each interpreter, indexed by [`Symbol::id`], so separate
//! interpreters do not see each other's definitions.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{OnceLock, RwLock};

#[repr(C, align(16))]
pub struct SymbolData {
    pub name: Box<str>,
    pub id: u32,
    pub keyword: bool,
    pub interned: bool,
    /// The home package: 0 for the base.
    pub package: u32,
}

#[derive(Copy, Clone)]
pub struct Symbol(&'static SymbolData);

unsafe impl Send for Symbol {}
unsafe impl Sync for Symbol {}

impl PartialEq for Symbol {
    #[inline(always)]
    fn eq(&self, o: &Symbol) -> bool {
        std::ptr::eq(self.0, o.0)
    }
}
impl Eq for Symbol {}
impl std::hash::Hash for Symbol {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.0.id.hash(h)
    }
}
impl std::fmt::Debug for Symbol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}", if self.0.keyword { ":" } else { "" }, self.0.name)
    }
}

struct Table {
    plain: HashMap<Box<str>, Symbol>,
    keywords: HashMap<Box<str>, Symbol>,
    /// The packages programs define; `packages[i - 1]` has the id `i`.
    packages: Vec<package::Package>,
    package_names: HashMap<Box<str>, u32>,
}

static NEXT_ID: AtomicU32 = AtomicU32::new(0);
static GENSYM_COUNTER: AtomicU32 = AtomicU32::new(1);

fn table() -> &'static RwLock<Table> {
    static TABLE: OnceLock<RwLock<Table>> = OnceLock::new();
    TABLE.get_or_init(|| {
        RwLock::new(Table {
            plain: HashMap::new(),
            keywords: HashMap::new(),
            packages: Vec::new(),
            package_names: HashMap::new(),
        })
    })
}

fn make(name: &str, keyword: bool, interned: bool) -> Symbol {
    make_in(name, keyword, interned, 0)
}

fn make_in(name: &str, keyword: bool, interned: bool, package: u32) -> Symbol {
    let data = Box::new(SymbolData {
        name: name.into(),
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        keyword,
        interned,
        package,
    });
    Symbol(Box::leak(data))
}

impl Symbol {
    /// Intern `name` exactly as given (no case conversion).
    pub fn intern(name: &str) -> Symbol {
        if let Some(s) = table().read().unwrap().plain.get(name) {
            return *s;
        }
        let mut t = table().write().unwrap();
        if let Some(s) = t.plain.get(name) {
            return *s;
        }
        let s = make(name, false, true);
        t.plain.insert(name.into(), s);
        s
    }
    pub fn keyword(name: &str) -> Symbol {
        if let Some(s) = table().read().unwrap().keywords.get(name) {
            return *s;
        }
        let mut t = table().write().unwrap();
        if let Some(s) = t.keywords.get(name) {
            return *s;
        }
        let s = make(name, true, true);
        t.keywords.insert(name.into(), s);
        s
    }
    /// A fresh uninterned symbol with exactly this name.
    pub fn uninterned(name: &str) -> Symbol {
        make(name, false, false)
    }
    /// Like `gensym`: a fresh uninterned symbol named `prefix` followed by a counter.
    pub fn gensym(prefix: &str) -> Symbol {
        let n = GENSYM_COUNTER.fetch_add(1, Ordering::Relaxed);
        make(&format!("{prefix}{n}"), false, false)
    }
    pub fn nil() -> Symbol {
        static NIL: OnceLock<Symbol> = OnceLock::new();
        *NIL.get_or_init(|| Symbol::intern("NIL"))
    }
    pub fn t() -> Symbol {
        static T: OnceLock<Symbol> = OnceLock::new();
        *T.get_or_init(|| Symbol::intern("T"))
    }
    #[inline(always)]
    pub fn is_nil(self) -> bool {
        self == Symbol::nil()
    }
    #[inline(always)]
    pub fn name(self) -> &'static str {
        &self.0.name
    }
    #[inline(always)]
    pub fn id(self) -> usize {
        self.0.id as usize
    }
    pub fn is_keyword(self) -> bool {
        self.0.keyword
    }
    pub fn is_interned(self) -> bool {
        self.0.interned
    }
    /// The home package of an interned symbol that is not a keyword: 0 for the base.
    #[inline(always)]
    pub fn package(self) -> u32 {
        self.0.package
    }
    #[inline(always)]
    pub fn as_ptr(self) -> *const SymbolData {
        self.0
    }
    #[inline(always)]
    pub fn from_ptr(p: *const SymbolData) -> Symbol {
        Symbol(unsafe { &*p })
    }
    /// Pattern variable: a symbol whose name starts with `?`.
    pub fn is_var(self) -> bool {
        !self.0.keyword && self.0.name.starts_with('?')
    }
    /// Sequence variable: a symbol whose name starts with `??`.
    pub fn is_seq_var(self) -> bool {
        !self.0.keyword && self.0.name.starts_with("??")
    }
}

/// Declares a struct of frequently used symbols, interned once.
macro_rules! well_known {
    ($($field:ident = $name:expr),* $(,)?) => {
        pub struct Syms { $(pub $field: Symbol),* }
        pub fn syms() -> &'static Syms {
            static S: OnceLock<Syms> = OnceLock::new();
            S.get_or_init(|| Syms { $($field: Symbol::intern($name)),* })
        }
    };
}

well_known! {
    quote = "QUOTE", function = "FUNCTION", backquote = "%BACKQUOTE", unquote = "%UNQUOTE",
    unquote_splicing = "%UNQUOTE-SPLICING", lambda = "LAMBDA", progn = "PROGN", if_ = "IF",
    let_ = "LET", let_star = "LET*", setq = "SETQ", declare = "DECLARE", the = "THE",
    block = "BLOCK", return_from = "RETURN-FROM", locally = "LOCALLY",
    symbol_macrolet = "SYMBOL-MACROLET", when = "WHEN", unless = "UNLESS", and = "AND", or = "OR",
    not = "NOT", otherwise = "OTHERWISE", optional = "&OPTIONAL", rest = "&REST", body = "&BODY",
    key = "&KEY", aux = "&AUX", whole = "&WHOLE", environment = "&ENVIRONMENT",
    allow_other_keys = "&ALLOW-OTHER-KEYS", type_ = "TYPE", ignore = "IGNORE",
    ignorable = "IGNORABLE", special = "SPECIAL", optimize = "OPTIMIZE", list = "LIST",
    list_star = "LIST*", append = "APPEND", cons = "CONS", funcall = "FUNCALL", apply = "APPLY",
    setf = "SETF", values = "VALUES", nil_block = "NIL", error = "ERROR", warning = "WARNING",
    term = "TERM", yield_rewrite = "YIELD-REWRITE", get_analysis_data = "GET-ANALYSIS-DATA",
    rules = "RULES", analysis = "ANALYSIS", integer = "INTEGER", fixnum = "FIXNUM",
    single_float = "SINGLE-FLOAT", star = "*", eql = "EQL", member = "MEMBER", satisfies = "SATISFIES",
    dynamic_extent = "DYNAMIC-EXTENT", inline = "INLINE", notinline = "NOTINLINE", ftype = "FTYPE",
    case = "CASE", cond = "COND", egraph_var = "*EGRAPH*", random_state_var = "*RANDOM-STATE*",
    package_var = "*PACKAGE*", standard_output = "*STANDARD-OUTPUT*", error_output = "*ERROR-OUTPUT*",
    enode_merge = "ENODE-MERGE",
}

/// The packages a program defines.
pub mod package {
    use super::{Symbol, make_in, table};
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicU32, Ordering};

    /// The id of the base, which is not a `Package`.
    pub const BASE: u32 = 0;

    pub struct Package {
        pub(super) name: Box<str>,
        nicknames: Vec<Box<str>>,
        /// The symbols present in the package: its own and the imported ones.
        own: HashMap<Box<str>, Symbol>,
        external: HashSet<u32>,
        uses: Vec<u32>,
        local_nicknames: Vec<(Box<str>, Box<str>)>,
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    pub enum Status {
        Internal,
        External,
        Inherited,
    }

    /// The names of the base: the packages of the implementation.
    const BASE_NAMES: &[&str] = &[
        "COMMON-LISP",
        "CL",
        "COMMON-LISP-USER",
        "CL-USER",
        "GGS",
        "GGS-USER",
        "GGS/COMMON",
        "GGS/UTIL",
        "GGS/STOCHASTIC",
        "GGS/EQSAT",
        "ALEXANDRIA",
        "SERAPEUM",
        "UIOP",
        "BIND",
        "METABANG-BIND",
        "LINEAR-PROGRAMMING",
        "FLOAT-FEATURES",
        "BORDEAUX-THREADS",
        "BT",
        "SB-EXT",
        "SB-INT",
        "SB-KERNEL",
    ];

    static CURRENT: AtomicU32 = AtomicU32::new(BASE);

    /// The package `*package*` holds, as far as reading and printing go.
    #[inline]
    pub fn current() -> u32 {
        CURRENT.load(Ordering::Relaxed)
    }

    pub fn set_current(id: u32) {
        CURRENT.store(id, Ordering::Relaxed);
    }

    /// Run `f` reading and printing in the base, whatever `*package*` is.
    pub fn in_base<T>(f: impl FnOnce() -> T) -> T {
        let saved = current();
        set_current(BASE);
        let r = f();
        set_current(saved);
        r
    }

    pub fn is_base_name(name: &str) -> bool {
        BASE_NAMES.contains(&name)
    }

    /// A package of the program, by name or nickname.
    pub fn find(name: &str) -> Option<u32> {
        table().read().unwrap().package_names.get(name).copied()
    }

    /// The package a prefix written in `from` stands for.  A name that no
    /// package of the program has is taken for one of the base.
    pub fn resolve(name: &str, from: u32) -> u32 {
        let t = table().read().unwrap();
        let mut name = name;
        if from != BASE
            && let Some(p) = t.packages.get(from as usize - 1)
            && let Some((_, target)) = p.local_nicknames.iter().find(|(nick, _)| &**nick == name)
        {
            name = target;
        }
        t.package_names.get(name).copied().unwrap_or(BASE)
    }

    /// The package of this name, made if there is none.  A name of the base
    /// gives the base.
    pub fn ensure(name: &str) -> u32 {
        if is_base_name(name) {
            return BASE;
        }
        let mut t = table().write().unwrap();
        if let Some(id) = t.package_names.get(name) {
            return *id;
        }
        t.packages.push(Package {
            name: name.into(),
            nicknames: Vec::new(),
            own: HashMap::new(),
            external: HashSet::new(),
            uses: Vec::new(),
            local_nicknames: Vec::new(),
        });
        let id = t.packages.len() as u32;
        t.package_names.insert(name.into(), id);
        id
    }

    pub fn add_nickname(id: u32, nick: &str) {
        if id == BASE || is_base_name(nick) {
            return;
        }
        let mut t = table().write().unwrap();
        if t.package_names.contains_key(nick) {
            return;
        }
        t.package_names.insert(nick.into(), id);
        t.packages[id as usize - 1].nicknames.push(nick.into());
    }

    pub fn add_local_nickname(id: u32, nick: &str, target: &str) {
        if id == BASE {
            return;
        }
        let mut t = table().write().unwrap();
        let p = &mut t.packages[id as usize - 1];
        p.local_nicknames.retain(|(n, _)| &**n != nick);
        p.local_nicknames.push((nick.into(), target.into()));
    }

    pub fn name(id: u32) -> String {
        if id == BASE {
            return "COMMON-LISP-USER".into();
        }
        table().read().unwrap().packages[id as usize - 1].name.to_string()
    }

    pub fn nicknames(id: u32) -> Vec<String> {
        if id == BASE {
            return vec!["CL-USER".into()];
        }
        table().read().unwrap().packages[id as usize - 1].nicknames.iter().map(|n| n.to_string()).collect()
    }

    pub fn use_list(id: u32) -> Vec<u32> {
        if id == BASE {
            return Vec::new();
        }
        let mut uses = vec![BASE];
        uses.extend(table().read().unwrap().packages[id as usize - 1].uses.iter().copied());
        uses
    }

    pub fn all() -> Vec<u32> {
        (0..=table().read().unwrap().packages.len() as u32).collect()
    }

    fn lookup(t: &super::Table, id: u32, name: &str) -> Option<(Symbol, Status)> {
        if id == BASE {
            return t.plain.get(name).map(|s| (*s, Status::External));
        }
        let p = &t.packages[id as usize - 1];
        if let Some(s) = p.own.get(name) {
            let status = if p.external.contains(&(s.id() as u32)) { Status::External } else { Status::Internal };
            return Some((*s, status));
        }
        if let Some(s) = t.plain.get(name) {
            return Some((*s, Status::Inherited));
        }
        for used in &p.uses {
            let q = &t.packages[*used as usize - 1];
            if let Some(s) = q.own.get(name)
                && q.external.contains(&(s.id() as u32))
            {
                return Some((*s, Status::Inherited));
            }
        }
        None
    }

    /// `find-symbol`
    pub fn find_symbol(id: u32, name: &str) -> Option<(Symbol, Status)> {
        lookup(&table().read().unwrap(), id, name)
    }

    /// `intern`: the symbol of this name accessible in the package, made in
    /// it if there is none.
    pub fn intern(id: u32, name: &str) -> Symbol {
        if id == BASE {
            return Symbol::intern(name);
        }
        if let Some((s, _)) = find_symbol(id, name) {
            return s;
        }
        let mut t = table().write().unwrap();
        if let Some((s, _)) = lookup(&t, id, name) {
            return s;
        }
        let s = make_in(name, false, true, id);
        t.packages[id as usize - 1].own.insert(name.into(), s);
        s
    }

    /// `shadow`: a symbol of the package's own under this name, even if one
    /// is inherited.
    pub fn shadow(id: u32, name: &str) -> Symbol {
        if id == BASE {
            return Symbol::intern(name);
        }
        let mut t = table().write().unwrap();
        if let Some(s) = t.packages[id as usize - 1].own.get(name) {
            return *s;
        }
        let s = make_in(name, false, true, id);
        t.packages[id as usize - 1].own.insert(name.into(), s);
        s
    }

    /// `import`: make the symbol present in the package.
    pub fn import(id: u32, s: Symbol) {
        if id == BASE {
            return;
        }
        table().write().unwrap().packages[id as usize - 1].own.insert(s.name().into(), s);
    }

    /// `export`
    pub fn export(id: u32, s: Symbol) {
        if id == BASE {
            return;
        }
        let mut t = table().write().unwrap();
        let p = &mut t.packages[id as usize - 1];
        p.own.insert(s.name().into(), s);
        p.external.insert(s.id() as u32);
    }

    /// `use-package`
    pub fn use_package(id: u32, used: u32) {
        if id == BASE || used == BASE || id == used {
            return;
        }
        let mut t = table().write().unwrap();
        let p = &mut t.packages[id as usize - 1];
        if !p.uses.contains(&used) {
            p.uses.push(used);
        }
    }

    pub fn external_symbols(id: u32) -> Vec<Symbol> {
        if id == BASE {
            return Vec::new();
        }
        let t = table().read().unwrap();
        let p = &t.packages[id as usize - 1];
        let mut out: Vec<Symbol> = p.own.values().filter(|s| p.external.contains(&(s.id() as u32))).copied().collect();
        out.sort_by_key(|s| s.id());
        out
    }

    /// How to write the symbol so that reading it in the current package
    /// gives it back: nothing, `PACKAGE:` or `PACKAGE::`.
    pub fn prefix(s: Symbol) -> Option<(String, &'static str)> {
        let home = s.package();
        if !s.is_interned() || s.is_keyword() {
            return None;
        }
        let cur = current();
        if home == BASE {
            // Visible everywhere, unless the current package shadows it.
            if cur == BASE {
                return None;
            }
            let t = table().read().unwrap();
            return match t.packages[cur as usize - 1].own.get(s.name()) {
                Some(found) if *found != s => Some(("COMMON-LISP".into(), ":")),
                _ => None,
            };
        }
        if cur == home {
            return None;
        }
        let t = table().read().unwrap();
        if matches!(lookup(&t, cur, s.name()), Some((found, _)) if found == s) {
            return None;
        }
        let p = &t.packages[home as usize - 1];
        let colons = if p.external.contains(&(s.id() as u32)) { ":" } else { "::" };
        // A nickname the current package has for the home package comes first.
        if cur != BASE
            && let Some((nick, _)) =
                t.packages[cur as usize - 1].local_nicknames.iter().find(|(_, target)| t.package_names.get(target) == Some(&home))
        {
            return Some((nick.to_string(), colons));
        }
        Some((p.name.to_string(), colons))
    }
}
