//! Lisp hash tables (`eq`, `eql`, `equal` tests) that iterate in the order
//! SBCL's do: in insertion order, with the slots of removed entries reused
//! the way SBCL reuses them.

use crate::value::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};

/// The hash function of the tables of the implementation: a multiplication
/// for every word.  The keys are addresses, small numbers and short strings,
/// and nobody chooses them to make them collide, so the slower hash that the
/// standard library defaults to buys nothing here.
#[derive(Default)]
pub struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.write_u64(u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        let mut last = [0u8; 8];
        let rest = chunks.remainder();
        last[..rest.len()].copy_from_slice(rest);
        self.write_u64(u64::from_le_bytes(last) ^ ((bytes.len() as u64) << 56));
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0xf135_7aea_2e62_a9c5);
    }
    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.write_u64(n as u64);
    }
    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.write_u64(n as u64);
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        // The product has its entropy in the high bits; a table takes the
        // low ones for the bucket.
        self.0.rotate_left(26)
    }
}

pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum HashTest {
    Eq,
    Eql,
    Equal,
}

/// A key wrapper that hashes and compares according to the table's test.
struct Key {
    raw: Raw,
    test: HashTest,
}

impl PartialEq for Key {
    fn eq(&self, o: &Key) -> bool {
        match self.test {
            HashTest::Eq => self.raw == o.raw,
            HashTest::Eql => raw_eql(self.raw, o.raw),
            HashTest::Equal => raw_equal(self.raw, o.raw),
        }
    }
}
impl Eq for Key {}
impl Hash for Key {
    fn hash<H: Hasher>(&self, h: &mut H) {
        match self.test {
            HashTest::Eq => self.raw.hash(h),
            HashTest::Eql => match raw_to_num(self.raw) {
                Some(n) if !is_fixnum(self.raw) && !is_single(self.raw) => n.hash_eql(h),
                _ => self.raw.hash(h),
            },
            HashTest::Equal => raw_equal_hash(self.raw, h),
        }
    }
}

pub struct LHash {
    pub test: HashTest,
    index: FastMap<Key, usize>,
    /// The entries by slot; removed entries are `None`.
    entries: Vec<Option<(Val, Val)>>,
    live: usize,
    /// SBCL keeps a small `eq` or `eql` table "flat" (a plain vector of
    /// pairs, searched linearly) until it outgrows a limit; from then on, and
    /// from the start for the other tests, it is a chained table.  The two
    /// reuse the slots of removed entries differently, which shows in the
    /// order of `maphash`.
    chained: bool,
    /// The free slots of a chained table, the latest freed last.
    free: Vec<usize>,
}

impl LHash {
    pub fn new(test: HashTest) -> LHash {
        LHash::with_size(test, 0)
    }
    /// A table made with `:size`.
    pub fn with_size(test: HashTest, size: usize) -> LHash {
        let limit = Self::flat_limit(test);
        LHash { test, index: FastMap::default(), entries: Vec::new(), live: 0, chained: size > limit, free: Vec::new() }
    }
    /// How many entries a flat table can hold (SBCL's `+flat-limit/eq+` and
    /// `+flat-limit/eql+`).
    fn flat_limit(test: HashTest) -> usize {
        match test {
            HashTest::Eq => 32,
            HashTest::Eql => 16,
            HashTest::Equal => 0,
        }
    }
    pub fn len(&self) -> usize {
        self.live
    }
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }
    pub fn get(&self, key: Raw) -> Option<&Val> {
        let i = *self.index.get(&Key { raw: key, test: self.test })?;
        self.entries[i].as_ref().map(|e| &e.1)
    }
    pub fn insert(&mut self, key: Val, value: Val) {
        let k = Key { raw: key.raw(), test: self.test };
        if let Some(&i) = self.index.get(&k) {
            self.entries[i].as_mut().unwrap().1 = value;
            return;
        }
        let slot = if self.live == self.entries.len() {
            // No slot to reuse.  A flat table that is full to its limit grows
            // into a chained one.
            if !self.chained && self.entries.len() >= Self::flat_limit(self.test) {
                self.chained = true;
            }
            self.entries.push(None);
            self.entries.len() - 1
        } else if self.chained {
            // The slot freed last.
            self.free.pop().expect("a chained table tracks its free slots")
        } else {
            // A flat table scans all its slots and keeps the last empty one.
            self.entries.iter().rposition(|e| e.is_none()).unwrap()
        };
        self.index.insert(k, slot);
        self.entries[slot] = Some((key, value));
        self.live += 1;
    }
    pub fn remove(&mut self, key: Raw) -> bool {
        match self.index.remove(&Key { raw: key, test: self.test }) {
            Some(i) => {
                self.entries[i] = None;
                self.live -= 1;
                if self.chained {
                    self.free.push(i);
                }
                true
            }
            None => false,
        }
    }
    pub fn clear(&mut self) {
        self.index.clear();
        self.entries.clear();
        self.free.clear();
        self.live = 0;
    }
    /// A snapshot of the entries, in the order `maphash` visits them.
    pub fn entries(&self) -> Vec<(Val, Val)> {
        self.entries.iter().flatten().cloned().collect()
    }
    /// Replace every key and value by `f` of it, then rebuild the index.
    pub fn rehash_with(&mut self, mut f: impl FnMut(&Val) -> Val) {
        for e in self.entries.iter_mut().flatten() {
            *e = (f(&e.0), f(&e.1));
        }
        self.rebuild_index();
    }
    /// Rewrite the words of the entries in place.  `f` may only change words
    /// that are not reference counted (the search collector moving its objects).
    /// The index is stale until [`LHash::rebuild_index`] runs.
    pub fn update_words(&mut self, mut f: impl FnMut(Raw) -> Raw) {
        for e in self.entries.iter_mut().flatten() {
            for v in [&mut e.0, &mut e.1] {
                let old = v.raw();
                let new = f(old);
                if new != old {
                    unsafe { std::ptr::write(v as *mut Val as *mut Raw, new) };
                }
            }
        }
    }
    pub fn rebuild_index(&mut self) {
        self.index.clear();
        for (i, e) in self.entries.iter().enumerate() {
            if let Some(e) = e {
                self.index.insert(Key { raw: e.0.raw(), test: self.test }, i);
            }
        }
    }
}
