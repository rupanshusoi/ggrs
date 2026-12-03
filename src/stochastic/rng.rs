//! SBCL's random number generator (MT19937), reproduced bit for bit so that a
//! search with a given seed takes the same trajectory as the original.
//!
//! This follows `src/code/target-random.lisp` of SBCL 2.6.11: the seeding of
//! `sb-ext:seed-random-state`, `random-chunk`, and the way `random` turns
//! chunks into fixnums and floats.

const N: usize = 624;
const M: usize = 397;
const UPPER: u32 = 0x8000_0000;
const LOWER: u32 = 0x7FFF_FFFF;
const A: u32 = 0x9908_B0DF;

#[derive(Clone)]
pub struct Mt {
    mt: [u32; N],
    index: usize,
}

impl Mt {
    /// `(init-random-state seed)`
    pub fn from_u32(seed: u32) -> Mt {
        let mut mt = [0u32; N];
        let mut s = seed;
        for (i, slot) in mt.iter_mut().enumerate() {
            if i > 0 {
                s = 1812433253u32.wrapping_mul(s ^ (s >> 30)).wrapping_add(i as u32);
            }
            *slot = s;
        }
        Mt { mt, index: N }
    }

    /// Seeding from a vector of 32-bit words.
    pub fn from_words(words: &[u32]) -> Mt {
        let mut s = Mt::from_u32(19650218);
        let l = words.len();
        if l == 0 {
            return s;
        }
        let mut i = 1;
        let mut j = 0;
        for _ in 0..N.max(l) {
            let prev = s.mt[i - 1];
            s.mt[i] = (s.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1664525)).wrapping_add(words[j]).wrapping_add(j as u32);
            i += 1;
            if i >= N {
                s.mt[0] = s.mt[N - 1];
                i = 1;
            }
            j += 1;
            if j >= l {
                j = 0;
            }
        }
        for _ in 0..N - 1 {
            let prev = s.mt[i - 1];
            s.mt[i] = (s.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                s.mt[0] = s.mt[N - 1];
                i = 1;
            }
        }
        s.mt[0] = 0x8000_0000;
        s
    }

    /// `(sb-ext:seed-random-state seed)` for a non-negative integer given as
    /// little-endian 32-bit words (no leading zero words, as `integer-length` implies).
    pub fn from_integer_words(words: &[u32]) -> Mt {
        let mut n = words.len();
        while n > 0 && words[n - 1] == 0 {
            n -= 1;
        }
        if n <= 1 { Mt::from_u32(if n == 0 { 0 } else { words[0] }) } else { Mt::from_words(&words[..n]) }
    }

    pub fn from_u64(seed: u64) -> Mt {
        Mt::from_integer_words(&[seed as u32, (seed >> 32) as u32])
    }

    #[cold]
    #[inline(never)]
    fn update(&mut self) {
        let mt = &mut self.mt;
        let mag = |y: u32| if y & 1 == 0 { 0 } else { A };
        for kk in 0..N - M {
            let y = (mt[kk] & UPPER) | (mt[kk + 1] & LOWER);
            mt[kk] = mt[kk + M] ^ (y >> 1) ^ mag(y);
        }
        for kk in N - M..N - 1 {
            let y = (mt[kk] & UPPER) | (mt[kk + 1] & LOWER);
            mt[kk] = mt[kk + M - N] ^ (y >> 1) ^ mag(y);
        }
        let y = (mt[N - 1] & UPPER) | (mt[0] & LOWER);
        mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag(y);
    }

    /// `random-chunk`: 32 random bits.
    #[inline(always)]
    pub fn chunk(&mut self) -> u32 {
        if self.index >= N {
            self.update();
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y
    }

    #[inline(always)]
    fn big_chunk(&mut self) -> u64 {
        let hi = self.chunk() as u64;
        (hi << 32) | self.chunk() as u64
    }

    /// `(random arg)` for a positive fixnum.
    #[inline]
    pub fn random_fixnum(&mut self, arg: i64) -> i64 {
        debug_assert!(arg > 0);
        if arg == 1 {
            return 0;
        }
        let n_bits = 64 - ((arg - 1) as u64).leading_zeros();
        let mask = (1u64 << n_bits) - 1;
        if n_bits <= 32 {
            loop {
                let bits = mask & self.chunk() as u64;
                if (bits as i64) < arg {
                    return bits as i64;
                }
            }
        } else {
            loop {
                let bits = mask & self.big_chunk();
                if (bits as i64) < arg {
                    return bits as i64;
                }
            }
        }
    }

    /// `(random arg)` for a positive single-float.
    #[inline]
    pub fn random_single(&mut self, arg: f32) -> f32 {
        loop {
            let bits = 0x3F80_0000 | ((self.chunk() >> 8) & 0x007F_FFFF);
            let candidate = arg * (f32::from_bits(bits) - 1.0);
            if candidate != arg {
                return candidate;
            }
        }
    }

    /// `(random arg)` for a positive double-float.
    pub fn random_double(&mut self, arg: f64) -> f64 {
        loop {
            let hi = 0x3FF0_0000 | ((self.chunk() >> 11) & 0x000F_FFFF);
            let lo = self.chunk();
            let candidate = arg * (f64::from_bits(((hi as u64) << 32) | lo as u64) - 1.0);
            if candidate != arg {
                return candidate;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_reference_mt19937() {
        // The reference implementation seeded with 5489 produces 3499211612 first.
        let mut mt = Mt::from_u32(5489);
        assert_eq!(mt.chunk(), 3499211612);
        // init_by_array {0x123, 0x234, 0x345, 0x456} produces 1067595299 first.
        let mut mt = Mt::from_words(&[0x123, 0x234, 0x345, 0x456]);
        assert_eq!(mt.chunk(), 1067595299);
    }
}
