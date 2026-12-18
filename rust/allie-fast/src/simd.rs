//! Eight FP32 numbers (AVX2, FMA). The crate is compiled for x86-64-v3 (.cargo/config.toml), so all of this inlines anywhere.

use std::arch::x86_64::*;
use std::ops::{Add, Div, Mul, Sub};

#[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
compile_error!("build with rustflags -C target-cpu=x86-64-v3 (rust/allie-fast/.cargo/config.toml)");

pub const VL: usize = 8;

/// FP32 of BF16 bits
#[inline(always)]
pub fn bf(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Clone, Copy)]
pub struct V(pub __m256);

impl Add for V {
    type Output = V;
    #[inline(always)]
    fn add(self, b: V) -> V {
        V(unsafe { _mm256_add_ps(self.0, b.0) })
    }
}

impl Sub for V {
    type Output = V;
    #[inline(always)]
    fn sub(self, b: V) -> V {
        V(unsafe { _mm256_sub_ps(self.0, b.0) })
    }
}

impl Mul for V {
    type Output = V;
    #[inline(always)]
    fn mul(self, b: V) -> V {
        V(unsafe { _mm256_mul_ps(self.0, b.0) })
    }
}

impl Div for V {
    type Output = V;
    #[inline(always)]
    fn div(self, b: V) -> V {
        V(unsafe { _mm256_div_ps(self.0, b.0) })
    }
}

impl V {
    #[inline(always)]
    pub fn zero() -> V {
        V(unsafe { _mm256_setzero_ps() })
    }

    #[inline(always)]
    pub fn set(a: f32) -> V {
        V(unsafe { _mm256_set1_ps(a) })
    }

    /// self * a + b
    #[inline(always)]
    pub fn fma(self, a: V, b: V) -> V {
        V(unsafe { _mm256_fmadd_ps(self.0, a.0, b.0) })
    }

    #[inline(always)]
    pub unsafe fn st(self, p: *mut f32) {
        _mm256_storeu_ps(p, self.0)
    }

    /// Stored as BF16, rounded to nearest even.
    #[inline(always)]
    pub unsafe fn st_bf16(self, p: *mut u16) {
        let u = _mm256_castps_si256(self.0);
        let odd = _mm256_and_si256(_mm256_srli_epi32::<16>(u), _mm256_set1_epi32(1));
        let r = _mm256_srli_epi32::<16>(_mm256_add_epi32(_mm256_add_epi32(u, odd), _mm256_set1_epi32(0x7fff)));
        let r = _mm256_permute4x64_epi64::<0b1000>(_mm256_packus_epi32(r, r));
        _mm_storeu_si128(p as *mut __m128i, _mm256_castsi256_si128(r))
    }

    #[inline(always)]
    pub fn sum(self) -> f32 {
        unsafe {
            let s = _mm_add_ps(_mm256_castps256_ps128(self.0), _mm256_extractf128_ps::<1>(self.0));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
        }
    }

    #[inline(always)]
    pub fn max(self) -> f32 {
        unsafe {
            let s = _mm_max_ps(_mm256_castps256_ps128(self.0), _mm256_extractf128_ps::<1>(self.0));
            let s = _mm_max_ps(s, _mm_movehl_ps(s, s));
            _mm_cvtss_f32(_mm_max_ss(s, _mm_movehdup_ps(s)))
        }
    }

    /// The larger, number by number.
    #[inline(always)]
    pub fn or(self, b: V) -> V {
        V(unsafe { _mm256_max_ps(self.0, b.0) })
    }

    /// Cephes' expf, within 2 ulp.
    #[inline(always)]
    pub fn exp(self) -> V {
        unsafe {
            let x = _mm256_min_ps(_mm256_max_ps(self.0, _mm256_set1_ps(-87.3)), _mm256_set1_ps(88.0));
            let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
            let x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
            let x = V(_mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), x));
            let mut y = V::set(1.987_569_1e-4);
            for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5] {
                y = y.fma(x, V::set(c));
            }
            y = y.fma(x * x, x + V::set(1.0));
            let p = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)));
            y * V(_mm256_castsi256_ps(p))
        }
    }

    #[inline(always)]
    pub fn sigmoid(self) -> V {
        V::set(1.0) / (V::set(1.0) + (V::zero() - self).exp())
    }

    #[inline(always)]
    pub fn silu(self) -> V {
        self * self.sigmoid()
    }

    /// gelu, the tanh approximation: x (1 + tanh u) / 2 = x sigmoid(2 u)
    #[inline(always)]
    pub fn gelu(self) -> V {
        let c = V::set(2.0 * 0.797_884_6);
        let u = (self * self * self).fma(V::set(0.044_715), self);
        self * (c * u).sigmoid()
    }

    /// gelu: max(x, 0) - |x| erfc(|x| / sqrt 2) / 2, erfc within 1.5e-7 (Abramowitz and Stegun, 7.1.26)
    #[inline(always)]
    pub fn gelu_exact(self) -> V {
        let a = self.or(V::zero() - self);
        let t = V::set(1.0) / a.fma(V::set(0.327_591_1 * std::f32::consts::FRAC_1_SQRT_2), V::set(1.0));
        let mut y = V::set(1.061_405_4);
        for c in [-1.453_152, 1.421_413_7, -0.284_496_74, 0.254_829_6] {
            y = y.fma(t, V::set(c));
        }
        self.or(V::zero()) - a * y * t * (a * a * V::set(-0.5)).exp() * V::set(0.5)
    }
}

/// Numbers that are read as FP32.
pub trait Number: Copy + 'static {
    unsafe fn ld(p: *const Self) -> V;
}

impl Number for u16 {
    #[inline(always)]
    unsafe fn ld(p: *const u16) -> V {
        V(_mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i)))))
    }
}

impl Number for f32 {
    #[inline(always)]
    unsafe fn ld(p: *const f32) -> V {
        V(_mm256_loadu_ps(p))
    }
}

/// A token's numbers as a matrix takes them: FP32, and for int8 rows integers of 16 bits times `by`, of each half of the stream.
#[derive(Clone, Copy)]
pub struct In {
    pub f: *const f32,
    pub q: *const i16,
    pub by: [f32; 2],
}

impl In {
    pub fn new(f: *const f32) -> In {
        In { f, q: std::ptr::null(), by: [1.0; 2] }
    }

    /// With the integers, made in q, of two halves of n numbers: as large as fit, and so that no row's sum of int8 products overflows 32 bits.
    pub unsafe fn fixed(f: *const f32, n: usize, q: *mut i16) -> In {
        In { f, q, by: [0, n].map(|o| Self::fix(f.add(o), n, q.add(o))) }
    }

    unsafe fn fix(f: *const f32, n: usize, q: *mut i16) -> f32 {
        let (sign, mut top, mut sum) = (_mm256_set1_ps(-0.0), _mm256_setzero_ps(), V::zero());
        for i in (0..n).step_by(VL) {
            let a = _mm256_andnot_ps(sign, f32::ld(f.add(i)).0);
            top = _mm256_max_ps(top, a);
            sum = sum + V(a);
        }
        let by = (V(top).max() / 32767.0).max(sum.sum() * (128.0 / 2147483648.0)).max(f32::MIN_POSITIVE);
        let r = V::set(by.recip());
        for i in (0..n).step_by(2 * VL) {
            let [a, b] = [0, VL].map(|j| _mm256_cvtps_epi32((f32::ld(f.add(i + j)) * r).0));
            _mm256_storeu_si256(q.add(i) as *mut __m256i, _mm256_permute4x64_epi64::<0b11011000>(_mm256_packs_epi32(a, b)));
        }
        by
    }
}

/// What a matrix's rows are made of, N of them to a register, and how sums of their products with a token's numbers are made.
pub trait Weight: Copy + 'static {
    const N: usize;
    type R: Copy;
    unsafe fn zero() -> Self::R;
    unsafe fn row(p: *const Self) -> Self::R;
    unsafe fn x(x: &In, i: usize) -> Self::R;
    unsafe fn acc(w: Self::R, x: Self::R, a: Self::R) -> Self::R;
    unsafe fn sum(a: &[Self::R]) -> f32;
}

/// int8: exact in 32 bits, twice as many products a cycle as FP32's.
impl Weight for i8 {
    const N: usize = 16;
    type R = __m256i;
    #[inline(always)]
    unsafe fn zero() -> __m256i {
        _mm256_setzero_si256()
    }
    #[inline(always)]
    unsafe fn row(p: *const i8) -> __m256i {
        _mm256_cvtepi8_epi16(_mm_loadu_si128(p as *const __m128i))
    }
    #[inline(always)]
    unsafe fn x(x: &In, i: usize) -> __m256i {
        _mm256_loadu_si256(x.q.add(i) as *const __m256i)
    }
    #[inline(always)]
    unsafe fn acc(w: __m256i, x: __m256i, a: __m256i) -> __m256i {
        _mm256_add_epi32(a, _mm256_madd_epi16(w, x))
    }
    #[inline(always)]
    unsafe fn sum(a: &[__m256i]) -> f32 {
        V(_mm256_cvtepi32_ps(a.iter().fold(Self::zero(), |a, b| _mm256_add_epi32(a, *b)))).sum()
    }
}

impl<T: Number> Weight for T {
    const N: usize = VL;
    type R = V;
    #[inline(always)]
    unsafe fn zero() -> V {
        V::zero()
    }
    #[inline(always)]
    unsafe fn row(p: *const T) -> V {
        T::ld(p)
    }
    #[inline(always)]
    unsafe fn x(x: &In, i: usize) -> V {
        f32::ld(x.f.add(i))
    }
    #[inline(always)]
    unsafe fn acc(w: V, x: V, a: V) -> V {
        w.fma(x, a)
    }
    #[inline(always)]
    unsafe fn sum(a: &[V]) -> f32 {
        a.iter().fold(V::zero(), |a, b| a + *b).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(f: impl Fn(V) -> V, x: [f32; 8]) -> [f32; 8] {
        let mut y = [0.0; 8];
        unsafe { f(f32::ld(x.as_ptr())).st(y.as_mut_ptr()) };
        y
    }

    #[test]
    fn functions() {
        for i in -2000..2000 {
            let x: [f32; 8] = std::array::from_fn(|j| i as f32 * 0.043 + j as f32 * 0.003);
            let off = |got: [f32; 8], want: &dyn Fn(f64) -> f64, by: f64| {
                for (x, y) in x.iter().zip(got) {
                    let w = want(*x as f64);
                    assert!((y as f64 - w).abs() <= by * w.abs() + 1e-30, "{x}: {y} and {w}");
                }
            };
            off(map(V::exp, x), &|x| x.exp(), 3e-7);
            off(map(V::sigmoid, x), &|x| 1.0 / (1.0 + (-x).exp()), 5e-7);
            off(map(V::silu, x), &|x| x / (1.0 + (-x).exp()), 5e-7);
            let g = |x: f64| x / (1.0 + (-2.0 * (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).exp());
            if x[0] > -5.0 {
                off(map(V::gelu, x), &g, 1e-5);
            }
        }
        // x (1 + erf(x / sqrt 2)) / 2
        let x = [-3.0, -1.0, -0.1, 0.0, 0.2, 1.0, 2.5, 6.0];
        let want = [-0.004_049_694, -0.158_655_25, -0.046_017_216, 0.0, 0.115_851_94, 0.841_344_75, 2.484_475_8, 6.0];
        map(V::gelu_exact, x).iter().zip(want).for_each(|(a, b)| assert!((a - b).abs() < 5e-7, "{a} and {b}"));
    }

    #[test]
    fn bf16() {
        let x = [1.0, 1.0 + 2.0f32.powi(-8), 1.0 + 3.0 * 2.0f32.powi(-8), -0.3, 1e-20, 0.0, -7.77, 3e9];
        let mut y = [0u16; 8];
        unsafe { f32::ld(x.as_ptr()).st_bf16(y.as_mut_ptr()) };
        assert_eq!((bf(y[1]), bf(y[2])), (1.0, 1.0 + 2.0f32.powi(-6))); // ties to even
        for (a, b) in x.iter().zip(y) {
            assert!((a - bf(b)).abs() <= a.abs() / 256.0);
        }
        assert_eq!(map(|_| unsafe { u16::ld(y.as_ptr()) }, x), y.map(bf));
        assert_eq!(V::set(2.0).sum(), 16.0);
        assert_eq!(unsafe { f32::ld(x.as_ptr()) }.max(), 3e9);
    }
}
