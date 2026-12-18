//! Matrix products and the elementwise steps, on one thread. Large matrices (the trunk's) are read as they lie in memory, rows of outputs
//! (`Mat`); the squares' and moves' small ones are kept by columns of 16 outputs (`Pack`).

#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use crate::simd::{bf, In, Number, Weight, V, VL};

/// Rows of numbers; int8 ones times a scale each.
#[derive(Clone, Copy)]
pub enum Rows {
    I8(*const i8, *const f32),
    Bf16(*const u16),
    F32(*const f32),
}

/// A matrix [rows, cols]. halves: of the mirrored trunk, its first half of rows reads the first `cols` inputs, the other the next.
#[derive(Clone, Copy)]
pub struct Mat {
    pub w: Rows,
    pub rows: usize,
    pub cols: usize,
    pub halves: bool,
}

unsafe impl Send for Mat {}
unsafe impl Sync for Mat {}

impl Mat {
    /// The matrix that begins r rows further on.
    pub unsafe fn from(&self, r: usize) -> Mat {
        let n = r * self.cols;
        let w = match self.w {
            Rows::I8(p, s) => Rows::I8(p.add(n), s.add(r)),
            Rows::Bf16(p) => Rows::Bf16(p.add(n)),
            Rows::F32(p) => Rows::F32(p.add(n)),
        };
        Mat { w, ..*self }
    }

    /// Matrix e of a stack of them.
    pub unsafe fn nth(&self, e: usize) -> Mat {
        self.from(e * self.rows)
    }

    pub fn int8(&self) -> bool {
        matches!(self.w, Rows::I8(..))
    }

    /// y[m * ldy + r - lo] = row r . x[m], r in lo..hi; x: of int8 rows `In::fixed`
    pub unsafe fn mul(&self, lo: usize, hi: usize, x: &[In], y: *mut f32, ldy: usize) {
        let half = self.rows / 2;
        if self.halves && lo < half && hi > half {
            self.mul(lo, half, x, y, ldy);
            return self.mul(half, hi, x, y.add(half - lo), ldy);
        }
        if lo >= hi {
            return;
        }
        let (side, k, n) = ((self.halves && lo >= half) as usize, self.cols, hi - lo);
        let off = side * k;
        match self.w {
            Rows::I8(p, s) => {
                dots(p.add(lo * k), k, n, x, off, y, ldy);
                for (m, x) in x.iter().enumerate() {
                    let y = y.add(m * ldy);
                    (0..n).for_each(|r| *y.add(r) *= x.by[side] * *s.add(lo + r));
                }
            }
            Rows::Bf16(p) => dots(p.add(lo * k), k, n, x, off, y, ldy),
            Rows::F32(p) => dots(p.add(lo * k), k, n, x, off, y, ldy),
        }
    }
}

/// Six tokens at a time, which stay in the L1 cache while the rows pass by.
unsafe fn dots<W: Weight>(w: *const W, k: usize, n: usize, x: &[In], off: usize, y: *mut f32, ldy: usize) {
    for (g, x) in x.chunks(6).enumerate() {
        let y = y.add(6 * g * ldy);
        match x.len() {
            1 => (0..n).for_each(|r| *y.add(r) = dot(w.add(r * k), &x[0], off, k)),
            2 => tiles::<W, 4, 2>(w, k, n, x, off, y, ldy),
            3 => tiles::<W, 4, 3>(w, k, n, x, off, y, ldy),
            4 => tiles::<W, 2, 4>(w, k, n, x, off, y, ldy),
            5 => tiles::<W, 2, 5>(w, k, n, x, off, y, ldy),
            _ => tiles::<W, 2, 6>(w, k, n, x, off, y, ldy),
        }
    }
}

/// One row . x[off..], n numbers
#[inline(always)]
pub unsafe fn dot<W: Weight>(w: *const W, x: &In, off: usize, n: usize) -> f32 {
    let mut a = [W::zero(); 8];
    let mut k = 0;
    while k < n {
        for (u, a) in a.iter_mut().enumerate().take((n - k) / W::N) {
            *a = W::acc(W::row(w.add(k + u * W::N)), W::x(x, off + k + u * W::N), *a);
        }
        k += 8 * W::N;
    }
    W::sum(&a)
}

#[inline(always)]
unsafe fn tiles<W: Weight, const R: usize, const M: usize>(w: *const W, k: usize, n: usize, x: &[In], off: usize, y: *mut f32, ldy: usize) {
    let mut r = 0;
    while r + R <= n {
        tile::<W, R, M>(w.add(r * k), k, x, off, y.add(r), ldy);
        r += R;
    }
    while r < n {
        tile::<W, 1, M>(w.add(r * k), k, x, off, y.add(r), ldy);
        r += 1;
    }
}

#[inline(always)]
unsafe fn tile<W: Weight, const R: usize, const M: usize>(w: *const W, n: usize, x: &[In], off: usize, y: *mut f32, ldy: usize) {
    let x: [In; M] = std::array::from_fn(|m| x[m]);
    let mut a = [[W::zero(); R]; M];
    let mut k = 0;
    while k < n {
        let w: [W::R; R] = std::array::from_fn(|r| W::row(w.add(r * n + k)));
        for m in 0..M {
            let x = W::x(&x[m], off + k);
            for r in 0..R {
                a[m][r] = W::acc(w[r], x, a[m][r]);
            }
        }
        k += W::N;
    }
    for m in 0..M {
        for r in 0..R {
            *y.add(m * ldy + r) = W::sum(&a[m][r..r + 1]);
        }
    }
}

/// A small matrix [outs, ins], outs a multiple of 16: 16 rows after 16, each 16 by columns. BF16, read as fast as FP32 and half as large.
pub struct Pack {
    pub outs: usize,
    pub ins: usize,
    w: Vec<u16>,
}

impl Pack {
    /// of: matrices of the same `ins`, one's rows after another's
    pub fn new(ins: usize, of: &[&[u16]]) -> Pack {
        let w: Vec<u16> = of.concat();
        let outs = w.len() / ins;
        assert!(outs.is_multiple_of(16) && w.len() == outs * ins);
        let w = (0..w.len()).map(|i| w[(i / (16 * ins) * 16 + i % 16) * ins + i / 16 % ins]).collect();
        Pack { outs, ins, w }
    }

    /// y[m] = W x[m], or added to y[m]; rows of x and y are ldx and ldy apart
    pub unsafe fn mul<const ADD: bool>(&self, x: *const f32, ldx: usize, n: usize, y: *mut f32, ldy: usize) {
        let mut m = 0;
        while m < n {
            let (x, y) = (x.add(m * ldx), y.add(m * ldy));
            match n - m {
                1 => self.group::<ADD, 1>(x, ldx, y, ldy),
                2 => self.group::<ADD, 2>(x, ldx, y, ldy),
                3 => self.group::<ADD, 3>(x, ldx, y, ldy),
                4 => self.group::<ADD, 4>(x, ldx, y, ldy),
                5 => self.group::<ADD, 5>(x, ldx, y, ldy),
                _ => self.group::<ADD, 6>(x, ldx, y, ldy),
            }
            m += 6;
        }
    }

    #[inline(always)]
    unsafe fn group<const ADD: bool, const M: usize>(&self, x: *const f32, ldx: usize, y: *mut f32, ldy: usize) {
        for p in 0..self.outs / 16 {
            let (w, y) = (self.w.as_ptr().add(p * 16 * self.ins), y.add(16 * p));
            let mut a = [[V::zero(); 2]; M];
            for k in 0..self.ins {
                let (u, v) = (u16::ld(w.add(16 * k)), u16::ld(w.add(16 * k + 8)));
                for (m, a) in a.iter_mut().enumerate() {
                    let x = V::set(*x.add(m * ldx + k));
                    *a = [u.fma(x, a[0]), v.fma(x, a[1])];
                }
            }
            for (m, a) in a.iter().enumerate() {
                let y = y.add(m * ldy);
                let was = if ADD { [f32::ld(y), f32::ld(y.add(8))] } else { [V::zero(); 2] };
                (a[0] + was[0]).st(y);
                (a[1] + was[1]).st(y.add(8));
            }
        }
    }
}

/// Sum over squares j of a set of sigmoid(a . b[j] / 4) m[j], a and b[j] of 16, m[j] of 32 numbers; b and m `ld` apart.
#[inline(always)]
pub unsafe fn pull(set: u64, a: *const f32, b: *const f32, m: *const f32, ld: usize, out: *mut f32) {
    let (mut js, mut s, mut n, mut left) = ([0usize; 64], [0f32; 64], 0, set);
    let (a0, a1) = (f32::ld(a), f32::ld(a.add(8)));
    while left != 0 {
        let j = left.trailing_zeros() as usize * ld;
        left &= left - 1;
        s[n] = (a0 * f32::ld(b.add(j))).fma(V::set(1.0), a1 * f32::ld(b.add(j + 8))).sum();
        js[n] = j;
        n += 1;
    }
    for i in (0..n).step_by(VL) {
        let p = s.as_mut_ptr().add(i);
        (f32::ld(p) * V::set(0.25)).sigmoid().st(p);
    }
    let mut y = [V::zero(); 4];
    for i in 0..n {
        let w = V::set(s[i]);
        for (c, y) in y.iter_mut().enumerate() {
            *y = f32::ld(m.add(js[i] + c * VL)).fma(w, *y);
        }
    }
    for (c, y) in y.iter().enumerate() {
        y.st(out.add(c * VL));
    }
}

/// y = x / sqrt(mean x^2 + eps), n a multiple of 8 (y may be x)
#[inline(always)]
pub unsafe fn norm(x: *const f32, y: *mut f32, n: usize) {
    let mut a = [V::zero(); 4];
    let mut i = 0;
    while i < n {
        for (u, a) in a.iter_mut().enumerate().take((n - i) / VL) {
            let v = f32::ld(x.add(i + u * VL));
            *a = v.fma(v, *a);
        }
        i += 4 * VL;
    }
    let s = ((a[0] + a[1]) + (a[2] + a[3])).sum();
    times(x, (s / n as f32 + f32::EPSILON).sqrt().recip(), y, n);
}

/// y = c x
#[inline(always)]
pub unsafe fn times(x: *const f32, c: f32, y: *mut f32, n: usize) {
    let c = V::set(c);
    let mut i = 0;
    while i < n {
        (f32::ld(x.add(i)) * c).st(y.add(i));
        i += VL;
    }
}

/// y += c x
#[inline(always)]
pub unsafe fn axpy<X: Number>(c: f32, x: *const X, y: *mut f32, n: usize) {
    let v = V::set(c);
    let mut i = 0;
    while i + VL <= n {
        v.fma(X::ld(x.add(i)), f32::ld(y.add(i))).st(y.add(i));
        i += VL;
    }
    debug_assert!(i == n);
}

/// Layer norm without weights.
pub unsafe fn layer_norm(x: *mut f32, n: usize) {
    let v = std::slice::from_raw_parts_mut(x, n);
    let mean = v.chunks_exact(VL).fold(V::zero(), |a, c| a + f32::ld(c.as_ptr())).sum() / n as f32;
    let mut var = V::zero();
    for c in v.chunks_exact(VL) {
        let d = f32::ld(c.as_ptr()) - V::set(mean);
        var = d.fma(d, var);
    }
    let r = (var.sum() / n as f32 + 1e-5).sqrt().recip();
    v.iter_mut().for_each(|x| *x = (*x - mean) * r);
}

/// x = gelu(x) (1 + film)
#[inline(always)]
pub unsafe fn gelu_film(x: *mut f32, film: *const f32, n: usize) {
    let mut i = 0;
    while i < n {
        (f32::ld(x.add(i)).gelu() * (V::set(1.0) + f32::ld(film.add(i)))).st(x.add(i));
        i += VL;
    }
}

/// n outputs of silu(a) b of the mirrored halves, which act on sums and differences: a, b, y hold the even half's and the odd half's.
pub unsafe fn swiglu(a: [*const f32; 2], b: [*const f32; 2], y: [*mut f32; 2], n: usize) {
    let half = V::set(0.5);
    let mut i = 0;
    while i < n {
        let (a0, a1) = (f32::ld(a[0].add(i)), f32::ld(a[1].add(i)));
        let (b0, b1) = (f32::ld(b[0].add(i)), f32::ld(b[1].add(i)));
        let r = V::set(std::f32::consts::FRAC_1_SQRT_2);
        let (u, v) = (((a0 + a1) * r).silu() * (b0 + b1), ((a0 - a1) * r).silu() * (b0 - b1));
        ((u + v) * half).st(y[0].add(i));
        ((u - v) * half).st(y[1].add(i));
        i += VL;
    }
}

/// 64 numbers, of which half of each pair of 32 turns by a place's angles.
#[inline(always)]
pub unsafe fn turn(u: *mut f32, cos: *const u16, sin: *const u16) {
    for i in [0, 8] {
        let (a, b, c, s) = (f32::ld(u.add(i)), f32::ld(u.add(i + 32)), u16::ld(cos.add(i)), u16::ld(sin.add(i)));
        (a * c + b * s).st(u.add(i));
        (b * c - a * s).st(u.add(i + 32));
    }
}

/// One head's attention: y = softmax(by q . k) v over rows k, v [64, BF16] of the first `sees` and of `rest`. score: room for as many.
pub unsafe fn attend(q: *const f32, k: *const u16, v: *const u16, sees: usize, rest: &[u32], by: f32, score: *mut f32, y: *mut f32) {
    let n = sees + rest.len();
    let row = |j: usize| 64 * if j < sees { j } else { *rest.get_unchecked(j - sees) as usize };
    let q: [V; 8] = std::array::from_fn(|c| f32::ld(q.add(c * VL)));
    for j in 0..n {
        let k = k.add(row(j));
        let mut s = q[0] * u16::ld(k);
        for (c, q) in q.iter().enumerate().skip(1) {
            s = q.fma(u16::ld(k.add(c * VL)), s);
        }
        *score.add(j) = s.sum() * by;
    }
    softmax(score, n);
    let mut o = [V::zero(); 8];
    for j in 0..n {
        let (p, v) = (V::set(*score.add(j)), v.add(row(j)));
        for (c, o) in o.iter_mut().enumerate() {
            *o = p.fma(u16::ld(v.add(c * VL)), *o);
        }
    }
    for (c, o) in o.iter().enumerate() {
        o.st(y.add(c * VL));
    }
}

/// In place; there must be room up to the next multiple of 8.
pub unsafe fn softmax(x: *mut f32, n: usize) {
    for i in n..n.next_multiple_of(VL) {
        *x.add(i) = f32::NEG_INFINITY;
    }
    let mut top = V::set(f32::NEG_INFINITY);
    for i in (0..n).step_by(VL) {
        top = top.or(f32::ld(x.add(i)));
    }
    let (top, mut sum) = (V::set(top.max()), V::zero());
    for i in (0..n).step_by(VL) {
        let e = (f32::ld(x.add(i)) - top).exp();
        e.st(x.add(i));
        sum = sum + e;
    }
    times(x, sum.sum().recip(), x, n);
}

/// y -= c (y . v) / (v . v) v, then y *= by: 64 numbers, v the token's own value
#[inline(always)]
pub unsafe fn less_own(y: *mut f32, v: *const u16, c: f32, by: f32) {
    let (mut yv, mut vv) = (V::zero(), V::zero());
    for i in (0..64).step_by(VL) {
        let v = u16::ld(v.add(i));
        yv = v.fma(f32::ld(y.add(i)), yv);
        vv = v.fma(v, vv);
    }
    axpy(-c * yv.sum() / vv.sum().max(1e-8), v, y, 64);
    times(y, by, y, 64);
}

/// FP32 of n BF16 numbers
pub fn widen(x: &[u16]) -> Vec<f32> {
    x.iter().map(|&v| bf(v)).collect()
}

/// y = softmax(by q . k) v over some rows of k and v, n numbers each, ld apart. score: room for as many rows, and 7 more.
#[inline(always)]
pub unsafe fn mix(q: *const f32, k: *const f32, v: *const f32, ld: usize, n: usize, rows: impl Iterator<Item = usize> + Clone, by: f32, score: *mut f32, y: *mut f32) {
    let mut m = 0;
    for r in rows.clone() {
        let mut a = V::zero();
        for i in (0..n).step_by(VL) {
            a = f32::ld(q.add(i)).fma(f32::ld(k.add(r * ld + i)), a);
        }
        *score.add(m) = a.sum() * by;
        m += 1;
    }
    softmax(score, m);
    std::ptr::write_bytes(y, 0, n);
    for (j, r) in rows.enumerate() {
        axpy(*score.add(j), v.add(r * ld), y, n);
    }
}

/// x = gelu(x)
#[inline(always)]
pub unsafe fn gelu(x: *mut f32, n: usize) {
    for i in (0..n).step_by(VL) {
        f32::ld(x.add(i)).gelu().st(x.add(i));
    }
}

/// x = gelu(x), not the tanh approximation
#[inline(always)]
pub unsafe fn gelu_exact(x: *mut f32, n: usize) {
    for i in (0..n).step_by(VL) {
        f32::ld(x.add(i)).gelu_exact().st(x.add(i));
    }
}

/// log softmax
pub fn log_softmax(z: &[f32]) -> Vec<f32> {
    let mut x = z.to_vec();
    x.resize(z.len().next_multiple_of(VL), f32::NEG_INFINITY);
    let mut top = V::set(f32::NEG_INFINITY);
    let mut sum = V::zero();
    unsafe {
        x.chunks_exact(VL).for_each(|c| top = top.or(f32::ld(c.as_ptr())));
        let top = V::set(top.max());
        x.chunks_exact(VL).for_each(|c| sum = sum + (f32::ld(c.as_ptr()) - top).exp());
        let less = top + V::set(sum.sum().ln());
        x.chunks_exact_mut(VL).for_each(|c| (f32::ld(c.as_ptr()) - less).st(c.as_mut_ptr()));
    }
    x.truncate(z.len());
    x
}

/// Minus the sum of p log p, by logs, whose number is a multiple of 8.
pub fn entropy(lp: &[f32]) -> f32 {
    let sum = lp.chunks_exact(VL).fold(V::zero(), |s, c| unsafe {
        let l = f32::ld(c.as_ptr());
        l.exp().fma(l, s)
    });
    -sum.sum()
}

/// a . b, n a multiple of 8
#[inline(always)]
pub unsafe fn inner<A: Number>(a: *const A, b: *const f32, n: usize) -> f32 {
    let mut s = V::zero();
    for i in (0..n).step_by(VL) {
        s = A::ld(a.add(i)).fma(f32::ld(b.add(i)), s);
    }
    s.sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn rng(mut s: u64) -> impl FnMut() -> f32 {
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }
    }

    fn bf16(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    fn near(got: &[f32], want: &[f64], by: f64) {
        assert_eq!(got.len(), want.len());
        got.iter().zip(want).for_each(|(g, w)| assert!((*g as f64 - w).abs() < by, "{g} and {w}"));
    }

    /// Every shape of tile, a share of the rows across both halves.
    #[test]
    fn matrices() {
        let (mut r, rows, cols) = (rng(5), 20, 48);
        let mut some = |n: usize| (0..n).map(|_| r()).collect::<Vec<f32>>();
        let f = some(rows * cols);
        let h: Vec<u16> = f.iter().map(|x| bf16(*x)).collect();
        let (q, s): (Vec<i8>, Vec<f32>) = (f.iter().map(|x| (x * 127.0) as i8).collect(), some(rows).iter().map(|s| s / 100.0).collect());
        let x = some(8 * 2 * cols);
        let mut ints = vec![0i16; x.len()];
        let own: [(Rows, &dyn Fn(usize, usize) -> f64); 3] = [
            (Rows::F32(f.as_ptr()), &|r, k| f[r * cols + k] as f64),
            (Rows::Bf16(h.as_ptr()), &|r, k| bf(h[r * cols + k]) as f64),
            (Rows::I8(q.as_ptr(), s.as_ptr()), &|r, k| q[r * cols + k] as f64 * s[r] as f64),
        ];
        for (w, of) in own {
            for (n, halves) in (1..=8).flat_map(|n| [(n, false), (n, true)]) {
                let m = Mat { w, rows, cols, halves };
                let xs: Vec<In> = (0..n).map(|m| unsafe { In::fixed(x.as_ptr().add(m * 2 * cols), cols, ints.as_mut_ptr().add(m * 2 * cols)) }).collect();
                let (lo, hi) = (3, 17);
                let mut y = vec![0.0; n * (hi - lo)];
                unsafe { m.mul(lo, hi, &xs, y.as_mut_ptr(), hi - lo) };
                let at = |m: usize, r: usize, k: usize| x[(2 * m + (halves && r >= rows / 2) as usize) * cols + k] as f64;
                let want: Vec<f64> = (0..n).flat_map(|m| (lo..hi).map(move |r| (m, r))).map(|(m, r)| (0..cols).map(|k| of(r, k) * at(m, r, k)).sum()).collect();
                near(&y, &want, 2e-3);
            }
        }
    }

    #[test]
    fn packs() {
        let (mut r, ins) = (rng(6), 61);
        let mut some = |n: usize| (0..n).map(|_| r()).collect::<Vec<f32>>();
        let [a, b] = [16, 32].map(|outs| some(outs * ins).into_iter().map(bf16).collect::<Vec<_>>());
        let (p, w) = (Pack::new(ins, &[&a, &b]), [&a[..], &b[..]].concat());
        for n in 1..=8 {
            let (x, y0) = (some(n * 64), some(n * 50));
            let mut y = y0.clone();
            unsafe { p.mul::<true>(x.as_ptr(), 64, n, y.as_mut_ptr(), 50) };
            for m in 0..n {
                let want: Vec<f64> = (0..48).map(|o| y0[m * 50 + o] as f64 + (0..ins).map(|k| bf(w[o * ins + k]) as f64 * x[m * 64 + k] as f64).sum::<f64>()).collect();
                near(&y[m * 50..][..48], &want, 1e-4);
            }
        }
    }

    #[test]
    fn elementwise() {
        let mut r = rng(7);
        let mut some = |n: usize| (0..n).map(|_| 3.0 * r()).collect::<Vec<f32>>();
        let f = |v: &[f32]| v.iter().map(|x| *x as f64).collect::<Vec<_>>();
        let silu = |x: f64| x / (1.0 + (-x).exp());
        let x = some(40);
        let (mut y, d) = (x.clone(), f(&x));
        unsafe { norm(x.as_ptr(), y.as_mut_ptr(), 40) };
        let rms = (d.iter().map(|x| x * x).sum::<f64>() / 40.0).sqrt();
        near(&y, &d.iter().map(|x| x / rms).collect::<Vec<_>>(), 1e-5);
        y.copy_from_slice(&x);
        unsafe { layer_norm(y.as_mut_ptr(), 40) };
        let mean = d.iter().sum::<f64>() / 40.0;
        let sd = (d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 40.0 + 1e-5).sqrt();
        near(&y, &d.iter().map(|x| (x - mean) / sd).collect::<Vec<_>>(), 1e-5);

        // a weighted sum over a set of squares
        let m = some(64 * 96);
        let (set, mut y) = (0x8000_0421_0010_0801u64, [0.0; 32]);
        unsafe { pull(set, m.as_ptr().add(48), m.as_ptr().add(80), m.as_ptr(), 96, y.as_mut_ptr()) };
        let mut want = [0.0; 32];
        for j in (0..64).filter(|j| set >> j & 1 > 0) {
            let a: f64 = (0..16).map(|c| m[48 + c] as f64 * m[j * 96 + 80 + c] as f64).sum();
            (0..32).for_each(|c| want[c] += m[j * 96 + c] as f64 / (1.0 + (-a / 4.0).exp()));
        }
        near(&y, &want, 1e-4);

        let v: [Vec<f32>; 4] = std::array::from_fn(|_| some(8));
        let (mut e, mut o) = (vec![0.0; 8], vec![0.0; 8]);
        unsafe { swiglu([v[0].as_ptr(), v[1].as_ptr()], [v[2].as_ptr(), v[3].as_ptr()], [e.as_mut_ptr(), o.as_mut_ptr()], 8) };
        let (c, [a, b, p, q]) = (0.5f64.sqrt(), v.map(|v| f(&v)));
        let y: Vec<[f64; 2]> = (0..8).map(|i| [1.0, -1.0].map(|s| silu(c * (a[i] + s * b[i])) * c * (p[i] + s * q[i]))).collect();
        near(&e, &y.iter().map(|y| c * (y[0] + y[1])).collect::<Vec<_>>(), 1e-5);
        near(&o, &y.iter().map(|y| c * (y[0] - y[1])).collect::<Vec<_>>(), 1e-5);
    }

    /// Rows of a game and of a line beside it, against a plain softmax.
    #[test]
    fn attention() {
        let mut r = rng(8);
        let mut some = |n: usize| (0..n).map(|_| r()).collect::<Vec<f32>>();
        let (q, k, v) = (some(64), some(64 * 20).into_iter().map(bf16).collect::<Vec<_>>(), some(64 * 20).into_iter().map(bf16).collect::<Vec<_>>());
        let (rest, mut score, mut y) = ([17u32, 11, 19], [0.0; 24], [0.0; 64]);
        unsafe { attend(q.as_ptr(), k.as_ptr(), v.as_ptr(), 10, &rest, 0.1, score.as_mut_ptr(), y.as_mut_ptr()) };
        let rows: Vec<usize> = (0..10).chain(rest.map(|r| r as usize)).collect();
        let p: Vec<f64> = rows.iter().map(|r| (0..64).map(|c| q[c] as f64 * bf(k[r * 64 + c]) as f64).sum::<f64>() * 0.1).map(f64::exp).collect();
        let sum: f64 = p.iter().sum();
        let want: Vec<f64> = (0..64).map(|c| rows.iter().zip(&p).map(|(r, p)| p / sum * bf(v[r * 64 + c]) as f64).sum()).collect();
        near(&y, &want, 1e-5);
    }

    fn rate(what: &str, macs: usize, mut f: impl FnMut()) {
        (0..2000).for_each(|_| f());
        let t = Instant::now();
        (0..20000).for_each(|_| f());
        let ns = t.elapsed().as_nanos() as f64 / 2e4;
        println!("{what:40} {ns:8.0} ns {:6.1} a ns", macs as f64 / ns);
    }

    #[test]
    #[ignore]
    fn bench() {
        let mut r = rng(1);
        let mut some = |n: usize| (0..n).map(|_| r()).collect::<Vec<f32>>();
        let half = |v: Vec<f32>| v.into_iter().map(bf16).collect::<Vec<_>>();
        unsafe {
            for (outs, ins) in [(96, 64), (64, 128), (64, 64)] {
                let p = Pack::new(ins, &[&half(some(outs * ins))]);
                let (x, mut y) = (some(6 * ins), vec![0.0; 6 * outs]);
                rate(&format!("pack {outs} x {ins}, 6 rows"), 6 * outs * ins, || p.mul::<false>(x.as_ptr(), ins, 6, y.as_mut_ptr(), outs));
            }
            let (m, mut out) = (some(64 * 96), [0.0; 32]);
            rate("pull, 6 of 64", 6 * 48, || pull(std::hint::black_box(0x8100_4010_0008_1000), m.as_ptr(), m.as_ptr().add(32), m.as_ptr(), 96, out.as_mut_ptr()));
            let (film, mut u) = (some(64), some(64));
            rate("gelu, film: 64", 64, || gelu_film(u.as_mut_ptr(), film.as_ptr(), 64));
            let (x, mut y) = (some(1536), vec![0.0; 1536]);
            rate("norm of 64", 64, || norm(x.as_ptr(), y.as_mut_ptr(), 64));
            rate("norm of 1536", 1536, || norm(x.as_ptr(), y.as_mut_ptr(), 1536));
            let w8 = crate::mem::Mem::<i8>::new(768 * 64, false);
            some(768 * 64).iter().enumerate().for_each(|(i, x)| *w8.at(i) = (x * 127.0) as i8);
            let (w16, s, x) = (half(some(768 * 64)), vec![0.01; 64], some(768 * 6));
            let q = crate::mem::Mem::<i16>::new(768 * 6, false);
            for rows in [Rows::I8(w8.at(0), s.as_ptr()), Rows::Bf16(w16.as_ptr())] {
                let w = Mat { w: rows, rows: 64, cols: 768, halves: false };
                for n in [1, 2, 4, 6] {
                    let xs: Vec<In> = (0..n).map(|m| In::fixed(x.as_ptr().add(m * 768), 384, q.at(m * 768))).collect();
                    rate(&format!("64 rows of 768, {n} tokens, int8 {}", w.int8()), 64 * 768 * n, || w.mul(0, 64, &xs, y.as_mut_ptr(), 64));
                }
            }
            rate("fixed, 768", 768, || {
                std::hint::black_box(In::fixed(x.as_ptr(), 384, q.at(0)));
            });
        }
    }
}
