//! The Reader (allie.lichess.reference's `reader`; SPEC.md, 4.5): a small transformer over the positions of a tree, which says what the
//! log-probabilities of the eight likeliest moves gain. Every thread runs `Run::all`, as in model.rs.

#![allow(clippy::missing_safety_doc)]

use crate::kernels::{axpy, gelu_exact, inner, layer_norm, mix, Mat, Pack, Rows};
use crate::mem::Mem;
use crate::pool::{split, Pool};
use crate::simd::{In, Number, VL};
use crate::weights::{Names, Store};

const D: usize = 384;
const HEADS: usize = 6;
const HIDDEN: usize = 4 * D;
/// A position's numbers, the hidden states aside: the stats and the line [12], values by the tail's second reading of token 0 [8] and by the
/// model's first [8], the context [12], a move's log-probability [1], by the second reading, and what that is more [2].
pub const SMALL: usize = 43;
/// Values less token 0's follow the values: backed up by these.
pub const BETAS: [f32; 4] = [0.0, 3.0, 10.0, 30.0];

/// A tree as the Reader sees it: token 0 the position at hand, 1 to 8 its likeliest moves.
pub struct Page {
    /// [tokens x SMALL]
    pub small: Vec<f32>,
    /// Hidden states, token 0's by the tail; and by the model.
    pub h: Vec<Vec<f32>>,
    pub first: Vec<f32>,
    pub parent: Vec<usize>,
    pub depth: Vec<usize>,
    /// The eight moves as their mover sees them.
    pub moves: [usize; 8],
}

impl Page {
    /// Whom a position attends to: itself, the one before it, those after it, its siblings and token 0, which attends to all.
    fn near(&self, i: usize) -> Vec<usize> {
        let p = &self.parent;
        (0..p.len()).filter(|&j| i == 0 || j == 0 || i == j || p[i] == j || p[j] == i || p[i] == p[j]).collect()
    }
}

struct Linear {
    w: Mat,
    b: Vec<f32>,
}

/// Weights and biases of a layer norm.
type Norm = [Vec<f32>; 2];

struct Layer {
    one: Norm,
    qkv: Linear,
    o: Linear,
    two: Norm,
    up: Linear,
    down: Linear,
}

pub struct Reader {
    small: Pack,
    h: Linear, // with every token's biases
    first: Linear,
    _first: Vec<u16>,
    context: Vec<f32>, // biases of token 0, and of the moves
    told: Vec<f32>,
    depth: *const u16, // [16, D]
    moves: *const u16, // [1968, D]
    layers: Vec<Layer>,
    norm: Norm,
    out: (Vec<u16>, f32),
    say: f32,
    /// Of every token: the stream, what a matrix reads of it, queries, keys and values or hidden units, what attention gives; a thread's own.
    x: Mem<f32>,
    u: Mem<f32>,
    w: Mem<f32>,
    y: Mem<f32>,
    tmp: Mem<f32>,
}

unsafe impl Send for Reader {}
unsafe impl Sync for Reader {}

impl Reader {
    pub fn new(look: &Store, width: usize) -> Result<Reader, String> {
        let w = Names { model: look, tail: None };
        let name = |k: &str| format!("reader.{k}");
        let floats = |k: &str, n: usize| w.f32(&name(k), &[n]).map(|v| v.to_vec());
        let table = |k: &str, n: usize, d: usize| w.bf16(&name(&format!("{k}.weight")), &[n, d]);
        let linear = |k: &str, n: usize, d: usize| Ok::<_, String>(Linear { w: w.mat(&name(&format!("{k}.weight")), &[n, d], false)?, b: floats(&format!("{k}.bias"), n)? });
        let norm = |k: &str| Ok::<_, String>([floats(&format!("{k}.weight"), D)?, floats(&format!("{k}.bias"), D)?]);
        let layer = |j: usize| {
            let k = |s: &str| format!("layers.{j}.{s}");
            Ok::<_, String>(Layer {
                one: norm(&k("one"))?,
                qkv: linear(&k("qkv"), 3 * D, D)?,
                o: linear(&k("o"), D, D)?,
                two: norm(&k("two"))?,
                up: linear(&k("mlp.0"), HIDDEN, D)?,
                down: linear(&k("mlp.2"), D, HIDDEN)?,
            })
        };
        let own = table("own", D, width + 8)?;
        let parts = [(table("s", D, 12)?, 12), (table("v", D, 8)?, 8), (own, width + 8), (table("x", D, 12)?, 12), (table("told", D, 1)?, 1), (table("look", D, 2)?, 2)];
        let row = |r: usize| parts.iter().flat_map(move |&(m, n)| &m[r * n + if n > width { width } else { 0 }..(r + 1) * n]).copied();
        let small: Vec<u16> = (0..D).flat_map(row).collect();
        let sum = |names: &[&str]| {
            let of = names.iter().map(|k| floats(&format!("{k}.bias"), D)).collect::<Result<Vec<_>, _>>()?;
            Ok::<_, String>((0..D).map(|i| of.iter().map(|b| b[i]).sum()).collect())
        };
        let first: Vec<u16> = own.chunks(width + 8).flat_map(|r| &r[..width]).copied().collect();
        Ok(Reader {
            small: Pack::new(SMALL, &[&small]),
            h: Linear { b: sum(&["s", "h", "v", "own"])?, ..linear("h", D, width)? },
            first: Linear { w: Mat { w: Rows::Bf16(first.as_ptr()), rows: D, cols: width, halves: false }, b: vec![0.0; D] },
            _first: first,
            context: sum(&["x"])?,
            told: sum(&["told", "look"])?,
            depth: table("depth", 16, D)?.as_ptr(),
            moves: table("move", 1968, D)?.as_ptr(),
            layers: (0..4).map(layer).collect::<Result<_, _>>()?,
            norm: norm("norm")?,
            out: (table("out", 1, D)?.to_vec(), floats("out.bias", 1)?[0]),
            say: w.f32(&name("say"), &[])?[0],
            x: Mem::default(),
            u: Mem::default(),
            w: Mem::default(),
            y: Mem::default(),
            tmp: Mem::default(),
        })
    }

    /// What the eight moves gain.
    pub fn read(&mut self, pool: &Pool, p: &Page) -> [f32; 8] {
        let (n, nt) = (p.parent.len(), pool.n());
        for (m, size) in [(&mut self.x, n * D), (&mut self.u, n * D), (&mut self.w, n * HIDDEN), (&mut self.y, n * D), (&mut self.tmp, nt * n * D)] {
            m.grow(size);
        }
        let me = &*self;
        pool.run(&|t| unsafe { Run { r: me, p, pool, t, nt, n, tmp: me.tmp.at(t * n * D) }.all() });
        std::array::from_fn(|j| unsafe {
            let u = me.u.at(0);
            norm(me.x.at((1 + j) * D), &me.norm, u);
            inner(me.out.0.as_ptr(), u, D) + me.out.1 + 10.0 * me.say * p.small[(1 + j) * SMALL + SMALL - 1]
        })
    }
}

/// y = the layer norm of x
unsafe fn norm(x: *const f32, w: &Norm, y: *mut f32) {
    std::ptr::copy_nonoverlapping(x, y, D);
    layer_norm(y, D);
    for i in (0..D).step_by(VL) {
        f32::ld(y.add(i)).fma(f32::ld(w[0].as_ptr().add(i)), f32::ld(w[1].as_ptr().add(i))).st(y.add(i));
    }
}

struct Run<'a> {
    r: &'a Reader,
    p: &'a Page,
    pool: &'a Pool,
    t: usize,
    nt: usize,
    n: usize,
    tmp: *mut f32,
}

impl Run<'_> {
    unsafe fn all(&self) {
        let (r, p) = (self.r, self.p);
        self.each(|k| {
            let x = r.x.at(k * D);
            r.small.mul::<false>(p.small.as_ptr().add(k * SMALL), SMALL, 1, x, D);
            axpy(1.0, r.depth.add(p.depth[k].min(15) * D), x, D);
            if k == 0 {
                axpy(1.0, r.context.as_ptr(), x, D);
            } else if k <= 8 {
                axpy(1.0, r.moves.add(p.moves[k - 1] * D), x, D);
                axpy(1.0, r.told.as_ptr(), x, D);
            }
        });
        let h: Vec<In> = p.h.iter().map(|h| In::new(h.as_ptr())).collect();
        self.add(&r.h, &h);
        self.add(&r.first, &[&[In::new(p.first.as_ptr())], &h[1..]].concat());
        let of = |m: &Mem<f32>, by: usize| (0..self.n).map(|k| In::new(m.at(k * by))).collect::<Vec<_>>();
        let (u, w, y) = (of(&r.u, D), of(&r.w, HIDDEN), of(&r.y, D));
        let near: Vec<Vec<usize>> = self.mine().map(|k| p.near(k)).collect();
        for l in &r.layers {
            self.each(|k| norm(r.x.at(k * D), &l.one, r.u.at(k * D)));
            self.set(&l.qkv, &u, |_, _| ());
            self.each(|k| {
                let (all, near) = (r.w.at(0), &near[k / self.nt]);
                for h in (0..D).step_by(D / HEADS) {
                    mix(all.add(k * HIDDEN + h), all.add(D + h), all.add(2 * D + h), HIDDEN, D / HEADS, near.iter().copied(), 0.125, self.tmp, r.y.at(k * D + h));
                }
            });
            self.add(&l.o, &y);
            self.each(|k| norm(r.x.at(k * D), &l.two, r.u.at(k * D)));
            self.set(&l.up, &u, |y, n| gelu_exact(y, n));
            self.pool.barrier(self.t);
            self.add(&l.down, &w);
        }
    }

    fn mine(&self) -> std::iter::StepBy<std::ops::Range<usize>> {
        (self.t..self.n.max(self.t)).step_by(self.nt)
    }

    /// f(token) for this thread's, between two waits for the others.
    unsafe fn each(&self, f: impl FnMut(usize)) {
        self.pool.barrier(self.t);
        self.mine().for_each(f);
        self.pool.barrier(self.t);
    }

    /// w = f(W x + b), this thread's rows of every token's.
    unsafe fn set(&self, w: &Linear, x: &[In], f: impl Fn(*mut f32, usize)) {
        split(&[(w.w.rows, 1)], self.t, self.nt, |_, lo, hi| {
            w.w.mul(lo, hi, x, self.r.w.at(lo), HIDDEN);
            for k in 0..self.n {
                let y = self.r.w.at(k * HIDDEN + lo);
                axpy(1.0, w.b.as_ptr().add(lo), y, hi - lo);
                f(y, hi - lo);
            }
        });
    }

    /// The stream += W x + b, likewise.
    unsafe fn add(&self, w: &Linear, x: &[In]) {
        split(&[(D, 1)], self.t, self.nt, |_, lo, hi| {
            let n = hi - lo;
            w.w.mul(lo, hi, x, self.tmp, n);
            for k in 0..self.n {
                let y = self.r.x.at(k * D + lo);
                axpy(1.0, self.tmp.add(k * n), y, n);
                axpy(1.0, w.b.as_ptr().add(lo), y, n);
            }
        });
    }
}
