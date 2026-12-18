//! The model and its tail: one step reads some positions of some games' lines, by one network, on all threads (allie.lichess.reference's
//! `forward`; SPEC.md, 1). Every thread runs the same code over its own share of each phase's work and waits for the others at its end
//! (`sync`). Sums are FP32 throughout; only what is kept for later positions (`Lines`) is BF16.

#![allow(clippy::missing_safety_doc, clippy::needless_range_loop)]

use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::OnceLock;
use std::time::Instant;

use crate::board::{clock, each, View, MOST, PAWN};
use crate::chess::vocab;
use crate::kernels::*;
use crate::mem::Mem;
use crate::pool::{split, Pool};
use crate::reader::{Page, Reader};
use crate::simd::{sigmoid, In, Number, V, VL};
use crate::weights::*;

pub const MOVE: usize = 378;
pub const MOVES: usize = 1968;
/// The outputs that are ever read: the moves, 4 others, think time (63), win, draw and loss.
pub const OUTS: usize = 2038;

const PHASES: [&str; 16] = ["wake", "board", "input", "squares' rows", "squares", "moves", "squares' out", "qkv", "attention", "o", "router", "up", "down", "head rows", "head", "reader"];
const WAKE: usize = 0;
const BOARD: usize = 1;
const INPUT: usize = 2;
const READ: usize = 3;
const SQUARES: usize = 4;
const ROUND: usize = 5;
const WRITE: usize = 6;
const QKV: usize = 7;
const ATTENTION: usize = 8;
const O: usize = 9;
const ROUTER: usize = 10;
const UP: usize = 11;
const DOWN: usize = 12;
const HEAD_ROWS: usize = 13;
const HEAD: usize = 14;
const READER: usize = 15;

/// What later positions read of a game's: keys, values, embeddings, what the squares hand on, and where their men stood a position before.
/// A row a position; a tree's go after its game's.
pub struct Lines {
    rows: usize,
    heads: usize,
    k: Mem<u16>,
    v: Mem<u16>,
    e: Mem<u16>,
    taps: Mem<u16>,
    came: Mem<u8>,
}

impl Lines {
    /// Costs memory only for rows that are written.
    pub fn new(c: &Config, rows: usize) -> Lines {
        let kv = || Mem::new(c.layers * c.heads() * rows * 64, false);
        Lines { rows, heads: c.heads(), k: kv(), v: kv(), e: Mem::new(rows * c.width, false), taps: Mem::new(c.taps() * rows * 4096, false), came: Mem::new(rows * 64, false) }
    }

    fn head(&self, i: usize, h: usize) -> usize {
        (i * self.heads + h) * self.rows * 64
    }

    fn tap(&self, j: usize, row: usize) -> *mut u16 {
        self.taps.at((j * self.rows + row) * 4096)
    }
}

/// A position to read.
pub struct Token {
    pub lines: *const Lines,
    /// Its place in its line, which is moves played.
    pub place: usize,
    /// It attends to its game's first `sees` rows and to those of `rest`: its line's in the tree, then its own, which is written.
    pub sees: usize,
    pub rest: Vec<u32>,
    pub token: usize,
    pub board: [u8; 68],
    pub moved: [u64; 2],
    pub feats: [f32; 3],
    /// At place 0: the header's columns.
    pub header: Option<[u16; 10]>,
    pub wanted: bool,
}

unsafe impl Send for Token {}
unsafe impl Sync for Token {}

impl Token {
    pub fn row(&self) -> usize {
        self.rest[self.rest.len() - 1] as usize
    }

    /// The row of the position lag + 1 before it.
    fn before(&self, lag: usize) -> usize {
        match self.rest.len().checked_sub(2 + lag) {
            Some(j) => self.rest[j] as usize,
            None => self.place - 1 - lag,
        }
    }
}

/// Of a position that was wanted: the final hidden state, and the logits, OUTS of them from MOVE on, moves as White sees the board.
pub struct Out {
    pub h: Vec<f32>,
    pub z: Vec<f32>,
}

/// A move's mirror image, ranks turned; and the first move between two squares (a promotion's: to no man; the queen's is 3 on).
pub struct Table {
    pub mirror: Vec<usize>,
    first: Vec<usize>,
}

pub fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| {
        let (v, mut first) = (vocab(), vec![usize::MAX; 4096]);
        let index = |fr: u8, to: u8, up: u8| (v.token(fr, to, up) as usize) - MOVE;
        for (i, [fr, to, _]) in v.table.iter().enumerate().rev() {
            first[*fr as usize * 64 + *to as usize] = i;
        }
        Table { mirror: v.table.iter().map(|&[fr, to, up]| index(fr ^ 56, to ^ 56, up)).collect(), first }
    })
}

/// What a step computes, by token.
#[derive(Default)]
struct State {
    views: Vec<UnsafeCell<Option<View>>>,
    was: Vec<[[u8; 64]; 8]>, // where each square's man stood lag + 1 positions before
    seen: Vec<usize>,        // the token as the mover sees it
    skips: Vec<UnsafeCell<[f32; 4]>>,
    picks: Vec<UnsafeCell<[(usize, f32); 8]>>,
    planes: Mem32,
    board: Mem32,
    channels: Mem32,
    x: Mem32,
    x0: Mem32,
    x2: Mem32,
    h: Mem32,
    qkv: Mem32,
    y: Mem32,
    saved: [Mem32; 4], // after three blocks for later ones, and for the end
    z: Mem32,
    hid: Mem32,
    experts: Mem32,
    read: Mem32,
    film: Mem32,
    s: Mem32, // the squares' states
    n: Mem32,
    w: Mem32,
    squeezed: Mem32,
    fold: Mem32,
    kv: Mem32,
    look: Mem32,
    looked: Mem32,
    m: Mem32, // the moves'
    slot_film: Mem32,
    enter: Mem32,
    give: Mem32,
    slot_qkv: Mem32,
    seats: Mem32,
    last: Mem32,
    gates: Mem32,
    ask: Mem32,
    pair: Mem32,
    score: Mem32,
    out: Mem32,
    tmp: Mem32, // each thread's
    fix: Mem<i16>,
}

type Mem32 = Mem<f32>;

pub struct Engine {
    pub config: Config,
    pub pool: Pool,
    input: Input,
    nets: Vec<Net>,
    reader: Option<Reader>,
    state: State,
    times: UnsafeCell<([f64; PHASES.len()], Option<Instant>)>,
    _stores: Vec<Store>,
}

unsafe impl Sync for Engine {}
unsafe impl Send for Engine {}

impl Engine {
    /// The model's network, then the tail's if there is one.
    pub fn new(pool: Pool, model: Store, look: Option<Store>) -> Result<Engine, String> {
        let config: Config = serde_json::from_str(&model.config).map_err(|e| format!("the model's config: {e}"))?;
        let own = Names { model: &model, tail: None };
        let (mut nets, mut reader) = (vec![Net::new(&own, &config)?], None);
        if let Some(look) = &look {
            let of: serde_json::Value = serde_json::from_str(&look.config).map_err(|e| format!("the lookahead's config: {e}"))?;
            if of["model_sha256"] != config.model_sha256 {
                return Err("a lookahead of another model".into());
            }
            if serde_json::json!([of["betas"], of["ways"], of["floor"]]) != serde_json::json!([[0, 3, 10, 30], 8, -12]) {
                return Err("a lookahead that this engine doesn't know".into());
            }
            nets.push(Net::new(&Names { model: &model, tail: Some(look) }, &config)?);
            reader = Some(Reader::new(look, config.width)?);
        }
        let input = Input::new(&own, &config)?;
        Ok(Engine { config, pool, input, nets, reader, state: State::default(), times: Default::default(), _stores: [Some(model), look].into_iter().flatten().collect() })
    }

    /// Seconds in each phase since the last call; on: go on counting.
    pub fn profile(&mut self, on: bool) -> Vec<(&'static str, f64)> {
        let t = self.times.get_mut();
        let out = PHASES.into_iter().zip(std::mem::take(&mut t.0)).collect();
        t.1 = on.then(Instant::now);
        out
    }

    /// What the likeliest moves gain by a tree: in h.
    pub fn judge(&mut self, p: &Page) -> Out {
        let start = Instant::now();
        let h = self.reader.as_mut().expect("a lookahead").read(&self.pool, p).into();
        let t = self.times.get_mut();
        if t.1.is_some() {
            t.0[READER] += start.elapsed().as_secs_f64();
        }
        Out { h, z: Vec::new() }
    }

    /// Reads tokens by a network; those of one line must be in order, and what they read of others read before. Returns the wanted ones' words.
    pub fn step(&mut self, net: usize, tokens: &[&Token]) -> Vec<Out> {
        let (n, nt, want) = (tokens.len(), self.pool.n(), (0..tokens.len()).filter(|&k| tokens[k].wanted).collect::<Vec<_>>());
        if n == 0 {
            return Vec::new();
        }
        self.state.ready(&self.config, tokens, nt);
        if let Some(t) = &mut self.times.get_mut().1 {
            *t = Instant::now();
        }
        let me = &*self;
        me.pool.run(&|t| unsafe {
            let run = Run { e: me, c: &me.config, net: &me.nets[net], s: &me.state, tokens, want: &want, t, nt, n, d: me.config.width, solo: n <= 2, tmp: me.state.tmp.at(t * n * TMP), fix: me.state.fix.at(t * n * TMP) };
            run.all()
        });
        let of = |p: *const f32, n: usize| unsafe { std::slice::from_raw_parts(p, n).to_vec() };
        let word = |(a, &k): (usize, &usize)| {
            let mut z = of(me.state.out.at(a * OUTS), OUTS);
            if tokens[k].board[64] == 0 {
                z[..MOVES].copy_from_slice(&table().mirror.iter().map(|&m| unsafe { *me.state.out.at(a * OUTS + m) }).collect::<Vec<_>>());
            }
            Out { h: of(me.state.last.at(a * me.config.width), me.config.width), z }
        };
        want.iter().enumerate().map(word).collect()
    }
}

/// Numbers of a thread's own memory, a token.
const TMP: usize = 4 * 2048;

impl State {
    fn ready(&mut self, c: &Config, tokens: &[&Token], nt: usize) {
        let (n, d) = (tokens.len(), c.width);
        self.views.resize_with(n, || UnsafeCell::new(None));
        self.skips.resize_with(n, Default::default);
        self.picks.resize_with(n, Default::default);
        let seats = 64 * c.seats;
        for (m, size) in [
            (&mut self.planes, 4096),
            (&mut self.board, 1024),
            (&mut self.channels, 1024),
            (&mut self.x, d),
            (&mut self.x0, d),
            (&mut self.x2, d),
            (&mut self.h, d * if n <= 2 { nt } else { 1 }),
            (&mut self.qkv, 3 * d),
            (&mut self.y, d),
            (&mut self.z, c.experts),
            (&mut self.hid, 2 * 2048),
            (&mut self.experts, 2 * c.topk * 512),
            (&mut self.read, 64 * c.planes),
            (&mut self.film, 64 * c.blocks),
            (&mut self.s, 4096),
            (&mut self.n, 4096),
            (&mut self.w, 2 * 64 * 96),
            (&mut self.squeezed, 64 * c.planes),
            (&mut self.fold, 64 * c.planes),
            (&mut self.kv, 64 * 128),
            (&mut self.look, 64 * c.looks),
            (&mut self.looked, 64 * c.looks),
            (&mut self.m, 4096),
            (&mut self.slot_film, 64),
            (&mut self.enter, seats),
            (&mut self.give, 4096),
            (&mut self.slot_qkv, 64 * 192),
            (&mut self.seats, seats),
            (&mut self.last, d),
            (&mut self.gates, 64),
            (&mut self.ask, 64),
            (&mut self.pair, 64 * 128),
            (&mut self.score, 64),
            (&mut self.out, OUTS),
            (&mut self.tmp, nt * TMP),
        ] {
            m.grow(n * size);
        }
        self.fix.grow(n * nt * TMP);
        self.saved.iter_mut().for_each(|m| m.grow(n * d));
        self.was.clear();
        self.seen.clear();
        for k in tokens {
            let (lines, mut tok) = (unsafe { &*k.lines }, k.token);
            let mut came: [u8; 64] = std::array::from_fn(|s| s as u8 ^ 56); // the views alternate
            if (MOVE..MOVE + MOVES).contains(&tok) {
                if k.board[64] == 1 {
                    tok = MOVE + table().mirror[tok - MOVE];
                }
                let [fr, to, _] = vocab().table[tok - MOVE];
                (came[fr as usize ^ 56], came[to as usize ^ 56]) = (to, fr);
            }
            let row = |r: usize| unsafe { &mut *(lines.came.at(64 * r) as *mut [u8; 64]) };
            *row(k.row()) = came;
            let mut was = [came; 8];
            for lag in 1..c.lags.min(k.place) {
                let before = *row(k.before(lag - 1));
                was[lag] = was[lag - 1].map(|s| before[s as usize]);
            }
            self.was.push(was);
            self.seen.push(tok);
        }
    }
}

struct Run<'a> {
    e: &'a Engine,
    c: &'a Config,
    net: &'a Net,
    s: &'a State,
    tokens: &'a [&'a Token],
    want: &'a [usize],
    t: usize,
    nt: usize,
    n: usize,
    d: usize,
    /// One or two tokens: what is cheaper than waiting for another thread, each does for itself.
    solo: bool,
    tmp: *mut f32,
    fix: *mut i16,
}

impl Run<'_> {
    unsafe fn all(&self) {
        self.sync(WAKE);
        self.input();
        for i in 0..self.c.layers {
            if let Some(j) = self.c.loops.iter().position(|&l| l == i) {
                self.squares_and_moves(i, j);
            }
            self.attention(i);
            self.mlp(i);
        }
        if !self.want.is_empty() {
            self.head();
        }
    }

    /// The end of a phase.
    #[inline]
    unsafe fn sync(&self, phase: usize) {
        self.e.pool.barrier(self.t);
        if self.t == 0 {
            let (sum, last) = &mut *self.e.times.get();
            if let Some(last) = last {
                sum[phase] += last.elapsed().as_secs_f64();
                *last = Instant::now();
            }
        }
    }

    /// This thread's of n things that cost the same, in pieces of `by`.
    fn share(&self, n: usize, by: usize) -> Range<usize> {
        let at = |t: usize| (n.div_ceil(by) * t / self.nt * by).min(n);
        at(self.t)..at(self.t + 1)
    }

    /// This thread's of n things, every nt-th.
    fn mine(&self, n: usize) -> std::iter::StepBy<Range<usize>> {
        (self.t..n.max(self.t)).step_by(self.nt)
    }

    /// This thread's part of several jobs of (steps, cost a step) each: f(job, from, to), in eights.
    fn split(&self, jobs: &[(usize, usize)], f: impl FnMut(usize, usize, usize)) {
        split(jobs, self.t, self.nt, f);
    }

    /// y = W x for several matrices and all of x's tokens; y a token after another.
    unsafe fn rows(&self, x: &[In], of: &[(&Mat, &Mem32)]) {
        let jobs: Vec<_> = of.iter().map(|(w, _)| (w.rows, w.cols)).collect();
        self.split(&jobs, |j, lo, hi| of[j].0.mul(lo, hi, x, of[j].1.at(lo), of[j].0.rows));
    }

    fn each(&self, m: &Mem32, by: usize) -> Vec<In> {
        (0..self.n).map(|k| In::new(m.at(k * by))).collect()
    }

    /// The same for int8 rows, n numbers each, from place `at` of this thread's memory for them.
    unsafe fn fixed(&self, x: Vec<In>, w: &Mat, n: usize, at: usize) -> Vec<In> {
        if w.int8() { x.iter().enumerate().map(|(j, x)| In::fixed(x.f, n / 2, self.fix.add(at + j * n))).collect() } else { x }
    }

    unsafe fn view(&self, k: usize) -> &View {
        (*self.s.views[k].get()).as_ref().unwrap()
    }

    unsafe fn input(&self) {
        let (s, w, d) = (self.s, &self.e.input, self.d);
        for k in self.mine(self.n) {
            let t = self.tokens[k];
            *s.views[k].get() = Some(View::new(&t.board, t.moved, &mut *(s.planes.at(k * 4096) as *mut [[f32; 64]; 64])));
        }
        self.sync(BOARD);
        let mut u = [0f32; 6 * 64];
        for q in self.share(self.n * 64, 1).step_by(6) {
            let n = 6.min(self.share(self.n * 64, 1).end - q);
            w.first.mul::<false>(s.planes.at(q * 64), 64, n, u.as_mut_ptr(), 64);
            gelu(u.as_mut_ptr(), 64 * n);
            w.squeeze.mul::<false>(u.as_ptr(), 64, n, s.board.at(q * 16), 16);
        }
        self.sync(BOARD);
        for k in self.mine(self.n) {
            let b = s.board.at(k * 1024);
            layer_norm(b, 1024);
            (0..1024).for_each(|i| *s.channels.at(k * 1024 + i % 16 * 64 + i / 16) = *b.add(i));
        }
        self.sync(BOARD);
        let b = self.each(&s.channels, 1024);
        self.split(&[(d, 1024)], |_, lo, hi| {
            let n = hi - lo;
            w.out.mul(lo, hi, &b, self.tmp, n);
            for (k, t) in self.tokens.iter().enumerate() {
                let (v, x, b) = (self.view(k), s.x.at(k * d + lo), self.tmp.add(k * n));
                v.meta.iter().for_each(|r| axpy(1.0, w.meta.add(r * d + lo), b, n));
                times(b, v.inside, x, n);
                axpy(1.0, w.embed[0].add(s.seen[k] * d + lo), x, n);
                for (c, f) in clock(&t.feats).iter().enumerate().filter(|(_, f)| **f != 0.0) {
                    axpy(*f, w.clock.add(c * d + lo), x, n);
                }
                t.header.iter().flatten().for_each(|r| axpy(1.0, w.header[0].add(*r as usize * d + lo), x, n));
                let e = (*t.lines).e.at(t.row() * d + lo);
                (0..n).step_by(VL).for_each(|i| f32::ld(x.add(i)).st_bf16(e.add(i)));
            }
        });
        self.sync(INPUT);
        for k in self.mine(self.n) {
            let (t, x, x0, x2) = (self.tokens[k], s.x.at(k * d), s.x0.at(k * d), s.x2.at(k * d));
            if t.place > 0 {
                let c = self.c.smear * sigmoid(inner(w.smear.as_ptr(), x, 16));
                axpy(c, (*t.lines).e.at(t.before(0) * d), x, d);
            }
            norm(x, x0, d);
            std::ptr::copy_nonoverlapping(x0, x, d);
            std::ptr::write_bytes(x2, 0, d);
            axpy(1.0, w.embed[1].add(s.seen[k] * d), x2, d);
            t.header.iter().flatten().for_each(|r| axpy(1.0, w.header[1].add(*r as usize * d), x2, d));
            norm(x2, x2, d);
            for (j, c) in self.c.skip.iter().enumerate() {
                (*s.skips[k].get())[j] = c * sigmoid(inner(w.skip.as_ptr().add(16 * j), x0, 16));
            }
            self.enter(0, k, 0..d);
        }
        self.sync(INPUT);
    }

    /// Numbers r of token k's stream as block i starts: with an earlier block's, and, unless squares and moves come first, blended.
    unsafe fn enter(&self, i: usize, k: usize, r: Range<usize>) {
        let (x, at) = (self.s.x.at(k * self.d + r.start), k * self.d + r.start);
        if let Some(j) = self.c.skip_out.iter().position(|&o| o == i) {
            axpy((*self.s.skips[k].get())[j], self.s.saved[self.c.skip_in.len() - 1 - j].at(at), x, r.len());
        }
        if i < self.c.layers && !self.c.loops.contains(&i) {
            self.blend(i, k, r);
        }
    }

    unsafe fn blend(&self, i: usize, k: usize, r: Range<usize>) {
        let (at, [a, b, c]) = (k * self.d + r.start, self.c.residual[i]);
        let x = self.s.x.at(at);
        times(x, a, x, r.len());
        axpy(b, self.s.x0.at(at), x, r.len());
        axpy(c, self.s.x2.at(at), x, r.len());
    }

    /// The stream, normed, of every token.
    unsafe fn hidden(&self, phase: usize) -> Vec<In> {
        let (d, first) = (self.d, if self.solo { self.t * self.n } else { 0 });
        let h = |k: usize| self.s.h.at((first + k) * d);
        if self.solo {
            (0..self.n).for_each(|k| norm(self.s.x.at(k * d), h(k), d));
        } else {
            self.mine(self.n).for_each(|k| norm(self.s.x.at(k * d), h(k), d));
            self.sync(phase);
        }
        (0..self.n).map(|k| In::new(h(k))).collect()
    }

    unsafe fn attention(&self, i: usize) {
        let (s, b, d, heads) = (self.s, &self.net.blocks[i], self.d, self.c.heads());
        let h = self.fixed(self.hidden(QKV), &b.qkv, d, 0);
        self.rows(&h, &[(&b.qkv, &s.qkv)]);
        self.sync(QKV);
        // q, k and v of a half's heads in turn
        let own = |k: usize, j: usize| s.qkv.at(k * 3 * d + (j / (heads / 2) * 3 * heads / 2 + j % (heads / 2)) * 64);
        let part = heads / 2 * 64;
        let keys = |k: usize, j: usize| {
            let (t, u) = (self.tokens[k], own(k, j));
            let (kept, w) = ((*t.lines).head(i, j) + t.row() * 64, &self.e.input);
            for v in [u, u.add(part)] {
                norm(v, v, 64);
                turn(v, w.cos.add(16 * t.place), w.sin.add(16 * t.place));
            }
            let v = u.add(2 * part);
            let g = 2.0 * sigmoid(inner(b.ve_gate.as_ptr().add(16 * j), h[k].f, 16));
            axpy(g, w.embed[2 + self.c.value_embed[i]].add(s.seen[k] * d + 64 * j), v, 64);
            for c in (0..64).step_by(VL) {
                f32::ld(u.add(part + c)).st_bf16((*t.lines).k.at(kept + c));
                f32::ld(v.add(c)).st_bf16((*t.lines).v.at(kept + c));
            }
        };
        let look = |k: usize, j: usize| {
            let (t, y) = (self.tokens[k], s.y.at(k * d + 64 * j));
            let (l, at) = (&*t.lines, (*t.lines).head(i, j));
            attend(own(k, j), l.k.at(at), l.v.at(at), t.sees, &t.rest, self.c.attn_scale, self.tmp, y);
            less_own(y, l.v.at(at + t.row() * 64), b.xsa[j], sigmoid(inner(b.gate.as_ptr().add(16 * j), h[k].f, 16)));
        };
        if self.n == 1 {
            self.mine(heads).for_each(|j| {
                keys(0, j);
                look(0, j);
            });
        } else {
            self.mine(self.n * heads).for_each(|u| keys(u / heads, u % heads));
            self.sync(ATTENTION);
            self.mine(self.n * heads).for_each(|u| look(u / heads, u % heads));
        }
        self.sync(ATTENTION);
        let y = self.fixed(self.each(&s.y, d), &b.o, d, 0);
        self.split(&[(d, d / 2)], |_, lo, hi| {
            b.o.mul(lo, hi, &y, self.tmp, hi - lo);
            (0..self.n).for_each(|k| axpy(1.0, self.tmp.add(k * (hi - lo)), s.x.at(k * d + lo), hi - lo));
        });
        self.sync(O);
    }

    /// Hidden units lo..hi of every token of x: those of the even half in out[..n], the odd half's after them.
    unsafe fn up(&self, w: &Mat, x: &[In], lo: usize, hi: usize, out: *mut f32) {
        let (units, n, m) = (w.rows / 4, hi - lo, x.len());
        let part = |p: usize| self.tmp.add(p * n * m);
        (0..4).for_each(|p| w.mul(p * units + lo, p * units + hi, x, part(p), n));
        for m in 0..m {
            let (at, y) = (|p: usize| part(p).add(m * n) as *const f32, out.add(m * 2 * units));
            swiglu([at(0), at(2)], [at(1), at(3)], [y.add(lo), y.add(units + lo)], n);
        }
    }

    /// A token's experts and their gates.
    unsafe fn route(&self, x: &Experts, k: usize) -> [(usize, f32); 8] {
        let (n, top) = (self.c.experts, self.c.topk);
        let z = std::slice::from_raw_parts(self.s.z.at(k * n), n);
        let mut best = [(0, f32::NEG_INFINITY); 9];
        for e in 0..n {
            let v = sigmoid(z[e]) + x.bias[e];
            let mut j = top;
            while j > 0 && best[j - 1].1 < v {
                best[j] = best[j - 1];
                j -= 1;
            }
            best[j] = (e, v);
        }
        let mut gate = [(0, 0.0); 8];
        let log: [f32; 8] = std::array::from_fn(|j| if j < top { let z = z[best[j].0]; z.min(0.0) - (-z.abs()).exp().ln_1p() } else { f32::NEG_INFINITY });
        let most = log.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = log.iter().map(|l| (l - most).exp()).sum();
        (0..top).for_each(|j| gate[j] = (best[j].0, (top as f32).sqrt() * (log[j] - most).exp() / sum));
        gate
    }

    unsafe fn mlp(&self, i: usize) {
        let (s, b, d, top) = (self.s, &self.net.blocks[i], self.d, self.c.topk);
        let h = self.fixed(self.hidden(UP), &b.up, d, 0);
        let units = b.up.rows / 4;
        let mut picks: Vec<(usize, usize, f32)> = Vec::new(); // expert, token, gate
        let shared = (units, 4 * b.up.cols * (self.n + 1));
        if let Some(x) = &b.experts {
            self.split(&[shared, (x.router.rows, x.router.cols)], |j, lo, hi| match j {
                0 => self.up(&b.up, &h, lo, hi, s.hid.at(0)),
                _ => {
                    x.router.mul(lo, hi, &h, s.z.at(lo), x.router.rows);
                    (0..self.n).for_each(|k| (lo..hi).for_each(|e| *s.z.at(k * x.router.rows + e) -= x.shift[e]));
                }
            });
            self.sync(ROUTER);
            let of = |k: usize, p: [(usize, f32); 8]| p.into_iter().take(top).map(move |(e, g)| (e, k, g));
            if self.solo {
                (0..self.n).for_each(|k| picks.extend(of(k, self.route(x, k))));
            } else {
                self.mine(self.n).for_each(|k| *s.picks[k].get() = self.route(x, k));
                self.sync(ROUTER);
                (0..self.n).for_each(|k| picks.extend(of(k, *s.picks[k].get())));
            }
            picks.sort_by_key(|p| p.0);
            let xs: Vec<_> = picks.iter().map(|p| h[p.1]).collect();
            let units = x.up.rows / 4;
            let (mut jobs, mut groups, mut at) = (Vec::new(), Vec::new(), 0);
            for g in picks.chunk_by(|a, b| a.0 == b.0) {
                jobs.push((units, g.len() + 1));
                groups.push((g[0].0, at..at + g.len()));
                at += g.len();
            }
            self.split(&jobs, |j, lo, hi| {
                let (e, r) = &groups[j];
                self.up(&x.up.nth(*e), &xs[r.clone()], lo, hi, s.experts.at(r.start * 2 * units));
            });
        } else {
            self.split(&[shared], |_, lo, hi| self.up(&b.up, &h, lo, hi, s.hid.at(0)));
        }
        self.sync(UP);
        let hid = self.fixed(self.each(&s.hid, 2 * units), &b.down, 2 * units, 0);
        let own = b.experts.as_ref().map(|x| {
            let n = 2 * x.down.cols;
            self.fixed((0..picks.len()).map(|j| In::new(s.experts.at(j * n))).collect(), &x.down, n, self.n * 2 * units)
        });
        self.split(&[(d, 1)], |_, lo, hi| {
            let n = hi - lo;
            b.down.mul(lo, hi, &hid, self.tmp, n);
            (0..self.n).for_each(|k| axpy(1.0, self.tmp.add(k * n), s.x.at(k * d + lo), n));
            let mut at = 0;
            for g in picks.chunk_by(|a, b| a.0 == b.0) {
                let (w, x) = (b.experts.as_ref().unwrap().down.nth(g[0].0), own.as_ref().unwrap());
                w.mul(lo, hi, &x[at..at + g.len()], self.tmp, n);
                g.iter().enumerate().for_each(|(m, p)| axpy(p.2, self.tmp.add(m * n), s.x.at(p.1 * d + lo), n));
                at += g.len();
            }
            let keep = [self.c.skip_in.iter().position(|&o| o == i), (i == self.c.backout_of).then_some(3)];
            for k in 0..self.n {
                let x = s.x.at(k * d + lo);
                keep.iter().flatten().for_each(|j| std::ptr::copy_nonoverlapping(x, s.saved[*j].at(k * d + lo), n));
                self.enter(i + 1, k, lo..hi);
            }
        });
        self.sync(DOWN);
    }

    /// This thread's share of the squares of some tokens: (index in `of`, token, squares).
    fn squares(&self, of: &[usize]) -> Vec<(usize, usize, Range<usize>)> {
        let r = self.share(64 * of.len(), 1);
        (r.start / 64..r.end.div_ceil(64)).map(|a| (a, of[a], r.start.max(64 * a) - 64 * a..r.end.min(64 * a + 64) - 64 * a)).filter(|p| !p.2.is_empty()).collect()
    }

    /// This thread's share of their candidate moves and seats: (index, token, slot).
    unsafe fn slots(&self, of: &[usize]) -> Vec<(usize, usize, usize)> {
        let count = |k: usize| self.view(k).n + self.c.seats;
        let (r, mut at, mut out) = (self.share(of.iter().map(|&k| count(k)).sum(), 1), 0, Vec::new());
        for (a, &k) in of.iter().enumerate() {
            let n = self.view(k).n;
            out.extend((r.start.max(at)..r.end.min(at + count(k)).max(r.start.max(at))).map(|j| (a, k, if j - at < n { j - at } else { MOST + j - at - n })));
            at += count(k);
        }
        out
    }

    /// The squares' states before their first block: what the stream says to them (and, in the first loop, the board), and what they were.
    unsafe fn stem(&self, w: &Squares, mine: &[(usize, usize, Range<usize>)], first: bool) {
        let (s, p) = (self.s, w.planes);
        for (a, k, r) in mine {
            for q in r.clone() {
                let (u, x) = (s.read.at(a * 64 * p), s.s.at(k * 4096 + q * 64));
                let mut v = [0f32; 64];
                let lead = if first { 29 } else { 0 };
                if first {
                    std::ptr::copy_nonoverlapping(s.board.at(k * 1024 + q * 16), v.as_mut_ptr(), 16);
                    v[16 + self.view(*k).men[q] as usize] = 1.0;
                    std::ptr::write_bytes(x, 0, 64);
                }
                let (rank, file) = (q / 8, q % 8);
                let (file, sign) = if file < 4 { (file, 1.0) } else { (7 - file, -1.0) };
                let even = u.add((rank * 4 + file) * p);
                (0..p).for_each(|c| v[lead + c] = *even.add(c) + sign * *even.add(32 * p + c));
                w.stem.mul::<true>(v.as_ptr(), 64, 1, x, 64);
                axpy(1.0, w.start.as_ptr().add(64 * q), x, 64);
            }
        }
    }

    /// What my squares hand on to later positions.
    unsafe fn tap_in(&self, tap: &Tap, j: usize, mine: &[(usize, usize, Range<usize>)]) {
        let mut u = [0f32; 128];
        let (u, v) = (u.as_mut_ptr(), u.as_mut_ptr().add(64));
        for (_, k, r) in mine {
            let t = self.tokens[*k];
            for q in r.clone() {
                norm(self.s.s.at(k * 4096 + q * 64), u, 64);
                tap.into.mul::<false>(u, 64, 1, v, 64);
                (0..64).step_by(VL).for_each(|i| f32::ld(v.add(i)).st_bf16((*t.lines).tap(j, t.row()).add(q * 64 + i)));
            }
        }
    }

    /// Adds to my squares what their men were in the positions before.
    unsafe fn tap_out(&self, tap: &Tap, j: usize, mine: &[(usize, usize, Range<usize>)]) {
        for (_, k, r) in mine {
            let t = self.tokens[*k];
            for q in r.clone() {
                let mut z = [V::zero(); 8];
                for lag in 0..self.c.lags.min(t.place) {
                    let (side, from) = (lag % 2 * 4, self.s.was[*k][lag][q] as usize);
                    let u = (*t.lines).tap(j, t.before(lag)).add(from * 64);
                    for c in side..side + 4 {
                        z[c] = u16::ld(u.add(c * VL)).fma(f32::ld(tap.fade.as_ptr().add(lag * 32 + c % 4 * VL)), z[c]);
                    }
                }
                tap.out.mul::<true>(z.as_ptr() as *const f32, 64, 1, self.s.s.at(k * 4096 + q * 64), 64);
            }
        }
    }

    /// The blocks of squares; taps: of them, the first that is still to come and its number among all. A block needs what every square asks,
    /// tells and shows (`w`), which the one before it made on its way out, into the other of two places: so threads wait once a block.
    unsafe fn blocks(&self, w: &Squares, mine: &[(usize, usize, Range<usize>)], taps: (usize, usize), phase: usize) {
        let (s, last) = (self.s, w.kinds.len() - 1);
        let told = |a: usize, l: usize| s.w.at((2 * a + l % 2) * 64 * 96);
        let near = |l: usize, (a, k, r): &(usize, usize, Range<usize>)| {
            let n = s.n.at(a * 4096);
            r.clone().for_each(|q| norm(s.s.at((k * 64 + q) * 64), n.add(q * 64), 64));
            w.near[l].mul::<false>(n.add(r.start * 64), 64, r.len(), told(*a, l).add(r.start * 96), 96);
        };
        mine.iter().for_each(|m| near(0, m));
        self.sync(phase);
        let (mut u, mut v) = ([0f32; 6 * 128], [0f32; 6 * 64]);
        let (u, v) = (u.as_mut_ptr(), v.as_mut_ptr());
        for (l, &[p, q]) in w.kinds.iter().enumerate() {
            let tap = (l < last && (l + 1) % self.c.segment == 0 && !w.taps.is_empty()).then(|| taps.0 + (l + 1) / self.c.segment - 1);
            for part in mine {
                let (a, k, r) = part;
                let (view, n, m) = (self.view(*k), s.n.at(a * 4096), told(*a, l));
                for at in r.clone().step_by(6) {
                    let some = 6.min(r.end - at);
                    for i in 0..some {
                        let (sq, u) = (at + i, u.add(i * 128));
                        std::ptr::copy_nonoverlapping(n.add(sq * 64), u, 64);
                        pull(view.seen[p][sq], m.add(sq * 96 + 64), m.add(32), m, 96, u.add(64));
                        pull(view.sees[q][sq], m.add(sq * 96 + 48), m.add(80), m, 96, u.add(96));
                    }
                    w.up[l].mul::<false>(u, 128, some, v, 64);
                    (0..some).for_each(|i| gelu_film(v.add(i * 64), s.film.at(a * 64 * w.kinds.len() + l * 64), 64));
                    w.down[l].mul::<true>(v, 64, some, s.s.at((k * 64 + at) * 64), 64);
                }
                if tap.is_none() && l < last {
                    near(l + 1, part);
                }
            }
            if let Some(j) = tap {
                self.tap_in(&w.taps[j], taps.1 + j - taps.0, mine);
                self.sync(phase);
                self.tap_out(&w.taps[j], taps.1 + j - taps.0, mine);
                mine.iter().for_each(|m| near(l + 1, m));
            }
            self.sync(phase);
        }
    }

    /// A round of the candidate moves, its first part: from the squares they leave and reach; what they tell these.
    unsafe fn moves_hear(&self, w: &Moves, slots: &[(usize, usize, usize)]) {
        let s = self.s;
        let (mut u, mut v, mut m) = ([0f32; 6 * 128], [0f32; 6 * 64], [0f32; 6 * 64]);
        for some in slots.chunks(6) {
            for (i, (_, k, j)) in some.iter().enumerate() {
                let u = u.as_mut_ptr().add(i * 128);
                std::ptr::write_bytes(u, 0, 128);
                if *j < MOST {
                    let (from, to) = self.view(*k).moves[*j];
                    norm(s.s.at(k * 4096 + from as usize * 64), u, 64);
                    norm(s.s.at(k * 4096 + to as usize * 64), u.add(64), 64);
                }
                norm(s.m.at((k * 64 + j) * 64), m.as_mut_ptr().add(i * 64), 64);
            }
            w.ends.mul::<false>(u.as_ptr(), 128, some.len(), v.as_mut_ptr(), 64);
            if let Some(own) = &w.own {
                own.mul::<true>(m.as_ptr(), 64, some.len(), v.as_mut_ptr(), 64);
            }
            for (i, (a, ..)) in some.iter().enumerate() {
                gelu_film(v.as_mut_ptr().add(i * 64), s.slot_film.at(a * 64), 64);
            }
            w.down.mul::<false>(v.as_ptr(), 64, some.len(), m.as_mut_ptr(), 64);
            for (i, (_, k, j)) in some.iter().enumerate() {
                let x = s.m.at((k * 64 + j) * 64);
                if w.own.is_none() {
                    std::ptr::write_bytes(x, 0, 64);
                }
                axpy(1.0, m.as_ptr().add(i * 64), x, 64);
                if let (Some((give, _)), true) = (&w.give, *j < MOST) {
                    norm(x, m.as_mut_ptr().add(i * 64), 64);
                    times(m.as_ptr().add(i * 64), 0.5, m.as_mut_ptr().add(i * 64), 64);
                    give.mul::<false>(m.as_ptr().add(i * 64), 64, 1, s.give.at((k * 64 + j) * 64), 64);
                }
            }
        }
    }

    /// The seats take the hidden state in; queries, keys and values.
    unsafe fn moves_ask(&self, w: &Moves, slots: &[(usize, usize, usize)]) {
        let mut u = [0f32; 64];
        for (a, k, j) in slots {
            let x = self.s.m.at((k * 64 + j) * 64);
            if *j >= MOST {
                axpy(1.0, self.s.enter.at(a * 64 * self.c.seats + (j - MOST) * 64), x, 64);
            }
            norm(x, u.as_mut_ptr(), 64);
            w.qkv.mul::<false>(u.as_ptr(), 64, 1, self.s.slot_qkv.at((k * 64 + j) * 192), 192);
        }
    }

    /// Each attends to all of its position's.
    unsafe fn moves_attend(&self, w: &Moves, slots: &[(usize, usize, usize)]) {
        for (a, k, j) in slots {
            let (n, all) = (self.view(*k).n, self.s.slot_qkv.at(k * 64 * 192));
            let (q, mut y) = (all.add(j * 192), [0f32; 64]);
            for h in [0, 32] {
                mix(q.add(h), all.add(64 + h), all.add(128 + h), 192, 32, (0..n).chain(MOST..64), 32f32.sqrt().recip(), self.tmp, y.as_mut_ptr().add(h));
            }
            let x = self.s.m.at((k * 64 + j) * 64);
            w.join.mul::<true>(y.as_ptr(), 64, 1, x, 64);
            if *j >= MOST {
                norm(x, self.s.seats.at(a * 64 * self.c.seats + (j - MOST) * 64), 64);
            }
        }
    }

    /// Loop j, before block i: the squares, a round of the moves, and what both tell the stream.
    unsafe fn squares_and_moves(&self, i: usize, j: usize) {
        let (s, w, d, p) = (self.s, &self.net.loops[j], self.d, self.c.planes);
        let of: Vec<usize> = (0..self.n).collect();
        let (mine, slots) = (self.squares(&of), self.slots(&of));
        let tap = j * self.c.blocks / self.c.segment - if j > 0 { 1 } else { 0 }; // this loop's first, among all
        let h = self.hidden(READ);
        self.rows(&h, &[(&w.squares.read, &s.read), (&w.squares.film, &s.film), (&w.moves.film, &s.slot_film), (&w.moves.enter, &s.enter)]);
        if j > 0 {
            self.tap_in(&w.squares.taps[0], tap, &mine);
        }
        self.sync(READ);
        if j > 0 {
            self.tap_out(&w.squares.taps[0], tap, &mine);
        }
        self.stem(&w.squares, &mine, j == 0);
        self.blocks(&w.squares, &mine, if j > 0 { (1, tap + 1) } else { (0, tap) }, SQUARES);

        let mut u = [0f32; 64];
        for (_, k, r) in &mine {
            for q in r.clone() {
                norm(s.s.at(k * 4096 + q * 64), u.as_mut_ptr(), 64);
                w.squeeze.mul::<false>(u.as_ptr(), 64, 1, s.squeezed.at((k * 64 + q) * p), p);
            }
        }
        self.moves_hear(&w.moves, &slots);
        self.sync(ROUND);
        for (_, k, r) in &mine {
            let view = self.view(*k);
            for q in r.clone() {
                let x = s.s.at(k * 4096 + q * 64);
                u.fill(0.0);
                let give = |j: usize| s.give.at((k * 64 + j) * 64);
                each(view.from[q]).for_each(|j| axpy(1.0, give(j), u.as_mut_ptr(), 32));
                each(view.to[q]).for_each(|j| axpy(1.0, give(j).add(32), u.as_mut_ptr(), 32));
                w.moves.give.as_ref().unwrap().1.mul::<true>(u.as_ptr(), 64, 1, x, 64);
                norm(x, u.as_mut_ptr(), 64);
                w.kv.mul::<false>(u.as_ptr(), 64, 1, s.kv.at((k * 64 + q) * 128), 128);
            }
        }
        self.moves_ask(&w.moves, &slots);
        for k in self.mine(self.n) {
            let (y, f) = (s.squeezed.at(k * 64 * p), s.fold.at(k * 64 * p));
            layer_norm(y, 64 * p);
            for rank in 0..8 {
                for file in 0..4 {
                    let (a, b, f) = (y.add((rank * 8 + file) * p), y.add((rank * 8 + 7 - file) * p), f.add((rank * 4 + file) * p));
                    for c in 0..p {
                        (*f.add(c), *f.add(32 * p + c)) = (*a.add(c) + *b.add(c), *a.add(c) - *b.add(c));
                    }
                }
            }
        }
        self.sync(ROUND);
        self.moves_attend(&w.moves, &slots);
        self.sync(ROUND);

        let (fold, seats, leave) = (self.each(&s.fold, 64 * p), self.each(&s.seats, 64 * self.c.seats), w.moves.leave.as_ref().unwrap());
        self.split(&[(d / 2, w.write.cols + leave.cols), (d / 2, w.write.cols)], |half, lo, hi| {
            let (at, n) = (half * d / 2 + lo, hi - lo);
            w.write.mul(at, at + n, &fold, self.tmp, n);
            (0..self.n).for_each(|k| axpy(self.view(k).inside, self.tmp.add(k * n), s.x.at(k * d + at), n));
            if half == 0 {
                leave.mul(lo, hi, &seats, self.tmp, n);
                (0..self.n).for_each(|k| axpy(1.0, self.tmp.add(k * n), s.x.at(k * d + at), n));
            }
        });
        self.sync(WRITE);
        let h = self.hidden(WRITE);
        self.rows(&h, &[(&w.look, &s.look)]);
        self.sync(WRITE);
        for u in self.mine(self.n * self.c.looks) {
            let kv = s.kv.at(u / self.c.looks * 64 * 128);
            mix(s.look.at(u * 64), kv, kv.add(64), 128, 64, 0..64, 0.125, self.tmp, s.looked.at(u * 64));
        }
        self.sync(WRITE);
        let looked = self.each(&s.looked, 64 * self.c.looks);
        self.split(&[(d / 2, w.teach.cols + 16), (d / 2, 16)], |half, lo, hi| {
            let (at, n) = (half * d / 2 + lo, hi - lo);
            if half == 0 {
                w.teach.mul(lo, hi, &looked, self.tmp, n);
                (0..self.n).for_each(|k| axpy(self.view(k).inside, self.tmp.add(k * n), s.x.at(k * d + at), n));
            }
            (0..self.n).for_each(|k| self.blend(i, k, at..at + n));
        });
        self.sync(WRITE);
    }

    unsafe fn head(&self) {
        let (s, w, d, of) = (self.s, &self.net.head, self.d, self.want);
        for a in self.mine(of.len()) {
            let (h, x) = (s.last.at(a * d), s.x.at(of[a] * d));
            axpy(-self.c.backout, s.saved[3].at(of[a] * d), x, d);
            norm(x, h, d);
        }
        self.sync(HEAD_ROWS);
        let h: Vec<_> = (0..of.len()).map(|a| In::new(s.last.at(a * d))).collect();
        let lm = Mat { rows: OUTS, ..w.lm_head.from(MOVE) };
        let m = &w.moves;
        self.rows(&h, &[(&w.squares.read, &s.read), (&w.squares.film, &s.film), (&w.gates, &s.gates), (&m.film, &s.slot_film), (&m.enter, &s.enter), (&w.ask, &s.ask), (&lm, &s.out)]);
        self.sync(HEAD_ROWS);
        let (mine, slots) = (self.squares(of), self.slots(of));
        self.stem(&w.squares, &mine, false);
        self.blocks(&w.squares, &mine, (0, 0), HEAD);
        let mut u = [0f32; 64];
        for (a, k, r) in &mine {
            for q in r.clone() {
                norm(s.s.at(k * 4096 + q * 64), u.as_mut_ptr(), 64);
                let pair = s.pair.at((a * 64 + q) * 128);
                w.out.mul::<false>(u.as_ptr(), 64, 1, pair, 128);
                (0..64).for_each(|r| *pair.add(r) *= (1.0 + *s.gates.at(a * 64 + r)) / 8.0);
            }
        }
        self.moves_hear(m, &slots);
        self.sync(HEAD);
        self.moves_ask(m, &slots);
        self.sync(HEAD);
        self.moves_attend(m, &slots);
        for (a, k, j) in slots.iter().filter(|p| p.2 < MOST) {
            norm(s.m.at((k * 64 + j) * 64), u.as_mut_ptr(), 64);
            *s.score.at(a * 64 + j) = inner(u.as_ptr(), s.ask.at(a * 64), 64) / 8.0;
        }
        self.sync(HEAD);
        let r = self.share(of.len() * OUTS, VL);
        for a in r.start / OUTS..r.end.div_ceil(OUTS) {
            let (r, view) = (r.start.max(a * OUTS) - a * OUTS..r.end.min(a * OUTS + OUTS) - a * OUTS, self.view(of[a]));
            let z = s.out.at(a * OUTS);
            for m in r.start..r.end.min(MOVES) {
                let [from, to, _] = vocab().table[m].map(|v| v as usize);
                *z.add(m) += inner(s.pair.at((a * 64 + from) * 128), s.pair.at((a * 64 + to) * 128 + 64), 64);
            }
            for (j, (from, to)) in view.moves[..view.n].iter().enumerate() {
                let first = table().first[*from as usize * 64 + *to as usize];
                let m = first.wrapping_add(if view.men[*from as usize] as usize == PAWN && *to >= 56 { 3 } else { 0 });
                if r.contains(&m) {
                    *z.add(m) += *s.score.at(a * 64 + j);
                }
            }
            r.for_each(|m| *z.add(m) = 23.0 * sigmoid((*z.add(m) + 5.0) / 7.5));
        }
        self.sync(HEAD);
    }
}
