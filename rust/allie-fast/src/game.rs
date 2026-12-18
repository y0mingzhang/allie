//! A game: its boards, its positions' rows in the caches, and what the model says of the last one.

use crate::chess::{advance, changed, HEADER, MOVE_START, START};
use crate::model::{Lines, Token};
use crate::server::By;
use crate::word::{Context, Word};
use crate::Inner;

/// Tokens that a game may have.
pub const CONTEXT: usize = 1025;

pub struct Game {
    form: usize,
    pub lines: Lines,
    /// The tokens read and their features; the boards after each move, and the squares that it changed.
    pub used: Vec<(i64, [f32; 3])>,
    pub boards: Vec<[u8; 68]>,
    pub moved: Vec<u64>,
    /// The position last read.
    pub root: Option<(Word, Context)>,
}

/// For Python, as allie.lichess.reference.Engine has it.
pub struct Said {
    pub lp: Vec<f32>,
    pub wdl: Vec<f32>,
    pub time: Vec<f32>,
    pub top: Vec<f32>,
    pub best: Vec<i64>,
    pub gains: Vec<f32>,
}

impl Game {
    pub fn new(e: &Inner, form: usize) -> Game {
        let tree = e.rule.as_ref().map_or(0, |r| r.sizes.iter().max().unwrap() + 1);
        Game { form, lines: Lines::new(&e.config, CONTEXT - HEADER + 1 + tree), used: Vec::new(), boards: vec![START], moved: vec![0], root: None }
    }

    pub fn read(&mut self, e: &Inner, now: Vec<(i64, [f32; 3])>) -> Result<(), String> {
        if now == self.used && self.root.is_some() {
            return Ok(());
        }
        if now.len() < HEADER || now.len() > CONTEXT {
            return Err(format!("{} tokens: a game has {HEADER} to {CONTEXT}", now.len()));
        }
        let ids: Vec<i64> = now[1..HEADER].iter().map(|t| t.0).collect();
        if ids[2..].iter().any(|d| !(0..10).contains(d)) {
            return Err("a rating's digit is 0 to 9".into());
        }
        let header = std::array::from_fn(|j| match ids[j] {
            x if j > 1 => (370 + 10 * (j - 2) as i64 + x) as u16,
            x if (10..MOVE_START).contains(&x) => (x - 10) as u16,
            _ => 368 + j as u16,
        });

        // rows that are the same: a row is of all tokens as far as its own
        let same = now.iter().zip(&self.used).take_while(|(a, b)| a == b).count().min(now.len() - 1);
        let (n, kept) = (now.len() - HEADER + 1, (same + 1).saturating_sub(HEADER));
        self.root = None;
        self.used.truncate(same);
        self.boards.truncate(kept.max(1));
        self.moved.truncate(kept.max(1));
        for t in &now[HEADER + self.boards.len() - 1..] {
            let mut b = *self.boards.last().unwrap();
            advance(&mut b, t.0)?;
            self.moved.push(changed(&b, self.boards.last().unwrap()));
            self.boards.push(b);
        }
        let token = |p: usize| Token {
            lines: &self.lines,
            place: p,
            sees: p,
            rest: vec![p as u32],
            token: now[HEADER - 1 + p].0 as usize,
            board: self.boards[p],
            moved: [self.moved[p], if p > 0 { self.moved[p - 1] } else { 0 }],
            feats: now[HEADER - 1 + p].1,
            header: (p == 0).then_some(header),
            wanted: p + 1 == n,
        };
        let out = e.server.read(By::Model, (kept..n).map(token).collect())?.remove(0);
        let elo = [&ids[2..6], &ids[6..10]].map(|d| d.iter().fold(0, |a, d| 10 * a + *d as i32));
        let side = (n - 1) % 2;
        let increment = if ids[1] < 191 { (ids[1] - 10).max(0) as f32 } else { 0.0 };
        self.root = Some((Word::new(out), Context { elo: [elo[side], elo[1 - side]], feats: now[now.len() - 1].1, increment, place: n - 1, form: self.form }));
        self.used = now;
        Ok(())
    }

    pub fn said(&self, e: &Inner) -> Said {
        let (w, c) = self.root.as_ref().expect("a position was read");
        let p = |v: &[f32]| v.iter().map(|l| l.exp()).collect();
        Said {
            lp: w.lp.clone(),
            wdl: p(&w.wdl),
            time: p(&w.time),
            top: w.top().into(),
            best: w.best.iter().map(|&m| m as i64).collect(),
            gains: e.rule.as_ref().map_or(Vec::new(), |r| r.gains(w, c)),
        }
    }
}
