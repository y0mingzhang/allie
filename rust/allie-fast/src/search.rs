//! The lookahead (allie.lichess.reference's `search`; SPEC.md, 4): a tree of likely lines below the position at hand, read by the tail some
//! positions at a time, that position once more, and the Reader's corrections to its likeliest moves.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::chess::{changed, play};
use crate::game::Game;
use crate::model::{table, Token, MOVE};
use crate::reader::{Page, BETAS, SMALL};
use crate::server::By;
use crate::word::{Context, Word, FLOOR};
use crate::Inner;

/// A tree's positions in the order in which they were read, for Python; 0 is the position at hand.
#[derive(Default)]
pub struct Tree {
    pub moves: Vec<i64>, // that led there, 0 to 1967
    pub parent: Vec<i64>,
    pub depth: Vec<i64>,
    pub lp: Vec<f32>,
    /// Its line's worth when it was taken.
    pub reach: Vec<f32>,
    /// Whether every move of its line is one of a man of the mover's to where he may stand.
    pub ok: Vec<bool>,
    pub stats: Vec<[f32; 8]>,
    /// The position at hand's by the second reading, the tail's, as all the others' are: what the strength constants were fitted on.
    pub again: [f32; 8],
    /// Of the likeliest moves (1 to 8): what their log-probabilities gain, and those by the second reading.
    pub delta: Vec<f32>,
    pub look: Vec<f32>,
}

/// What the moves below a position need of it.
struct Node {
    board: [u8; 68],
    moved: [u64; 2],
    feats: [f32; 3],
    /// Seconds that the move to it took, and that one from it should.
    spent: f32,
    think: f32,
    /// Its line's rows in the caches, below the position at hand.
    rows: Vec<u32>,
    best: [usize; 8],
    top: [f32; 8],
    h: Vec<f32>,
}

/// Seconds that calls of 8, 16, 32, .. positions and the Reader a position take.
pub struct Pace(Mutex<[Took; 8]>);

#[derive(Clone, Copy)]
struct Took {
    least: f64,
    last: f64,
    when: Instant,
}

impl Took {
    /// The least yet, and what the last ones took more, which counts less the longer ago it was: other games' searches or a busy CPU may be gone.
    fn now(&self) -> f64 {
        self.least + (self.last - self.least) * (-self.when.elapsed().as_secs_f64() / 0.5).exp()
    }
}

const READER: usize = 7;

impl Pace {
    pub fn new() -> Pace {
        let took = |t: f64| Took { least: t, last: t, when: Instant::now() };
        Pace(Mutex::new(std::array::from_fn(|j| took(if j == READER { 1e-4 } else { 0.012 * (1 << j) as f64 }))))
    }

    fn call(k: usize) -> usize {
        ((k / 8).ilog2() as usize).min(READER - 1)
    }

    /// Slower: so it is; faster: it may be.
    fn note(&self, j: usize, took: f64) {
        let v = &mut self.0.lock().unwrap()[j];
        *v = Took { least: v.least.min(took), last: took.max(0.7 * v.now() + 0.3 * took), when: Instant::now() };
    }

    /// Whether k more positions fit before the end, when a tree has `have`; less than 16 are no tree.
    fn fits(&self, have: usize, k: usize, end: Option<Instant>) -> bool {
        let Some(end) = end else { return true };
        let p = self.0.lock().unwrap().map(|t| t.now());
        let calls = if have == 0 { 2.0 * p[0] } else { p[Pace::call(k)] };
        Instant::now() + Duration::from_secs_f64(calls + p[READER] * (have + k).max(16) as f64) <= end
    }
}

/// How many positions a tree of so many gets next: 8, from 32 on half the last power of two.
fn calls(have: usize) -> usize {
    ((1usize << (usize::BITS - have.leading_zeros())) / 4).max(8)
}

/// Whether a tree grows to each of these sizes.
pub fn check(sizes: &[usize]) -> Result<(), String> {
    let most = *sizes.iter().max().unwrap_or(&0);
    let grown: Vec<usize> = std::iter::successors(Some(0), |&n| Some(n + calls(n))).take_while(|&n| n <= most).filter(|&n| n != 8).collect();
    sizes.iter().all(|n| grown.contains(n)).then_some(()).ok_or(format!("sizes {sizes:?}: trees grow to {grown:?}"))
}

impl Game {
    /// A tree of `size` positions, or as many as can be read by `end`; none: not even 16.
    pub fn search(&self, e: &Inner, size: usize, end: Option<Instant>) -> Result<Option<Tree>, String> {
        let sizes = &e.rule.as_ref().ok_or("no lookahead was loaded")?.sizes;
        if size == 0 || !sizes.contains(&size) {
            return Err(format!("a search of {size} positions: one of {sizes:?} but 0"));
        }
        let (word, c) = self.root.as_ref().ok_or("no position was read")?;
        let (n, root) = (c.place + 1, self.node(word, c));
        let mut t = Tree { stats: vec![word.stats()], ..Tree::default() };
        t.push(-1, 0, 0, 0.0, 0.0, true);
        // of every position's likeliest moves what their lines are worth, -1e9 once taken
        let mut worth: Vec<f32> = root.top.map(|p| 0.5 * (p + (-p.exp().min(0.999)).ln_1p())).into();
        let token = |node: &Node, m: usize, place: usize, header| Token {
            lines: &self.lines,
            place,
            sees: n,
            rest: node.rows.clone(),
            token: m,
            board: node.board,
            moved: node.moved,
            feats: node.feats,
            header,
            wanted: true,
        };
        let again = token(&Node { rows: vec![(n + size) as u32], h: Vec::new(), ..root }, self.used.last().unwrap().0 as usize, n - 1, None);
        let (mut nodes, mut again, mut second) = (vec![root], Some(again), None);
        while nodes.len() <= size {
            let (have, start) = (nodes.len() - 1, Instant::now());
            let k = calls(have);
            if !e.pace.fits(have, k, end) {
                if have < 16 {
                    return Ok(None);
                }
                break;
            }
            let mut best: Vec<usize> = (0..worth.len()).collect();
            if have > 0 {
                let first = |a: &usize, b: &usize| worth[*b].total_cmp(&worth[*a]).then(a.cmp(b));
                best.select_nth_unstable_by(k - 1, first);
                best.truncate(k);
                best.sort_unstable_by(first);
            }
            let mut tokens = Vec::with_capacity(k + 1);
            for at in best {
                let (up, way) = (at / 8, at % 8);
                let (node, p) = below(&nodes[up], way, c, (n + nodes.len() - 1) as u32);
                t.push(nodes[up].best[way] as i64, up, t.depth[up] + 1, nodes[up].top[way], worth[at], p && t.ok[up]);
                worth[at] = -1e9;
                tokens.push(token(&node, MOVE + nodes[up].best[way], n - 1 + node.rows.len(), None));
                nodes.push(node);
            }
            tokens.extend(again.take());
            let mut outs = e.server.read(By::Tail, tokens)?;
            if have == 0 {
                second = outs.pop().map(Word::new);
            }
            for (i, o) in (have + 1..).zip(outs) {
                let w = Word::new(o);
                t.stats.push(w.stats());
                worth.extend(w.top().map(|p| if t.ok[i] { t.reach[i] + p } else { -1e9 }));
                (nodes[i].best, nodes[i].top, nodes[i].think) = (w.best, w.top(), w.think());
                nodes[i].h = w.h;
            }
            e.pace.note(Pace::call(k), start.elapsed().as_secs_f64());
        }

        let (start, second) = (Instant::now(), second.expect("a first call"));
        t.look = word.best.iter().map(|&m| second.lp[m]).collect();
        t.again = second.stats();
        let page = t.page(word, second, c, nodes);
        t.delta = e.server.judge(page)?;
        e.pace.note(READER, start.elapsed().as_secs_f64() / t.moves.len() as f64);
        t.delta.iter_mut().zip(word.top()).filter(|(_, p)| *p <= FLOOR).for_each(|(d, _)| *d = 0.0);
        Ok(Some(t))
    }

    /// The position at hand.
    fn node(&self, w: &Word, c: &Context) -> Node {
        let at = self.boards.len() - 1;
        let (now, was) = (c.feats, self.used[self.used.len() - 2].1);
        let took = was[0] - now[1] + c.increment;
        Node {
            board: self.boards[at],
            moved: [self.moved[at], if at > 0 { self.moved[at - 1] } else { 0 }],
            feats: now,
            spent: if at > 2 && now[1] >= 0.0 && was[0] >= 0.0 && took >= 0.0 { took } else { -1.0 },
            think: w.think(),
            rows: Vec::new(),
            best: w.best,
            top: w.top(),
            h: w.h.clone(),
        }
    }
}

/// The position after the way-th likeliest move from another, its row in the caches, and whether the move is one.
fn below(up: &Node, way: usize, c: &Context, row: u32) -> (Node, bool) {
    let mut board = up.board;
    let (ok, f, timed) = (play(&mut board, up.best[way]), up.feats, up.feats[0] >= 0.0);
    let node = Node {
        moved: [changed(&board, &up.board), up.moved[0]],
        board,
        feats: [f[1], if timed { (f[0] - up.think + c.increment).max(0.0) } else { -1.0 }, up.spent],
        spent: if timed { up.think } else { -1.0 },
        think: 0.0,
        rows: [&up.rows[..], &[row]].concat(),
        best: [0; 8],
        top: [0.0; 8],
        h: Vec::new(),
    };
    (node, ok)
}

impl Tree {
    fn push(&mut self, m: i64, parent: usize, depth: i64, lp: f32, reach: f32, ok: bool) {
        self.moves.push(m);
        self.parent.push(parent as i64);
        self.depth.push(depth);
        self.lp.push(lp);
        self.reach.push(reach);
        self.ok.push(ok);
    }

    /// Win less loss for the side to move of each position by its stats, had both sides picked among the moves below it by p exp(beta value),
    /// those not looked at worth what the position itself seems.
    fn back(&self, stats: &[[f32; 8]], beta: f32) -> Vec<f32> {
        let n = stats.len();
        let (mut v, mut top, mut low, mut mass) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0f32; n]);
        for i in (0..n).rev() {
            let own = stats[i][0].exp() - stats[i][2].exp();
            let rest = (1.0 - mass[i]).max(0.0) * (beta * own).exp();
            v[i] = (top[i] + rest * own) / (low[i] + rest);
            if i > 0 && self.ok[i] {
                let (up, p) = (self.parent[i] as usize, self.lp[i].exp());
                let e = p * (-beta * v[i]).exp();
                top[up] -= e * v[i];
                low[up] += e;
                mass[up] += p;
            }
        }
        v
    }

    /// What the Reader is told; second: the tail's word on the position at hand.
    fn page(&self, root: &Word, second: Word, c: &Context, nodes: Vec<Node>) -> Page {
        let (n, mut now) = (self.moves.len(), self.stats.clone());
        now[0] = second.stats();
        let values = |s: &[[f32; 8]]| BETAS.map(|b| self.back(s, b).iter().map(|v| (0.99 * v).atanh()).collect::<Vec<_>>());
        let (v, first) = (values(&now), values(&self.stats));
        let (mut small, top) = (Vec::with_capacity(n * SMALL), root.top());
        for i in 0..n {
            small.extend(now[i]);
            small.extend([self.lp[i], self.lp[i].exp(), self.reach[i].max(-20.0), self.ok[i] as u8 as f32]);
            for v in [&v, &first] {
                small.extend(v.iter().map(|v| v[i]));
                small.extend(v.iter().map(|v| v[i] - v[0]));
            }
            small.extend(if i == 0 { c.numbers() } else { [0.0; 12] });
            small.extend(if (1..9).contains(&i) { [top[i - 1].max(FLOOR), self.look[i - 1].max(FLOOR), (self.look[i - 1] - top[i - 1]).clamp(-4.0, 4.0)] } else { [0.0; 3] });
        }
        let white = nodes[0].board[64] == 1;
        let mut h: Vec<Vec<f32>> = nodes.into_iter().map(|n| n.h).collect();
        let first = std::mem::replace(&mut h[0], second.h);
        let of = |v: &[i64]| v.iter().map(|&x| x as usize).collect();
        Page { small, h, first, parent: of(&self.parent), depth: of(&self.depth), moves: root.best.map(|m| if white { m } else { table().mirror[m] }) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert!(check(&[0, 16, 24, 32, 48, 64, 96, 128, 192, 256]).is_ok());
        assert!(check(&[0, 8]).is_err() && check(&[0, 40, 64]).is_err());
    }

    /// A slow call stops the next ones, but not for long.
    #[test]
    fn pace() {
        let p = Pace::new();
        let soon = || Some(Instant::now() + Duration::from_millis(400));
        assert!(p.fits(0, 8, None) && p.fits(0, 8, soon()) && !p.fits(0, 8, Some(Instant::now())));
        p.note(Pace::call(64), 2.0);
        assert!(p.fits(32, 16, soon()) && !p.fits(128, 64, soon()));
        p.0.lock().unwrap()[Pace::call(64)].when -= Duration::from_millis(1200);
        assert!(p.fits(128, 64, soon()));
        (0..30).for_each(|_| p.note(Pace::call(64), 0.01));
        assert!(p.fits(128, 64, Some(Instant::now() + Duration::from_millis(60))));
    }
}
