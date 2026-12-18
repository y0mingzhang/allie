//! What the model says of a position, and what a lookahead of each size should gain there (SPEC.md, 3).

use crate::kernels::{dot, entropy, gelu_exact, log_softmax};
use crate::model::{Out, MOVES};
use crate::simd::In;
use crate::weights::{Names, Store};

const TIME: std::ops::Range<usize> = MOVES + 4..MOVES + 67;
const WDL: std::ops::Range<usize> = MOVES + 67..MOVES + 70;
/// Less likely moves count as this likely.
pub const FLOOR: f32 = -12.0;

/// The think-time bins' seconds.
pub fn seconds() -> [f32; 63] {
    std::array::from_fn(|k| if k < 16 { k as f32 } else { (16.0 * ((k - 16) as f64 / 7.06).exp()) as f32 })
}

/// A position's logits, read.
pub struct Word {
    pub h: Vec<f32>,
    pub lp: Vec<f32>,   // of all moves
    pub wdl: Vec<f32>,  // logs, as the think time's
    pub time: Vec<f32>,
    pub best: [usize; 8], // the likeliest moves
}

impl Word {
    pub fn new(o: Out) -> Word {
        let [lp, wdl, time] = [0..MOVES, WDL, TIME].map(|r| log_softmax(&o.z[r]));
        let mut best = [0; 8];
        let mut n = 0;
        for (m, p) in lp.iter().enumerate() {
            if n == 8 && *p <= lp[best[7]] {
                continue;
            }
            let at = best[..n].iter().position(|&b| lp[b] < *p).unwrap_or(n);
            n = (n + 1).min(8);
            best[at..n].rotate_right(1);
            best[at] = m;
        }
        Word { h: o.h, lp, wdl, time, best }
    }

    pub fn top(&self) -> [f32; 8] {
        self.best.map(|m| self.lp[m])
    }

    /// The mean think time, in whole seconds.
    pub fn think(&self) -> f32 {
        self.time.iter().zip(seconds()).map(|(p, s)| p.exp() * s).sum::<f32>().round_ties_even()
    }

    /// Log win, draw, loss; the moves' entropy, the likeliest's log-probability; the think time's mean log and spread; log odds.
    pub fn stats(&self) -> [f32; 8] {
        let s = seconds().map(f32::ln_1p);
        let mean: f32 = self.time.iter().zip(s).map(|(p, s)| p.exp() * s).sum();
        let square: f32 = self.time.iter().zip(s).map(|(p, s)| p.exp() * s * s).sum();
        let [win, draw, loss]: [f32; 3] = std::array::from_fn(|i| self.wdl[i].exp());
        let odds = ((win + draw / 2.0 + 1e-4) / (loss + draw / 2.0 + 1e-4)).ln();
        [self.wdl[0], self.wdl[1], self.wdl[2], entropy(&self.lp), self.top()[0], mean, (square - mean * mean).max(0.0).sqrt(), odds]
    }
}

/// Of the player to move and the game, what the networks of the lookahead are told.
pub struct Context {
    pub elo: [i32; 2], // the mover's, the opponent's
    pub feats: [f32; 3],
    pub increment: f32,
    pub place: usize,
    pub form: usize, // bullet, blitz, rapid, classical
}

impl Context {
    pub fn numbers(&self) -> [f32; 12] {
        let [a, b] = self.elo.map(|e| e as f32 / 500.0 - 3.5);
        let clock = self.feats.map(|t| if t >= 0.0 { t.ln_1p() } else { -1.0 } / 5.0);
        let is = |f: usize| if f == self.form { 1.0 } else { 0.0 };
        [a, b, a - b, clock[0], clock[1], clock[2], self.increment.ln_1p(), self.place as f32 / 50.0, is(0), is(1), is(2), is(3)]
    }
}

type Linear = (Vec<f32>, Vec<f32>); // rows, biases

pub struct Rule {
    mean: Vec<f32>,
    main: Vec<f32>,
    mu: Vec<f32>,
    sd: Vec<f32>,
    layers: Vec<Linear>,
    pub sizes: Vec<usize>,
}

impl Rule {
    pub fn new(look: &Store, width: usize) -> Result<Rule, String> {
        let config: serde_json::Value = serde_json::from_str(&look.config).map_err(|e| e.to_string())?;
        let sizes: Vec<usize> = serde_json::from_value(config["sizes"].clone()).map_err(|e| format!("the sizes: {e}"))?;
        let w = Names { model: look, tail: None };
        let get = |k: &str, shape: &[usize]| w.f32(&format!("rule.{k}"), shape).map(|v| v.to_vec());
        let shapes = [(256, 180), (256, 256), (sizes.len(), 256)];
        let layer = |(j, (n, k)): (usize, &(usize, usize))| Ok::<_, String>((get(&format!("{j}.weight"), &[*n, *k])?, get(&format!("{j}.bias"), &[*n])?));
        Ok(Rule {
            mean: get("mean", &[width])?,
            main: get("main", &[128, width])?,
            mu: get("mu", &[180])?,
            sd: get("sd", &[180])?,
            layers: shapes.iter().enumerate().map(layer).collect::<Result<_, _>>()?,
            sizes,
        })
    }

    /// The loss that a lookahead of each of the sizes should save.
    pub fn gains(&self, w: &Word, c: &Context) -> Vec<f32> {
        let mut x: Vec<f32> = c.numbers().into();
        x.extend(w.stats());
        x.extend(w.top().map(|p| p.max(FLOOR)));
        x.extend(w.top().map(f32::exp));
        let cell = 4 * c.form + [1400, 2000, 2400].iter().filter(|e| c.elo[0] >= **e).count();
        x.extend((0..16).map(|k| if k == cell { 1.0 } else { 0.0 }));
        let h: Vec<f32> = w.h.iter().zip(&self.mean).map(|(a, b)| a - b).collect();
        let times = |w: &[f32], x: &[f32]| {
            let (n, all) = (x.len() & !7, In::new(x.as_ptr()));
            let rest = |r: &[f32]| r[n..].iter().zip(&x[n..]).map(|(a, b)| a * b).sum::<f32>();
            w.chunks(x.len()).map(|r| unsafe { dot(r.as_ptr(), &all, 0, n) } + rest(r)).collect::<Vec<_>>()
        };
        x.extend(times(&self.main, &h));
        x.iter_mut().zip(self.mu.iter().zip(&self.sd)).for_each(|(x, (m, s))| *x = ((*x - m) / s).clamp(-8.0, 8.0));
        for (j, (w, b)) in self.layers.iter().enumerate() {
            x = times(w, &x).iter().zip(b).map(|(x, b)| x + b).collect();
            if j + 1 < self.layers.len() {
                unsafe { gelu_exact(x.as_mut_ptr(), x.len()) };
            }
        }
        x
    }
}
