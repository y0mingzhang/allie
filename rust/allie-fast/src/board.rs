//! What the model reads of a board (allie.lichess.reference's look_at, reach and mover): as the side to move sees it (for Black, ranks mirrored
//! and colours swapped), 64 numbers a square, seven sets of squares seen from each, and the candidate moves, checks aside.

use std::sync::OnceLock;

/// The mover's men 1-6, the opponent's 6 more.
pub const PAWN: usize = 1;
const KNIGHT: usize = 2;
const BISHOP: usize = 3;
const ROOK: usize = 4;
const QUEEN: usize = 5;
const KING: usize = 6;
/// Candidate moves that fit; the slots after them are the hidden state's.
pub const MOST: usize = 60;

const WAYS: [(i32, i32); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]; // (files, ranks); 4 lines, 4 diagonals
const LEAPS: [(i32, i32); 8] = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)];

struct Tables {
    rays: [[u64; 65]; 8], // of no square (64): nothing
    knight: [u64; 64],
    king: [u64; 64],
    ours: [u64; 64], // whom a pawn of the mover's would attack
    theirs: [u64; 64],
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let step = |s: usize, (a, b): (i32, i32), n: i32| {
            let (x, y) = (s as i32 % 8 + n * a, s as i32 / 8 + n * b);
            if (0..8).contains(&x) && (0..8).contains(&y) { 1u64 << (8 * y + x) } else { 0 }
        };
        let near = |ways: &[(i32, i32)]| std::array::from_fn(|s| ways.iter().fold(0, |m, &w| m | step(s, w, 1)));
        Tables {
            rays: std::array::from_fn(|d| std::array::from_fn(|s| if s < 64 { (1..8).fold(0, |m, n| m | step(s, WAYS[d], n)) } else { 0 })),
            knight: near(&LEAPS),
            king: near(&WAYS),
            ours: near(&WAYS[4..6]),
            theirs: near(&WAYS[6..8]),
        }
    })
}

/// From square s along way d: the squares as far as the first man, him included, and those after him as far as the second.
fn look(t: &Tables, d: usize, s: usize, men: u64) -> (u64, u64) {
    let up = matches!(d, 0 | 2 | 4 | 5);
    let first = |m: u64| if up || m == 0 { m.trailing_zeros() } else { m.ilog2() } as usize;
    let all = t.rays[d][s];
    let rest = t.rays[d][first(all & men)];
    (all ^ rest, rest ^ t.rays[d][first(rest & men)])
}

/// The squares of a set.
pub fn each(mut set: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let s = set.trailing_zeros() as usize;
        set &= set.wrapping_sub(1);
        (s < 64).then_some(s)
    })
}

#[derive(Clone)]
pub struct View {
    pub men: [u8; 64],
    /// Rows of board.meta: side (0 Black, 1 White), castling rights, en passant.
    pub meta: [usize; 3],
    pub inside: f32,
    /// Seen from each square: 0 what its man attacks, 1 straight ahead, 2 diagonally ahead, 3 lines, 4 diagonals, 5 a knight's, 6 a king's step.
    pub sees: [[u64; 64]; 7],
    /// Whence each square is seen so.
    pub seen: [[u64; 64]; 7],
    /// The candidate moves, (from, to) ascending, and which of them leave and reach each square.
    pub moves: [(u8, u8); MOST],
    pub n: usize,
    pub from: [u64; 64],
    pub to: [u64; 64],
}

impl View {
    /// state: the board's 68 bytes; moved: the squares changed by the last move and by the one before; planes: [64 x 64] for the result.
    pub fn new(state: &[u8; 68], moved: [u64; 2], planes: &mut [[f32; 64]; 64]) -> View {
        let black = state[64] == 0;
        let turn = |s: usize| if black { s ^ 56 } else { s };
        let men: [u8; 64] = std::array::from_fn(|s| match state[turn(s)] {
            m if m == 0 || !black => m,
            m => (m + 5) % 12 + 1,
        });
        let (r, ep) = (state[65] as usize, state[66] as usize);
        let rights = if black { r >> 2 | (r & 3) << 2 } else { r };
        let moved = moved.map(|m| if black { m.swap_bytes() } else { m });
        let mut of = [0u64; 13];
        men.iter().enumerate().for_each(|(s, &m)| of[m as usize] |= 1 << s);
        let mut v = View {
            men,
            meta: [state[64] as usize, 2 + rights, 18 + ep],
            inside: state[67] as f32,
            sees: [[0; 64]; 7],
            seen: [[0; 64]; 7],
            moves: [(0, 0); MOST],
            n: 0,
            from: [0; 64],
            to: [0; 64],
        };
        let (t, all) = (tables(), !of[0]);
        let count = |m: u64| m.count_ones() as f32;
        for s in 0..64 {
            let w: [(u64, u64); 8] = std::array::from_fn(|d| look(t, d, s, all));
            let or = |at: &[usize]| at.iter().fold((0, 0), |(a, b), &d| (a | w[d].0, b | w[d].1));
            let ((line, line2), (diagonal, diagonal2)) = (or(&[0, 1, 2, 3]), or(&[4, 5, 6, 7]));
            let (knight, king) = (t.knight[s], t.king[s]);
            let man = men[s] as usize;
            let kind = if man > 6 { man - 6 } else { man };
            let slides = |a: u64, b: u64| if matches!(kind, BISHOP | QUEEN) { a } else { 0 } | if matches!(kind, ROOK | QUEEN) { b } else { 0 };
            let attacks = match kind {
                PAWN => if man == PAWN { t.ours[s] } else { t.theirs[s] },
                KNIGHT => knight,
                KING => king,
                _ => slides(diagonal, line),
            };
            let behind = slides(diagonal2, line2);
            for (k, set) in [attacks, w[2].0, w[4].0 | w[5].0, line, diagonal, knight, king].into_iter().enumerate() {
                v.sees[k][s] = set;
            }
            // along lines and diagonals, and by leaps, who sees is seen
            for (k, set) in [w[3].0, w[6].0 | w[7].0, line, diagonal, knight, king].into_iter().enumerate() {
                v.seen[k + 1][s] = set;
            }
            each(attacks).for_each(|q| v.seen[0][q] |= 1 << s);

            let p = &mut planes[s];
            p.fill(0.0);
            p[man] = 1.0;
            let whence = [knight, diagonal, line, diagonal | line, king];
            for side in 0..2 {
                p[13 + 6 * side] = count([t.theirs[s], t.ours[s]][side] & of[6 * side + PAWN]) / 2.0;
                for (k, set) in whence.iter().enumerate() {
                    p[14 + 6 * side + k] = count(set & of[6 * side + KNIGHT + k]) / 2.0;
                }
                for (k, set) in [diagonal2, line2, diagonal2 | line2].iter().enumerate() {
                    p[38 + 3 * side + k] = count(set & of[6 * side + BISHOP + k]) / 2.0;
                }
                for (k, set) in [knight, diagonal, line].iter().enumerate() {
                    p[56 + 3 * side + k] = count(set & of[6 * side + KING]);
                }
                p[62 + side] = (moved[side] >> s & 1) as f32;
            }
            for (c, set) in of.iter().enumerate() {
                p[25 + c] = count(attacks & set) / if c == 0 { 8.0 } else { 2.0 };
            }
            for c in 1..13 {
                p[43 + c] = count(behind & of[c]) / 2.0;
            }
        }

        let own = of[1..7].iter().fold(0, |a, b| a | b);
        let hit = all & !own | if ep > 0 { 1 << (39 + ep) } else { 0 };
        for s in each(own) {
            let man = men[s] as usize;
            let mut to = v.sees[0][s] & !own;
            if man == PAWN {
                let push = (1u64 << s) << 8 & !all;
                to = to & hit | push | if s / 8 == 1 { push << 8 & !all } else { 0 };
            }
            if man == KING && rights & 1 > 0 && all & 0x60 == 0 {
                to |= 1 << 6;
            }
            if man == KING && rights & 2 > 0 && all & 0xe == 0 {
                to |= 1 << 2;
            }
            for q in each(to).take(MOST - v.n) {
                v.from[s] |= 1 << v.n;
                v.to[q] |= 1 << v.n;
                v.moves[v.n] = (s as u8, q as u8);
                v.n += 1;
            }
        }
        v
    }
}

/// Of the mover's time, the opponent's and the mover's last think, each 18 numbers; none of a time unknown (below 0).
pub fn clock(feats: &[f32; 3]) -> [f32; 54] {
    let mut f = [0.0; 54];
    for (t, f) in feats.iter().zip(f.chunks_exact_mut(18)) {
        if *t >= 0.0 {
            let v = t.ln_1p() / 10.0;
            for k in 0..8 {
                (f[k], f[8 + k]) = (v * std::f32::consts::PI * (1 << k) as f32).sin_cos();
            }
            (f[16], f[17]) = (v, 1.0);
        }
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::START;

    #[test]
    fn start() {
        let mut p = [[0.0; 64]; 64];
        let v = View::new(&START, [0, 0], &mut p);
        assert_eq!(v.n, 20);
        assert_eq!(&v.moves[..4], [(1, 16), (1, 18), (6, 21), (6, 23)]);
        assert_eq!(v.sees[3][0], 1 << 1 | 1 << 8);
        assert_eq!(v.sees[1][8], (1u64 << 16) * (1 + (1 << 8) + (1 << 16) + (1 << 24) + (1 << 32)));
        let mut black = START;
        black[64] = 0;
        let mut q = [[0.0; 64]; 64];
        let w = View::new(&black, [0, 0], &mut q);
        assert!(p == q && v.sees == w.sees && v.men == w.men && w.meta == [0, 17, 18]);
    }

    #[test]
    fn seen_is_sees_turned() {
        let mut s = START;
        for (a, b) in [(12, 28), (51, 35), (5, 33), (59, 31), (6, 21)] {
            s[b] = s[a];
            s[a] = 0;
        }
        let v = View::new(&s, [0, 0], &mut [[0.0; 64]; 64]);
        for k in 0..7 {
            for a in 0..64 {
                for b in 0..64 {
                    assert_eq!(v.sees[k][a] >> b & 1, v.seen[k][b] >> a & 1, "{k} {a} {b}");
                }
            }
        }
    }
}
