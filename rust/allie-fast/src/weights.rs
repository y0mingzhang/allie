//! The files of allie.lichess.export (safetensors) and the networks in them. A file's numbers are read as they are into memory of the
//! engine's own, by its threads; the trunk's matrices are used there, the small ones packed.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;

use serde::Deserialize;
use serde_json::Value;

use crate::kernels::{widen, Mat, Pack, Rows};
use crate::mem::Mem;
use crate::pool::Pool;

type Res<T> = Result<T, String>;

pub struct Store {
    data: Mem<u8>,
    tensors: HashMap<String, (String, Vec<usize>, usize)>,
    pub config: String,
}

impl Store {
    pub fn load(path: &str, pool: &Pool) -> Res<Store> {
        let err = |e: &dyn std::fmt::Display| format!("{path}: {e}");
        let f = File::open(path).map_err(|e| err(&e))?;
        let mut n = [0; 8];
        f.read_exact_at(&mut n, 0).map_err(|e| err(&e))?;
        let (n, size) = (u64::from_le_bytes(n), f.metadata().map_err(|e| err(&e))?.len());
        if n > size.saturating_sub(8) {
            return Err(err(&"not a safetensors file"));
        }
        let mut head = vec![0; n as usize];
        f.read_exact_at(&mut head, 8).map_err(|e| err(&e))?;
        let head: HashMap<String, Value> = serde_json::from_slice(&head).map_err(|e| err(&e))?;
        let (start, bytes) = (8 + n, (size - 8 - n) as usize);
        let (mut tensors, mut config) = (HashMap::new(), String::new());
        for (k, v) in head {
            if k == "__metadata__" {
                config = v["config"].as_str().ok_or_else(|| err(&"no config"))?.into();
                continue;
            }
            let bad = || err(&format!("{k}: a tensor outside the file"));
            let kind = v["dtype"].as_str().ok_or_else(bad)?.to_string();
            let shape: Vec<usize> = serde_json::from_value(v["shape"].clone()).map_err(|e| err(&e))?;
            let [a, z]: [usize; 2] = serde_json::from_value(v["data_offsets"].clone()).map_err(|e| err(&e))?;
            let width = match &kind[..] {
                "I8" => 1,
                "BF16" => 2,
                "F32" => 4,
                _ => return Err(err(&format!("{k}: {kind}"))),
            };
            if z > bytes || a > z || z - a != width * shape.iter().product::<usize>() || a % width != 0 {
                return Err(bad());
            }
            tensors.insert(k, (kind, shape, a));
        }
        const PART: usize = 1 << 22;
        let data = Mem::<u8>::new(bytes, true);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        pool.run(&|_| loop {
            let a = next.fetch_add(PART, std::sync::atomic::Ordering::Relaxed);
            if a >= bytes {
                break;
            }
            let part = unsafe { std::slice::from_raw_parts_mut(data.at(a), PART.min(bytes - a)) };
            if f.read_exact_at(part, start + a as u64).is_err() {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
        if failed.into_inner() {
            return Err(err(&"cannot be read"));
        }
        Ok(Store { data, tensors, config })
    }
}

/// The tensors of one network: those of a tail by name, the model's where it has none of its own.
pub struct Names<'a> {
    pub model: &'a Store,
    pub tail: Option<&'a Store>,
}

impl Names<'_> {
    fn find(&self, name: &str) -> Res<(&str, &[usize], *const u8)> {
        let tail = self.tail.and_then(|s| Some((s, s.tensors.get(&format!("tail.{name}"))?)));
        let (s, (kind, shape, at)) = tail.or_else(|| Some((self.model, self.model.tensors.get(name)?))).ok_or(format!("no tensor {name}"))?;
        Ok((kind, shape, s.data.at(*at)))
    }

    /// The numbers of a tensor whose shape must be this one.
    fn get<T>(&self, name: &str, shape: &[usize], kind: &str) -> Res<&[T]> {
        let (k, s, p) = self.find(name)?;
        if k != kind || s != shape {
            return Err(format!("{name}: {k} {s:?}, not {kind} {shape:?}"));
        }
        Ok(unsafe { std::slice::from_raw_parts(p as *const T, shape.iter().product()) })
    }

    pub fn bf16(&self, name: &str, shape: &[usize]) -> Res<&[u16]> {
        self.get(name, shape, "BF16")
    }

    pub fn f32(&self, name: &str, shape: &[usize]) -> Res<&[f32]> {
        self.get(name, shape, "F32")
    }

    /// A matrix or a stack of them, [.., rows, cols], whose first is returned; [2, rows, cols]: of the mirrored halves.
    pub fn mat(&self, name: &str, shape: &[usize], halves: bool) -> Res<Mat> {
        let (cols, rows) = (shape[shape.len() - 1], shape[shape.len() - 2] * if halves { 2 } else { 1 });
        let w = match self.find(name)?.0 {
            "I8" => Rows::I8(self.get(name, shape, "I8")?.as_ptr(), self.f32(&format!("{name}.scale"), &shape[..shape.len() - 1])?.as_ptr()),
            "BF16" => Rows::Bf16(self.bf16(name, shape)?.as_ptr()),
            _ => Rows::F32(self.f32(name, shape)?.as_ptr()),
        };
        Ok(Mat { w, rows, cols, halves })
    }

    fn pack(&self, name: &str, outs: usize, ins: usize) -> Res<Pack> {
        Ok(Pack::new(ins, &[self.bf16(name, &[outs, ins])?]))
    }

    /// Of each of n blocks, those matrices' rows together.
    fn packs(&self, names: &[String], n: usize, outs: usize, ins: usize) -> Res<Vec<Pack>> {
        let of = names.iter().map(|k| self.bf16(k, &[n, outs, ins])).collect::<Res<Vec<_>>>()?;
        Ok((0..n).map(|l| Pack::new(ins, &of.iter().map(|w| &w[l * outs * ins..][..outs * ins]).collect::<Vec<_>>())).collect())
    }
}

#[derive(Deserialize, Clone)]
pub struct Config {
    pub layers: usize,
    pub width: usize,
    pub experts: usize,
    pub topk: usize,
    pub dense: usize,
    pub attn_scale: f32,
    pub value_embed: Vec<usize>,
    pub residual: Vec<[f32; 3]>,
    pub smear: f32,
    pub backout: f32,
    pub skip: Vec<f32>,
    pub skip_in: Vec<usize>,
    pub skip_out: Vec<usize>,
    pub backout_of: usize,
    pub loops: Vec<usize>,
    pub blocks: usize,
    pub segment: usize,
    pub lags: usize,
    pub head_blocks: usize,
    pub edges: HashMap<String, Vec<[usize; 2]>>,
    pub looks: usize,
    pub seats: usize,
    pub heads: usize,
    pub planes: usize,
    pub head_planes: usize,
    pub rank: usize,
    pub model_sha256: String,
}

impl Config {
    pub fn heads(&self) -> usize {
        self.width / 64
    }

    /// The squares' hand-overs from position to position.
    pub fn taps(&self) -> usize {
        self.loops.len() * self.blocks / self.segment - 1
    }

    fn check(&self) -> Res<()> {
        let ok = self.width.is_multiple_of(128)
            && self.residual.len() == self.layers
            && self.value_embed.len() == self.layers
            && [self.skip.len(), self.skip_in.len(), self.skip_out.len()] == [3; 3]
            && (self.seats, self.heads, self.rank, self.planes) == (4, 2, 64, 32)
            && self.blocks.is_multiple_of(self.segment)
            && self.edges.values().flatten().flatten().all(|&k| k < 7)
            && self.lags <= 8
            && self.topk <= 8;
        ok.then_some(()).ok_or("a config that this engine doesn't know".into())
    }
}

pub struct Experts {
    pub up: Mat, // the first's
    pub down: Mat,
    pub router: Mat,
    pub shift: Vec<f32>, // router mu: the router reads what is left without mu
    pub bias: Vec<f32>,
}

pub struct Block {
    pub qkv: Mat,
    pub o: Mat,
    pub gate: Vec<u16>,
    pub ve_gate: Vec<u16>,
    pub xsa: Vec<f32>,
    pub up: Mat,
    pub down: Mat,
    pub experts: Option<Experts>,
}

pub struct Tap {
    pub into: Pack,
    pub fade: Vec<f32>, // [lags, 32]
    pub out: Pack,
}

/// Blocks of squares.
pub struct Squares {
    pub planes: usize,
    pub read: Mat,
    pub film: Mat,
    pub stem: Pack,
    pub start: Vec<f32>,
    pub near: Vec<Pack>, // inner, near, far
    pub up: Vec<Pack>,
    pub down: Vec<Pack>,
    pub kinds: Vec<[usize; 2]>,
    pub taps: Vec<Tap>,
}

/// A round of the candidate moves.
pub struct Moves {
    pub film: Mat,
    pub enter: Mat,
    pub ends: Pack,
    pub own: Option<Pack>,
    pub down: Pack,
    pub give: Option<(Pack, Pack)>,
    pub qkv: Pack,
    pub join: Pack,
    pub leave: Option<Mat>,
}

pub struct Loop {
    pub squares: Squares,
    pub squeeze: Pack,
    pub write: Mat,
    pub moves: Moves,
    pub look: Mat,
    pub kv: Pack,
    pub teach: Mat,
}

pub struct Head {
    pub squares: Squares,
    pub out: Pack,
    pub gates: Mat,
    pub moves: Moves,
    pub ask: Mat,
    pub lm_head: Mat,
}

/// The model, or the tail: what of it isn't its own is the same memory.
pub struct Net {
    pub blocks: Vec<Block>,
    pub loops: Vec<Loop>,
    pub head: Head,
}

pub const VOCAB: usize = 2432;
pub const PLACES: usize = 2048;

/// What comes before the blocks, the model's in every network.
pub struct Input {
    pub embed: Vec<*const u16>, // the tokens' rows: embed, embed2, value_embed.*
    pub header: [*const u16; 2],
    pub clock: *const u16,
    pub smear: Vec<u16>,
    pub skip: Vec<u16>, // [skips, 16]
    pub first: Pack,
    pub squeeze: Pack,
    pub out: Mat,
    pub meta: *const u16,
    pub cos: *const u16,
    pub sin: *const u16,
}

unsafe impl Send for Input {}
unsafe impl Sync for Input {}

impl Input {
    pub fn new(w: &Names, c: &Config) -> Res<Input> {
        let d = c.width;
        let table = |name: &str, n: usize| Ok::<_, String>(w.bf16(name, &[n, d])?.as_ptr());
        let mut embed = vec![table("embed", VOCAB)?, table("embed2", VOCAB)?];
        for j in 0..=*c.value_embed.iter().max().unwrap() {
            embed.push(table(&format!("value_embed.{j}"), VOCAB)?);
        }
        let mut skip = Vec::new();
        for j in 0..c.skip.len() {
            skip.extend(w.bf16(&format!("skip.{j}"), &[1, 16])?);
        }
        Ok(Input {
            embed,
            header: [table("header", 456)?, table("header2", 456)?],
            clock: table("clock", 54)?,
            smear: w.bf16("smear", &[1, 16])?.into(),
            skip,
            first: w.pack("board.first", 64, 64)?,
            squeeze: w.pack("board.squeeze", 16, 64)?,
            out: w.mat("board.out", &[d, 1024], false)?,
            meta: table("board.meta", 27)?,
            cos: w.bf16("cos", &[PLACES, 16])?.as_ptr(),
            sin: w.bf16("sin", &[PLACES, 16])?.as_ptr(),
        })
    }
}

impl Net {
    pub fn new(w: &Names, c: &Config) -> Res<Net> {
        c.check()?;
        let blocks = (0..c.layers).map(|i| block(w, c, i)).collect::<Res<Vec<_>>>()?;
        // what the engine has room for, a token (model.rs)
        let fits = |b: &Block| {
            let (own, experts) = (b.up.rows / 2, b.experts.as_ref().map_or(0, |x| x.up.rows / 2));
            own <= 4096 && experts <= 1024 && own + c.topk * experts <= 8192
        };
        if !blocks.iter().all(fits) {
            return Err("hidden layers wider than this engine has room for".into());
        }
        // a tail's shared units read the same numbers as the model's experts
        if blocks.iter().any(|b| b.experts.as_ref().is_some_and(|x| x.up.int8() != b.up.int8())) {
            return Err("a model and a lookahead of which only one is in int8".into());
        }
        let loops = c.loops.iter().enumerate().map(|(j, i)| one_loop(w, c, j, *i)).collect::<Res<_>>()?;
        let d = c.width / 2;
        let head = Head {
            squares: squares(w, c, "head", c.head_blocks, c.head_planes, c.head_planes, 0)?,
            out: w.pack("head.out", 128, 64)?,
            gates: w.mat("head.gates", &[64, c.width], false)?,
            moves: moves(w, c, "moves.head", false, false)?,
            ask: w.mat("moves.ask", &[64, d], false)?,
            lm_head: w.mat("lm_head", &[VOCAB, c.width], false)?,
        };
        Ok(Net { blocks, loops, head })
    }
}

fn block(w: &Names, c: &Config, i: usize) -> Res<Block> {
    let (d, h, b) = (c.width / 2, c.heads(), |k: &str| format!("blocks.{i}.{k}"));
    let dense = i < c.dense;
    let (up, down) = if dense { (b("fc"), b("proj")) } else { (b("shared_up"), b("shared_down")) };
    let hidden = |name: &str| Ok::<_, String>(*w.find(name)?.1.last().unwrap());
    let experts = || {
        let (n, router, mu) = (hidden(&b("down"))?, w.f32(&b("router"), &[c.experts, d])?, w.f32(&b("mu"), &[d])?);
        let dot = |r: &[f32]| r.iter().zip(mu).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
        Ok::<_, String>(Experts {
            up: w.mat(&b("up"), &[c.experts, 2, 2 * n, d], true)?,
            down: w.mat(&b("down"), &[c.experts, 2, d, n], true)?,
            router: w.mat(&b("router"), &[c.experts, d], false)?,
            shift: router.chunks(d).map(dot).collect(),
            bias: w.f32(&b("bias"), &[c.experts])?.into(),
        })
    };
    Ok(Block {
        qkv: w.mat(&b("qkv"), &[2, 3 * d, d], true)?,
        o: w.mat(&b("o"), &[2, d, d], true)?,
        gate: w.bf16(&b("gate"), &[h, 16])?.into(),
        ve_gate: w.bf16(&b("ve_gate"), &[h, 16])?.into(),
        xsa: widen(&w.bf16("xsa", &[c.layers, h])?[i * h..][..h]),
        up: w.mat(&up, &[2, 2 * hidden(&down)?, d], true)?,
        down: w.mat(&down, &[2, d, hidden(&down)?], true)?,
        experts: if dense { None } else { Some(experts()?) },
    })
}

fn squares(w: &Names, c: &Config, name: &str, n: usize, planes: usize, stem: usize, taps: usize) -> Res<Squares> {
    let (d, k) = (c.width / 2, |k: &str| format!("{name}.{k}"));
    let kinds = c.edges.get(name.trim_start_matches("loops.")).filter(|e| e.len() == n).ok_or(format!("{name}: no edges"))?;
    let tap = |j: usize| {
        let (k, l) = (|k: &str| format!("{name}.taps.{j}.{k}"), c.lags);
        let fade = widen(w.bf16(&k("fade"), &[32, l])?);
        Ok::<_, String>(Tap { into: w.pack(&k("in"), 64, 64)?, fade: (0..32 * l).map(|i| fade[i % 32 * l + i / 32]).collect(), out: w.pack(&k("out"), 64, 64)? })
    };
    Ok(Squares {
        planes,
        read: w.mat(&k("read"), &[2, 32 * planes, d], true)?,
        film: w.mat(&k("film"), &[64 * n, d], false)?,
        stem: w.pack(&k("stem"), 64, stem)?,
        start: w.f32(&k("start"), &[64, 64])?.into(),
        near: w.packs(&[k("inner"), k("near"), k("far")], n, 32, 64)?,
        up: w.packs(&[k("up")], n, 64, 128)?,
        down: w.packs(&[k("down")], n, 64, 64)?,
        kinds: kinds.clone(),
        taps: (0..taps).map(tap).collect::<Res<_>>()?,
    })
}

fn moves(w: &Names, c: &Config, name: &str, first: bool, inside: bool) -> Res<Moves> {
    let (d, k) = (c.width / 2, |k: &str| format!("{name}.{k}"));
    let give = || Ok::<_, String>((w.pack(&k("give"), 64, 64)?, w.pack(&k("back"), 64, 32)?));
    Ok(Moves {
        film: w.mat(&k("film"), &[64, d], false)?,
        enter: w.mat(&k("enter"), &[256, d], false)?,
        ends: w.pack(&k("ends"), 64, 128)?,
        own: if first { None } else { Some(w.pack(&k("own"), 64, 64)?) },
        down: w.pack(&k("down"), 64, 64)?,
        give: if inside { Some(give()?) } else { None },
        qkv: w.pack(&k("qkv"), 192, 64)?,
        join: w.pack(&k("join"), 64, 64)?,
        leave: if inside { Some(w.mat(&k("leave"), &[d, 256], false)?) } else { None },
    })
}

/// Loop j, before block i.
fn one_loop(w: &Names, c: &Config, j: usize, i: usize) -> Res<Loop> {
    let (d, planes, taps) = (c.width / 2, c.planes, c.blocks / c.segment);
    let stem = if j == 0 { 16 + 13 + planes } else { planes };
    Ok(Loop {
        squares: squares(w, c, &format!("loops.{i}"), c.blocks, planes, stem, if j == 0 { taps - 1 } else { taps })?,
        squeeze: w.pack(&format!("loops.{i}.squeeze"), 32, 64)?,
        write: w.mat(&format!("loops.{i}.write"), &[2, d, 32 * planes], true)?,
        moves: moves(w, c, &format!("moves.{i}"), j == 0, true)?,
        look: w.mat(&format!("looks.{i}.look"), &[64 * c.looks, d], false)?,
        kv: w.pack(&format!("looks.{i}.kv"), 128, 64)?,
        teach: w.mat(&format!("looks.{i}.teach"), &[d, 64 * c.looks], false)?,
    })
}
