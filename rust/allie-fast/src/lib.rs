//! Allie 2.2's CPU engine (SPEC.md): Python sees `allie_fast.Engine` and its games.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyImportError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub mod board;
pub mod chess;
pub mod cpus;
pub mod game;
pub mod kernels;
pub mod mem;
pub mod model;
pub mod pool;
pub mod reader;
pub mod search;
pub mod server;
pub mod simd;
pub mod weights;
pub mod word;

/// Of what Python sees; bumped when it changes.
pub const INTERFACE: u32 = 5;

pub struct Inner {
    pub server: server::Server,
    pub config: weights::Config,
    pub rule: Option<word::Rule>,
    pub pace: search::Pace,
    text: String,
    threads: usize,
}

#[pyclass(module = "allie_fast")]
struct Engine {
    inner: Arc<Inner>,
}

#[pymethods]
impl Engine {
    /// model, look: files of allie.lichess.export. threads 0: one NUMA node's cores, of `cpus` or those this process may use; spin: seconds
    /// that idle threads wait awake; max_items: positions read at once; gather: seconds that a search waits for other games'.
    #[new]
    #[pyo3(signature = (model, look=None, threads=0, cpus=None, spin=0.002, max_items=128, gather=3e-4))]
    fn new(py: Python<'_>, model: String, look: Option<String>, threads: usize, cpus: Option<Vec<i32>>, spin: f64, max_items: usize, gather: f64) -> PyResult<Engine> {
        let load = move || -> Result<Inner, String> {
            let (ids, caches) = cpus::choose(threads, cpus)?;
            let gather = Duration::try_from_secs_f64(gather.max(0.0)).map_err(|e| format!("gather: {e}"))?;
            let pool = pool::Pool::new(ids.len(), Some(ids), Some(caches), spin);
            let model = weights::Store::load(&model, &pool)?;
            let look = look.map(|p| weights::Store::load(&p, &pool)).transpose()?;
            let (text, threads) = (model.config.clone(), pool.n());
            let config: weights::Config = serde_json::from_str(&text).map_err(|e| format!("the model's config: {e}"))?;
            let rule = look.as_ref().map(|l| word::Rule::new(l, config.width)).transpose()?;
            search::check(rule.as_ref().map_or(&[], |r| &r.sizes))?;
            let engine = model::Engine::new(pool, model, look)?;
            Ok(Inner { server: server::Server::new(engine, max_items, gather), config, rule, pace: search::Pace::new(), text, threads })
        };
        Ok(Engine { inner: Arc::new(py.allow_threads(load).map_err(PyValueError::new_err)?) })
    }

    /// form: 0 bullet (and faster), 1 blitz, 2 rapid, 3 classical (and slower).
    fn game(&self, form: usize) -> PyResult<Game> {
        if form > 3 {
            return Err(PyValueError::new_err("form: 0 to 3"));
        }
        Ok(Game { inner: self.inner.clone(), game: Mutex::new(game::Game::new(&self.inner, form)) })
    }

    #[getter]
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import_bound("json")?.call_method1("loads", (&self.inner.text,))
    }

    #[getter]
    fn sizes(&self) -> Vec<usize> {
        self.inner.rule.as_ref().map_or(vec![0], |r| r.sizes.clone())
    }

    #[getter]
    fn threads(&self) -> usize {
        self.inner.threads
    }

    #[getter]
    fn isa(&self) -> &'static str {
        "avx2"
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (s, d) = (self.inner.server.stats(), PyDict::new_bound(py));
        for (k, v) in [("steps", s.steps), ("positions", s.positions), ("requests", s.requests), ("widest", s.widest)] {
            d.set_item(k, v)?;
        }
        d.set_item("seconds", s.seconds)?;
        d.set_item("waited", s.waited)?;
        Ok(d)
    }

    /// Seconds in each phase of the steps since the last call; on: go on counting.
    #[pyo3(signature = (on=true))]
    fn profile<'py>(&self, py: Python<'py>, on: bool) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        for (k, v) in py.allow_threads(|| self.inner.server.profile(on)) {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    /// on: no step runs until it is lifted as often.
    fn pause(&self, py: Python<'_>, on: bool) {
        py.allow_threads(|| self.inner.server.pause(on));
    }
}

#[pyclass(module = "allie_fast")]
struct Game {
    inner: Arc<Inner>,
    game: Mutex<game::Game>,
}

#[pymethods]
impl Game {
    /// The position after these tokens, with the clock features of each: reads what is new since the last call. lp [1968], wdl [3], time
    /// [63]: log-probabilities of the moves, probabilities of the others; move, top [8]: the likeliest moves; gains: a search's, by size.
    fn read<'py>(&self, py: Python<'py>, tokens: &Bound<'py, PyAny>, feats: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
        let np = py.import_bound("numpy")?;
        let tokens: PyReadonlyArray1<i64> = np.call_method1("ascontiguousarray", (tokens, "int64"))?.extract()?;
        let feats: PyReadonlyArray2<f32> = np.call_method1("ascontiguousarray", (feats, "float32"))?.extract()?;
        if feats.shape() != [tokens.len(), 3] {
            return Err(PyValueError::new_err("feats: 3 numbers a token"));
        }
        let (t, f) = (tokens.as_slice()?, feats.as_slice()?);
        if !f.iter().all(|x| x.is_finite()) {
            return Err(PyValueError::new_err("feats: finite numbers"));
        }
        let now: Vec<(i64, [f32; 3])> = t.iter().zip(f.chunks_exact(3)).map(|(t, f)| (*t, [f[0], f[1], f[2]])).collect();
        let said = py.allow_threads(|| {
            let mut g = self.game.lock().unwrap_or_else(|e| e.into_inner());
            g.read(&self.inner, now).map(|_| g.said(&self.inner))
        });
        let s = said.map_err(error)?;
        let d = PyDict::new_bound(py);
        for (k, v) in [("lp", s.lp), ("wdl", s.wdl), ("time", s.time), ("top", s.top), ("gains", s.gains)] {
            if !v.is_empty() {
                d.set_item(k, PyArray1::from_vec_bound(py, v))?;
            }
        }
        d.set_item("move", PyArray1::from_vec_bound(py, s.best))?;
        Ok(d)
    }

    /// A tree of `size` positions below the one last read, or of the largest of the engine's sizes that can be had by the deadline
    /// (time.monotonic()); None: of none. By position, 0 the one at hand: parent, depth, move [its index, from -1], lp, ok, reach, stats [x 8]; wdl
    /// [x 3], 0's by the second reading; delta, look [8]: what the log-probabilities of moves 1 to 8 gain, and those by the second reading.
    #[pyo3(signature = (size, deadline=f64::INFINITY))]
    fn search<'py>(&self, py: Python<'py>, size: usize, deadline: f64) -> PyResult<Option<Bound<'py, PyDict>>> {
        let start = Instant::now();
        let end = (deadline - monotonic()).clamp(0.0, 1e9);
        let end = (deadline < f64::INFINITY).then(|| start + Duration::from_secs_f64(end));
        let found = py.allow_threads(|| self.game.lock().unwrap_or_else(|e| e.into_inner()).search(&self.inner, size, end));
        let Some(t) = found.map_err(error)? else { return Ok(None) };
        let d = PyDict::new_bound(py);
        d.set_item("n", t.moves.len() - 1)?;
        d.set_item("wdl", PyArray1::from_vec_bound(py, std::iter::once(&t.again).chain(&t.stats[1..]).flat_map(|s| [s[0].exp(), s[1].exp(), s[2].exp()]).collect()).reshape([t.stats.len(), 3])?)?;
        d.set_item("stats", PyArray1::from_vec_bound(py, t.stats.concat()).reshape([t.stats.len(), 8])?)?;
        for (k, v) in [("move", t.moves), ("parent", t.parent), ("depth", t.depth)] {
            d.set_item(k, PyArray1::from_vec_bound(py, v))?;
        }
        for (k, v) in [("lp", t.lp), ("reach", t.reach), ("delta", t.delta), ("look", t.look)] {
            d.set_item(k, PyArray1::from_vec_bound(py, v))?;
        }
        d.set_item("ok", PyArray1::from_vec_bound(py, t.ok))?;
        d.set_item("seconds", start.elapsed().as_secs_f64())?;
        Ok(Some(d))
    }
}

fn error(e: String) -> PyErr {
    if e.starts_with("the engine") { PyRuntimeError::new_err(e) } else { PyValueError::new_err(e) }
}

/// Python's time.monotonic().
fn monotonic() -> f64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    t.tv_sec as f64 + 1e-9 * t.tv_nsec as f64
}

/// What the crate is compiled for (is_x86_feature_detected! would take it for granted).
fn avx2_fma() -> bool {
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    __cpuid(0).eax >= 7 && __cpuid_count(7, 0).ebx >> 5 & 1 == 1 && __cpuid(1).ecx >> 12 & 1 == 1
}

#[pymodule]
fn allie_fast(m: &Bound<'_, PyModule>) -> PyResult<()> {
    if !avx2_fma() {
        return Err(PyImportError::new_err("allie_fast needs a CPU with AVX2 and FMA"));
    }
    m.add("INTERFACE", INTERFACE)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Engine>()?;
    m.add_class::<Game>()?;
    chess::register(m)
}
