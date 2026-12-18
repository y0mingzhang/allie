//! The thread that owns the engine. Games' threads queue positions to read and block until theirs are done; what waits together is read in
//! one step. Moves go before trees, the Reader's before the tail's positions, which wait a moment for those of the other games whose searches
//! the last step served.

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::model::{Engine, Out, Token};
use crate::reader::Page;

type Answer = Result<Vec<Out>, String>;

#[derive(Default)]
struct Reply {
    done: Mutex<Option<Answer>>,
    cv: Condvar,
}

/// Whose word is asked for, the most urgent first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum By {
    Model,
    Reader,
    Tail,
}

struct Request {
    by: By,
    tokens: Vec<Token>,
    page: Option<Page>,
    reply: Arc<Reply>,
}

#[derive(Default)]
struct Queue {
    waiting: VecDeque<Request>,
    paused: usize,
    busy: bool,
    stop: bool,
    /// Searches in the last step.
    last: usize,
}

#[derive(Default, Clone)]
pub struct Stats {
    pub steps: usize,
    pub positions: usize,
    pub requests: usize,
    pub widest: usize,
    /// Seconds in steps, and waiting for more.
    pub seconds: f64,
    pub waited: f64,
}

struct Shared {
    engine: Mutex<Engine>,
    queue: Mutex<Queue>,
    cv: Condvar,
    most: usize,
    gather: Duration,
    stats: Mutex<Stats>,
}

pub struct Server {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    pid: u32,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    /// The next requests, all to the same; none: stopped.
    fn take(&self) -> Option<Vec<Request>> {
        let mut q = lock(&self.queue);
        while !q.stop && (q.paused > 0 || q.waiting.is_empty()) {
            q = self.cv.wait(q).unwrap();
        }
        q.busy = true;
        let (start, mut batch, mut n) = (Instant::now(), Vec::<Request>::new(), 0);
        loop {
            if q.stop {
                return None;
            }
            let by = batch.first().map_or_else(|| q.waiting.iter().map(|r| r.by).min().unwrap(), |r| r.by);
            for r in std::mem::take(&mut q.waiting) {
                if r.by == by && (batch.is_empty() || n + r.tokens.len() <= self.most) {
                    n += r.tokens.len();
                    batch.push(r);
                } else {
                    q.waiting.push_back(r);
                }
            }
            let left = self.gather.saturating_sub(start.elapsed());
            if by < By::Tail || n >= self.most || batch.len() >= q.last || left.is_zero() || q.waiting.iter().any(|r| r.by < By::Tail) {
                break;
            }
            q = self.cv.wait_timeout(q, left).unwrap().0;
        }
        if batch[0].by == By::Tail {
            q.last = batch.len();
        }
        lock(&self.stats).waited += start.elapsed().as_secs_f64();
        Some(batch)
    }

    /// Steps for some requests, the answers in their order.
    fn run(&self, batch: &[Request]) -> Result<Vec<Vec<Out>>, String> {
        let tokens: Vec<&Token> = batch.iter().flat_map(|r| &r.tokens).collect();
        let start = Instant::now();
        let steps = || match batch[0].by {
            By::Reader => batch.iter().flat_map(|r| &r.page).map(|p| lock(&self.engine).judge(p)).collect(),
            by => tokens.chunks(self.most).flat_map(|t| lock(&self.engine).step((by == By::Tail) as usize, t)).collect::<Vec<_>>(),
        };
        let mut outs = catch_unwind(AssertUnwindSafe(steps)).map_err(|e| {
            let what = e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string()));
            format!("the engine failed: {}", what.unwrap_or_default())
        })?;
        let mut s = lock(&self.stats);
        s.steps += tokens.len().div_ceil(self.most);
        s.positions += tokens.len();
        s.requests += batch.len();
        s.widest = s.widest.max(tokens.len().min(self.most));
        s.seconds += start.elapsed().as_secs_f64();
        let mut outs = outs.drain(..);
        let count = |r: &Request| r.page.iter().count() + r.tokens.iter().filter(|t| t.wanted).count();
        Ok(batch.iter().map(|r| outs.by_ref().take(count(r)).collect()).collect())
    }

    fn serve(&self) {
        while let Some(batch) = self.take() {
            let set = |r: &Request, a: Answer| {
                *lock(&r.reply.done) = Some(a);
                r.reply.cv.notify_all();
            };
            match self.run(&batch) {
                Ok(outs) => batch.iter().zip(outs).for_each(|(r, o)| set(r, Ok(o))),
                // one's failure is only its own
                Err(_) if batch.len() > 1 => batch.iter().for_each(|r| set(r, self.run(std::slice::from_ref(r)).map(|mut o| o.remove(0)))),
                Err(e) => set(&batch[0], Err(e)),
            }
            lock(&self.queue).busy = false;
            self.cv.notify_all();
        }
        lock(&self.queue).waiting.drain(..).for_each(|r| {
            *lock(&r.reply.done) = Some(Err("the engine has stopped".into()));
            r.reply.cv.notify_all();
        });
    }
}

impl Server {
    /// most: positions in a step; gather: how long trees' positions wait for others.
    pub fn new(engine: Engine, most: usize, gather: Duration) -> Server {
        let shared = Arc::new(Shared { engine: Mutex::new(engine), queue: Default::default(), cv: Condvar::new(), most: most.max(1), gather, stats: Default::default() });
        let me = shared.clone();
        let thread = std::thread::Builder::new().name("allie-engine".into()).spawn(move || me.serve()).expect("a thread");
        Server { shared, thread: Some(thread), pid: std::process::id() }
    }

    /// Reads positions by the model or its tail and waits for the wanted ones' words. Their lines must outlive the call.
    pub fn read(&self, by: By, tokens: Vec<Token>) -> Answer {
        self.ask(by, tokens, None)
    }

    /// What the Reader makes of a tree.
    pub fn judge(&self, page: Page) -> Result<Vec<f32>, String> {
        Ok(self.ask(By::Reader, Vec::new(), Some(page))?.remove(0).h)
    }

    fn ask(&self, by: By, tokens: Vec<Token>, page: Option<Page>) -> Answer {
        let reply = Arc::new(Reply::default());
        {
            let mut q = lock(&self.shared.queue);
            if q.stop || self.pid != std::process::id() {
                return Err("the engine has stopped".into());
            }
            q.waiting.push_back(Request { by, tokens, page, reply: reply.clone() });
        }
        self.shared.cv.notify_all();
        let mut done = lock(&reply.done);
        loop {
            match done.take() {
                Some(a) => return a,
                None => done = reply.cv.wait(done).unwrap(),
            }
        }
    }

    /// on: no step starts until as many calls have lifted it, and none is running when this returns.
    pub fn pause(&self, on: bool) {
        let mut q = lock(&self.shared.queue);
        q.paused = if on { q.paused + 1 } else { q.paused.saturating_sub(1) };
        self.shared.cv.notify_all();
        while on && q.busy && !q.stop {
            q = self.shared.cv.wait(q).unwrap();
        }
    }

    pub fn stats(&self) -> Stats {
        lock(&self.shared.stats).clone()
    }

    pub fn profile(&self, on: bool) -> Vec<(&'static str, f64)> {
        lock(&self.shared.engine).profile(on)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            std::mem::forget(self.thread.take()); // a fork's copy: the thread is the parent's
            return;
        }
        lock(&self.shared.queue).stop = true;
        self.shared.cv.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
