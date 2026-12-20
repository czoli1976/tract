//! A persistent fork-join pool for tract's per-op parallel regions.
//!
//! Each region is a flat list of `n` tasks, claimed by index from a shared
//! counter. The calling thread claims tasks like any worker, so a pool of `n`
//! threads keeps `n` cores busy with `n - 1` spawned workers. Between regions,
//! workers spin for a while before parking, so the back-to-back regions of a
//! plan run reach running threads instead of waking parked ones. A spinning
//! worker also slows the thread running the serial work between regions (on
//! Apple silicon a busy core lowers the cluster's clock), so the spin is tuned
//! at run time by [`SpinTuner`] unless [`TRACT_SPIN_POOL_SPIN_US`] fixes it.
//!
//! A worker that has not picked a region up by the time the caller has claimed
//! every task is not waited for: the caller only waits for the workers that
//! attached to the region. A region submitted while another runs (a second
//! thread sharing the pool, or a task submitting from inside a region) runs
//! serially on the submitting thread.

use std::any::Any;
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use tract_data::internal::TractResult;

tract_data::declare_knob!(
    global TRACT_SPIN_POOL_SPIN_US,
    Option<usize>,
    None,
    "Microseconds an idle spin-pool worker keeps polling for the next parallel region before parking. 0 parks at once. Unset tunes the spin at run time."
);

tract_data::declare_knob!(
    global TRACT_DISABLE_SPIN_POOL_PCORES,
    bool,
    false,
    "On Apple targets, keep the requested spin-pool width beyond the performance cores and leave workers at the default QoS class instead of user-interactive."
);

tract_data::declare_knob!(
    global TRACT_DISABLE_SPIN_POOL_WFE,
    bool,
    false,
    "On aarch64, poll with a busy loop between spin-pool regions instead of waiting for the next region with WFE."
);

tract_data::declare_knob!(
    global TRACT_SPIN_POOL_CALLER_QOS,
    bool,
    false,
    "On Apple targets, also raise the thread that builds a spin pool to the user-interactive QoS class, as its workers are."
);

const COUNT_MASK: u64 = 0xFFFF;
const CLOSED: u64 = 1 << 16;
const EPOCH_SHIFT: u32 = 17;

type Task = dyn Fn(usize) + Sync;

thread_local! {
    static IN_REGION: Cell<bool> = const { Cell::new(false) };
}

struct Shared {
    /// `epoch << EPOCH_SHIFT | CLOSED? | attached workers`.
    state: AtomicU64,
    task: Mutex<Option<&'static Task>>,
    next: AtomicUsize,
    n_tasks: AtomicUsize,
    sleepers: AtomicUsize,
    sleep_lock: Mutex<()>,
    wake: Condvar,
    shutdown: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    spin_ns: AtomicU64,
}

impl Shared {
    fn claim_all(&self, task: &(dyn Fn(usize) + Sync + '_)) {
        let n = self.n_tasks.load(Ordering::Relaxed);
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            task(i);
        }
    }

    fn worker(&self) {
        IN_REGION.set(true);
        let mut seen = self.state.load(Ordering::Acquire) >> EPOCH_SHIFT;
        while !self.shutdown.load(Ordering::Acquire) {
            let Some(epoch) = self.attach(seen) else {
                self.idle(seen);
                continue;
            };
            seen = epoch;
            let task = (*self.task.lock().unwrap()).expect("attached region has a task");
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| self.claim_all(task))) {
                self.panic.lock().unwrap().get_or_insert(payload);
                self.next.store(usize::MAX / 2, Ordering::Relaxed);
            }
            self.state.fetch_sub(1, Ordering::Release);
        }
    }

    /// Joins the open region newer than `seen`, if any, returning its epoch.
    fn attach(&self, seen: u64) -> Option<u64> {
        let mut s = self.state.load(Ordering::Acquire);
        loop {
            if s & CLOSED != 0 || s >> EPOCH_SHIFT == seen {
                return None;
            }
            match self.state.compare_exchange_weak(s, s + 1, Ordering::Acquire, Ordering::Acquire) {
                Ok(_) => return Some(s >> EPOCH_SHIFT),
                Err(now) => s = now,
            }
        }
    }

    fn fresh(&self, seen: u64) -> bool {
        let s = self.state.load(Ordering::Acquire);
        s & CLOSED == 0 && s >> EPOCH_SHIFT != seen
    }

    fn idle(&self, seen: u64) {
        let spin = Duration::from_nanos(self.spin_ns.load(Ordering::Relaxed));
        let wfe = cfg!(target_arch = "aarch64") && !TRACT_DISABLE_SPIN_POOL_WFE.get();
        let start = Instant::now();
        while start.elapsed() < spin {
            for _ in 0..64 {
                let s = self.state.load(Ordering::Acquire);
                if (s & CLOSED == 0 && s >> EPOCH_SHIFT != seen)
                    || self.shutdown.load(Ordering::Relaxed)
                {
                    return;
                }
                if wfe {
                    wait_for_write(&self.state, s);
                } else {
                    std::hint::spin_loop();
                }
            }
        }
        let guard = self.sleep_lock.lock().unwrap();
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        let _guard = self
            .wake
            .wait_while(guard, |_| !self.fresh(seen) && !self.shutdown.load(Ordering::SeqCst))
            .unwrap();
        self.sleepers.fetch_sub(1, Ordering::SeqCst);
    }

    fn wake_sleepers(&self) {
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = self.sleep_lock.lock().unwrap();
            self.wake.notify_all();
        }
    }
}

/// Waits, in a low-power state, until `state` may no longer hold `observed`.
///
/// Arms the exclusive monitor on `state` and sleeps with WFE unless it already
/// changed; a store to its cache line, an event or an interrupt wakes the core,
/// so a return says nothing about the value and the caller reloads it.
fn wait_for_write(state: &AtomicU64, observed: u64) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: an exclusive load of a valid, aligned u64 and a WFE; neither
    // writes memory, and the monitor they leave armed is harmless.
    unsafe {
        std::arch::asm!(
            "ldxr {v}, [{p}]",
            "cmp {v}, {o}",
            "b.ne 2f",
            "wfe",
            "2:",
            p = in(reg) state.as_ptr(),
            o = in(reg) observed,
            v = out(reg) _,
            options(nostack, readonly),
        );
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (state, observed);
}

/// Picks the workers' spin from the time the pool's caller takes per region.
///
/// Regions are counted in windows of [`SpinTuner::WINDOW`]; a window's cost is
/// the mean interval between consecutive region opens, each capped at
/// [`SpinTuner::MAX_INTERVAL`] so a caller idle between inferences does not
/// swamp it. That interval holds both what spinning saves (wake-ups) and what
/// it costs (a slower serial path). After each switch the tuner ignores
/// regions for [`SpinTuner::SETTLE`], as the previous spin's effect outlasts
/// it. The tuner tries every candidate of [`SpinTuner::SPINS`] for one window,
/// keeps the cheapest for [`SpinTuner::EXPLOIT`] windows, then tries them all
/// again. The first round only warms up and records nothing; a candidate's
/// cost is the lowest of its last [`SpinTuner::KEPT`] windows, as interference
/// only ever adds time.
#[derive(Debug)]
struct SpinTuner {
    costs: [[f64; SpinTuner::KEPT]; SpinTuner::SPINS.len()],
    rounds: usize,
    current: usize,
    exploring: bool,
    windows_left: usize,
    last_open: Option<Instant>,
    settle_until: Option<Instant>,
    regions: usize,
    elapsed: Duration,
}

impl SpinTuner {
    const SPINS: [Duration; 4] = [
        Duration::ZERO,
        Duration::from_micros(20),
        Duration::from_micros(50),
        Duration::from_micros(200),
    ];
    const WINDOW: usize = 512;
    const EXPLOIT: usize = 8;
    const KEPT: usize = 3;
    const MAX_INTERVAL: Duration = Duration::from_millis(10);
    const SETTLE: Duration = Duration::from_millis(100);

    fn new() -> SpinTuner {
        SpinTuner {
            costs: [[f64::INFINITY; Self::KEPT]; Self::SPINS.len()],
            rounds: 0,
            current: 0,
            exploring: true,
            windows_left: Self::SPINS.len(),
            last_open: None,
            settle_until: None,
            regions: 0,
            elapsed: Duration::ZERO,
        }
    }

    fn spin(&self) -> Duration {
        Self::SPINS[self.current]
    }

    /// Records a region opening at `now`; returns the spin to switch to when a
    /// window just closed.
    fn on_open(&mut self, now: Instant) -> Option<Duration> {
        let settling = self.settle_until.is_some_and(|until| now < until);
        if let Some(last) = self.last_open.replace(now)
            && !settling
        {
            self.elapsed += now.saturating_duration_since(last).min(Self::MAX_INTERVAL);
            self.regions += 1;
        }
        if self.regions < Self::WINDOW {
            return None;
        }
        let cost = self.elapsed.as_secs_f64() / self.regions as f64;
        self.regions = 0;
        self.elapsed = Duration::ZERO;
        self.settle_until = Some(now + Self::SETTLE);
        if self.rounds > 0 || !self.exploring {
            let kept = &mut self.costs[self.current];
            kept.rotate_right(1);
            kept[0] = cost;
        }
        self.windows_left -= 1;
        if self.exploring && self.windows_left > 0 {
            self.current += 1;
        } else if self.exploring && self.rounds == 0 {
            self.rounds = 1;
            self.windows_left = Self::SPINS.len();
            self.current = 0;
        } else if self.exploring {
            self.rounds += 1;
            self.exploring = false;
            self.windows_left = Self::EXPLOIT;
            self.current = self.cheapest();
            log::debug!("spin pool: keeping {:?} after round {}", self.spin(), self.rounds);
        } else if self.windows_left == 0 {
            self.exploring = true;
            self.windows_left = Self::SPINS.len();
            self.current = 0;
        }
        Some(self.spin())
    }

    fn cheapest(&self) -> usize {
        let cost = |i: usize| self.costs[i].iter().copied().fold(f64::INFINITY, f64::min);
        (0..Self::SPINS.len()).min_by(|&a, &b| cost(a).total_cmp(&cost(b))).unwrap_or(0)
    }
}

/// The pool width to build for a request of `threads`: capped at the
/// performance cores on Apple targets with several core levels, so no worker
/// spills onto an efficiency core, unless [`TRACT_DISABLE_SPIN_POOL_PCORES`].
fn pool_width(threads: usize) -> usize {
    let threads = threads.max(1);
    #[cfg(target_vendor = "apple")]
    if !TRACT_DISABLE_SPIN_POOL_PCORES.get()
        && let Some(topology) = crate::topology::topology()
        && topology.levels.len() > 1
        && let Some(performance) = topology.performance()
    {
        return threads.min(performance.physical_cpus.max(1));
    }
    threads
}

/// Asks the scheduler to keep the current thread on performance cores.
///
/// Apple targets have no core affinity: the user-interactive QoS class is the
/// lever that keeps a thread off the efficiency cores. A worker left there runs
/// its share of every region several times slower than the caller, which then
/// waits for it at each close. A no-op elsewhere, or under
/// [`TRACT_DISABLE_SPIN_POOL_PCORES`].
fn prefer_performance_cores() {
    #[cfg(target_vendor = "apple")]
    if !TRACT_DISABLE_SPIN_POOL_PCORES.get() {
        const QOS_CLASS_USER_INTERACTIVE: std::ffi::c_uint = 0x21;
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(
                qos_class: std::ffi::c_uint,
                relative_priority: std::ffi::c_int,
            ) -> std::ffi::c_int;
        }
        // SAFETY: plain FFI call on the current thread with a valid QoS class.
        let status = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
        if status != 0 {
            log::debug!("spin pool: pthread_set_qos_class_self_np failed with {status}");
        }
    }
}

/// Runs `task(i)` for `i` in `0..n` on at most `width` threads with
/// `dispatch_apply_f` on the user-interactive global queue, resuming a task's
/// panic on the caller once every iteration has returned.
///
/// GCD sizes an apply by the QoS class's active parallelism, every core, and
/// only clamps it to the iteration count; so the apply gets `width` iterations,
/// the caller running one, and each claims tasks from a shared counter.
#[cfg(target_vendor = "apple")]
fn gcd_apply(n: usize, width: usize, task: &(dyn Fn(usize) + Sync + '_)) {
    use std::ffi::c_void;

    struct Region<'a> {
        task: &'a (dyn Fn(usize) + Sync + 'a),
        n: usize,
        next: AtomicUsize,
        panic: Mutex<Option<Box<dyn Any + Send>>>,
    }

    unsafe extern "C" {
        fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
        fn dispatch_apply_f(
            iterations: usize,
            queue: *mut c_void,
            context: *mut c_void,
            work: unsafe extern "C" fn(*mut c_void, usize),
        );
    }

    unsafe extern "C" fn iteration(context: *mut c_void, _: usize) {
        // SAFETY: `context` is the `Region` below, alive until dispatch_apply_f returns.
        let region = unsafe { &*(context as *const Region) };
        let claim = || {
            loop {
                let i = region.next.fetch_add(1, Ordering::Relaxed);
                if i >= region.n {
                    break;
                }
                (region.task)(i);
            }
        };
        if let Err(payload) = catch_unwind(AssertUnwindSafe(claim)) {
            region.next.store(usize::MAX / 2, Ordering::Relaxed);
            region.panic.lock().unwrap().get_or_insert(payload);
        }
    }

    if n <= 1 {
        (0..n).for_each(task);
        return;
    }
    const QOS_CLASS_USER_INTERACTIVE: isize = 0x21;
    let region = Region { task, n, next: AtomicUsize::new(0), panic: Mutex::new(None) };
    // SAFETY: dispatch_apply_f returns once every iteration has run, so the
    // context outlives every call to `iteration`, which never unwinds.
    unsafe {
        let queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        let context = &region as *const Region as *mut c_void;
        dispatch_apply_f(width.clamp(1, n), queue, context, iteration);
    }
    if let Some(payload) = region.panic.into_inner().unwrap() {
        resume_unwind(payload);
    }
}

/// A fixed-size fork-join pool whose calling thread takes part in each region.
/// See the module documentation for the scheduling contract.
pub struct SpinPool {
    shared: Arc<Shared>,
    /// Serialises regions; holds the spin tuner unless the spin is fixed.
    submit: Mutex<Option<SpinTuner>>,
    threads: usize,
    handles: Vec<JoinHandle<()>>,
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    gcd: bool,
}

impl std::fmt::Debug for SpinPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SpinPool({})", self.threads)
    }
}

impl SpinPool {
    /// A pool keeping `threads` cores busy: the caller plus `threads - 1`
    /// spawned workers named `{name}-{i}`. On Apple targets the width is capped
    /// at the performance cores and workers ask for them (see [`pool_width`]
    /// and [`prefer_performance_cores`]). Fails where threads cannot be spawned.
    pub fn new(threads: usize, name: &str) -> std::io::Result<SpinPool> {
        let threads = pool_width(threads);
        if TRACT_SPIN_POOL_CALLER_QOS.get() {
            prefer_performance_cores();
        }
        let shared = Arc::new(Shared {
            state: AtomicU64::new(CLOSED),
            task: Mutex::new(None),
            next: AtomicUsize::new(0),
            n_tasks: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            sleep_lock: Mutex::new(()),
            wake: Condvar::new(),
            shutdown: AtomicBool::new(false),
            panic: Mutex::new(None),
            spin_ns: AtomicU64::new(0),
        });
        let tuner = match TRACT_SPIN_POOL_SPIN_US.get() {
            Some(us) => {
                shared.spin_ns.store(us as u64 * 1000, Ordering::Relaxed);
                None
            }
            None => {
                let tuner = SpinTuner::new();
                shared.spin_ns.store(tuner.spin().as_nanos() as u64, Ordering::Relaxed);
                Some(tuner)
            }
        };
        let mut pool =
            SpinPool { shared, submit: Mutex::new(tuner), threads, handles: vec![], gcd: false };
        for i in 1..threads {
            let shared = pool.shared.clone();
            let handle =
                std::thread::Builder::new().name(format!("{name}-{i}")).spawn(move || {
                    prefer_performance_cores();
                    shared.worker();
                })?;
            pool.handles.push(handle);
        }
        Ok(pool)
    }

    /// A pool that hands each region to Grand Central Dispatch's
    /// user-interactive global queue with `dispatch_apply_f` instead of its own
    /// workers. `threads` only sizes the work split: GCD picks the threads, the
    /// caller among them. Apple targets only.
    #[cfg(target_vendor = "apple")]
    pub fn gcd(threads: usize) -> SpinPool {
        let mut pool = SpinPool::new(1, "tract-gcd").expect("a one-thread pool spawns nothing");
        pool.threads = pool_width(threads);
        pool.gcd = true;
        pool
    }

    /// Threads a region runs on, the caller included.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Runs `task(i)` for every `i` in `0..n` and returns once all have run.
    /// Tasks run concurrently in no particular order; the first error returned
    /// is the one reported, and tasks not yet started when it is seen still run.
    /// A panicking task is resumed on the caller once the region has drained.
    pub fn run(&self, n: usize, task: impl Fn(usize) -> TractResult<()> + Sync) -> TractResult<()> {
        let error = Mutex::new(None);
        let task = |i: usize| {
            if let Err(e) = task(i) {
                error.lock().unwrap().get_or_insert(e);
            }
        };
        self.run_infallible(n, &task);
        match error.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn run_infallible<'t>(&self, n: usize, task: &'t (dyn Fn(usize) + Sync + 't)) {
        #[cfg(target_vendor = "apple")]
        if self.gcd {
            return gcd_apply(n, self.threads, task);
        }
        let busy = IN_REGION.get();
        let guard =
            if n <= 1 || self.threads <= 1 || busy { None } else { self.submit.try_lock().ok() };
        let Some(mut guard) = guard else {
            (0..n).for_each(task);
            return;
        };
        let shared = &*self.shared;
        if let Some(spin) = guard.as_mut().and_then(|tuner| tuner.on_open(Instant::now())) {
            shared.spin_ns.store(spin.as_nanos() as u64, Ordering::Relaxed);
        }
        // SAFETY: the reference is published to workers only between the open
        // and the close below, and `run_infallible` does not return (nor unwind)
        // before every worker that attached in that window has detached, after
        // which no worker reads the slot until the next region overwrites it.
        let erased: &'static Task =
            unsafe { std::mem::transmute::<&'t (dyn Fn(usize) + Sync + 't), &'static Task>(task) };
        *shared.task.lock().unwrap() = Some(erased);
        shared.n_tasks.store(n, Ordering::Relaxed);
        shared.next.store(0, Ordering::Relaxed);
        let epoch = (shared.state.load(Ordering::Relaxed) >> EPOCH_SHIFT) + 1;
        shared.state.store(epoch << EPOCH_SHIFT, Ordering::SeqCst);
        shared.wake_sleepers();
        IN_REGION.set(true);
        let mine = catch_unwind(AssertUnwindSafe(|| shared.claim_all(task)));
        IN_REGION.set(false);
        if mine.is_err() {
            shared.next.store(usize::MAX / 2, Ordering::Relaxed);
        }
        shared.state.fetch_or(CLOSED, Ordering::AcqRel);
        while shared.state.load(Ordering::Acquire) & COUNT_MASK != 0 {
            std::hint::spin_loop();
        }
        *shared.task.lock().unwrap() = None;
        if let Err(payload) = mine {
            resume_unwind(payload);
        }
        if let Some(payload) = shared.panic.lock().unwrap().take() {
            resume_unwind(payload);
        }
    }

    /// Hands each item of `items` to `f` with its index, running across the pool.
    pub fn for_each_owned<I: Send>(
        &self,
        items: Vec<I>,
        f: impl Fn(usize, I) -> TractResult<()> + Sync,
    ) -> TractResult<()> {
        let slots: Vec<Mutex<Option<I>>> = items.into_iter().map(|i| Mutex::new(Some(i))).collect();
        self.run(slots.len(), |i| {
            let item = slots[i].lock().unwrap().take().expect("each slot runs once");
            f(i, item)
        })
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        let state = self.shared.state.load(Ordering::SeqCst);
        self.shared.state.store(state, Ordering::SeqCst);
        {
            let _guard = self.shared.sleep_lock.lock().unwrap();
            self.shared.wake.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn tuner_settles_on_the_cheapest_spin() {
        let mut tuner = SpinTuner::new();
        let mut now = Instant::now();
        let mut picked = vec![];
        let n = SpinTuner::SPINS.len();
        while picked.len() < 2 * n {
            let interval = if tuner.spin() == SpinTuner::SPINS[1] { 10 } else { 12 };
            now += Duration::from_micros(interval);
            if let Some(spin) = tuner.on_open(now) {
                picked.push(spin);
            }
        }
        assert_eq!(picked[..n - 1], SpinTuner::SPINS[1..]);
        assert_eq!(picked[n - 1], SpinTuner::SPINS[0]);
        assert_eq!(picked[n..2 * n - 1], SpinTuner::SPINS[1..]);
        assert_eq!(picked[2 * n - 1], SpinTuner::SPINS[1]);
    }

    #[test]
    fn tuner_ignores_the_warm_up_round() {
        let mut tuner = SpinTuner::new();
        let mut now = Instant::now();
        let mut switches = 0;
        while switches < SpinTuner::SPINS.len() {
            now += Duration::from_micros(10);
            switches += tuner.on_open(now).is_some() as usize;
        }
        assert!(tuner.costs.iter().flatten().all(|c| c.is_infinite()));
    }

    #[test]
    fn tuner_ignores_regions_right_after_a_switch() {
        let mut tuner = SpinTuner::new();
        let mut now = Instant::now();
        while tuner.on_open(now).is_none() {
            now += Duration::from_micros(10);
        }
        now += Duration::from_micros(10);
        tuner.on_open(now);
        assert_eq!(tuner.regions, 0);
        tuner.on_open(now + SpinTuner::SETTLE);
        tuner.on_open(now + SpinTuner::SETTLE + Duration::from_micros(10));
        assert_eq!(tuner.regions, 2);
    }

    #[test]
    fn tuner_caps_idle_intervals() {
        let mut tuner = SpinTuner::new();
        let start = Instant::now();
        tuner.on_open(start);
        tuner.on_open(start + Duration::from_secs(5));
        assert_eq!(tuner.elapsed, SpinTuner::MAX_INTERVAL);
    }

    #[test]
    fn every_task_runs_once() {
        let pool = SpinPool::new(4, "test").unwrap();
        for n in [0, 1, 2, 3, 4, 7, 64, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .unwrap();
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "n={n}");
        }
    }

    #[test]
    fn error_is_reported_and_pool_reusable() {
        let pool = SpinPool::new(3, "test").unwrap();
        let r = pool.run(16, |i| if i == 5 { tract_data::internal::bail!("five") } else { Ok(()) });
        assert!(r.is_err());
        let count = AtomicUsize::new(0);
        pool.run(16, |_| {
            count.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .unwrap();
        assert_eq!(count.load(Ordering::Relaxed), 16);
    }

    #[test]
    fn panic_is_resumed_on_caller_and_pool_reusable() {
        let pool = SpinPool::new(4, "test").unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| {
            pool.run(64, |i| {
                assert!(i != 40, "boom");
                Ok(())
            })
        }));
        assert!(r.is_err());
        let count = AtomicUsize::new(0);
        pool.run(64, |_| {
            count.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .unwrap();
        assert_eq!(count.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn nested_and_concurrent_regions_run_serially() {
        let pool = Arc::new(SpinPool::new(4, "test").unwrap());
        let count = AtomicUsize::new(0);
        pool.run(8, |_| {
            pool.run(8, |_| {
                count.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
        })
        .unwrap();
        assert_eq!(count.load(Ordering::Relaxed), 64);
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let pool = pool.clone();
                std::thread::spawn(move || {
                    let c = AtomicUsize::new(0);
                    for _ in 0..200 {
                        pool.run(32, |_| {
                            c.fetch_add(1, Ordering::Relaxed);
                            Ok(())
                        })
                        .unwrap();
                    }
                    c.load(Ordering::Relaxed)
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), 200 * 32);
        }
    }

    #[test]
    fn regions_after_parking_still_run() {
        let pool = SpinPool::new(4, "test").unwrap();
        for _ in 0..3 {
            std::thread::sleep(Duration::from_millis(5));
            let count = AtomicUsize::new(0);
            pool.run(100, |_| {
                count.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .unwrap();
            assert_eq!(count.load(Ordering::Relaxed), 100);
        }
    }
}
