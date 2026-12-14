//! A persistent fork-join pool whose workers spin between jobs and whose
//! caller runs tasks alongside them.
//!
//! A rayon `install` from outside the pool parks the caller on a latch and
//! wakes sleeping workers through the OS, which costs tens of microseconds
//! once the workers have gone idle. Inference runs one parallel op after
//! another with short serial gaps, so [`SpinPool`] keeps its workers spinning
//! on a shared epoch for [`TRACT_SPIN_POOL_SPIN_US`] after each job before
//! they park, and the caller claims tasks itself instead of waiting.
//!
//! Tasks are claimed one index at a time from a shared counter, so uneven
//! tasks balance across threads the way rayon's stealing does.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicPtr;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Acquire;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::Ordering::Release;
use std::sync::atomic::Ordering::SeqCst;
use std::thread::JoinHandle;
use std::time::Duration;
use std::time::Instant;

tract_data::declare_knob!(
    global TRACT_SPIN_POOL,
    bool,
    false,
    "Back `Executor::multithread` with the persistent spinning pool instead of a rayon pool."
);

tract_data::declare_knob!(
    global TRACT_SPIN_POOL_SPIN_US,
    usize,
    2000,
    "Microseconds a spinning-pool worker polls for the next job before it parks. 0 parks at once."
);

struct Job<'a> {
    task: &'a (dyn Fn(usize) + Sync),
    n_tasks: usize,
    next: AtomicUsize,
    panicked: AtomicBool,
}

impl Job<'_> {
    fn run_tasks(&self) {
        loop {
            let ix = self.next.fetch_add(1, Relaxed);
            if ix >= self.n_tasks {
                return;
            }
            if std::panic::catch_unwind(AssertUnwindSafe(|| (self.task)(ix))).is_err() {
                self.panicked.store(true, Relaxed);
            }
        }
    }
}

struct Shared {
    epoch: AtomicUsize,
    job: AtomicPtr<Job<'static>>,
    active: AtomicUsize,
    sleepers: AtomicUsize,
    park: Mutex<()>,
    wake: Condvar,
    shutdown: AtomicBool,
    spin: Duration,
}

impl Shared {
    /// Joins the job currently posted, if any.
    ///
    /// `active` is raised before `job` is read and the caller clears `job`
    /// before it waits for `active` to drain, both `SeqCst`, so either this
    /// sees a null pointer or the caller sees this worker as active and keeps
    /// the job alive until it leaves.
    fn help(&self) {
        self.active.fetch_add(1, SeqCst);
        let job = self.job.load(SeqCst);
        if !job.is_null() {
            // SAFETY: non-null `job` points to the `Job` on the stack of the
            // `SpinPool::run` call that posted it, which does not return while
            // `active` counts this thread (see above).
            unsafe { &*job }.run_tasks();
        }
        self.active.fetch_sub(1, Release);
    }

    fn worker(&self) {
        let mut seen = self.epoch.load(Acquire);
        loop {
            let start = Instant::now();
            let mut polls = 0u32;
            while self.epoch.load(Acquire) == seen {
                std::hint::spin_loop();
                polls = polls.wrapping_add(1);
                if polls % 1024 == 0 && start.elapsed() >= self.spin {
                    let guard = self.park.lock().unwrap();
                    self.sleepers.fetch_add(1, SeqCst);
                    let guard =
                        self.wake.wait_while(guard, |_| self.epoch.load(SeqCst) == seen).unwrap();
                    self.sleepers.fetch_sub(1, SeqCst);
                    drop(guard);
                }
            }
            seen = self.epoch.load(Acquire);
            if self.shutdown.load(Acquire) {
                return;
            }
            self.help();
        }
    }
}

/// A fixed set of `n - 1` worker threads plus the calling thread, running
/// index-parallel jobs.
///
/// One job runs at a time. A [`SpinPool::run`] that finds the pool busy, from
/// another thread or from inside one of its own tasks, runs its tasks inline
/// on the calling thread, so nesting and concurrent callers cannot deadlock.
pub struct SpinPool {
    shared: Arc<Shared>,
    busy: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for SpinPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SpinPool({} threads)", self.threads())
    }
}

impl SpinPool {
    /// Builds a pool of `n` threads, the caller included, so `n - 1` are
    /// spawned. The spin budget is read from [`TRACT_SPIN_POOL_SPIN_US`].
    pub fn new(n: usize, name: &str) -> std::io::Result<SpinPool> {
        let shared = Arc::new(Shared {
            epoch: AtomicUsize::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            active: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            park: Mutex::new(()),
            wake: Condvar::new(),
            shutdown: AtomicBool::new(false),
            spin: Duration::from_micros(TRACT_SPIN_POOL_SPIN_US.get() as u64),
        });
        let mut pool = SpinPool { shared, busy: Mutex::new(()), workers: vec![] };
        for i in 1..n.max(1) {
            let shared = pool.shared.clone();
            let handle = std::thread::Builder::new()
                .name(format!("{name}-{i}"))
                .spawn(move || shared.worker())?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }

    /// Threads that run a job, the caller included.
    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Calls `task(i)` once for every `i` in `0..n_tasks`, spread over the
    /// pool and the calling thread, and returns once all calls have returned.
    /// A panic in any task is resumed on the caller after the others finish.
    pub fn run(&self, n_tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        let job =
            Job { task, n_tasks, next: AtomicUsize::new(0), panicked: AtomicBool::new(false) };
        let guard = match self.busy.try_lock() {
            Ok(guard) if n_tasks > 1 && !self.workers.is_empty() => guard,
            _ => {
                job.run_tasks();
                return Self::resume(&job);
            }
        };
        let shared = &*self.shared;
        shared.job.store((&job as *const Job).cast_mut().cast(), SeqCst);
        shared.epoch.fetch_add(1, SeqCst);
        if shared.sleepers.load(SeqCst) > 0 {
            drop(shared.park.lock().unwrap());
            shared.wake.notify_all();
        }
        job.run_tasks();
        shared.job.store(std::ptr::null_mut(), SeqCst);
        while shared.active.load(SeqCst) != 0 {
            std::hint::spin_loop();
        }
        drop(guard);
        Self::resume(&job)
    }

    fn resume(job: &Job) {
        if job.panicked.load(Relaxed) {
            panic!("a SpinPool task panicked");
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Release);
        self.shared.epoch.fetch_add(1, SeqCst);
        drop(self.shared.park.lock().unwrap());
        self.shared.wake.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    #[test]
    fn every_task_runs_once() {
        let pool = SpinPool::new(4, "test").unwrap();
        for n in [0, 1, 2, 3, 7, 64, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, &|i| {
                hits[i].fetch_add(1, Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1), "n={n}");
        }
    }

    #[test]
    fn workers_join_after_parking() {
        let scope = tract_data::knobs::KnobScope::new([("TRACT_SPIN_POOL_SPIN_US", "0")]).unwrap();
        let pool = scope.enter(|| SpinPool::new(3, "test")).unwrap();
        for _ in 0..200 {
            let sum = AtomicUsize::new(0);
            pool.run(16, &|i| {
                sum.fetch_add(i, Relaxed);
            });
            assert_eq!(sum.load(Relaxed), 120);
            std::thread::sleep(Duration::from_micros(50));
        }
    }

    #[test]
    fn nested_and_concurrent_runs_complete() {
        let pool = Arc::new(SpinPool::new(4, "test").unwrap());
        let total = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    for _ in 0..50 {
                        pool.run(8, &|_| {
                            pool.run(4, &|_| {
                                total.fetch_add(1, Relaxed);
                            })
                        });
                    }
                });
            }
        });
        assert_eq!(total.load(Relaxed), 3 * 50 * 8 * 4);
    }

    #[test]
    fn panic_reaches_caller() {
        let pool = SpinPool::new(4, "test").unwrap();
        let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
            pool.run(16, &|i| assert_ne!(i, 11));
        }));
        assert!(r.is_err());
        let count = AtomicUsize::new(0);
        pool.run(16, &|_| {
            count.fetch_add(1, Relaxed);
        });
        assert_eq!(count.load(Relaxed), 16);
    }
}
