//! Ultra-low-latency persistent thread pool with hybrid atomic-spin + futex/condvar parking.
//! Uses per-worker monotonic wake counters (`worker_gen[w]`) so ONLY the workers participating in
//! a job are woken and EVERY woken worker is strictly joined before `parallel_for` returns
//! (100% ABA-free and data-race-free even when `active_workers` varies from 2 to 16 every stage!).

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

const MAX_POOL_WORKERS: usize = 64;

#[repr(align(64))]
struct CachePadded<T>(T);

struct Shared {
    // Read-mostly job descriptor (separate 64-byte cache line from `remaining`!)
    job_desc: CachePadded<JobDesc>,
    // Hot atomic completion counter on its own 64-byte cache line -> ZERO false sharing across 16 cores!
    remaining: CachePadded<AtomicUsize>,
    // Per-worker generation counters: ONLY woken workers (1..active_workers) are incremented,
    // and EVERY incremented worker is guaranteed to decrement `remaining` before `parallel_for` returns!
    worker_gen: [CachePadded<AtomicUsize>; MAX_POOL_WORKERS],
    // Parking state on its own 64-byte cache line
    park_state: CachePadded<ParkState>,
    num_threads: usize,
}

struct JobDesc {
    job_fn: AtomicPtr<()>,
    job_vtable: AtomicPtr<()>,
    total_chunks: AtomicUsize,
    active_workers: AtomicUsize,
    shutdown: AtomicBool,
}

struct ParkState {
    parked: AtomicUsize,
    sleep_lock: Mutex<()>,
    wake_cv: Condvar,
}

unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct FastPool {
    shared: Arc<Shared>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl FastPool {
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.clamp(1, MAX_POOL_WORKERS);
        let shared = Arc::new(Shared {
            job_desc: CachePadded(JobDesc {
                job_fn: AtomicPtr::new(std::ptr::null_mut()),
                job_vtable: AtomicPtr::new(std::ptr::null_mut()),
                total_chunks: AtomicUsize::new(0),
                active_workers: AtomicUsize::new(1),
                shutdown: AtomicBool::new(false),
            }),
            remaining: CachePadded(AtomicUsize::new(0)),
            worker_gen: std::array::from_fn(|_| CachePadded(AtomicUsize::new(0))),
            park_state: CachePadded(ParkState {
                parked: AtomicUsize::new(0),
                sleep_lock: Mutex::new(()),
                wake_cv: Condvar::new(),
            }),
            num_threads,
        });

        let mut handles = Vec::with_capacity(num_threads.saturating_sub(1));
        for worker_id in 1..num_threads {
            let s = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("ht-worker-{}", worker_id))
                .spawn(move || worker_loop(worker_id, s))
                .expect("failed to spawn worker thread");
            handles.push(h);
        }

        Self { shared, handles }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.shared.num_threads
    }

    /// Runs `f(chunk_index, total_chunks)` across up to `num_threads` threads in parallel.
    pub fn parallel_for<F>(&self, total_chunks: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total_chunks == 0 {
            return;
        }
        if total_chunks == 1 || self.shared.num_threads <= 1 {
            for i in 0..total_chunks {
                f(i, total_chunks);
            }
            return;
        }

        let active_workers = total_chunks.min(self.shared.num_threads);
        let bg_workers = active_workers - 1;

        let f_ref: &(dyn Fn(usize, usize) + Sync) = &f;
        let (data_ptr, vtable_ptr): (*mut (), *mut ()) = unsafe { std::mem::transmute(f_ref) };

        let jd = &self.shared.job_desc.0;
        jd.job_fn.store(data_ptr, Ordering::Relaxed);
        jd.job_vtable.store(vtable_ptr, Ordering::Relaxed);
        jd.total_chunks.store(total_chunks, Ordering::Relaxed);
        jd.active_workers.store(active_workers, Ordering::Relaxed);
        self.shared.remaining.0.store(bg_workers, Ordering::Release);

        // Publish per-worker wake counters ONLY for `1..active_workers` with SeqCst ordering
        // so unused workers never wake and NEVER race with subsequent jobs!
        for w in 1..active_workers {
            self.shared.worker_gen[w].0.fetch_add(1, Ordering::SeqCst);
        }
        // Zero-syscall fast path when workers are hot-spinning; lost-wakeup-free when parked!
        if self.shared.park_state.0.parked.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.park_state.0.sleep_lock.lock().unwrap();
            self.shared.park_state.0.wake_cv.notify_all();
        }

        // Calling thread executes its own share immediately (zero wait!)
        let mut idx = 0;
        while idx < total_chunks {
            f(idx, total_chunks);
            idx += active_workers;
        }

        // Wait for ALL `bg_workers` woken above to finish (strictly joined before returning!)
        let mut spins = 0u32;
        while self.shared.remaining.0.load(Ordering::Acquire) > 0 {
            if spins < 2048 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
                spins = 0;
            }
        }
    }
}

fn worker_loop(worker_id: usize, shared: Arc<Shared>) {
    let jd = &shared.job_desc.0;
    let ps = &shared.park_state.0;
    let my_gen = &shared.worker_gen[worker_id].0;
    let mut seen_gen = 0usize;
    loop {
        let mut spins = 0u32;
        let mut cur_gen = my_gen.load(Ordering::Acquire);
        while cur_gen == seen_gen && !jd.shutdown.load(Ordering::Acquire) {
            if spins < 12000 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let mut guard = ps.sleep_lock.lock().unwrap();
                ps.parked.fetch_add(1, Ordering::SeqCst);
                while my_gen.load(Ordering::SeqCst) == seen_gen
                    && !jd.shutdown.load(Ordering::Acquire)
                {
                    guard = ps.wake_cv.wait(guard).unwrap();
                }
                ps.parked.fetch_sub(1, Ordering::SeqCst);
                drop(guard);
                spins = 0;
            }
            cur_gen = my_gen.load(Ordering::Acquire);
        }

        if jd.shutdown.load(Ordering::Acquire) {
            return;
        }
        // Exactly one job was dispatched to this worker (`cur_gen == seen_gen + 1`)!
        seen_gen = cur_gen;

        let active = jd.active_workers.load(Ordering::Acquire);
        let total = jd.total_chunks.load(Ordering::Acquire);
        let data_ptr = jd.job_fn.load(Ordering::Acquire);
        let vtable_ptr = jd.job_vtable.load(Ordering::Acquire);
        let f: &(dyn Fn(usize, usize) + Sync) =
            unsafe { std::mem::transmute((data_ptr, vtable_ptr)) };

        let mut idx = worker_id;
        while idx < total {
            f(idx, total);
            idx += active;
        }
        shared.remaining.0.fetch_sub(1, Ordering::Release);
    }
}

impl Drop for FastPool {
    fn drop(&mut self) {
        self.shared.job_desc.0.shutdown.store(true, Ordering::Release);
        {
            let _g = self.shared.park_state.0.sleep_lock.lock().unwrap();
            self.shared.park_state.0.wake_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pool_varying_active_workers_exact_once_barrier() {
        let pool = FastPool::new(16);
        let counts: Vec<AtomicUsize> = (0..16).map(|_| AtomicUsize::new(0)).collect();
        let pattern = [16usize, 8, 16, 4, 16, 8, 2, 16, 3, 12, 8, 16];
        for iter in 0..4000 {
            let n = pattern[iter % pattern.len()];
            for c in &counts[..n] {
                c.store(0, Ordering::Relaxed);
            }
            pool.parallel_for(n, |i, _| {
                counts[i].fetch_add(1, Ordering::Relaxed);
            });
            for i in 0..n {
                assert_eq!(
                    counts[i].load(Ordering::Relaxed),
                    1,
                    "chunk {} executed wrong count at iter {} (n={})",
                    i,
                    iter,
                    n
                );
            }
        }
    }
}
