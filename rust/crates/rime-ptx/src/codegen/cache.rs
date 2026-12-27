//! Concurrent compiler requests for the same work share one result.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

type Entry<V, E> = Arc<OnceLock<Result<V, E>>>;

struct Table<K, V, E> {
    entries: HashMap<K, Entry<V, E>>,
    order: VecDeque<K>,
    max_entries: Option<usize>,
}

/// Completed kernels or audits scoped to the compiler that owns them.
/// The table lock covers only lookup and publication. In particular an
/// expensive audit never blocks compilation of a different kernel.
pub struct Cache<K, V, E> {
    table: Mutex<Table<K, V, E>>,
}

impl<K, V, E> Default for Cache<K, V, E> {
    fn default() -> Self {
        Self::new(None)
    }
}

impl<K, V, E> Cache<K, V, E> {
    fn new(max_entries: Option<usize>) -> Self {
        Self {
            table: Mutex::new(Table {
                entries: HashMap::new(),
                order: VecDeque::new(),
                max_entries,
            }),
        }
    }

    /// Creates a cache bounded to at most `max_entries` retained keys (FIFO eviction).
    pub fn with_capacity(max_entries: usize) -> Self {
        Self::new(Some(max_entries.max(1)))
    }

    fn table(&self) -> MutexGuard<'_, Table<K, V, E>> {
        self.table.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<K, V, E> fmt::Debug for Cache<K, V, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let t = self.table();
        f.debug_struct("Cache")
            .field("entries", &t.entries.len())
            .field("max_entries", &t.max_entries)
            .finish()
    }
}

impl<K: Eq + Hash + Clone, V, E> Cache<K, V, E> {
    fn get_or_insert(&self, key: &K) -> Entry<V, E> {
        let mut table = self.table();
        if let Some(entry) = table.entries.get(key) {
            return Arc::clone(entry);
        }
        if let Some(cap) = table.max_entries {
            while table.entries.len() >= cap {
                let Some(oldest) = table.order.pop_front() else {
                    break;
                };
                table.entries.remove(&oldest);
            }
            table.order.push_back(key.clone());
        }
        let entry = Arc::new(OnceLock::new());
        table.entries.insert(key.clone(), Arc::clone(&entry));
        entry
    }

    fn remove_if_same(&self, key: &K, entry: &Entry<V, E>) {
        let mut table = self.table();
        if table.entries.get(key).is_some_and(|current| Arc::ptr_eq(current, entry)) {
            table.entries.remove(key);
            if let Some(pos) = table.order.iter().position(|k| k == key) {
                table.order.remove(pos);
            }
        }
    }
}

impl<K: Eq + Hash + Clone, V: Clone, E: Clone> Cache<K, V, E> {
    /// Share an in-progress computation, retaining only successes.
    /// Concurrent callers see the same failure, even if a new request
    /// has since started another computation for that key.
    pub fn get_or_build(&self, key: K, build: impl FnOnce() -> Result<V, E>) -> Result<V, E> {
        let entry = self.get_or_insert(&key);
        let result = entry.get_or_init(build);
        if result.is_err() {
            self.remove_if_same(&key, &entry);
        }
        result.clone()
    }
}

impl<K: Eq + Hash + Clone, V: Clone> Cache<K, V, ()> {
    /// Share an in-progress computation whose error type is not `Clone`, retaining only successes.
    /// The caller that ran a failing `build` receives its exact owned error; any concurrent waiter
    /// that observed the failed slot re-runs `build` to produce its own error without caching it.
    pub fn get_or_try_build<E>(
        &self,
        key: K,
        mut build: impl FnMut() -> Result<V, E>,
    ) -> Result<V, E> {
        let entry = self.get_or_insert(&key);
        let mut my_err: Option<E> = None;
        let result = entry.get_or_init(|| match build() {
            Ok(v) => Ok(v),
            Err(e) => {
                my_err = Some(e);
                Err(())
            }
        });
        if let Ok(v) = result {
            return Ok(v.clone());
        }
        self.remove_if_same(&key, &entry);
        match my_err {
            Some(e) => Err(e),
            None => build(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::thread;

    #[test]
    fn independent_builds_overlap_and_identical_requests_share_their_artifact() {
        let cache = Cache::default();
        assert_eq!(cache.get_or_build(0, || Err("failed")), Err("failed"));
        let start = Barrier::new(8);
        let owners = Barrier::new(2);
        thread::scope(|scope| {
            let jobs: Vec<_> = (0..8).map(|id| {
                let (cache, start, owners) = (&cache, &start, &owners);
                scope.spawn(move || {
                    start.wait();
                    cache.get_or_build(id % 2, || {
                        owners.wait();
                        Ok(Arc::new(id))
                    }).unwrap()
                })
            }).collect();
            let results: Vec<_> = jobs.into_iter().map(|job| job.join().unwrap()).collect();
            for (id, artifact) in results.iter().enumerate() {
                assert_eq!(**artifact % 2, id % 2);
                assert!(Arc::ptr_eq(artifact, &results[id % 2]));
            }
        });
    }

    #[test]
    fn get_or_try_build_shares_success_and_does_not_cache_non_clone_errors() {
        struct NonCloneErr(&'static str);
        let cache: Cache<u32, Arc<u32>, ()> = Cache::default();
        let err = cache
            .get_or_try_build(1, || Err(NonCloneErr("transient")))
            .err()
            .expect("first call fails");
        assert_eq!(err.0, "transient");
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let a = cache
            .get_or_try_build(1, || -> Result<Arc<u32>, NonCloneErr> {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(Arc::new(42))
            })
            .ok()
            .expect("second call succeeds");
        let b = cache
            .get_or_try_build(1, || -> Result<Arc<u32>, NonCloneErr> {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(Arc::new(99))
            })
            .ok()
            .expect("third call hits cache");
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn with_capacity_bounds_retained_entries_by_fifo_eviction() {
        let cache: Cache<u32, u32, ()> = Cache::with_capacity(2);
        let mut builds = 0u32;
        for k in [1, 2, 3] {
            let v = cache.get_or_try_build(k, || -> Result<u32, ()> {
                builds += 1;
                Ok(k * 10)
            }).unwrap();
            assert_eq!(v, k * 10);
        }
        assert_eq!(cache.table().entries.len(), 2);
        // Key 2 and 3 remain cached; key 1 was evicted and rebuilds.
        assert_eq!(cache.get_or_try_build(2, || -> Result<u32, ()> { builds += 1; Ok(0) }).unwrap(), 20);
        assert_eq!(builds, 3);
        assert_eq!(cache.get_or_try_build(1, || -> Result<u32, ()> { builds += 1; Ok(11) }).unwrap(), 11);
        assert_eq!(builds, 4);
    }
}
