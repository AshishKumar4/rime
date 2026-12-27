//! Concurrent compiler requests for the same work share one result.

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

type Entry<V, E> = Arc<OnceLock<Result<V, E>>>;

/// Completed kernels or audits scoped to the compiler that owns them.
/// The table lock covers only lookup and publication. In particular an
/// expensive audit never blocks compilation of a different kernel.
pub struct Cache<K, V, E> {
    entries: Mutex<HashMap<K, Entry<V, E>>>,
}

impl<K, V, E> Default for Cache<K, V, E> {
    fn default() -> Self {
        Self { entries: Mutex::new(HashMap::new()) }
    }
}

impl<K, V, E> Cache<K, V, E> {
    fn entries(&self) -> MutexGuard<'_, HashMap<K, Entry<V, E>>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<K, V, E> fmt::Debug for Cache<K, V, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cache").field("entries", &self.entries().len()).finish()
    }
}

impl<K: Eq + Hash + Clone, V: Clone, E: Clone> Cache<K, V, E> {
    /// Share an in-progress computation, retaining only successes.
    /// Concurrent callers see the same failure, even if a new request
    /// has since started another computation for that key.
    pub fn get_or_build(&self, key: K, build: impl FnOnce() -> Result<V, E>) -> Result<V, E> {
        let entry = {
            let mut entries = self.entries();
            entries.get(&key).cloned().unwrap_or_else(|| {
                let entry = Arc::new(OnceLock::new());
                entries.insert(key.clone(), Arc::clone(&entry));
                entry
            })
        };
        let result = entry.get_or_init(build);
        if result.is_err() {
            let mut entries = self.entries();
            if entries.get(&key).is_some_and(|current| Arc::ptr_eq(current, &entry)) {
                entries.remove(&key);
            }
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
        let entry = {
            let mut entries = self.entries();
            entries.get(&key).cloned().unwrap_or_else(|| {
                let entry = Arc::new(OnceLock::new());
                entries.insert(key.clone(), Arc::clone(&entry));
                entry
            })
        };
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
        {
            let mut entries = self.entries();
            if entries
                .get(&key)
                .is_some_and(|current| Arc::ptr_eq(current, &entry))
            {
                entries.remove(&key);
            }
        }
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
}
