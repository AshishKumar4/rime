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
}
