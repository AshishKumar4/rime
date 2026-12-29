use std::sync::{Barrier, Condvar, Mutex};
use std::thread;

use super::*;
use crate::exchange::Peers;

#[derive(Default)]
struct Bootstrap(Mutex<HashMap<String, Vec<u8>>>, Condvar);

impl Store for Bootstrap {
    fn put(&self, key: &str, value: &[u8]) -> Result<(), Error> {
        self.0.lock().unwrap().insert(key.to_owned(), value.to_vec());
        self.1.notify_all();
        Ok(())
    }

    fn get(&self, key: &str) -> Result<Vec<u8>, Error> {
        let known = self.1.wait_while(self.0.lock().unwrap(), |keys| !keys.contains_key(key)).unwrap();
        Ok(known[key].clone())
    }
}

#[test]
fn distributed_owners_match_turns_and_release_failed_ranks() {
    let teams = {
        let store = Bootstrap::default();
        thread::scope(|scope| {
            let connect = &store;
            let workers = [0, 1, 2].map(|process| scope.spawn(move || {
                let mut target = Target {
                    devices: vec![0],
                    memory: Some((process as u64 + 1) * 1024),
                    device_memory: [(0i64, (process as u64 + 1) * 1024)].into_iter().collect(),
                    ..Target::default()
                };
                let nodes = Processes { process, count: 3, partition: None };
                let cluster = Cluster::connect(&mut target, nodes, connect).unwrap();
                assert_eq!(target.memory, Some(1024));
                assert_eq!(target.memory_of(0), Some(1024));
                assert_eq!(target.memory_of(1), Some(2048));
                assert_eq!(target.memory_of(2), Some(3072));
                // Only process 1's local device attains the [1, 2] subset minimum (2048);
                // process 2 has 3072 locally so it must not blame its own ordinal 0.
                let want_ord = if process == 1 { 0 } else { -1 };
                assert_eq!(target.memory_for(&[1, 2]), (Some(2048), want_ord));
                let team = Team::new(&[1, 0], &target.topology, Some(&cluster), "program").unwrap();
                (team, cluster)
            }));
            workers.map(|worker| worker.join().unwrap())
        })
    };
    let [(zero, root), (one, peer), outside] = teams;
    let (left, lost) = std::sync::mpsc::channel();
    let _outstanding = root.link.watch(vec![2], move || left.send(()).unwrap());
    drop(outside);
    // The first process fails a local check before rank admission. The
    // second must not consume a contribution from a later execution.
    drop(zero.begin(7));
    assert!(one.begin(7).admit(false).is_err());
    let gate = Barrier::new(2);
    let run = |team: &Team| {
        let rank = team.ranks()[0];
        assert!(team.begin(10 + rank as i32).admit(false).is_err());
        let mut call = team.begin(12);
        let idle = if rank == 0 { vec![1, 3] } else { vec![3, 2] };
        assert_eq!(call.instance(&idle).unwrap(), 3);
        let transfers = call.transfers(team).unwrap();
        gate.wait();
        if rank == 0 { transfers.fail(); } else { assert!(transfers.ready(0, &[0, 1], 1).is_err()); }
        drop(transfers);
        let result = team.run(team.begin(20), vec![rank], |peer, id| {
            let all = peer.gather(&[1, 0], vec![id as u8])?;
            Ok(all.iter().map(|bytes| bytes[0]).collect::<Vec<_>>())
        }).unwrap();
        assert_eq!(result, [vec![1, 0]]);
        // Both components can be ready at once. Their enqueue order
        // must agree across processes, regardless of worker wake order.
        let order = Mutex::new(Vec::new());
        let turns = [team.begin(21), team.begin(22)];
        thread::scope(|scope| {
            for (id, mut turn) in turns.into_iter().enumerate() {
                let order = &order;
                scope.spawn(move || {
                    let _permit = turn.admit(true).unwrap();
                    order.lock().unwrap().push(id);
                });
            }
        });
        order.into_inner().unwrap()
    };
    thread::scope(|scope| {
        let first = scope.spawn(|| run(&zero));
        let second = run(&one);
        assert_eq!(first.join().unwrap(), second);
    });
    // A graceful peer departure did not poison earlier completions.
    // A first terminal task report does stop a still-live subscription.
    assert!(lost.try_recv().is_err());
    root.update(2, None);
    lost.recv().unwrap();
    // Re-announcing a live process keeps its clique. A new incarnation
    // of that process cannot satisfy the previous clique's waits.
    let (send, stopped) = std::sync::mpsc::channel();
    let _subscription = zero.on_loss(move || send.send(()).unwrap()).unwrap();
    root.update(1, Some(5));
    root.update(1, Some(5));
    assert!(stopped.try_recv().is_err());
    root.update(1, Some(6));
    stopped.recv().unwrap();
    drop(peer);
}
