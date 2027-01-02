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

#[test]
fn distributed_sharded_bounded_dynamic_input_runs_across_hosts() {
    use crate::client::Client;
    use crate::host::Host;
    use crate::number::Element;
    use crate::program::{Shape, Space};

    let mlir = r#""builtin.module"() ({
      "sdy.mesh"() <{mesh = #sdy.mesh<["x"=2]>, sym_name = "mesh"}> : () -> ()
      "func.func"() <{
        arg_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}],
        function_type = (tensor<?xf32, #stablehlo.bounds<8>>) -> (tensor<f32>, tensor<i32>),
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<8>>):
        %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
        %sum = "stablehlo.reduce"(%x, %z) <{dimensions = array<i64: 0>}> ({
        ^add(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<f32>) -> tensor<f32>
        %sz = "stablehlo.get_dimension_size"(%x) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
        "func.return"(%sum, %sz) : (tensor<f32>, tensor<i32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;

    let store = Bootstrap::default();
    let f32_bytes = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let results = thread::scope(|scope| {
        let store_ref = &store;
        let workers = [0i32, 1i32].map(|process| {
            scope.spawn(move || {
                let client = Client::join(Box::new(Host::new(1)), process, 2, None, store_ref)
                    .expect("connect distributed Host client");
                // CompileOptionsProto with ExecutableBuildOptions.num_partitions = 2 (build field 5).
                let build_opts = [0x28u8, 2];
                let compile_opts = [0x1au8, build_opts.len() as u8, build_opts[0], build_opts[1]];
                let exec = client
                    .compile(mlir.as_bytes(), &compile_opts)
                    .expect("compile sharded bounded-dynamic");
                let local_dev = exec.local_devices()[0];
                // Global actual = 6 across 2 hosts (shard bound = 4 per host):
                // host 0 has 4 active elements [1, 2, 3, 4], host 1 has 2 active [5, 6] + poison [999, 999].
                let (actual, vals) = if process == 0 {
                    (4u64, [1.0f32, 2.0, 3.0, 4.0])
                } else {
                    (2u64, [5.0f32, 6.0, 999.0, 999.0])
                };
                let arg = client
                    .buffer_with_dynamic_dims(
                        local_dev,
                        Space::Device,
                        Shape { element: Element::F32, dims: vec![4] },
                        vec![actual],
                        vec![0],
                        &f32_bytes(&vals),
                    )
                    .expect("create sharded dyn buffer");
                let (outs, ev) = exec.execute(&[&arg], &[], &[]).expect("execute distributed").pop().unwrap();
                ev.wait().expect("wait distributed");
                let mut sum_raw = [0u8; 4];
                let mut sz_raw = [0u8; 4];
                outs[0].read(0, &mut sum_raw).unwrap();
                outs[1].read(0, &mut sz_raw).unwrap();
                (f32::from_le_bytes(sum_raw), i32::from_le_bytes(sz_raw))
            })
        });
        workers.map(|w| w.join().unwrap())
    });
    // Exact global sum 1+2+3+4+5+6 = 21.0 (excluding 999.0 poison on host 1) and global size = 6 on BOTH hosts!
    assert_eq!(results[0], (21.0, 6));
    assert_eq!(results[1], (21.0, 6));

    // 2. Replicated bounded-dynamic program with ZERO collectives across 2 hosts: team must still
    //    join for entry dynamic-extent exchange so non-empty inputs succeed and disagreements fail.
    let mlir_nocol = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?xf32, #stablehlo.bounds<8>>) -> (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>),
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<8>>):
        %y = "stablehlo.negate"(%x) : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<?xf32, #stablehlo.bounds<8>>
        %sz = "stablehlo.get_dimension_size"(%x) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
        "func.return"(%y, %sz) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let store_nocol = Bootstrap::default();
    let nocol_res = thread::scope(|scope| {
        let store_ref = &store_nocol;
        let workers = [0i32, 1i32].map(|process| {
            scope.spawn(move || {
                let client = Client::join(Box::new(Host::new(1)), process, 2, None, store_ref).unwrap();
                let build_opts = [0x28u8, 2];
                let compile_opts = [0x1au8, build_opts.len() as u8, build_opts[0], build_opts[1]];
                let exec = client.compile(mlir_nocol.as_bytes(), &compile_opts).unwrap();
                let local_dev = exec.local_devices()[0];
                let arg = client
                    .buffer_with_dynamic_dims(
                        local_dev,
                        Space::Device,
                        Shape { element: Element::F32, dims: vec![8] },
                        vec![3],
                        vec![0],
                        &f32_bytes(&[1.0, 2.0, 3.0, 99.0, 99.0, 99.0, 99.0, 99.0]),
                    )
                    .unwrap();
                let (outs, ev) = exec.execute(&[&arg], &[], &[]).unwrap().pop().unwrap();
                ev.wait().unwrap();
                let mut y_raw = [0u8; 32];
                let mut sz_raw = [0u8; 4];
                outs[0].read(0, &mut y_raw).unwrap();
                outs[1].read(0, &mut sz_raw).unwrap();
                let y3: Vec<f32> = y_raw.as_chunks::<4>().0[..3].iter().map(|b| f32::from_le_bytes(*b)).collect();
                (y3, outs[0].unpadded_dims().to_vec(), i32::from_le_bytes(sz_raw))
            })
        });
        workers.map(|w| w.join().unwrap())
    });
    assert_eq!(nocol_res[0], (vec![-1.0, -2.0, -3.0], vec![3], 3));
    assert_eq!(nocol_res[1], (vec![-1.0, -2.0, -3.0], vec![3], 3));

    // 3. 2x2 mesh (`["x"=2, "y"=2]`) sharded only along `"x"` (replicated on `"y"`):
    //    duplicate replicas at each shard position must be compared before summing distinct positions.
    let mlir_2x2 = r#""builtin.module"() ({
      "sdy.mesh"() <{mesh = #sdy.mesh<["x"=2, "y"=2]>, sym_name = "mesh"}> : () -> ()
      "func.func"() <{
        arg_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}],
        function_type = (tensor<?xf32, #stablehlo.bounds<8>>) -> (tensor<f32>, tensor<i32>),
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?xf32, #stablehlo.bounds<8>>):
        %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
        %sum = "stablehlo.reduce"(%x, %z) <{dimensions = array<i64: 0>}> ({
        ^add(%a: tensor<f32>, %b: tensor<f32>):
          %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%s) : (tensor<f32>) -> ()
        }) : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<f32>) -> tensor<f32>
        %sz = "stablehlo.get_dimension_size"(%x) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
        "func.return"(%sum, %sz) : (tensor<f32>, tensor<i32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let store_2x2 = Bootstrap::default();
    let res_2x2 = thread::scope(|scope| {
        let store_ref = &store_2x2;
        let workers = [0i32, 1i32].map(|process| {
            scope.spawn(move || {
                // 2 hosts × 2 devices each = 4 ranks: process 0 owns x=0 (y=0,1), process 1 owns x=1 (y=0,1).
                let client = Client::join(Box::new(Host::new(2)), process, 2, None, store_ref).unwrap();
                let build_opts = [0x28u8, 4];
                let compile_opts = [0x1au8, build_opts.len() as u8, build_opts[0], build_opts[1]];
                let exec = client.compile(mlir_2x2.as_bytes(), &compile_opts).unwrap();
                let devs = exec.local_devices();
                let (actual, vals) = if process == 0 {
                    (4u64, [1.0f32, 2.0, 3.0, 4.0])
                } else {
                    (2u64, [5.0f32, 6.0, 999.0, 999.0])
                };
                let b0 = client
                    .buffer_with_dynamic_dims(
                        devs[0],
                        Space::Device,
                        Shape { element: Element::F32, dims: vec![4] },
                        vec![actual],
                        vec![0],
                        &f32_bytes(&vals),
                    )
                    .unwrap();
                let b1 = client
                    .buffer_with_dynamic_dims(
                        devs[1],
                        Space::Device,
                        Shape { element: Element::F32, dims: vec![4] },
                        vec![actual],
                        vec![0],
                        &f32_bytes(&vals),
                    )
                    .unwrap();
                let runs = exec.execute(&[&b0, &b1], &[], &[]).unwrap();
                let mut out_vals = Vec::new();
                for (outs, ev) in runs {
                    ev.wait().unwrap();
                    let mut sum_raw = [0u8; 4];
                    let mut sz_raw = [0u8; 4];
                    outs[0].read(0, &mut sum_raw).unwrap();
                    outs[1].read(0, &mut sz_raw).unwrap();
                    out_vals.push((f32::from_le_bytes(sum_raw), i32::from_le_bytes(sz_raw)));
                }
                // Disagreeing replica extents on y=0 vs y=1 for the same x shard position must fail.
                let bad_b1 = client
                    .buffer_with_dynamic_dims(
                        devs[1],
                        Space::Device,
                        Shape { element: Element::F32, dims: vec![4] },
                        vec![actual.saturating_sub(1)],
                        vec![0],
                        &f32_bytes(&vals),
                    )
                    .unwrap();
                let bad_err = exec.execute(&[&b0, &bad_b1], &[], &[]).err().map(|e| e.code);
                (out_vals, bad_err)
            })
        });
        workers.map(|w| w.join().unwrap())
    });
    assert_eq!(res_2x2[0].0, vec![(21.0, 6), (21.0, 6)]);
    assert_eq!(res_2x2[1].0, vec![(21.0, 6), (21.0, 6)]);
    assert_eq!(res_2x2[0].1, Some(crate::Code::Invalid));
    assert_eq!(res_2x2[1].1, Some(crate::Code::Invalid));
}
