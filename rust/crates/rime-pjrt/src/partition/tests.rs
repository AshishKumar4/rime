//! Programs compute the same however they are split.

use std::collections::BTreeSet;

use super::{Speeds, partition};
use crate::ahead::exposed;
use crate::Error;
use crate::compile::{Action, Compiled, Step, Target, Until, compile, finish, least};
use crate::exchange::{Exchange, Kind};
use crate::fuse::tests::{B200, Held, Maker, run};
use crate::number::{Element, Number};
use crate::options::{Options, Which};
use crate::program::{
    Along, Binary, Compare, Composite, Dot, Function, Gather, Literal, Node, Op, Param, Program, Scatter, Setting, Shape, Space, Unary, Value,
};
use crate::sharding::{Axis, Dim, Grid, Sharding, Split};

/// The axes of eight devices, two by two by two, as other meshes have them too: one of the first two together, and one of
/// all.
const AXES: [&[Axis]; 8] = [
    &[Axis { stride: 4, size: 2 }],
    &[Axis { stride: 2, size: 2 }],
    &[Axis { stride: 1, size: 2 }],
    &[Axis { stride: 2, size: 4 }],
    &[Axis { stride: 1, size: 8 }],
    &[Axis { stride: 1, size: 2 }, Axis { stride: 2, size: 4 }],
    &[Axis { stride: 4, size: 2 }, Axis { stride: 2, size: 2 }],
    &[Axis { stride: 1, size: 2 }, Axis { stride: 4, size: 2 }],
];

/// The devices in an order of their own.
const ORDER: [u32; 8] = [3, 1, 2, 0, 7, 4, 5, 6];

fn over(dims: Vec<Dim>) -> Sharding {
    Sharding { devices: ORDER.to_vec(), dims, ..Sharding::default() }
}

/// The devices of [`ORDER`] in the order of a mesh whose last axis is that one's first.
fn turned() -> Vec<u32> {
    (0..8).map(|number| ORDER[number >> 1 | (number & 1) << 2]).collect()
}

/// Some way to split a tensor of the extents `dims`, all of whose parts are of one size if it is to be `even`.
fn some_sharding(maker: &mut Maker, dims: &[u64], even: bool) -> Sharding {
    let mut free: Vec<Axis> = Vec::new();
    let mut found = Vec::new();
    for size in dims {
        let axes = maker.random.one(&AXES);
        let count: u64 = axes.iter().map(|axis| axis.size).product();
        let meets = axes.iter().any(|axis| {
            free.iter().any(|used| axis.stride < used.stride * used.size && used.stride < axis.stride * axis.size)
        });
        let fits = !meets && (size.is_multiple_of(count) || !even) && maker.random.below(3) > 0;
        let axes = if fits { axes.to_vec() } else { Vec::new() };
        free.extend(&axes);
        found.push(Dim { axes, open: maker.random.below(3) == 0, priority: 0 });
    }
    let devices = if maker.random.below(3) == 0 { turned() } else { ORDER.to_vec() };
    Sharding { devices, ..over(found) }
}

/// `program` for one device, which has all of every tensor.
fn alone(program: &Program) -> Program {
    let mut program = program.clone();
    program.partitions = 1;
    for function in &mut program.functions {
        function.params.iter_mut().for_each(|param| param.sharding = None);
        function.results.iter_mut().for_each(|sharding| *sharding = None);
    }
    for node in program.bodies.iter_mut().flat_map(|body| &mut body.nodes) {
        if matches!(node.op, Op::Constrain(_)) {
            node.op = Op::Same;
        }
    }
    program
}

/// The part of `bytes`, a tensor of the extents `dims`, that `device` has.
fn part(bytes: &[u8], shape: &Shape, split: Option<&Split>, device: usize) -> Vec<u8> {
    let Some(split) = split else {
        return bytes.to_vec();
    };
    let size = shape.element.bytes();
    let mut found = Vec::new();
    for (nth, element) in bytes.chunks_exact(size).enumerate() {
        let mut left = nth as u64;
        let mut own = true;
        for (dim, extent) in shape.dims.iter().enumerate().rev() {
            let part = extent / split.counts[dim];
            own &= left % extent / part == split.places[device][dim];
            left /= extent;
        }
        if own {
            found.extend(element);
        }
    }
    found
}

/// Checks that as many devices as `options` say compute what one does of `program`, by its definition and as compiled for a device, which is
/// returned.
fn check(program: &Program, options: &Options, maker: &mut Maker, name: &str) -> Compiled {
    // The way that takes the least memory, or the first.
    let by: Compiler = if maker.random.below(2) == 0 { least } else { compile };
    check_by(program, options, maker, name, (|_| None, by))
}

type Compiler = fn(Program, &Options, &Target) -> Result<Compiled, Error>;

/// [`check`] where a device has as many bytes of memory as `memory` says, if it says so, and `by` compiles.
fn check_by(
    program: &Program,
    options: &Options,
    maker: &mut Maker,
    name: &str,
    (memory, by): (fn(&mut Maker) -> Option<u64>, Compiler),
) -> Compiled {
    let whole = alone(program);
    let one = compile(whole.clone(), &Options::default(), &Target::default()).expect("a program for one device");
    let shape = |value: &Value| whole.values[*value].clone();
    let body = whole.body_of(whole.main);
    let inputs: Vec<Vec<u8>> = body.args.iter().map(|arg| maker.random.tensor(&shape(arg))).collect();
    let want = run(&one, &vec![inputs.clone()]).remove(0);
    let count = options.partitions as usize;
    let memory = memory(maker);
    let mut on = Target { device: Some(B200), devices: (0..i64::from(options.partitions)).collect(), memory, ..Target::default() };
    // Pairs within each four-device island can issue peer stores.
    for &a in &on.devices {
        for &b in &on.devices {
            if a != b && a / 4 == b / 4 { on.peers.insert((a, b)); }
        }
    }
    let [defined, compiled] = [&Target::default(), &on].map(|target| {
        by(program.clone(), options, target).unwrap_or_else(|why| panic!("{name}: {why}\n{program:#?}"))
    });
    for compiled in [&defined, &compiled] {
        let own = |device: usize| -> Vec<Vec<u8>> {
            let args = inputs.iter().zip(&body.args).zip(&compiled.splits.0);
            args.map(|((bytes, arg), split)| part(bytes, &shape(arg), split.as_ref(), device)).collect()
        };
        let found: Held = run(compiled, &(0..count).map(own).collect());
        for (device, found) in found.iter().enumerate() {
            let results = want.iter().zip(&body.results).zip(&compiled.splits.1);
            for (nth, ((bytes, result), split)) in results.enumerate() {
                let want = part(bytes, &shape(result), split.as_ref(), device);
                assert!(found[nth] == want, "{name}: result {nth} of device {device}, split {split:?}\n{program:#?}\n{:#?}", compiled.steps);
            }
        }
    }
    compiled
}

fn anywhere() -> Options {
    Options { partitions: 8, inputs: Which(vec![true]), outputs: Which(vec![true]), ..Options::default() }
}

/// The exchanges that a device makes, in loops and out of them.
fn exchanges(steps: &[Step]) -> Vec<Kind> {
    let kinds = |step: &Step| match &step.action {
        Action::Exchange(what, _) | Action::Peer(what, _) => vec![what.kind.clone()],
        Action::Loop { steps, .. } => exchanges(steps),
        _ => Vec::new(),
    };
    steps.iter().flat_map(kinds).collect()
}

#[test]
fn programs_compute_the_same_however_they_are_split() {
    let (mut exchanged, mut kinds) = (0, BTreeSet::new());
    for seed in 1..=1200 {
        let mut maker = Maker::new(seed);
        let mut pool = Vec::new();
        for _ in 0..3 {
            let rank = maker.random.below(4);
            let dims: Vec<u64> = (0..rank).map(|_| [1, 2, 4, 8, 3, 6, 16][maker.random.below(7)]).collect();
            let element = maker.random.one(&[Element::S32, Element::S32, Element::U8, Element::F32]);
            pool.push(maker.param(element, &dims));
        }
        for _ in 0..3 + seed as usize % 14 {
            maker.add(0, &mut pool, 2);
            if maker.random.below(4) == 0 {
                let value = maker.random.one(&pool);
                let Shape { element, dims } = maker.shape(value);
                let sharding = some_sharding(&mut maker, &dims, false);
                pool.push(maker.op(0, Op::Constrain(sharding), &[value], (element, &dims)));
            }
        }
        let mut results: Vec<Value> = (0..2).map(|_| maker.random.one(&pool)).collect();
        results.extend(pool.last());
        let mut program = maker.returns(&results);
        program.partitions = 8;
        for nth in 0..3 {
            let shape = maker.shape(program.bodies[0].args[nth]);
            let sharding = some_sharding(&mut maker, &shape.dims, true);
            program.functions[0].params[nth].sharding = (maker.random.below(4) > 0).then_some(sharding);
            let shape = maker.shape(results[nth]);
            let sharding = some_sharding(&mut maker, &shape.dims, true);
            program.functions[0].results[nth] = (maker.random.below(3) == 0).then_some(sharding);
        }
        let options = if maker.random.below(4) == 0 {
            Options { partitions: 8, ..Options::default() }
        } else {
            anywhere()
        };
        let compiled = check(&program, &options, &mut maker, &format!("seed {seed}"));
        let found = exchanges(&compiled.steps);
        exchanged += usize::from(!found.is_empty());
        kinds.extend(found.iter().map(|kind| format!("{kind:?}").split([' ', '(']).next().map(str::to_owned)));
        // What is said is kept, for all axes that divide a tensor.
        for (sharding, split) in program.functions[0].results.iter().zip(&compiled.splits.1) {
            let Some(sharding) = sharding.as_ref().filter(|sharding| sharding.dims.iter().all(|dim| !dim.open)) else {
                continue;
            };
            let counts: Vec<u64> = sharding.dims.iter().map(|dim| dim.axes.iter().map(|axis| axis.size).product()).collect();
            let has = split.as_ref().map_or_else(|| vec![1; counts.len()], |split| split.counts.clone());
            assert_eq!(has, counts, "seed {seed}");
        }
    }
    // It is no test of exchanges if there are few.
    assert!(exchanged > 500 && kinds.len() == 4, "{exchanged} {kinds:?}");
}

fn dot(batch: &[(usize, usize)], contract: &[(usize, usize)]) -> Op {
    Op::Dot(Dot { batch: batch.to_vec(), contract: contract.to_vec(), ..Dot::default() })
}

fn along(axes: &[Axis]) -> Dim {
    Dim { axes: axes.to_vec(), ..Dim::default() }
}

const DATA: Axis = Axis { stride: 2, size: 4 };
const MODEL: Axis = Axis { stride: 1, size: 2 };

/// A step of training two layers: what `weights` says of how theirs are split, and the new ones.
fn step(maker: &mut Maker, weights: [[Dim; 2]; 2]) -> Program {
    let (batch, width, inner) = (4096, 1024, 4096);
    let f32 = |dims: &'static [u64]| (Element::F32, dims);
    let x = maker.param(Element::F32, &[batch, width]);
    let a = maker.param(Element::F32, &[width, inner]);
    let b = maker.param(Element::F32, &[inner, width]);
    let hidden = maker.op(0, dot(&[], &[(1, 0)]), &[x, a], f32(&[4096, 4096]));
    let hidden = maker.op(0, Op::Unary(Unary::Tanh), &[hidden], f32(&[4096, 4096]));
    let y = maker.op(0, dot(&[], &[(1, 0)]), &[hidden, b], f32(&[4096, 1024]));
    let wrong = maker.op(0, Op::Binary(Binary::Subtract), &[y, x], f32(&[4096, 1024]));
    let square = maker.op(0, Op::Binary(Binary::Multiply), &[wrong, wrong], f32(&[4096, 1024]));
    let loss = maker.reduce(0, square, &[0, 1], Binary::Add, 0);
    let by_b = maker.op(0, dot(&[], &[(0, 0)]), &[hidden, wrong], f32(&[4096, 1024]));
    let back = maker.op(0, dot(&[], &[(1, 1)]), &[wrong, b], f32(&[4096, 4096]));
    let by_a = maker.op(0, dot(&[], &[(0, 0)]), &[x, back], f32(&[1024, 4096]));
    let new_a = maker.op(0, Op::Binary(Binary::Subtract), &[a, by_a], f32(&[1024, 4096]));
    let new_b = maker.op(0, Op::Binary(Binary::Subtract), &[b, by_b], f32(&[4096, 1024]));
    let mut program = maker.returns(&[new_a, new_b, loss]);
    program.partitions = 8;
    program.functions[0].params[0].sharding = Some(over(vec![along(&[DATA]), along(&[])]));
    for (nth, dims) in weights.into_iter().enumerate() {
        program.functions[0].params[1 + nth].sharding = Some(over(dims.to_vec()));
    }
    program
}

/// What two meshes say of one tensor is compared by the devices, in whatever order each has them: nothing is exchanged
/// where both say the same. Where one has them in no order of the other's axes, the parts of a result are moved to the
/// devices it has them on as the program ends, each device's where that mesh says.
#[test]
fn meshes_may_have_the_devices_in_another_order() {
    let compiled = |devices: Vec<u32>, axis: Axis| {
        let mut maker = Maker::new(1);
        let x = maker.param(Element::S32, &[16]);
        let y = maker.op(0, Op::Binary(Binary::Add), &[x, x], (Element::S32, &[16]));
        let mut program = maker.returns(&[y]);
        program.partitions = 8;
        program.functions[0].params[0].sharding = Some(over(vec![along(&[Axis { stride: 4, size: 2 }])]));
        program.functions[0].results[0] = Some(Sharding { devices, ..over(vec![along(&[axis])]) });
        let exchanged = check(&program, &anywhere(), &mut maker, &format!("{axis:?}")).steps;
        exchanges(&exchanged)
    };
    // The first axis of one is the last of the other.
    assert_eq!(compiled(turned(), Axis { stride: 1, size: 2 }), []);
    assert_eq!(compiled(turned(), Axis { stride: 4, size: 2 }).len(), 1);
    let mut swapped = ORDER.to_vec();
    swapped.swap(0, 7);
    assert!(matches!(compiled(swapped, Axis { stride: 4, size: 2 })[..], [Kind::Permute(_)]));
}

#[test]
fn gspmd_boundary_placement_controls_data_and_partitions() {
    let source = |s: &str, n: u32| format!(r#""builtin.module"() ({{
      "func.func"() <{{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>,
            arg_attrs = [{{mhlo.sharding = "{s}"}}], res_attrs = [{{mhlo.sharding = "{s}"}}]}}> ({{
      ^bb0(%x: tensor<4xf32>):
        "func.return"(%x) : (tensor<4xf32>) -> ()
      }}) : () -> ()
    }}) {{mhlo.num_partitions = {n} : i32, mhlo.num_replicas = 1 : i32}} : () -> ()"#);
    let client = crate::client::Client::new(Box::new(crate::host::Host::new(2)));
    let module = source("{maximal device=1}", 1);
    let loaded = client.compile(module.as_bytes(), &[]).unwrap();
    assert_eq!(loaded.devices(), [1]);
    for (name, bytes) in [
        ("i1", [0, 1, 1, 0]), ("ui2", [3, 0, 2, 1]), ("i4", [15, 7, 8, 0]),
    ] {
        let code = source("{maximal device=1}", 2).replace("4xf32", &format!("4x{name}"));
        let program = Program::read(code.as_bytes()).unwrap();
        let opts = Options { partitions: 2, ..Options::default() };
        let owners = vec![vec![vec![0; 4]], vec![bytes.to_vec()]];
        for device in [None, Some(B200)] {
            let target = Target { device, devices: vec![0, 1], ..Target::default() };
            let plan = compile(program.clone(), &opts, &target).unwrap();
            assert_eq!(run(&plan, &owners), vec![owners[1].clone(); 2]);
        }
    }
    let data = |index: u32| vec![[0x80000000u32, 0x7fc00029, index, 0xfefeffff]
        .into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>()];
    for (placement, n) in [
        ("{maximal device=1}", 2),
        ("{manual}", 2),
        ("{devices=[2,2,2]<=[8] last_tile_dims={replicated, replicated}}", 8),
        ("{devices=[2,2,2]<=[8] last_tile_dims={manual, replicated}}", 8),
    ] {
        let p = Program::read(source(placement, n).as_bytes()).unwrap();
        let opts = Options { partitions: n, ..Options::default() };
        for device in [None, Some(B200)] {
            let target = Target { device, devices: (0..i64::from(n)).collect(), ..Target::default() };
            let compiled = compile(p.clone(), &opts, &target).unwrap();
            let input = (0..n).map(|i| match n {
                2 => data(i),
                _ => {
                    let subgroup = if placement.contains("{manual,") { i / 2 } else { i / 4 };
                    vec![subgroup.to_le_bytes().repeat(2)]
                }
            }).collect::<Held>();
            let expected = if placement == "{maximal device=1}" { vec![data(1); 2] } else { input.clone() };
            assert_eq!(run(&compiled, &input), expected);
            let local = compiled.program.main();
            assert!(local.params.iter().all(|p| p.sharding.is_none()));
            assert!(local.results.iter().all(Option::is_none));
        }
    }
}

/// The same six devices, arranged as rows of three on the way in
/// and rows of two on the way out. Check the actual part delivered to
/// each rank, including when none of the physical ranks are in order.
#[test]
fn crossing_mesh_boundaries_preserve_the_callers_tiles() {
    let tiles = |devices, stride| Sharding {
        devices,
        dims: vec![along(&[Axis { stride, size: 6 / stride }]), along(&[Axis { stride: 1, size: stride }])],
        ..Sharding::default()
    };
    let words = |rows: u32, columns: u32, tile: u32, scale: u32| {
        let x = tile / columns * (6 / rows);
        let y = tile % columns * (6 / columns);
        (0..6 / rows).flat_map(move |r| (0..6 / columns).map(move |c| scale * ((r + x) * 6 + c + y)))
            .flat_map(u32::to_le_bytes).collect::<Vec<_>>()
    };
    let mut maker = Maker::new(1);
    let x = maker.param(Element::U32, &[6, 6]);
    let y = maker.op(0, Op::Binary(Binary::Add), &[x, x], (Element::U32, &[6, 6]));
    let mut program = maker.returns(&[y]);
    program.partitions = 6;
    program.functions[0].params[0].sharding = Some(tiles(Vec::new(), 3));
    let input = (0..6).map(|i| vec![words(2, 3, i, 1)]).collect();
    for order in [vec![0, 1, 2, 3, 4, 5], vec![3, 0, 5, 1, 4, 2]] {
        program.functions[0].results[0] = Some(tiles(order.clone(), 2));
        let mut expected = vec![vec![]; 6];
        for (tile, rank) in order.into_iter().enumerate() {
            expected[rank as usize] = vec![words(3, 2, tile as u32, 2)];
        }
        for device in [None, Some(B200)] {
            let target = Target { devices: (0..6).collect(), device, ..Target::default() };
            let plan = compile(program.clone(), &Options { partitions: 6, ..Options::default() }, &target).unwrap();
            assert_eq!(run(&plan, &input), expected);
        }
    }
}

/// Collective positions and the tensor shards returned to the caller
/// must agree after a mesh dimension splits. The varying axes here
/// are nonadjacent and named in reverse physical stride order.
#[test]
fn exchanging_subaxes_keeps_rank_and_shard_order() {
    let text = r#""builtin.module"() ({
      "sdy.mesh"() <{mesh = #sdy.mesh<["bank"=6, "lane"=2], device_ids=[5,1,2,10,6,9,3,7,11,4,0,8]>,
        sym_name = "devices"}> : () -> ()
      "func.func"() <{sym_name = "main", function_type = (tensor<1xui32>) -> tensor<4xui32>}> ({
        ^bb0(%x: tensor<1xui32>):
        %g = "stablehlo.all_gather"(%x) <{all_gather_dim = 0 : i64, use_global_device_ids,
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @devices, axes = [
            #stablehlo.axis_ref<name = "lane">, #stablehlo.axis_ref<name = "bank", sub_axis_info = (1)2>]>}>
          : (tensor<1xui32>) -> tensor<4xui32>
        "func.return"(%g) : (tensor<4xui32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 12 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let program = Program::read(text.as_bytes()).unwrap();
    let target = Target { devices: (0..12).collect(), device: Some(B200), ..Target::default() };
    let plan = compile(program, &Options { partitions: 12, ..Options::default() }, &target).unwrap();
    let inputs = (0..12u32).map(|i| vec![i.to_le_bytes().to_vec()]).collect();
    let outputs = run(&plan, &inputs);
    let order = vec![5, 1, 2, 10, 6, 9, 3, 7, 11, 4, 0, 8];
    let sharding = Sharding { devices: order.clone(), ..Sharding::default() };
    let mut grid = Grid::new(12, [&sharding], [Axis { size: 6, stride: 2 }]).unwrap();
    grid.divide(0, 2);
    let split = grid.split(&[vec![2, 0]], &[1]).unwrap();
    let groups = grid.groups(&[2, 0]);
    assert_eq!(groups.len(), 3);
    for (middle, members) in groups.iter().enumerate() {
        assert_eq!(members.len(), 4);
        for (tile, &device) in members.iter().enumerate() {
            let coordinate = (tile % 2 * 3 + middle) * 2 + tile / 2;
            assert_eq!(device, order[coordinate]);
            let gathered: Vec<_> = members.iter().flat_map(|i| i.to_le_bytes()).collect();
            assert_eq!(outputs[device as usize][0], gathered);
            assert_eq!(split.places[device as usize], [tile as u64]);
            assert_eq!(split.shares[device as usize], middle as u64);
        }
    }
}

/// Only one of two orthogonal axes fits the two rows. The first
/// priority places the result, the other input is exchanged.
#[test]
fn propagation_respects_each_dimensions_priority() {
    let mut maker = Maker::new(1);
    let dims = [2, 4096];
    let [a, b] = [(); 2].map(|_| maker.param(Element::S32, &dims));
    let c = maker.op(0, Op::Binary(Binary::Add), &[a, b], (Element::S32, &dims));
    let mut program = maker.returns(&[c]);
    program.partitions = 4;
    let options = Options { partitions: 4, ..anywhere() };
    for first in [1, 2] {
        for (param, stride) in program.functions[0].params.iter_mut().zip([1, 2]) {
            let axis = Axis { stride, size: 2 };
            let rows = Dim { priority: u64::from(stride != first), ..along(&[axis]) };
            param.sharding = Some(Sharding { dims: vec![rows, Dim::default()], ..Sharding::default() });
        }
        let compiled = check(&program, &options, &mut maker, "prioritized row split");
        let result = compiled.splits.1[0].as_ref().unwrap();
        for (rank, tile) in result.places.iter().enumerate() {
            assert_eq!(tile[0], (rank as u64 / first) % 2);
        }
    }
}

/// Entry points can already describe an SPMD program. Their local
/// inputs are different, and each group determines its own gather order.
#[test]
fn native_rank_operations_use_their_local_inputs() {
    let mut maker = Maker::new(1);
    let x = maker.param(Element::U32, &[1]);
    let id = maker.op(0, Op::PartitionId, &[], (Element::U32, &[]));
    let device = maker.op(0, Op::Reshape, &[id], (Element::U32, &[1]));
    let mine = maker.op(0, Op::Binary(Binary::Add), &[x, device], (Element::U32, &[1]));
    let gather = Exchange { kind: Kind::AllGather { dim: 0 }, groups: vec![vec![3, 0], vec![1, 2]] };
    let both = maker.op(0, Op::Exchange(gather), &[mine], (Element::U32, &[2]));
    let mut program = maker.returns(&[both]);
    program.partitions = 4;
    let input = (0..4u32).map(|i| vec![(3 * i).to_le_bytes().to_vec()]).collect();
    let expected = [[12u32, 0], [4, 8], [4, 8], [12, 0]].map(|row| vec![row.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>()]);
    for device in [None, Some(B200)] {
        let target = Target { devices: (0..4).collect(), device, ..Target::default() };
        let plan = compile(program.clone(), &Options { partitions: 4, ..Options::default() }, &target).unwrap();
        assert_eq!(run(&plan, &input), expected);
    }
}

#[test]
fn native_rank_values_stay_local_until_their_exchange() {
    let mut maker = Maker::new(1);
    let shape = (Element::U32, &[128][..]);
    let [local, tiled] = [(); 2].map(|_| maker.param(shape.0, shape.1));
    let id = maker.op(0, Op::PartitionId, &[], (Element::U32, &[]));
    let bias = maker.op(0, Op::Broadcast { dims: vec![] }, &[id], shape);
    let add = |m: &mut Maker, a, b| m.op(0, Op::Binary(Binary::Add), &[a, b], shape);
    let groups = vec![vec![0, 1]];
    let sum = |m: &mut Maker, x| {
        let what = Exchange { kind: Kind::AllReduce(Binary::Add), groups: groups.clone() };
        m.op(0, Op::Exchange(what), &[x], shape)
    };
    let x = add(&mut maker, local, tiled);
    let y = add(&mut maker, bias, tiled);
    let results = [x, y].map(|v| sum(&mut maker, v));
    let mut program = maker.returns(&results);
    program.partitions = 2;
    let axis = Axis { stride: 1, size: 2 };
    program.functions[0].params[1].sharding = Some(Sharding {
        dims: vec![along(&[axis])], ..Sharding::default()
    });
    let inputs = (0..2u32).map(|rank| vec![
        (0..128).flat_map(|i| (rank * 1000 + i).to_le_bytes()).collect(),
        (rank * 64..rank * 64 + 64).flat_map(u32::to_le_bytes).collect(),
    ]).collect();
    let expected: Held = vec![vec![
        (0..128u32).flat_map(|i| (1000 + i * 4).to_le_bytes()).collect(),
        (0..128u32).flat_map(|i| (1 + i * 2).to_le_bytes()).collect(),
    ]; 2];
    let options = Options { partitions: 2, ..Options::default() };
    for device in [None, Some(B200)] {
        let target = Target { devices: vec![0, 1], device, ..Target::default() };
        let plan = compile(program.clone(), &options, &target).unwrap();
        assert_eq!(run(&plan, &inputs), expected);
    }

    // Different branches must not combine unrelated reductions simply
    // because a rank is at the same ordinal within its communicator.
    let index = maker.op(0, Op::Convert, &[id], (Element::S32, &[]));
    let arms = [local, bias].map(|v| {
        let arm = maker.body(&[]);
        let what = Exchange { kind: Kind::AllReduce(Binary::Add), groups: groups.clone() };
        let result = maker.op(arm, Op::Exchange(what), &[v], shape);
        maker.program.bodies[arm].results = vec![result];
        arm
    });
    let result = maker.op(0, Op::Case { bodies: arms.to_vec() }, &[index], shape);
    let mut divergent = maker.returns(&[result]);
    divergent.partitions = 2;
    let target = Target { devices: vec![0, 1], device: Some(B200), ..Target::default() };
    let error = compile(divergent.clone(), &options, &target).unwrap_err();
    assert_eq!(error.code, crate::Code::Unimplemented);
    let defined = compile(divergent, &options, &Target::default()).unwrap();
    let values = vec![vec![vec![0; 512], vec![0; 512]]; 2];
    let error = crate::fuse::tests::run_with(&defined, &values, None).unwrap_err();
    assert_eq!(error.code, crate::Code::InvalidArgument);

    for shares in [false, true] {
        let layout = Sharding {
            dims: vec![if shares { Dim::default() } else { along(&[axis]) }],
            unreduced: if shares { vec![axis] } else { vec![] },
            ..Sharding::default()
        };
        let mut wrong = program.clone();
        let body = wrong.main().body;
        let nodes = &mut wrong.bodies[body].nodes;
        let index = nodes.iter().position(|n| n.results == [y]).unwrap();
        let illegal = wrong.values.len();
        wrong.values.push(wrong.values[bias].clone());
        nodes[index].operands[0] = illegal;
        nodes.insert(index, Node {
            op: Op::Constrain(layout), operands: vec![bias], results: vec![illegal], captures: vec![],
        });
        let error = compile(wrong, &options, &Target::default()).unwrap_err();
        assert_eq!(error.code, crate::Code::InvalidArgument);
    }

    // Exporting each rank's own contribution is different from
    // projecting a replicated tensor into one nonzero summand.
    let mut returned = maker.returns(&[bias, local, local]);
    returned.partitions = 2;
    returned.functions[0].results[0] = Some(Sharding {
        dims: vec![Dim::default()], unreduced: vec![axis], ..Sharding::default()
    });
    for (nth, devices) in [Vec::new(), vec![1, 0]].into_iter().enumerate() {
        returned.functions[0].results[1 + nth] = Some(Sharding {
            devices, dims: vec![along(&[axis])], ..Sharding::default()
        });
    }
    for device in [None, Some(B200)] {
        let target = Target { devices: vec![0, 1], device, ..Target::default() };
        let plan = compile(returned.clone(), &options, &target).unwrap();
        assert_eq!(plan.splits.1[0].as_ref().unwrap().shares, [0, 1]);
        let tile = |rank: u32, which: u32| (0..64u32).flat_map(|i| (rank * 1000 + which * 64 + i).to_le_bytes()).collect::<Vec<_>>();
        let inputs = (0..2).map(|rank| vec![[tile(rank, 0), tile(rank, 1)].concat(), vec![0; 512]]).collect();
        let expected = [0u32, 1].map(|rank| vec![rank.to_le_bytes().repeat(128), tile(rank, rank), tile(rank, 1 - rank)]);
        assert_eq!(run(&plan, &inputs), expected);
    }
}

/// The rows of the reduction mesh are columns of the output mesh.
/// The two different reductions must both contribute to each tile.
#[test]
fn native_rank_contributions_follow_the_output_mesh() {
    let mut maker = Maker::new(1);
    let x = maker.param(Element::U32, &[4]);
    let id = maker.op(0, Op::PartitionId, &[], (Element::U32, &[]));
    let local = maker.op(0, Op::Broadcast { dims: vec![] }, &[id], (Element::U32, &[4]));
    let what = Exchange { kind: Kind::AllReduce(Binary::Add), groups: vec![vec![0, 1], vec![2, 3]] };
    let rows = maker.op(0, Op::Exchange(what), &[local], (Element::U32, &[4]));
    let mut program = maker.returns(&[x, rows]);
    program.partitions = 4;
    let (outer, inner) = (Axis { stride: 2, size: 2 }, Axis { stride: 1, size: 2 });
    let tiled = Sharding { dims: vec![along(&[outer])], ..Sharding::default() };
    program.functions[0].params[0].sharding = Some(tiled.clone());
    program.functions[0].results[0] = Some(tiled.clone());
    program.functions[0].results[1] = Some(Sharding { devices: vec![0, 2, 3, 1], unreduced: vec![inner], ..tiled });
    let inputs = vec![vec![vec![0; 8]]; 4];
    let expected = [1u32, 1, 5, 5].map(|rank| vec![vec![0; 8], rank.to_le_bytes().repeat(2)]);
    for device in [None, Some(B200)] {
        let target = Target { devices: vec![0, 1, 2, 3], device, ..Target::default() };
        let plan = compile(program.clone(), &Options { partitions: 4, ..Options::default() }, &target).unwrap();
        assert_eq!(run(&plan, &inputs), expected);
    }
}

/// Two nonidentical summands per tile. The result is replicated in a
/// different mesh order, while the second output retains the summands.
#[test]
fn unreduced_inputs_keep_their_summands_until_consumed() {
    let text = r#""builtin.module"() ({
       "sdy.mesh"() <{mesh = #sdy.mesh<["tile"=2, "part"=2], device_ids=[2,0,3,1]>, sym_name = "a"}> : () -> ()
       "sdy.mesh"() <{mesh = #sdy.mesh<["tile"=2, "part"=2]>, sym_name = "b"}> : () -> ()
       "func.func"() <{sym_name = "main", function_type = (tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>),
         arg_attrs = [{sdy.sharding = #sdy.sharding<@a, [{"tile"}], unreduced={"part"}>}],
         res_attrs = [{sdy.sharding = #sdy.sharding<@b, [{"tile"}], replicated={"part"}>},
                      {sdy.sharding = #sdy.sharding<@a, [{"tile"}], unreduced={"part"}>}]}> ({
        ^bb0(%x: tensor<4xi32>):
         %y = "stablehlo.add"(%x, %x) : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
         "func.return"(%y, %x) : (tensor<4xi32>, tensor<4xi32>) -> ()
       }) : () -> ()
    }) {mhlo.num_partitions = 4 : i32} : () -> ()"#;
    let program = Program::read(text.as_bytes()).unwrap();
    let options = Options { partitions: 4, ..Options::default() };
    let pair = |n: i32| [n, n * 10].into_iter().flat_map(i32::to_le_bytes).collect::<Vec<_>>();
    let inputs = (1..=4).map(|rank| vec![pair(rank)]).collect();
    for device in [None, Some(B200)] {
        let target = Target { devices: (0..4).collect(), device, ..Target::default() };
        let plan = compile(program.clone(), &options, &target).unwrap();
        let expected: Held = (0..4).map(|rank| vec![pair(if rank < 2 { 8 } else { 12 }), pair(rank + 1)]).collect();
        assert_eq!(run(&plan, &inputs), expected);
        assert_eq!(plan.splits.1[1].as_ref().unwrap().shares, [1, 1, 0, 0]);
    }

    // Rank-0 scalar `unreduced` constraints and explicit reduced `[]` targets must survive
    // decoding across native Shardy (`sdy.reshard`, `sdy.data_flow_edge`) and plain-VHLO
    // (`@Sharding`, `@xla.sdy.FuncResultSharding`), keeping separate scalar partials on each
    // device while reducing when resharded back to a replicated scalar.
    let scalar_native = r#""builtin.module"() ({
       "sdy.mesh"() <{mesh = #sdy.mesh<["data"=2]>, sym_name = "m"}> : () -> ()
       "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> (tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>),
         arg_attrs = [{sdy.sharding = #sdy.sharding<@m, [{"data"}]>}],
         res_attrs = [{sdy.sharding = #sdy.sharding<@m, [], unreduced={"data"}>},
                      {sdy.sharding = #sdy.sharding<@m, [], unreduced={"data"}>},
                      {sdy.sharding = #sdy.sharding<@m, [], unreduced={"data"}>},
                      {sdy.sharding = #sdy.sharding<@m, []>}]}> ({
        ^bb0(%x: tensor<4xf32>):
         %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
         %c5 = "stablehlo.constant"() <{value = dense<5.0> : tensor<f32>}> : () -> tensor<f32>
         %sum = "stablehlo.reduce"(%x, %z) <{dimensions = array<i64: 0>}> ({
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
           %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
           "stablehlo.return"(%s) : (tensor<f32>) -> ()
         }) : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
         %partial = "sdy.reshard"(%sum) <{sharding = #sdy.sharding<@m, [], unreduced={"data"}>}> : (tensor<f32>) -> tensor<f32>
         %edge_partial = "sdy.data_flow_edge"(%partial) <{sharding = #sdy.sharding<@m, [], unreduced={"data"}>}> : (tensor<f32>) -> tensor<f32>
         %c5_unred = "sdy.reshard"(%c5) <{sharding = #sdy.sharding<@m, [], unreduced={"data"}>}> : (tensor<f32>) -> tensor<f32>
         %shifted_partial = "stablehlo.add"(%edge_partial, %c5_unred) : (tensor<f32>, tensor<f32>) -> tensor<f32>
         %reduced = "sdy.reshard"(%edge_partial) <{sharding = #sdy.sharding<@m, []>}> : (tensor<f32>) -> tensor<f32>
         %doubled = "stablehlo.add"(%reduced, %reduced) : (tensor<f32>, tensor<f32>) -> tensor<f32>
         "func.return"(%partial, %shifted_partial, %doubled, %reduced) : (tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>) -> ()
       }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32} : () -> ()"#;
    let scalar_vhlo_custom = r##""builtin.module"() ({
       "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> (tensor<f32>, tensor<f32>),
         arg_attrs = [{mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@m, [{\"data\"}]>"}}]}> ({
        ^bb0(%x: tensor<4xf32>):
         %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
         %sum = "stablehlo.reduce"(%x, %z) <{dimensions = array<i64: 0>}> ({
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
           %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
           "stablehlo.return"(%s) : (tensor<f32>) -> ()
         }) : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
         %partial = "stablehlo.custom_call"(%sum) <{call_target_name = "Sharding"}> {
           mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@m, [], unreduced={\"data\"}>"}
         } : (tensor<f32>) -> tensor<f32>
         %out_partial = "stablehlo.custom_call"(%partial) <{call_target_name = "xla.sdy.FuncResultSharding"}> {
           mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@m, [], unreduced={\"data\"}>"}
         } : (tensor<f32>) -> tensor<f32>
         %reduced = "stablehlo.custom_call"(%partial) <{call_target_name = "Sharding"}> {
           mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@m, []>"}
         } : (tensor<f32>) -> tensor<f32>
         %doubled = "stablehlo.add"(%reduced, %reduced) : (tensor<f32>, tensor<f32>) -> tensor<f32>
         "func.return"(%out_partial, %doubled) : (tensor<f32>, tensor<f32>) -> ()
       }) : () -> ()
    }) {mhlo.frontend_attributes = {xla.sdy.meshes = "{m = #sdy.mesh<[\"data\"=2]>}"}, mhlo.num_partitions = 2 : i32} : () -> ()"##;
    let f32s = |xs: &[f32]| xs.iter().copied().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
    let scalar_in: Held = vec![vec![f32s(&[1.0, 2.0])], vec![f32s(&[3.0, 4.0])]];
    let opts2 = Options { partitions: 2, ..Options::default() };
    for device in [None, Some(B200)] {
        let target2 = Target { devices: vec![0, 1], device, ..Target::default() };
        let p_native = compile(Program::read(scalar_native.as_bytes()).unwrap(), &opts2, &target2).unwrap();
        // Output 0: local partials `[3, 7]`; output 1: `partial + reshard(5.0, unreduced)` = `[8, 7]`;
        // output 2: `doubled` after explicit `reshard([], reduced)` then returned unreduced = `[20, -0.0]`
        // (`first_share` seeds the non-leader rank with IEEE-754 additive identity `-0.0f32`;
        // would stay `[6, 14]` if the intermediate `reshard(..., [])` had been dropped as `Op::Same`);
        // output 3: reduced global sum `[10, 10]`.
        assert_eq!(
            run(&p_native, &scalar_in),
            vec![
                vec![f32s(&[3.0]), f32s(&[8.0]), f32s(&[20.0]), f32s(&[10.0])],
                vec![f32s(&[7.0]), f32s(&[7.0]), f32s(&[-0.0]), f32s(&[10.0])],
            ]
        );
        assert_eq!(p_native.splits.1[0].as_ref().unwrap().shares, [0, 1]);
        assert_eq!(p_native.splits.1[1].as_ref().unwrap().shares, [0, 1]);
        assert_eq!(p_native.splits.1[2].as_ref().unwrap().shares, [0, 1]);
        assert_eq!(p_native.splits.1[3], None);

        let p_custom = compile(Program::read(scalar_vhlo_custom.as_bytes()).unwrap(), &opts2, &target2).unwrap();
        assert_eq!(
            run(&p_custom, &scalar_in),
            vec![vec![f32s(&[3.0]), f32s(&[20.0])], vec![f32s(&[7.0]), f32s(&[20.0])]]
        );
        assert_eq!(p_custom.splits.1[0].as_ref().unwrap().shares, [0, 1]);
        assert_eq!(p_custom.splits.1[1], None);
    }

    // Scalar combiner sharding checks: an empty scalar `sdy.reshard` inside a `reduce` combiner
    // elides cleanly, while a non-empty `unreduced` constraint or missing required `sharding`
    // inside a combiner fails explicitly instead of silently becoming identity.
    let trivial_combiner = r#""builtin.module"() ({
       "sdy.mesh"() <{mesh = #sdy.mesh<["data"=2]>, sym_name = "m"}> : () -> ()
       "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<f32>,
         arg_attrs = [{sdy.sharding = #sdy.sharding<@m, [{"data"}]>}]}> ({
        ^bb0(%x: tensor<4xf32>):
         %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
         %sum = "stablehlo.reduce"(%x, %z) <{dimensions = array<i64: 0>}> ({
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
           %s = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
           %r = "sdy.reshard"(%s) <{sharding = #sdy.sharding<@m, []>}> : (tensor<f32>) -> tensor<f32>
           "stablehlo.return"(%r) : (tensor<f32>) -> ()
         }) : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
         "func.return"(%sum) : (tensor<f32>) -> ()
       }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32} : () -> ()"#;
    let trivial_prog = Program::read(trivial_combiner.as_bytes()).unwrap();
    assert!(trivial_prog.unknown().is_empty());
    let target2 = Target { devices: vec![0, 1], device: None, ..Target::default() };
    let compiled_trivial = compile(trivial_prog, &opts2, &target2).unwrap();
    assert_eq!(run(&compiled_trivial, &scalar_in), vec![vec![f32s(&[10.0])], vec![f32s(&[10.0])]]);

    let nonempty_combiner = trivial_combiner.replace(
        r#"#sdy.sharding<@m, []>"#,
        r#"#sdy.sharding<@m, [], unreduced={"data"}>"#,
    );
    let nonempty_prog = Program::read(nonempty_combiner.as_bytes()).unwrap();
    assert!(
        !nonempty_prog.unknown().is_empty(),
        "non-empty sharding constraint inside reduce combiner must fail explicitly"
    );

    let missing_sharding_combiner = concat!(
        "\"builtin.module\"() ({ \"func.func\"() <{sym_name = \"main\", function_type = (tensor<2xf32>) -> tensor<2xf32>}> ({ ",
        "^bb0(%x: tensor<2xf32>): %y = \"stablehlo.all_reduce\"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, ",
        "replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({ ",
        "^bb0(%a: tensor<f32>, %b: tensor<f32>): %s = \"stablehlo.add\"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32> ",
        "%sc = \"sdy.sharding_constraint\"(%s) : (tensor<f32>) -> tensor<f32> \"stablehlo.return\"(%sc) : (tensor<f32>) -> () ",
        "}) : (tensor<2xf32>) -> tensor<2xf32> \"func.return\"(%y) : (tensor<2xf32>) -> () }) : () -> () ",
        "}) {mhlo.num_partitions = 2 : i32} : () -> ()",
    );
    let missing_prog = Program::read(missing_sharding_combiner.as_bytes()).unwrap();
    assert!(
        !missing_prog.unknown().is_empty(),
        "missing required sharding attr inside all_reduce combiner must fail explicitly"
    );

    // Helper function defined BEFORE or AFTER `main` returning a non-empty `unreduced` reshard
    // inside a `reduce` combiner must be rejected in BOTH definition orders (`fill_ops` must not
    // drain callee block ops before `other_than_each_within` inspects them).
    let helper_fn = concat!(
        "\"func.func\"() <{sym_name = \"bad_comb\", function_type = (tensor<f32>, tensor<f32>) -> tensor<f32>}> ({ ",
        "^bb0(%a: tensor<f32>, %b: tensor<f32>): %s = \"stablehlo.add\"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32> ",
        "%r = \"sdy.reshard\"(%s) <{sharding = #sdy.sharding<@m, [], unreduced={\"data\"}>}> : (tensor<f32>) -> tensor<f32> ",
        "\"func.return\"(%r) : (tensor<f32>) -> () }) : () -> ()",
    );
    let main_fn = concat!(
        "\"func.func\"() <{sym_name = \"main\", function_type = (tensor<4xf32>) -> tensor<f32>, ",
        "arg_attrs = [{sdy.sharding = #sdy.sharding<@m, [{\"data\"}]>}]}> ({ ",
        "^bb0(%x: tensor<4xf32>): %z = \"stablehlo.constant\"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32> ",
        "%sum = \"stablehlo.reduce\"(%x, %z) <{dimensions = array<i64: 0>}> ({ ",
        "^bb0(%a: tensor<f32>, %b: tensor<f32>): %c = \"func.call\"(%a, %b) <{callee = @bad_comb}> : (tensor<f32>, tensor<f32>) -> tensor<f32> ",
        "\"stablehlo.return\"(%c) : (tensor<f32>) -> () }) : (tensor<4xf32>, tensor<f32>) -> tensor<f32> ",
        "\"func.return\"(%sum) : (tensor<f32>) -> () }) : () -> ()",
    );
    for (first, second) in [(helper_fn, main_fn), (main_fn, helper_fn)] {
        let mod_text = format!(
            "\"builtin.module\"() ({{ \"sdy.mesh\"() <{{mesh = #sdy.mesh<[\"data\"=2]>, sym_name = \"m\"}}> : () -> () {first} {second} }}) {{mhlo.num_partitions = 2 : i32}} : () -> ()"
        );
        let prog = Program::read(mod_text.as_bytes()).unwrap();
        assert!(
            !prog.unknown().is_empty(),
            "reduce combiner calling helper with unreduced reshard must be refused regardless of definition order"
        );
    }
}

/// Sorting columns must not restart the eigenvector row at zero on
/// every device when the input matrix was replicated.
#[test]
fn sorted_eigenvectors_keep_their_global_rows() {
    let text = r#""builtin.module"() ({
       "sdy.mesh"() <{mesh = #sdy.mesh<["row"=2]>, sym_name = "mesh"}> : () -> ()
       "func.func"() <{sym_name = "main", function_type = (tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<2xf32>),
         arg_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}],
         res_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{"row"}, {}]>},
                      {sdy.sharding = #sdy.sharding<@mesh, [{}]>}]}> ({
        ^bb0(%x: tensor<2x2xf32>):
         %r:2 = "stablehlo.custom_call"(%x) <{call_target_name = "Eigh", api_version = 1 : i32,
           backend_config = "1,1,100,1e-6"}> : (tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<2xf32>)
         "func.return"(%r#0, %r#1) : (tensor<2x2xf32>, tensor<2xf32>) -> ()
       }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32} : () -> ()"#;
    let program = Program::read(text.as_bytes()).unwrap();
    let bytes = |xs: &[f32]| xs.iter().copied().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
    let inputs = vec![vec![bytes(&[2., 0., 0., 1.])]; 2];
    let options = Options { partitions: 2, ..Options::default() };
    let rows = [[0., 1.], [1., 0.]].map(|row| vec![bytes(&row), bytes(&[1., 2.])]);
    for device in [None, Some(B200)] {
        let target = Target { device, devices: vec![0, 1], ..Target::default() };
        let plan = compile(program.clone(), &options, &target).unwrap();
        assert_eq!(run(&plan, &inputs), rows);
    }
}

fn b200() -> Target {
    Target { device: Some(B200), ..Target::default() }
}

#[test]
fn cards_of_one_architecture_split_at_their_own_rates() {
    let program = Program::read(&crate::fixtures::read("mlp.1.27.3.mixed.mlirbc")).unwrap();
    let card = |model: &str| Target {
        model: model.into(),
        device: Some(rime_xla::wire::DeviceTarget { sm_major: 9, sm_minor: 0, sm_count: 114, ..B200 }),
        devices: vec![0],
        ..Target::default()
    };
    let (pcie, mut nvl) = (card("NVIDIA H100 PCIe"), card("NVIDIA H100 NVL"));
    nvl.device.as_mut().unwrap().sm_count = 132;
    let options = Options::default();
    let price = |target: &Target| partition(&program, &options, target, false).unwrap().speeds;
    let (slow, fast) = (price(&pcie), price(&nvl));
    assert!(slow.products < fast.products && slow.sent_at_start() < fast.sent_at_start());
    assert_eq!(slow.slowest(), 64e9);
    assert_eq!(fast.slowest(), 300e9);
    let key = |target: &Target| crate::fingerprint::fingerprint(&program, &options, target);
    assert_ne!(key(&pcie), key(&nvl));
    assert_eq!(key(&pcie), key(&card("h100-pcie")));
    let mut slice = pcie.clone();
    slice.device.as_mut().unwrap().sm_count /= 2;
    let half = price(&slice);
    assert_eq!((2. * half.cores, 2. * half.products), (slow.cores, slow.products));
    let ampere = |model: &str| Target {
        device: Some(rime_xla::wire::DeviceTarget {
            sm_major: 8, sm_minor: 0, arch_suffix: rime_xla::wire::ArchSuffix::Base, sm_count: 108, ..B200
        }),
        ..card(model)
    };
    let (pcie, sxm) = (ampere("NVIDIA A100-PCIE-40GB"), ampere("NVIDIA A100-SXM4-40GB"));
    assert_eq!((price(&pcie).slowest(), price(&sxm).slowest()), (32e9, 300e9));
    assert_ne!(key(&pcie), key(&sxm));
}

/// An exchange along axes goes as fast as the slowest link along them that the program says, and along those it says
/// nothing of, as rime-facts has the devices' links.
#[test]
fn an_exchange_goes_over_the_slowest_link_along_its_axes() {
    let (rows, columns) = (Axis { stride: 2, size: 2 }, Axis { stride: 1, size: 2 });
    let grid = Grid::new(4, std::iter::empty(), [rows, columns]).expect("a grid");
    let speeds = Speeds::of(&b200(), &[(vec![0, 0, 1, 1], 1e9)]);
    let along = |axis: Axis| grid.along(axis).collect::<Vec<usize>>();
    assert_eq!(speeds.link_rate(&grid.groups(&along(rows))), 1e9);
    assert_eq!(speeds.link_rate(&grid.groups(&along(columns))), 900e9);
    assert_eq!(speeds.link_rate(&grid.groups(&[along(rows), along(columns)].concat())), 1e9);
    assert_eq!(speeds.slowest(), 1e9);
    // What the caller measured is what the links are, faster than rime-facts has them or not.
    assert_eq!(Speeds::of(&b200(), &[(vec![0, 0, 1, 1], 2e12)]).slowest(), 2e12);
    assert_eq!(Speeds::of(&b200(), &[]).slowest(), 900e9);
    // Changing from a physical 2x3 grid to a 3x2 computation still
    // crosses the boundary between ranks two and three.
    let grid = Grid::new(6, std::iter::empty(), [Axis { stride: 1, size: 2 }]).unwrap();
    let speeds = Speeds::of(&b200(), &[(vec![0, 0, 0, 1, 1, 1], 1e9)]);
    assert_eq!(speeds.link_rate(&grid.groups(&[1])), 1e9);
}

/// So it is where one of the meshes has the devices in their own order, which it names by none of them: of two devices,
/// halves of a tensor are moved from one order to the other, either way.
#[test]
fn a_mesh_in_the_devices_own_order_meets_another() {
    for (from, to) in [(Vec::new(), vec![1, 0]), (vec![1, 0], Vec::new())] {
        let mut maker = Maker::new(1);
        let x = maker.param(Element::S32, &[4]);
        let y = maker.op(0, Op::Binary(Binary::Add), &[x, x], (Element::S32, &[4]));
        let mut program = maker.returns(&[y]);
        program.partitions = 2;
        let halves = |devices: Vec<u32>| Sharding { devices, dims: vec![along(&[Axis { stride: 1, size: 2 }])], ..Sharding::default() };
        program.functions[0].params[0].sharding = Some(halves(from.clone()));
        program.functions[0].results[0] = Some(halves(to.clone()));
        let options = Options { partitions: 2, ..anywhere() };
        let exchanged = check(&program, &options, &mut maker, &format!("{from:?} to {to:?}")).steps;
        assert!(matches!(exchanges(&exchanged)[..], [Kind::Permute(_)]), "{from:?} to {to:?}");
    }
}

/// What devices do by themselves over a mesh whose order shares no axes with the program's first is done by the devices
/// of the first's numbers, each for the device of its number in that mesh: each has the parts that one would, gathers
/// with those it would and in its place, sends to whom it would, and its number is that one's. So it is where that is in
/// the definition of a composite, which is taken apart.
#[test]
fn devices_by_themselves_over_a_mesh_in_another_order_play_its_devices() {
    let all = Axis { stride: 1, size: 8 };
    let program = |defined: bool| {
        let mut maker = Maker::new(1);
        let x = maker.param(Element::S32, &[8]);
        let element = maker.value(Element::S32, &[1]);
        let manual = maker.body(&[element]);
        let own = maker.program.bodies[manual].args[0];
        let device = maker.op(manual, Op::PartitionId, &[], (Element::U32, &[]));
        let device = maker.op(manual, Op::Convert, &[device], (Element::S32, &[]));
        let device = maker.op(manual, Op::Broadcast { dims: Vec::new() }, &[device], (Element::S32, &[1]));
        let mine = maker.op(manual, Op::Binary(Binary::Add), &[own, device], (Element::S32, &[1]));
        // Each with the other of its pair, the second first, and then to the next of the mesh.
        let pairs: Vec<Vec<u32>> = (0..4).map(|pair| vec![ORDER[2 * pair + 1], ORDER[2 * pair]]).collect();
        let both = Exchange { kind: Kind::AllGather { dim: 0 }, groups: pairs };
        let both = maker.op(manual, Op::Exchange(both), &[mine], (Element::S32, &[2]));
        let sent = (0..8).map(|number| (ORDER[number], ORDER[(number + 1) % 8])).collect();
        let next = Exchange { kind: Kind::Permute(sent), groups: vec![ORDER.to_vec()] };
        let next = maker.op(manual, Op::Exchange(next), &[both], (Element::S32, &[2]));
        maker.program.bodies[manual].results = vec![next];
        let theirs = || vec![Sharding { devices: ORDER.to_vec(), dims: vec![along(&[all])], ..Sharding::default() }];
        let op = Op::Manual { body: manual, inputs: theirs(), outputs: theirs(), manual: vec![all] };
        let found = if defined {
            let inner = maker.body(&[x]);
            let tensor = maker.program.bodies[inner].args[0];
            let found = maker.op(inner, op, &[tensor], (Element::S32, &[16]));
            maker.program.bodies[inner].results = vec![found];
            let function = Function { name: "played".into(), body: inner, params: vec![Default::default()], results: vec![None], spaces: vec![Space::Device] };
            maker.program.functions.push(function);
            let composite = Composite { name: "played".into(), version: 1, attrs: Vec::new(), function: 1 };
            maker.op(0, Op::Composite(composite), &[x], (Element::S32, &[16]))
        } else {
            maker.op(0, op, &[x], (Element::S32, &[16]))
        };
        let mut program = maker.returns(&[found]);
        program.partitions = 8;
        let ours = || Some(Sharding { devices: Vec::new(), dims: vec![along(&[all])], ..Sharding::default() });
        program.functions[0].params[0].sharding = ours();
        program.functions[0].results[0] = ours();
        program
    };
    let bytes = |numbers: &[i32]| -> Vec<u8> { numbers.iter().flat_map(|val| val.to_le_bytes()).collect() };
    let numbers: Vec<i32> = (0..8).map(|nth| 100 * nth).collect();
    // The device of each number in their mesh has that element and adds its own number to it; that of the next number
    // gets both of its pair's, the second first.
    let mine = |number: usize| numbers[number] + ORDER[number] as i32;
    let want: Vec<i32> = (0..8).map(|number| (number + 7) % 8).flat_map(|from| [mine(from | 1), mine(from & !1)]).collect();
    let [given, made] = [8, 16].map(|size| Shape { element: Element::S32, dims: vec![size] });
    for defined in [false, true] {
        for target in [Target::default(), Target { device: Some(B200), devices: (0..8).collect(), ..Target::default() }] {
            let compiled = compile(program(defined), &anywhere(), &target).expect("a program");
            let (split, made_split) = (compiled.splits.0[0].as_ref(), compiled.splits.1[0].as_ref());
            let found = run(&compiled, &(0..8).map(|device| vec![part(&bytes(&numbers), &given, split, device)]).collect());
            for (device, found) in found.iter().enumerate() {
                assert_eq!(found[0], part(&bytes(&want), &made, made_split, device), "defined {defined}, device {device}");
            }
        }
    }
}

/// Each device's updates of its rows land in the output of the device each is for, where the update says, by its
/// definition and as compiled for a device: StableHLO's `ragged_all_to_all` within `shard_map`, as JAX's docstring has
/// its sending and receiving, each device with rows, offsets and sizes of its own.
#[test]
fn a_ragged_all_to_all_lands_each_devices_rows_where_they_say() {
    const DEVICES: usize = 4;
    const EACH: usize = 2;
    let all = Axis { stride: 1, size: DEVICES as u64 };
    let (rows, landing, updates) = (4, 16, DEVICES * EACH);
    // Of device `d`, update `i` for the device at place `i / EACH`: where its rows start, how many, and where they land
    // there, apart from those of every other update for that device.
    let start = |d: usize, i: usize| ((d + 2 * i) % 3) as i32;
    let size = |d: usize, i: usize| ((d + i) % 3) as i32;
    let land = |d: usize, i: usize| ((d * EACH + i % EACH) * 2) as i32;
    let row = |d: usize, r: usize| [(100 * d + 10 * r) as i32, (100 * d + 10 * r + 1) as i32];
    let mut maker = Maker::new(3);
    let s32 = |dims: &[u64]| (Element::S32, dims.to_vec());
    let whole = [s32(&[(DEVICES * rows) as u64, 2]), s32(&[(DEVICES * landing) as u64, 2])];
    let indices = s32(&[(DEVICES * updates) as u64]);
    let given: Vec<Value> = [&whole[0], &whole[1], &indices, &indices, &indices, &indices]
        .iter().map(|(element, dims)| maker.param(*element, dims)).collect();
    let parts: Vec<Value> = [s32(&[rows as u64, 2]), s32(&[landing as u64, 2])].into_iter()
        .chain((0..4).map(|_| s32(&[updates as u64])))
        .map(|(element, dims)| maker.value(element, &dims)).collect();
    let manual = maker.body(&parts);
    let inside = maker.program.bodies[manual].args.clone();
    let ragged = Exchange { kind: Kind::RaggedAllToAll, groups: vec![(0..DEVICES as u32).collect()] };
    let landed = maker.op(manual, Op::Exchange(ragged), &inside, (Element::S32, &[landing as u64, 2]));
    maker.program.bodies[manual].results = vec![landed];
    let rows_split = [all];
    let split = |rank: usize| Sharding {
        devices: Vec::new(),
        dims: (0..rank).map(|dim| along(if dim == 0 { &rows_split } else { &[] })).collect(),
        ..Sharding::default()
    };
    let op = Op::Manual {
        body: manual,
        inputs: [2, 2, 1, 1, 1, 1].map(split).to_vec(),
        outputs: vec![split(2)],
        manual: vec![all],
    };
    let result = maker.op(0, op, &given, (Element::S32, &[(DEVICES * landing) as u64, 2]));
    let mut program = maker.returns(&[result]);
    program.partitions = DEVICES as u32;
    for (param, rank) in program.functions[0].params.iter_mut().zip([2, 2, 1, 1, 1, 1]) {
        param.sharding = Some(split(rank));
    }
    program.functions[0].results[0] = Some(split(2));

    let words = |numbers: Vec<i32>| -> Vec<u8> { numbers.into_iter().flat_map(i32::to_le_bytes).collect() };
    let each = |of: &dyn Fn(usize, usize) -> i32| words((0..DEVICES).flat_map(|d| (0..updates).map(move |i| of(d, i))).collect());
    // What each device gets of each, as its receiving says: the sizes of its updates from each.
    let received = |d: usize, i: usize| size(i / EACH, d * EACH + i % EACH);
    let inputs = [
        words((0..DEVICES).flat_map(|d| (0..rows).flat_map(move |r| row(d, r))).collect()),
        words(vec![-1; DEVICES * landing * 2]),
        each(&start),
        each(&size),
        each(&land),
        each(&received),
    ];
    let mut want = vec![-1; DEVICES * landing * 2];
    for to in 0..DEVICES {
        for from in 0..DEVICES {
            for i in to * EACH..(to + 1) * EACH {
                for r in 0..size(from, i) as usize {
                    let at = (to * landing + land(from, i) as usize + r) * 2;
                    want[at..at + 2].copy_from_slice(&row(from, start(from, i) as usize + r));
                }
            }
        }
    }
    let want = words(want);
    let shapes: Vec<Shape> = given.iter().map(|value| program.values[*value].clone()).collect();
    let made = program.values[result].clone();
    let options = Options { partitions: DEVICES as u32, ..Options::default() };
    let devices = (0..DEVICES as i64).collect();
    for target in [Target::default(), Target { device: Some(B200), devices, ..Target::default() }] {
        let compiled = compile(program.clone(), &options, &target).expect("a program");
        let own = |device: usize| -> Vec<Vec<u8>> {
            let args = inputs.iter().zip(&shapes).zip(&compiled.splits.0);
            args.map(|((bytes, shape), split)| part(bytes, shape, split.as_ref(), device)).collect()
        };
        let found = run(&compiled, &(0..DEVICES).map(own).collect());
        for (device, found) in found.iter().enumerate() {
            let target = target.device.is_some();
            assert_eq!(found[0], part(&want, &made, compiled.splits.1[0].as_ref(), device), "device {device}, compiled {target}");
        }
    }
}

/// Nothing is exchanged that need not be, and results stay as they are made.
#[test]
fn a_step_of_training_takes_as_few_exchanges_as_it_can() {
    let on = Target { device: Some(B200), devices: (0..8).collect(), ..Target::default() };
    let compiled = |weights| compile(step(&mut Maker::new(1), weights), &anywhere(), &on).expect("a program");
    let count = |found: &[Kind], is: fn(&Kind) -> bool| found.iter().filter(|kind| is(kind)).count();
    let counts = |compiled: &Compiled, nth: usize| compiled.splits.1[nth].as_ref().map(|split| split.counts.clone());

    // Weights in parts on all devices are brought together to be used, and their gradients added up in parts.
    let whole = [along(&[DATA]), along(&[])];
    let sharded = compiled([whole.clone(), whole]);
    let found = exchanges(&sharded.steps);
    assert_eq!(count(&found, |kind| matches!(kind, Kind::AllGather { .. })), 2, "{found:?}");
    assert_eq!(count(&found, |kind| matches!(kind, Kind::ReduceScatter { .. })), 2, "{found:?}");
    assert_eq!(count(&found, |kind| matches!(kind, Kind::AllReduce(_))), 1, "{found:?}");
    assert_eq!(found.len(), 5, "{found:?}");
    assert_eq!([0, 1, 2].map(|nth| counts(&sharded, nth)), [Some(vec![4, 1]), Some(vec![4, 1]), None]);

    // Each device has some columns of the first and those rows of the second, and nothing of them is exchanged.
    let halves = compiled([[along(&[]), along(&[MODEL])], [along(&[MODEL]), along(&[])]]);
    let found = exchanges(&halves.steps);
    assert_eq!(count(&found, |kind| matches!(kind, Kind::AllReduce(_))), found.len(), "{found:?}");
    assert!(found.len() <= 5, "{found:?}");
    assert_eq!([0, 1, 2].map(|nth| counts(&halves, nth)), [Some(vec![1, 2]), Some(vec![2, 1]), None]);
}

/// What a loop sums of parts of a batch, as gradients, is added up over devices once, after the loop: also where it scales
/// them down, and where the sum is of a wider type.
#[test]
fn a_loop_that_sums_shares_exchanges_the_sum() {
    for (own, sum) in [(Element::S32, Element::S32), (Element::F32, Element::F32), (Element::F16, Element::F32)] {
        let mut maker = Maker::new(5);
        let to: &[u64] = &[8, 4];
        let (x, y) = (maker.param(own, &[16, 8]), maker.param(own, &[16, 4]));
        let state = [maker.splat(0, Element::S32, &[], 0), maker.splat(0, sum, to, 3)];
        let (condition, turn) = (maker.body(&state), maker.body(&state));
        let counter = maker.program.bodies[condition].args[0];
        let limit = maker.splat(condition, Element::S32, &[], 5);
        let more = maker.op(condition, Op::Compare(Compare::Lt), &[counter, limit], (Element::Pred, &[]));
        maker.program.bodies[condition].results = vec![more];
        let [counter, before] = maker.program.bodies[turn].args[..] else { unreachable!("it has two") };
        let grads = maker.op(turn, dot(&[], &[(0, 0)]), &[x, y], (own, to));
        let grads = if own == sum { grads } else { maker.op(turn, Op::Convert, &[grads], (sum, to)) };
        let (scale, scaled) = if sum.is_integer() {
            (counter, Op::Binary(Binary::Multiply))
        } else {
            (maker.splat(turn, sum, &[], 4), Op::Binary(Binary::Divide))
        };
        let scale = maker.op(turn, Op::Broadcast { dims: Vec::new() }, &[scale], (sum, to));
        let grads = maker.op(turn, scaled, &[grads, scale], (sum, to));
        let after = maker.op(turn, Op::Binary(Binary::Add), &[before, grads], (sum, to));
        let one = maker.splat(turn, Element::S32, &[], 1);
        let next = maker.op(turn, Op::Binary(Binary::Add), &[counter, one], (Element::S32, &[]));
        maker.program.bodies[turn].results = vec![next, after];
        let results: Vec<Value> = state.iter().map(|value| maker.like(*value)).collect();
        maker.node(0, Op::While { condition, body: turn }, &state, results.clone());
        let mut program = maker.returns(&results[1..]);
        program.partitions = 8;
        for param in &mut program.functions[0].params {
            param.sharding = Some(over(vec![along(&[DATA]), along(&[])]));
        }
        let compiled = check(&program, &anywhere(), &mut maker, "a sum of shares");
        let outside = compiled.steps.iter().filter(|step| matches!(step.action, Action::Exchange(..) | Action::Peer(..))).count();
        assert_eq!((outside, exchanges(&compiled.steps).len()), (1, 1), "{own:?}: {:#?}", compiled.steps);
    }
}

const WIDTH: u64 = 4096;

fn bytes_of(element: Element, val: f64) -> Vec<u8> {
    let mut bytes = vec![0; element.bytes()];
    Number::Float(val).write(element, &mut bytes);
    bytes
}

/// Two rows of [`WIDTH`] elements, of `vals`, which devices have one each of.
fn rows(maker: &mut Maker, element: Element, vals: [f64; 2]) -> Value {
    let bytes = vals.iter().flat_map(|val| bytes_of(element, *val).repeat(WIDTH as usize)).collect();
    let x = maker.op(0, Op::Constant(Literal { bytes, splat: false }), &[], (element, &[2, WIDTH]));
    maker.op(0, Op::Constrain(over(vec![along(&[MODEL]), along(&[])])), &[x], (element, &[2, WIDTH]))
}

/// The sum of [`rows`].
fn sum_of_rows(maker: &mut Maker, element: Element, vals: [f64; 2]) -> Value {
    let x = rows(maker, element, vals);
    maker.reduce(0, x, &[0], Binary::Add, 0)
}

/// Checks that devices compute `first` and one by it, which tells the signs of zeros apart, as one does.
fn first_and_inverse(mut maker: Maker, first: Value, name: &str) {
    let to = maker.shape(first).element;
    let one = maker.splat(0, to, &[1], 1);
    let inverse = maker.op(0, Op::Binary(Binary::Divide), &[one, first], (to, &[1]));
    let mut program = maker.returns(&[first, inverse]);
    program.partitions = 8;
    check(&program, &anywhere(), &mut maker, name);
}

/// A sum of floats is whole before anything is done to it that its shares do not bear: they may be infinite where it is
/// not, a sum of theirs has no sign where it is zero, and is not rounded when they are wider, unless it is added to sums.
/// It would be cheaper later here, when less is left of it.
#[test]
fn sums_are_whole_before_what_is_not_the_same_of_their_shares() {
    use Element::{Bf16, F16, F32, S32};
    let by = Op::Binary;
    let cases = [
        // More than there are numbers for, one way and the other; a zero with a sign; nothing by nothing.
        (F16, [32768.0, -32768.0], by(Binary::Add), None),
        (F16, [256.0, -256.0], by(Binary::Multiply), Some(256.0)),
        (F16, [256.0, -256.0], by(Binary::Divide), Some(1.0 / 256.0)),
        (F32, [1.0, -1.0], Op::Unary(Unary::Negate), None),
        (F32, [1.0, 0.0], by(Binary::Divide), Some(0.0)),
        (F32, [1.0, 0.0], by(Binary::Multiply), Some(f64::INFINITY)),
    ];
    for (element, rows, op, with) in cases {
        let mut maker = Maker::new(1);
        let sum = sum_of_rows(&mut maker, element, rows);
        let mut operands = vec![sum];
        if let Some(val) = with {
            let constant = Op::Constant(Literal { bytes: bytes_of(element, val), splat: true });
            operands.push(maker.op(0, constant, &[], (element, &[WIDTH])));
        } else if matches!(op, Op::Binary(_)) {
            // It is added to itself.
            operands.push(sum);
        }
        let made = maker.op(0, op.clone(), &operands, (element, &[WIDTH]));
        let first = maker.op(0, Op::Slice { start: vec![0], stride: vec![1] }, &[made], (element, &[1]));
        first_and_inverse(maker, first, &format!("{op:?} of {rows:?}"));
    }

    // Digits that a narrower type has none for: 256 and 1 make 256 in BF16, and 257 in F32. A turn of a loop makes the
    // sum wider, and adds to it what is no sum: a zero, the largest of ones, or what the loop holds and turns to its
    // negative each time. Or it adds the sum to a total that the loop holds, which the turn reads too. Each time the sum
    // is rounded to BF16 first.
    #[derive(Clone, Copy, Debug)]
    enum Plus {
        Nothing,
        Zero,
        Largest,
        Held,
        Total,
    }
    for plus in [Plus::Nothing, Plus::Zero, Plus::Largest, Plus::Held, Plus::Total] {
        let mut maker = Maker::new(1);
        let sum = sum_of_rows(&mut maker, Bf16, [256.0, 1.0]);
        let ones = rows(&mut maker, F32, [1.0, 1.0]);
        let largest = maker.reduce(0, ones, &[0], Binary::Maximum, 0);
        let (wide, single) = ((F32, &[WIDTH][..]), (F32, &[1][..]));
        let starts: [(Element, &[u64], i64); 4] = [(S32, &[], 0), (F32, &[1], 0), (F32, &[WIDTH], 1), (F32, &[WIDTH], 0)];
        let state = starts.map(|(element, dims, val)| maker.splat(0, element, dims, val));
        let (condition, turn) = (maker.body(&state), maker.body(&state));
        let counter = maker.program.bodies[condition].args[0];
        let limit = maker.splat(condition, S32, &[], 1);
        let more = maker.op(condition, Op::Compare(Compare::Lt), &[counter, limit], (Element::Pred, &[]));
        maker.program.bodies[condition].results = vec![more];
        let [counter, _, held, total] = maker.program.bodies[turn].args[..] else { unreachable!("it has four") };
        let widened = maker.op(turn, Op::Convert, &[sum], wide);
        let made = match plus {
            Plus::Nothing => widened,
            Plus::Zero => {
                let zero = maker.splat(turn, F32, &[WIDTH], 0);
                maker.op(turn, by(Binary::Add), &[widened, zero], wide)
            }
            Plus::Largest => maker.op(turn, by(Binary::Add), &[widened, largest], wide),
            Plus::Held => maker.op(turn, by(Binary::Add), &[widened, held], wide),
            Plus::Total => maker.op(turn, by(Binary::Add), &[total, widened], wide),
        };
        let first = maker.op(turn, Op::Slice { start: vec![0], stride: vec![1] }, &[made], single);
        let turned = maker.op(turn, Op::Unary(Unary::Negate), &[held], wide);
        let one = maker.splat(turn, S32, &[], 1);
        let next = maker.op(turn, by(Binary::Add), &[counter, one], (S32, &[]));
        let total = if matches!(plus, Plus::Total) { made } else { total };
        maker.program.bodies[turn].results = vec![next, first, turned, total];
        let results: Vec<Value> = state.iter().map(|value| maker.like(*value)).collect();
        maker.node(0, Op::While { condition, body: turn }, &state, results.clone());
        first_and_inverse(maker, results[1], &format!("a wide sum plus {plus:?}"));
    }
}

/// So it is of every result of a fold of several tensors, whatever the first of them bears.
#[test]
fn sums_that_are_folded_together_are_whole_where_one_has_to_be() {
    let mut maker = Maker::new(1);
    let sums = [(Element::F32, 1.0), (Element::F16, 32768.0)].map(|(element, most)| {
        sum_of_rows(&mut maker, element, [most, -most])
    });
    let zeros = [Element::F32, Element::F16].map(|element| maker.splat(0, element, &[], 0));
    let body = maker.body(&[zeros, zeros].concat());
    let args = maker.program.bodies[body].args.clone();
    let both = [0, 1].map(|nth| {
        let to = maker.shape(args[nth]).element;
        maker.op(body, Op::Binary(Binary::Add), &[args[nth], args[2 + nth]], (to, &[]))
    });
    maker.program.bodies[body].results = both.to_vec();
    let results = zeros.map(|zero| maker.like(zero));
    maker.node(0, Op::Reduce { dims: vec![0], body }, &[sums, zeros].concat(), results.to_vec());
    let mut program = maker.returns(&results);
    program.partitions = 8;
    check(&program, &anywhere(), &mut maker, "two sums");
}

/// Weights that each layer brings together are in memory for a few layers, and not all of them from the start. Those that
/// are used again on the way back are brought together again only where there is no memory to hold them until then, those
/// that would be held the longest first, as few as fit. However that is, the device waits for the first of them alone: the
/// others come while it computes the layers before theirs. Less memory than the least that holds them is refused.
#[test]
fn layers_hold_only_the_weights_they_are_about_to_use() {
    const LAYERS: usize = 12;
    let program = |back: bool| {
        let mut maker = Maker::new(1);
        // It takes less to bring a layer's weights together than to add up its results in parts, and less than the layer.
        let of = (Element::F32, &[1 << 16, 4096][..]);
        let mut x = maker.param(Element::F32, of.1);
        let weights: Vec<Value> = (0..LAYERS).map(|_| maker.param(Element::F32, &[4096, 4096])).collect();
        for weight in weights.iter().chain(weights.iter().rev().filter(|_| back)) {
            let sum = maker.op(0, dot(&[], &[(1, 0)]), &[x, *weight], of);
            x = maker.op(0, Op::Unary(Unary::Tanh), &[sum], of);
        }
        let mut program = maker.returns(&[x]);
        program.partitions = 8;
        program.functions[0].params.iter_mut().for_each(|param| param.sharding = Some(over(vec![along(&[DATA]), along(&[])])));
        program
    };
    let on = |memory| Target { device: Some(B200), devices: (0..8).collect(), memory, ..Target::default() };
    let compiled = |back: bool, memory: Option<u64>, way: fn(Program, &Options, &Target) -> Result<Compiled, Error>| {
        let compiled = way(program(back), &anywhere(), &on(memory)).expect("a program");
        let is_gather = |step: &&Step| matches!(&step.action, Action::Exchange(what, _) | Action::Peer(what, _) if matches!(what.kind, Kind::AllGather { .. }));
        let gathers: Vec<&Step> = compiled.steps.iter().filter(is_gather).collect();
        let tensors: BTreeSet<usize> = gathers.iter().flat_map(|step| &step.writes).copied().collect();
        let (waits, one) = exposed(&compiled.steps, &compiled.tensors, &Speeds::of(&b200(), &[]));
        assert!(waits < 1.01 * one, "{waits} s of waiting, where an exchange takes {one}: {back} {memory:?}");
        (gathers.len(), tensors.len(), compiled.bytes())
    };
    let (gathers, tensors, few) = compiled(false, None, compile);
    assert!(gathers == LAYERS && tensors <= 4, "{tensors} tensors of {gathers}");
    let mut peers = on(None);
    peers.peers = (0..8).flat_map(|a| (0..8).map(move |b| (a, b))).collect();
    let direct = compile(program(false), &anywhere(), &peers).unwrap();
    let (stall, first) = exposed(&direct.steps, &direct.tensors, &Speeds::of(&b200(), &[]));
    assert!(first > 0.0 && stall <= first * 1.01, "{stall} seconds exposed for {first} seconds on the first layer");
    let (gathers, tensors, all) = compiled(true, Some(1 << 40), compile);
    assert_eq!((gathers, tensors), (LAYERS, LAYERS));
    // In a memory that no way of it fits, the way of it that takes the least.
    let (most, tensors, less) = compiled(true, Some(1 << 30), least);
    // Those that are used again soon are held from one use to the other, beside those on their way.
    let held = 2 * LAYERS - most;
    assert!((3 * LAYERS / 2..2 * LAYERS).contains(&most) && tensors <= held + 4, "{tensors} tensors of {most}");
    assert!(few < less && less < all, "{less} bytes of {all}, and {few} on the way there");
    // Halfway between, some are gathered again, and fewer than where all that can be are.
    let between = less + (all - less) / 2;
    let (gathers, _, bytes) = compiled(true, Some(between), compile);
    assert!(bytes <= between && (LAYERS + 1..most).contains(&gathers), "{gathers} gathers of {most} in {bytes} bytes of {between}");
    let refused = compile(program(true), &anywhere(), &on(Some(less - 1))).expect_err("too little memory");
    assert_eq!(refused.code, crate::Code::ResourceExhausted, "{}", refused.message);
}

/// A loop of `layers` layers, each of which uses its weights of all that devices hold in parts, as JAX's scan of a model's
/// layers does where they are split as FSDP splits them, and where they and the rows of the batch are `kept` so in the
/// loop, says so. A layer keeps
/// what it makes between -1 and 1, so that every sum of its products is exact, however it is added up.
fn scanned(maker: &mut Maker, layers: u64, [batch, width]: [u64; 2], kept: bool, reverse: bool) -> Program {
    use Element::{F32, S32};
    let x = maker.param(F32, &[batch, width]);
    let weights = maker.param(F32, &[layers, width, width]);
    let (first, last, direction, by) = if reverse && !kept {
        (layers as i64 - 1, 0, Compare::Ge, Binary::Subtract)
    } else {
        (0, layers as i64, Compare::Lt, Binary::Add)
    };
    let mut state = vec![maker.splat(0, S32, &[], first), x];
    let stack = [layers, batch, width];
    if kept { state.push(maker.splat(0, F32, &stack, 0)); }
    let (condition, turn) = (maker.body(&state), maker.body(&state));
    let counter = maker.program.bodies[condition].args[0];
    let limit = maker.splat(condition, S32, &[], last);
    let more = maker.op(condition, Op::Compare(direction), &[counter, limit], (Element::Pred, &[]));
    maker.program.bodies[condition].results = vec![more];
    let args = &maker.program.bodies[turn].args;
    let (counter, x) = (args[0], args[1]);
    let zero = maker.splat(turn, S32, &[], 0);
    // Reverse scans may count upward while using n-1-i as the actual
    // index. Pipelining then carries that index beside its gather.
    let index = if reverse && kept {
        let last = maker.splat(turn, S32, &[], layers as i64 - 1);
        maker.op(turn, Op::Binary(Binary::Subtract), &[last, counter], (S32, &[]))
    } else {
        counter
    };
    let layer = maker.op(turn, Op::DynamicSlice, &[weights, index, zero, zero], (F32, &[1, width, width]));
    let split = over(vec![along(&[]), along(&[DATA]), along(&[])]);
    let layer = if kept { maker.op(turn, Op::Constrain(split), &[layer], (F32, &[1, width, width])) } else { layer };
    let layer = maker.op(turn, Op::Reshape, &[layer], (F32, &[width, width]));
    let y = maker.op(turn, dot(&[], &[(1, 0)]), &[x, layer], (F32, &[batch, width]));
    let [low, high] = [-1, 1].map(|end| maker.splat(turn, F32, &[], end));
    let y = maker.op(turn, Op::Clamp, &[low, y, high], (F32, &[batch, width]));
    let rows = over(vec![along(&[DATA]), along(&[])]);
    let y = if kept { maker.op(turn, Op::Constrain(rows), &[y], (F32, &[batch, width])) } else { y };
    let one = maker.splat(turn, S32, &[], 1);
    let next = maker.op(turn, Op::Binary(by), &[counter, one], (S32, &[]));
    let mut outputs = vec![next, y];
    if kept {
        // The pipeliner pairs turns and peels one or two. Only the
        // writes of both together cover this returned stack.
        let before = maker.program.bodies[turn].args[2];
        let row = maker.op(turn, Op::Reshape, &[y], (F32, &[1, batch, width]));
        let after = maker.op(turn, Op::DynamicUpdateSlice, &[before, row, index, zero, zero], (F32, &stack));
        outputs.push(after);
    }
    maker.program.bodies[turn].results = outputs;
    let results: Vec<Value> = state.iter().map(|value| maker.like(*value)).collect();
    maker.node(0, Op::While { condition, body: turn }, &state, results.clone());
    let mut program = maker.returns(&results[1..]);
    program.partitions = 8;
    program.functions[0].params[0].sharding = Some(over(vec![along(&[DATA]), along(&[])]));
    program.functions[0].params[1].sharding = Some(over(vec![along(&[]), along(&[DATA]), along(&[])]));
    program
}

/// How often `steps` gather, counting each turn of their loops; and how often before any loop.
fn gathers(steps: &[Step]) -> (u32, u32) {
    let is_gather = |step: &Step| matches!(&step.action, Action::Exchange(what, _) | Action::Peer(what, _) if matches!(what.kind, Kind::AllGather { .. }));
    let mut all = 0;
    for step in steps {
        all += match &step.action {
            Action::Loop { until: Until::Count(count), steps, .. } => count * gathers(steps).0,
            _ => u32::from(is_gather(step)),
        };
    }
    let first_loop = steps.iter().position(|step| matches!(step.action, Action::Loop { .. })).unwrap_or(steps.len());
    (all, steps[..first_loop].iter().filter(|step| is_gather(step)).count() as u32)
}

/// Layers in a loop gather each layer's weights during the turn before, behind its work, and none twice or in vain, with
/// any number of layers. They do so also where nothing says to keep the weights split in the loop and all of them would
/// fit, as gathering all of them before the loop would be waited for. Where two layers' weights do not fit the device,
/// the loop stays as it was.
#[test]
fn a_loop_of_layers_gathers_the_next_layer_behind_its_work() {
    for (layers, reverse) in (2..=6).flat_map(|n| [(n, false), (n, true)]) {
        let mut maker = Maker::new(layers);
        let program = scanned(&mut maker, layers, [64, 8], true, reverse);
        // So small a turn hides no exchange: its loop gathers ahead where nothing is gathered before it.
        let ahead: Compiler = |program, options, target| {
            let mut local = partition(&program, options, target, false)?;
            if target.device.is_some() {
                assert!(crate::next::ahead(&mut local)?, "a loop that gathers ahead");
            }
            finish(local, (target, options.deterministic), String::new())
        };
        let compiled = check_by(&program, &anywhere(), &mut maker, &format!("{layers} layers"), (|_| None, ahead));
        if let Some(first) = compiled.steps.iter().position(|step| matches!(step.action, Action::Loop { .. })) {
            let stack = compiled.outputs[1];
            assert!(!compiled.steps[..first].iter().any(|step| step.writes.contains(&stack)));
        }
    }
    let shape = [1 << 16, 4096];
    for (layers, reverse) in [(6, false), (7, false), (6, true), (7, true)] {
        let on = |memory| {
            let mut target = Target { device: Some(B200), devices: (0..8).collect(), memory, ..Target::default() };
            if reverse {
                target.peers = (0..8).flat_map(|a| (0..8).map(move |b| (a, b))).collect();
            }
            target
        };
        let program = scanned(&mut Maker::new(1), layers, shape, false, reverse);
        let compiled = compile(program.clone(), &anywhere(), &on(None)).expect("a program");
        assert_eq!(gathers(&compiled.steps), (layers as u32, 1), "{layers}: {:#?}", compiled.steps);
        let turn = compiled.steps.iter().find_map(|step| match &step.action {
            Action::Loop { steps, .. } => Some(steps),
            _ => None,
        });
        let turn = turn.expect("a loop of pairs of turns");
        let (waits, one) = exposed(turn, &compiled.tensors, &Speeds::of(&b200(), &[]));
        assert!(waits < 0.5 * one, "{layers}: {waits} s of waiting in a turn, where an exchange takes {one}");
        // One layer's weights less than the loop that gathers ahead has: it gathers in each turn, after nothing.
        let tight = compiled.bytes() - 1;
        let kept = compile(program, &anywhere(), &on(Some(tight))).expect("a program");
        assert_eq!(gathers(&kept.steps), (layers as u32, 0), "{layers} in {tight} bytes");
    }
}

/// Weights that only the second of two kernels needs come while the first one runs, though no memory is of use to both.
#[test]
fn an_exchange_goes_behind_a_kernel_where_nothing_is_shared() {
    let mut maker = Maker::new(1);
    let x = maker.param(Element::F32, &[1 << 16, 4096]);
    let whole = maker.param(Element::F32, &[4096, 4096]);
    let apart = maker.param(Element::F32, &[4096, 2048]);
    let first = maker.op(0, dot(&[], &[(1, 0)]), &[x, whole], (Element::F32, &[1 << 16, 4096]));
    let second = maker.op(0, dot(&[], &[(1, 0)]), &[first, apart], (Element::F32, &[1 << 16, 2048]));
    let mut program = maker.returns(&[second]);
    program.partitions = 8;
    for (param, axes) in program.functions[0].params.iter_mut().zip([&[DATA][..], &[], &[DATA]]) {
        param.sharding = Some(over(vec![along(axes), along(&[])]));
    }
    let on = Target { device: Some(B200), devices: (0..8).collect(), ..Target::default() };
    let compiled = compile(program, &anywhere(), &on).expect("a program");
    let found = exchanges(&compiled.steps);
    assert!(matches!(found[..], [Kind::AllGather { .. }]), "{found:?}");
    let (waits, one) = exposed(&compiled.steps, &compiled.tensors, &Speeds::of(&b200(), &[]));
    assert!(waits < 0.01 * one, "{waits} s of waiting, where the exchange takes {one}: {:#?}", compiled.steps);
}

/// What devices do by themselves along one axis is split along the others as anything is, and what is around it as it says.
#[test]
fn what_devices_do_by_themselves_is_split_along_the_other_axes() {
    let mut maker = Maker::new(9);
    let x = maker.param(Element::S32, &[8, 16]);
    let twice = maker.op(0, Op::Binary(Binary::Add), &[x, x], (Element::S32, &[8, 16]));
    let part = maker.value(Element::S32, &[2, 16]);
    let body = maker.body(&[part]);
    let inside = maker.program.bodies[body].args[0];
    let square = maker.op(body, Op::Binary(Binary::Multiply), &[inside, inside], (Element::S32, &[2, 16]));
    maker.program.bodies[body].results = vec![square];
    let result = maker.value(Element::S32, &[8, 16]);
    let own = || over(vec![Dim { axes: vec![DATA], open: true, priority: 0 }, Dim { open: true, ..Dim::default() }]);
    maker.node(0, Op::Manual { body, inputs: vec![own()], outputs: vec![own()], manual: vec![DATA] }, &[twice], vec![result]);
    let mut program = maker.returns(&[result]);
    program.partitions = 8;
    program.functions[0].params[0].sharding = Some(over(vec![along(&[]), along(&[MODEL])]));
    let on = Target { device: Some(B200), devices: (0..8).collect(), ..Target::default() };
    let compiled = compile(program, &anywhere(), &on).expect("a program");
    assert!(exchanges(&compiled.steps).is_empty());
    let counts = |split: &Option<Split>| split.as_ref().map(|split| split.counts.clone());
    assert_eq!([counts(&compiled.splits.0[0]), counts(&compiled.splits.1[0])], [Some(vec![1, 2]), Some(vec![4, 2])]);
}

/// A composite whose definition does each row by itself stays whole on rows, and is taken apart on columns.
#[test]
fn composites_stay_whole_where_devices_have_whole_rows() {
    for (dim, stays) in [(0, true), (1, false)] {
        let mut maker = Maker::new(5);
        let x = maker.param(Element::S32, &[8, 16]);
        let body = maker.body(&[x]);
        let inside = maker.program.bodies[body].args[0];
        let sum = maker.reduce(body, inside, &[1], Binary::Add, 0);
        maker.program.bodies[body].results = vec![sum];
        let function = Function { name: "sums".into(), body, params: vec![Default::default()], results: vec![None], spaces: vec![Space::Device] };
        maker.program.functions.push(function);
        let composite = Composite { name: "sums".into(), version: 1, attrs: Vec::new(), function: 1 };
        let sums = maker.op(0, Op::Composite(composite), &[x], (Element::S32, &[8]));
        let mut program = maker.returns(&[sums]);
        program.partitions = 8;
        let mut dims = vec![along(&[]), along(&[])];
        dims[dim] = along(&[DATA]);
        program.functions[0].params[0].sharding = Some(over(dims));
        let local = partition(&program, &anywhere(), &Target::default(), true).expect("what a device does");
        let nodes = local.program.bodies.iter().flat_map(|body| &body.nodes);
        assert_eq!(nodes.filter(|node| matches!(node.op, Op::Composite(_))).count(), usize::from(stays));
        check(&program, &anywhere(), &mut maker, "sums");
    }
}

/// What is looked up on the one device that has it is that to the last bit, of floats that are no number too.
#[test]
fn what_is_looked_up_keeps_every_bit() {
    use Element::{Bf16, C64, F8E4M3FN, F16, F32, F64, S8, S16, S32, S64};
    for (int, element) in [(S32, F32), (S16, Bf16), (S16, F16), (S64, F64), (S64, C64), (S8, F8E4M3FN), (S16, S16)] {
        let mut maker = Maker::new(1);
        // Small integers below zero have the bits of floats that are no number, each of its own.
        let (given, places) = (maker.param(int, &[64, 16]), maker.param(Element::S32, &[8]));
        let table = maker.op(0, Op::Bitcast, &[given], (element, &[64, 16]));
        let from = vec![Along { start: Some(0), at: None, size: 1 }, Along { start: None, at: Some(1), size: 16 }];
        let gather = Op::Gather(Gather { from, starts: vec![Some(0)] });
        let found = maker.op(0, gather, &[table, places], (element, &[8, 16]));
        let found = maker.op(0, Op::Bitcast, &[found], (int, &[8, 16]));
        let mut program = maker.returns(&[found]);
        program.partitions = 8;
        program.functions[0].params[0].sharding = Some(over(vec![along(&[DATA]), along(&[])]));
        let options = Options { partitions: 8, ..Options::default() };
        let compiled = check(&program, &options, &mut maker, "bits");
        let found = exchanges(&compiled.steps);
        assert!(matches!(found[..], [Kind::AllReduce(Binary::Add)]), "{element} {found:?}");
    }
}

/// What is looked up on the one device that has it, or put where several devices put something, is what it was: to add
/// zero to its negative would change its sign.
#[test]
fn zeros_keep_their_sign_over_devices() {
    let mut maker = Maker::new(1);
    let row = |at: Option<usize>, start| Along { start, at, size: if start.is_some() { 1 } else { 16 } };
    // Negated, a zero is the negative one.
    let [table, rows] = [64, 8].map(|count| {
        let given = maker.param(Element::F32, &[count, 16]);
        maker.op(0, Op::Unary(Unary::Negate), &[given], (Element::F32, &[count, 16]))
    });
    let places = maker.param(Element::S32, &[8]);
    let slices = vec![row(None, Some(0)), row(Some(1), None)];
    let gather = Gather { from: slices.clone(), starts: vec![Some(0)] };
    let found = maker.op(0, Op::Gather(gather), &[table, places], (Element::F32, &[8, 16]));
    let scatter = Scatter { unique: false, to: slices, starts: vec![Some(0)], by: Some(Binary::Add) };
    let put = maker.op(0, Op::Scatter(scatter), &[table, places, rows], (Element::F32, &[64, 16]));
    let mut program = maker.returns(&[found, put]);
    program.partitions = 8;
    for (which, all) in [(0, vec![along(&[DATA]), along(&[])]), (1, vec![along(&[DATA]), along(&[])]), (2, vec![along(&[DATA])])] {
        let mut program = program.clone();
        program.functions[0].params[which].sharding = Some(over(all));
        let compiled = check(&program, &Options { partitions: 8, ..Options::default() }, &mut maker, "zeros");
        assert!(which == 2 || !exchanges(&compiled.steps).is_empty());
    }
}

/// Numbers of more digits than their type has are rounded as they are for one device: once.
#[test]
fn numbers_that_are_counted_in_parts_are_rounded_once() {
    let mut maker = Maker::new(1);
    let found = maker.op(0, Op::Iota { dim: 0 }, &[], (Element::Bf16, &[4096]));
    let mut program = maker.returns(&[found]);
    program.partitions = 8;
    program.functions[0].results[0] = Some(over(vec![along(&[DATA])]));
    let compiled = check(&program, &anywhere(), &mut maker, "numbers");
    assert!(compiled.splits.1[0].is_some());
}

/// A definition that goes one way or another with a tensor from around both, which each device then has whole.
#[test]
fn a_composite_can_branch_on_what_is_around_it() {
    for partitions in [1, 8] {
        let mut maker = Maker::new(1);
        let of = (Element::F32, &[16, 8][..]);
        let (which, x) = (maker.param(Element::S32, &[]), maker.param(Element::F32, of.1));
        let body = maker.body(&[which, x]);
        let [which_way, own] = [0, 1].map(|nth| maker.program.bodies[body].args[nth]);
        let twice = maker.op(body, Op::Binary(Binary::Add), &[own, own], of);
        let ways = [0; 2].map(|_| maker.body(&[]));
        maker.program.bodies[ways[0]].results = vec![twice];
        let negated = maker.op(ways[1], Op::Unary(Unary::Negate), &[twice], of);
        maker.program.bodies[ways[1]].results = vec![negated];
        let chosen = maker.op(body, Op::Case { bodies: ways.to_vec() }, &[which_way], of);
        maker.program.bodies[body].results = vec![chosen];
        let function = Function { name: "ways".into(), body, params: vec![Default::default(); 2], results: vec![None], spaces: vec![Space::Device] };
        maker.program.functions.push(function);
        let composite = Composite { name: "ways".into(), version: 1, attrs: Vec::new(), function: 1 };
        let found = maker.op(0, Op::Composite(composite), &[which, x], of);
        let mut program = maker.returns(&[found]);
        program.partitions = partitions;
        if partitions > 1 {
            program.functions[0].params[1].sharding = Some(over(vec![along(&[DATA]), along(&[])]));
        }
        check(&program, &Options { partitions, ..anywhere() }, &mut maker, "ways");
    }
}

/// One definition in another is split as that is, along what they share.
#[test]
fn a_composite_in_another_is_split_with_it() {
    let mut maker = Maker::new(1);
    let of = (Element::S32, &[16, 4][..]);
    let x = maker.param(Element::S32, of.1);
    // The inner one adds up the rows of its argument twice over, and the outer one adds an element of each to them.
    let [inner, outer] = [0; 2].map(|_| maker.body(&[x]));
    let own = maker.program.bodies[inner].args[0];
    let twice = maker.op(inner, Op::Binary(Binary::Add), &[own, own], of);
    let sums = maker.reduce(inner, twice, &[1], Binary::Add, 0);
    maker.program.bodies[inner].results = vec![sums];
    let composite = |function| Op::Composite(Composite { name: "rows".into(), version: 1, attrs: Vec::new(), function });
    let own = maker.program.bodies[outer].args[0];
    let sums = maker.op(outer, composite(1), &[own], (Element::S32, &[16]));
    let square = maker.op(outer, Op::Binary(Binary::Multiply), &[sums, sums], (Element::S32, &[16]));
    maker.program.bodies[outer].results = vec![square];
    for (name, body) in [("inner", inner), ("outer", outer)] {
        let function = Function { name: name.into(), body, params: vec![Default::default()], results: vec![None], spaces: vec![Space::Device] };
        maker.program.functions.push(function);
    }
    let found = maker.op(0, composite(2), &[x], (Element::S32, &[16]));
    let mut program = maker.returns(&[found]);
    program.partitions = 8;
    program.functions[0].params[0].sharding = Some(over(vec![along(&[DATA]), along(&[])]));
    program.functions[0].results[0] = Some(over(vec![along(&[DATA])]));
    let compiled = check(&program, &anywhere(), &mut maker, "rows");
    assert!(exchanges(&compiled.steps).is_empty(), "{:#?}", compiled.steps);
}

/// A definition may itself say what each device does, in a branch and in a definition within it too.
#[test]
fn a_composite_can_go_over_devices() {
    let mut maker = Maker::new(1);
    let of = (Element::S32, &[16][..]);
    let (which, x) = (maker.param(Element::S32, &[]), maker.param(Element::S32, of.1));
    // Each device adds up the parts of all, in a mesh of one axis.
    let axis = Axis { stride: 1, size: 8 };
    let part = maker.value(Element::S32, &[2]);
    let manual = maker.body(&[part]);
    let own = maker.program.bodies[manual].args[0];
    let all = Exchange { kind: Kind::AllReduce(Binary::Add), groups: vec![(0..8).collect()] };
    let sum = maker.op(manual, Op::Exchange(all), &[own], (Element::S32, &[2]));
    maker.program.bodies[manual].results = vec![sum];
    let sharding = |axes: &[Axis]| vec![over(vec![along(axes)])];
    let inner = maker.body(&[x]);
    let tensor = maker.program.bodies[inner].args[0];
    let op = Op::Manual { body: manual, inputs: sharding(&[axis]), outputs: sharding(&[]), manual: vec![axis] };
    let sums = maker.op(inner, op, &[tensor], (Element::S32, &[2]));
    maker.program.bodies[inner].results = vec![sums];
    let outer = maker.body(&[which, x]);
    let [which_way, tensor] = [0, 1].map(|nth| maker.program.bodies[outer].args[nth]);
    let ways = [0; 2].map(|_| maker.body(&[]));
    for (nth, body) in [(1, inner), (2, outer)] {
        let count = maker.program.bodies[body].args.len();
        let function = Function { name: format!("of {nth}"), body, params: vec![Default::default(); count], results: vec![None], spaces: vec![Space::Device] };
        maker.program.functions.push(function);
    }
    let composite = |function| Op::Composite(Composite { name: "sums".into(), version: 1, attrs: Vec::new(), function });
    let sums = maker.op(ways[0], composite(1), &[tensor], (Element::S32, &[2]));
    maker.program.bodies[ways[0]].results = vec![sums];
    let first = Op::Slice { start: vec![0], stride: vec![1] };
    let first = maker.op(ways[1], first, &[tensor], (Element::S32, &[2]));
    maker.program.bodies[ways[1]].results = vec![first];
    let chosen = maker.op(outer, Op::Case { bodies: ways.to_vec() }, &[which_way], (Element::S32, &[2]));
    maker.program.bodies[outer].results = vec![chosen];
    let found = maker.op(0, composite(2), &[which, x], (Element::S32, &[2]));
    let mut program = maker.returns(&[found]);
    program.partitions = 8;
    let options = Options { partitions: 8, ..Options::default() };
    for target in [Target::default(), Target { device: Some(B200), devices: (0..8).collect(), ..Target::default() }] {
        let compiled = compile(program.clone(), &options, &target).expect("a program");
        let numbers: Vec<i32> = (0..16).collect();
        let bytes = |numbers: &[i32]| -> Vec<u8> { numbers.iter().flat_map(|val| val.to_le_bytes()).collect() };
        for (way, want) in [(0, [56, 64]), (1, [0, 1])] {
            let found = run(&compiled, &vec![vec![bytes(&[way]), bytes(&numbers)]; 8]);
            assert_eq!(found, vec![vec![bytes(&want)]; 8]);
        }
    }
}

/// A program as JAX writes it for a mesh, with shardings of its arguments alone.
#[test]
fn an_exported_program_is_split_over_a_mesh() {
    let program = Program::read(&crate::fixtures::read("sharded.1.27.3.mixed.mlirbc")).expect("a program");
    let on = Target { device: Some(B200), devices: (0..8).collect(), ..Target::default() };
    let compiled = compile(program, &anywhere(), &on).expect("a program for eight devices");
    assert!(compiled.splits.0.iter().any(Option::is_some));
}

/// TP-sharded `Op::Grouped(Forward)` (contracting `K`) and `Op::Grouped(Input)` (contracting `N`)
/// fold along the contracting dimension (`AllReduce(Add)`) instead of AllGathering activations or
/// weights, and PBQP prices `Op::Grouped` compute so sharding stays distributed rather than replicated.
#[test]
fn grouped_products_fold_contracting_axes_and_price_compute() {
    use crate::program::Grouped;

    let tp = Axis { stride: 1, size: 2 };
    let over2 = |dims: Vec<Dim>| Sharding { devices: vec![0, 1], dims, ..Sharding::default() };
    let offsets_bytes: Vec<u8> = [0i32, 48, 80].into_iter().flat_map(i32::to_le_bytes).collect();
    let run_tp_pair = |compiled: &Compiled, host: &Compiled, a_full: &[u8], b_full: &[u8]| {
        let host_in: Held = vec![vec![a_full.to_vec(), b_full.to_vec(), offsets_bytes.clone()]];
        let want = run(host, &host_in);
        let dev_in: Held = (0..2)
            .map(|r| {
                vec![
                    part(a_full, &host.tensors[host.inputs[0]].shape, compiled.splits.0[0].as_ref(), r),
                    part(b_full, &host.tensors[host.inputs[1]].shape, compiled.splits.0[1].as_ref(), r),
                    offsets_bytes.clone(),
                ]
            })
            .collect();
        (run(compiled, &dev_in), want)
    };
    for (kind, a_dims, b_dims, out_dims, b_sharding) in [
        // Forward: A[128, 256/tp] @ W[2, 256/tp, 128] -> Out[128, 128] (fold K)
        (Grouped::Forward, [128u64, 256], [2u64, 256, 128], [128u64, 128], vec![along(&[]), along(&[tp]), along(&[])]),
        // Input: dY[128, 256/tp] @ W[2, 128, 256/tp]^T -> dX[128, 128] (fold N)
        (Grouped::Input, [128u64, 256], [2u64, 128, 256], [128u64, 128], vec![along(&[]), along(&[]), along(&[tp])]),
    ] {
        let mut maker = Maker::new(207397);
        let a = maker.param(Element::Bf16, &a_dims);
        let b = maker.param(Element::Bf16, &b_dims);
        let offs = maker.param(Element::S32, &[3]);
        let y = maker.op(0, Op::Grouped(kind), &[a, b, offs], (Element::F32, &out_dims));
        let mut program = maker.returns(&[y]);
        program.partitions = 2;
        program.functions[0].params[0].sharding = Some(over2(vec![along(&[]), along(&[tp])]));
        program.functions[0].params[1].sharding = Some(over2(b_sharding));
        program.functions[0].params[2].sharding = Some(over2(vec![along(&[])]));
        program.functions[0].results[0] = Some(over2(vec![along(&[]), along(&[])]));

        let options = Options { partitions: 2, ..Options::default() };
        let on = Target { device: Some(B200), devices: vec![0, 1], ..Target::default() };
        let compiled = compile(program.clone(), &options, &on).expect("compile tp grouped");
        let found_exchanges = exchanges(&compiled.steps);
        assert!(
            found_exchanges.iter().any(|k| matches!(k, Kind::AllReduce(Binary::Add))),
            "{kind:?}: TP-contracting Op::Grouped must fold via AllReduce(Add), got {found_exchanges:?}"
        );
        assert!(
            !found_exchanges.iter().any(|k| matches!(k, Kind::AllGather { .. })),
            "{kind:?}: TP-contracting Op::Grouped must not AllGather A or W, got {found_exchanges:?}"
        );

        let host = compile(alone(&program), &Options::default(), &Target::default()).expect("host grouped");
        let a_full = maker.random.tensor(&host.tensors[host.inputs[0]].shape);
        let b_full = maker.random.tensor(&host.tensors[host.inputs[1]].shape);
        let (got, want) = run_tp_pair(&compiled, &host, &a_full, &b_full);
        assert_eq!(got[0], want[0], "{kind:?}: rank 0 TP folded Op::Grouped must match Host");
        assert_eq!(got[1], want[0], "{kind:?}: rank 1 TP folded Op::Grouped must match Host");
    }

    // Two-layer TP MoE MLP (`w_up` sharded on N -> unconstrained `h` -> `w_down` sharded on K):
    // must keep `h` sharded across TP and emit a single `AllReduce(Add)` with zero `AllGather`.
    {
        let mut maker = Maker::new(207398);
        let x = maker.param(Element::Bf16, &[128, 128]);
        let w1 = maker.param(Element::Bf16, &[2, 128, 256]);
        let w2 = maker.param(Element::Bf16, &[2, 256, 128]);
        let offs = maker.param(Element::S32, &[3]);
        let h_f32 = maker.op(0, Op::Grouped(Grouped::Forward), &[x, w1, offs], (Element::F32, &[128, 256]));
        let h = maker.op(0, Op::Convert, &[h_f32], (Element::Bf16, &[128, 256]));
        let y = maker.op(0, Op::Grouped(Grouped::Forward), &[h, w2, offs], (Element::F32, &[128, 128]));
        let mut program = maker.returns(&[y]);
        program.partitions = 2;
        program.functions[0].params[0].sharding = Some(over2(vec![along(&[]), along(&[])]));
        program.functions[0].params[1].sharding = Some(over2(vec![along(&[]), along(&[]), along(&[tp])]));
        program.functions[0].params[2].sharding = Some(over2(vec![along(&[]), along(&[tp]), along(&[])]));
        program.functions[0].params[3].sharding = Some(over2(vec![along(&[])]));
        program.functions[0].results[0] = Some(over2(vec![along(&[]), along(&[])]));

        let compiled = compile(
            program,
            &Options { partitions: 2, ..Options::default() },
            &Target { device: Some(B200), devices: vec![0, 1], ..Target::default() },
        )
        .expect("compile 2-layer tp moe");
        let found_exchanges = exchanges(&compiled.steps);
        assert_eq!(
            found_exchanges,
            vec![Kind::AllReduce(Binary::Add)],
            "2-layer TP MoE MLP must fold via one AllReduce(Add) with zero AllGather, got {found_exchanges:?}"
        );
    }

    // BF16 cancellation witness across TP-folded `Op::Grouped(Forward)` + `Reshape` + remat origin:
    // A = 1, W[g, 0, :] = 3, W[g, 1..128, :] = 2 (rank 0 partial = 257), W[g, 128..256, :] = -2
    // (rank 1 partial = -256). Unsharded gives 257 - 256 = 1.0 (0x3f80), whereas rounding partials
    // to BF16 before AllReduce gives BF16(257) - 256 = 0.0. Reducing in F32 then narrowing once
    // must match Host bit-for-bit at 0x3f80 (and 0x0000 on unrouted rows 80..128) while retaining
    // remat provenance (`model_flops == Some(0.0)`) on the local grouped product.
    {
        let mut maker = Maker::new(207399);
        let a = maker.param(Element::Bf16, &[128, 256]);
        let w = maker.param(Element::Bf16, &[2, 256, 128]);
        let offs = maker.param(Element::S32, &[3]);
        let y = maker.op(0, Op::Grouped(Grouped::Forward), &[a, w, offs], (Element::Bf16, &[128, 128]));
        maker.program.origins.insert(y, crate::program::Origin {
            name: Some("jit(step)/rematted_computation/moe_tp".into()),
            ..Default::default()
        });
        let out = maker.op(0, Op::Reshape, &[y], (Element::Bf16, &[2, 64, 128]));
        let mut program = maker.returns(&[out]);
        program.partitions = 2;
        program.functions[0].params[0].sharding = Some(over2(vec![along(&[]), along(&[tp])]));
        program.functions[0].params[1].sharding = Some(over2(vec![along(&[]), along(&[tp]), along(&[])]));
        program.functions[0].params[2].sharding = Some(over2(vec![along(&[])]));
        program.functions[0].results[0] = Some(over2(vec![along(&[]), along(&[]), along(&[])]));

        let compiled = compile(
            program.clone(),
            &Options { partitions: 2, ..Options::default() },
            &Target { device: Some(B200), devices: vec![0, 1], ..Target::default() },
        )
        .expect("compile bf16 tp cancel");
        assert_eq!(exchanges(&compiled.steps), vec![Kind::AllReduce(Binary::Add)]);
        let cost = crate::plan::cost_analysis(&compiled);
        assert_eq!(cost.model_flops, Some(0.0), "remat provenance must survive folded F32 AllReduce + Convert");

        let host = compile(alone(&program), &Options::default(), &Target::default()).expect("host bf16 cancel");
        let a_full: Vec<u8> = (0..128 * 256).flat_map(|_| 0x3f80u16.to_le_bytes()).collect();
        let mut w_full = vec![0u8; 2 * 256 * 128 * 2];
        for g in 0..2 {
            for k in 0..256 {
                let bits: u16 = if k == 0 {
                    0x4040 // 3.0
                } else if k < 128 {
                    0x4000 // 2.0
                } else {
                    0xc000 // -2.0
                };
                for n in 0..128 {
                    let at = ((g * 256 + k) * 128 + n) * 2;
                    w_full[at..at + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
        let (got, want) = run_tp_pair(&compiled, &host, &a_full, &w_full);
        assert_eq!(got[0], want[0], "rank 0 BF16 TP cancellation must match Host (1.0, not 0.0)");
        assert_eq!(got[1], want[0], "rank 1 BF16 TP cancellation must match Host (1.0, not 0.0)");
        let out_u16: Vec<u16> = got[0][0].as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect();
        assert!(out_u16[..80 * 128].iter().all(|&b| b == 0x3f80), "routed rows must equal 1.0 (0x3f80)");
        assert!(out_u16[80 * 128..].iter().all(|&b| b == 0x0000), "unrouted rows must equal 0.0");
    }
}

/// Verifies `partition::rules::composite` + `partition::lower::scaled_composite_attrs`:
/// 1. Multi-factor `Reshape` soundness inside composites: barring a flattened dim bars its
///    contributing factors too, conflicting factorizations (`[4,8] -> [32] -> [8,4]`) bar both
///    sides, and barring a leading factor bars trailing factors in the same dim.
/// 2. `Op::While` + flattening `Reshape` composites (`rime.sinkhorn` and stateful `DynamicSlice` /
///    `DynamicUpdateSlice` loops) preserve their `Role::Each` batch/seq/head dimensions without
///    `take_apart`, while data-dependent `While` conditions bar state tensors so ranks never diverge.
/// 3. Stage 4 `rime.attention` (`bshd` GQA with explicit `heads=4, gqa_ratio=2` under TP=2, and
///    `bhsd` `[B*H, S, D]` with `B == H == 2` where `H` is barred) scales explicit head attrs
///    exact-to-rank without failing Stage 4 contract checks.
#[test]
fn composite_partition_preserves_while_reshape_and_scaled_heads() {
    let dp = Axis { stride: 1, size: 2 };
    let over2 = |dims: Vec<Dim>| Sharding { devices: vec![0, 1], dims, ..Sharding::default() };
    let dev2 = Target { device: Some(B200), devices: vec![0, 1], ..Target::default() };
    let launch_names = |c: &Compiled| -> Vec<String> {
        c.steps
            .iter()
            .filter_map(|s| match &s.action {
                Action::Launch(k) => Some(k.name.clone()),
                _ => None,
            })
            .collect()
    };
    let run_2gpu_vs_host = |program: &Program, compiled: &Compiled, host: &Compiled, seed: u64, tol: f64, label: &str| {
        let mut rng = crate::fuse::tests::Random(seed);
        let full_inputs: Vec<Vec<u8>> = program
            .bodies[program.main().body]
            .args
            .iter()
            .map(|&v| rng.tensor(&program.values[v]))
            .collect();
        let host_out = run(host, &vec![full_inputs.clone()]);
        let mut dev_inputs = Vec::with_capacity(2);
        for rank in 0..2 {
            let mut rank_in = Vec::with_capacity(full_inputs.len());
            for (i, bytes) in full_inputs.iter().enumerate() {
                let shape = &program.values[program.bodies[program.main().body].args[i]];
                rank_in.push(part(bytes, shape, compiled.splits.0[i].as_ref(), rank));
            }
            dev_inputs.push(rank_in);
        }
        let dev_out = run(compiled, &dev_inputs);
        for (out_i, &res_v) in program.bodies[program.main().body].results.iter().enumerate() {
            let shape = &program.values[res_v];
            for (rank, dev_rank) in dev_out.iter().enumerate() {
                let want = part(&host_out[0][out_i], shape, compiled.splits.1[out_i].as_ref(), rank);
                let got = &dev_rank[out_i];
                assert_eq!(got.len(), want.len(), "{label}: rank {rank} out {out_i} byte len mismatch");
                let eb = shape.element.bytes();
                for (elem_i, (g, w)) in got.chunks_exact(eb).zip(want.chunks_exact(eb)).enumerate() {
                    let gf = Number::read(shape.element, g).float();
                    let wf = Number::read(shape.element, w).float();
                    assert!(
                        (gf - wf).abs() <= tol * wf.abs().max(1.0),
                        "{label}: rank {rank} out {out_i}[{elem_i}] got {gf} want {wf} (tol {tol})"
                    );
                }
            }
        }
    };

    let reduce_max = |m: &mut Maker, body: usize, of: Value, dim: usize| -> Value {
        let shape = m.program.values[of].clone();
        let comb = m.body(&[]);
        let a = m.value(Element::F32, &[]);
        let b = m.value(Element::F32, &[]);
        m.program.bodies[comb].args = vec![a, b];
        let r = m.op(comb, Op::Binary(Binary::Maximum), &[a, b], (Element::F32, &[]));
        m.program.bodies[comb].results = vec![r];
        let init = m.op(
            body,
            Op::Constant(Literal { bytes: f32::NEG_INFINITY.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::F32, &[]),
        );
        let kept: Vec<u64> = shape.dims.iter().enumerate().filter(|&(i, _)| i != dim).map(|(_, &d)| d).collect();
        m.op(body, Op::Reduce { dims: vec![dim], body: comb }, &[of, init], (Element::F32, &kept))
    };

    // 1a. P0 soundness witness: composite flattens `[4, 8, 16] -> [32, 16]` and reduces dim 0 -> `[16]`.
    //     Barring `(flat, 0)` must bar `(x, 0)` and `(x, 1)` so sharding `x` on dim 0 never emits
    //     an invalid `[2, 8, 16] -> [32, 16]` reshape.
    {
        let mut m = Maker::new(207420);
        let x = m.param(Element::F32, &[4, 8, 16]);
        let body = m.body(&[x]);
        let arg = m.program.bodies[body].args[0];
        let flat = m.op(body, Op::Reshape, &[arg], (Element::F32, &[32, 16]));
        let sum = m.reduce(body, flat, &[0], Binary::Add, 0);
        m.program.bodies[body].results = vec![sum];
        let func = m.program.functions.len();
        m.program.functions.push(Function {
            name: "reduce_flat".into(), body, params: vec![Param::default()], results: vec![None], spaces: vec![Space::Device],
        });
        let out = m.op(
            0,
            Op::Composite(Composite { name: "test.reduce_flat".into(), version: 1, attrs: Vec::new(), function: func }),
            &[x],
            (Element::F32, &[16]),
        );
        let mut prog = m.returns(&[out]);
        prog.partitions = 2;
        prog.functions[0].params[0].sharding = Some(over2(vec![along(&[dp]), along(&[]), along(&[])]));
        prog.functions[0].results[0] = Some(over2(vec![along(&[])]));
        let host = compile(alone(&prog), &Options::default(), &Target::default()).expect("host 1a");
        let dev = compile(prog.clone(), &Options { partitions: 2, ..Options::default() }, &dev2).expect("dev 1a");
        run_2gpu_vs_host(&prog, &dev, &host, 207420, 1e-5, "reduce_flat");
    }

    // 1b. Conflicting reshape factorizations inside one composite (`[4, 8] -> [32] -> [8, 4]`) and
    //     barred leading factor (`[32, 16] -> [4, 8, 16] -> reduce(dim=0) -> [8, 16]`).
    {
        let mut m = Maker::new(207421);
        let x = m.param(Element::F32, &[4, 8]);
        let body = m.body(&[x]);
        let arg = m.program.bodies[body].args[0];
        let flat = m.op(body, Op::Reshape, &[arg], (Element::F32, &[32]));
        let sq = m.op(body, Op::Binary(Binary::Multiply), &[flat, flat], (Element::F32, &[32]));
        let reshaped = m.op(body, Op::Reshape, &[sq], (Element::F32, &[8, 4]));
        m.program.bodies[body].results = vec![reshaped];
        let func = m.program.functions.len();
        m.program.functions.push(Function {
            name: "conflict_reshape".into(), body, params: vec![Param::default()], results: vec![None], spaces: vec![Space::Device],
        });
        let out = m.op(
            0,
            Op::Composite(Composite { name: "test.conflict_reshape".into(), version: 1, attrs: Vec::new(), function: func }),
            &[x],
            (Element::F32, &[8, 4]),
        );
        let mut prog = m.returns(&[out]);
        prog.partitions = 2;
        prog.functions[0].params[0].sharding = Some(over2(vec![along(&[dp]), along(&[])]));
        prog.functions[0].results[0] = Some(over2(vec![along(&[dp]), along(&[])]));
        let host = compile(alone(&prog), &Options::default(), &Target::default()).expect("host 1b");
        let dev = compile(prog.clone(), &Options { partitions: 2, ..Options::default() }, &dev2).expect("dev 1b");
        run_2gpu_vs_host(&prog, &dev, &host, 207421, 1e-5, "conflict_reshape");
    }
    {
        let mut m = Maker::new(207422);
        let x = m.param(Element::F32, &[32, 16]);
        let body = m.body(&[x]);
        let arg = m.program.bodies[body].args[0];
        let unflat = m.op(body, Op::Reshape, &[arg], (Element::F32, &[4, 8, 16]));
        let red = m.reduce(body, unflat, &[0], Binary::Add, 0);
        m.program.bodies[body].results = vec![red];
        let func = m.program.functions.len();
        m.program.functions.push(Function {
            name: "lead_bar".into(), body, params: vec![Param::default()], results: vec![None], spaces: vec![Space::Device],
        });
        let out = m.op(
            0,
            Op::Composite(Composite { name: "test.lead_bar".into(), version: 1, attrs: Vec::new(), function: func }),
            &[x],
            (Element::F32, &[8, 16]),
        );
        let mut prog = m.returns(&[out]);
        prog.partitions = 2;
        prog.functions[0].params[0].sharding = Some(over2(vec![along(&[dp]), along(&[])]));
        prog.functions[0].results[0] = Some(over2(vec![along(&[dp]), along(&[])]));
        let host = compile(alone(&prog), &Options::default(), &Target::default()).expect("host 1c");
        let dev = compile(prog.clone(), &Options { partitions: 2, ..Options::default() }, &dev2).expect("dev 1c");
        run_2gpu_vs_host(&prog, &dev, &host, 207422, 1e-5, "lead_bar");
    }

    // 2a. Real Dew-shaped Stage 4 `rime.sinkhorn` (`[B, S, 4, 4]` -> `[B*S, 16]` ->
    //     `rime.sinkhorn` whose portable body reshapes `[M, 16] -> [M, 4, 4]` + `Op::While`
    //     -> `[M, 16]` -> `[B, S, 4, 4]`): must stay WHOLE (zero exchanges, native `rime.sinkhorn`
    //     launch, no `take_apart`) under DP (`B`) sharding on 2× B200.
    // 2b. Composite directly flattening `[4, 8, 4, 4] -> [32, 4, 4]` across `Op::While` must stay
    //     WHOLE under both DP (`B`) and SP (`S`) sharding with zero exchanges.
    for (mode, shard_dim, tag) in [
        (true, 0usize, "sinkhorn_dp"),
        (false, 0usize, "while_flat_dp"),
        (false, 1usize, "while_flat_sp"),
    ] {
        let mut m = Maker::new(207423 + shard_dim as u64 + if mode { 0 } else { 10 });
        let logits = m.param(Element::F32, &[4, 8, 4, 4]);
        let comp_in = if mode {
            m.op(0, Op::Reshape, &[logits], (Element::F32, &[32, 16]))
        } else {
            logits
        };
        let body = m.body(&[comp_in]);
        let arg = m.program.bodies[body].args[0];
        let flat = m.op(body, Op::Reshape, &[arg], (Element::F32, &[32, 4, 4]));
        // Softmax along dim 2 + eps
        let mx = reduce_max(&mut m, body, flat, 2);
        let mxb = m.op(body, Op::Broadcast { dims: vec![0, 1] }, &[mx], (Element::F32, &[32, 4, 4]));
        let sh = m.op(body, Op::Binary(Binary::Subtract), &[flat, mxb], (Element::F32, &[32, 4, 4]));
        let ex = m.op(body, Op::Unary(Unary::Exp), &[sh], (Element::F32, &[32, 4, 4]));
        let esum = m.reduce(body, ex, &[2], Binary::Add, 0);
        let esumb = m.op(body, Op::Broadcast { dims: vec![0, 1] }, &[esum], (Element::F32, &[32, 4, 4]));
        let sm = m.op(body, Op::Binary(Binary::Divide), &[ex, esumb], (Element::F32, &[32, 4, 4]));
        let eps = m.op(body, Op::Constant(Literal { bytes: 1e-6f32.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[32, 4, 4]));
        let p0 = m.op(body, Op::Binary(Binary::Add), &[sm, eps], (Element::F32, &[32, 4, 4]));
        // First column normalization (dim 1)
        let csum0 = m.reduce(body, p0, &[1], Binary::Add, 0);
        let csum0b = m.op(body, Op::Broadcast { dims: vec![0, 2] }, &[csum0], (Element::F32, &[32, 4, 4]));
        let cden0 = m.op(body, Op::Binary(Binary::Add), &[csum0b, eps], (Element::F32, &[32, 4, 4]));
        let init_m = m.op(body, Op::Binary(Binary::Divide), &[p0, cden0], (Element::F32, &[32, 4, 4]));
        // `Op::While` for `iters - 1 = 3` row+col alternating normalizations
        let zero_i = m.splat(body, Element::S32, &[], 0);
        let cond_b = m.body(&[zero_i, init_m]);
        let [ci, _cm] = m.program.bodies[cond_b].args[..] else { unreachable!() };
        let limit = m.splat(cond_b, Element::S32, &[], 3);
        let lt = m.op(cond_b, Op::Compare(Compare::Lt), &[ci, limit], (Element::Pred, &[]));
        m.program.bodies[cond_b].results = vec![lt];
        let turn_b = m.body(&[zero_i, init_m]);
        let [ti, tm] = m.program.bodies[turn_b].args[..] else { unreachable!() };
        let teps = m.op(turn_b, Op::Constant(Literal { bytes: 1e-6f32.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[32, 4, 4]));
        let rsum = m.reduce(turn_b, tm, &[2], Binary::Add, 0);
        let rsumb = m.op(turn_b, Op::Broadcast { dims: vec![0, 1] }, &[rsum], (Element::F32, &[32, 4, 4]));
        let rden = m.op(turn_b, Op::Binary(Binary::Add), &[rsumb, teps], (Element::F32, &[32, 4, 4]));
        let rm = m.op(turn_b, Op::Binary(Binary::Divide), &[tm, rden], (Element::F32, &[32, 4, 4]));
        let csum = m.reduce(turn_b, rm, &[1], Binary::Add, 0);
        let csumb = m.op(turn_b, Op::Broadcast { dims: vec![0, 2] }, &[csum], (Element::F32, &[32, 4, 4]));
        let cden = m.op(turn_b, Op::Binary(Binary::Add), &[csumb, teps], (Element::F32, &[32, 4, 4]));
        let cm = m.op(turn_b, Op::Binary(Binary::Divide), &[rm, cden], (Element::F32, &[32, 4, 4]));
        let one = m.splat(turn_b, Element::S32, &[], 1);
        let next_i = m.op(turn_b, Op::Binary(Binary::Add), &[ti, one], (Element::S32, &[]));
        m.program.bodies[turn_b].results = vec![next_i, cm];
        let wi = m.like(zero_i);
        let wm = m.like(init_m);
        m.node(body, Op::While { condition: cond_b, body: turn_b }, &[zero_i, init_m], vec![wi, wm]);
        let comp_res_dims: &[u64] = if mode { &[32, 16] } else { &[4, 8, 4, 4] };
        let unflat = m.op(body, Op::Reshape, &[wm], (Element::F32, comp_res_dims));
        m.program.bodies[body].results = vec![unflat];
        let func = m.program.functions.len();
        m.program.functions.push(Function {
            name: "sinkhorn_def".into(), body, params: vec![Param::default()], results: vec![None], spaces: vec![Space::Device],
        });
        let comp_name = if mode { "rime.sinkhorn" } else { "test.while_flat" };
        let comp_out = m.op(
            0,
            Op::Composite(Composite {
                name: comp_name.into(),
                version: 1,
                attrs: if mode {
                    vec![
                        ("dim".into(), Setting::Integer(4)),
                        ("iters".into(), Setting::Integer(4)),
                        ("backward".into(), Setting::Bool(false)),
                        ("eps".into(), Setting::Float(1e-6)),
                    ]
                } else {
                    Vec::new()
                },
                function: func,
            }),
            &[comp_in],
            (Element::F32, comp_res_dims),
        );
        let out = if mode {
            m.op(0, Op::Reshape, &[comp_out], (Element::F32, &[4, 8, 4, 4]))
        } else {
            comp_out
        };
        let mut prog = m.returns(&[out]);
        prog.partitions = 2;
        let mut dims = vec![along(&[]); 4];
        dims[shard_dim] = along(&[dp]);
        prog.functions[0].params[0].sharding = Some(over2(dims.clone()));
        prog.functions[0].results[0] = Some(over2(dims));

        let local = partition(&prog, &Options { partitions: 2, ..Options::default() }, &dev2, false).expect(tag);
        let kept = local.program.bodies[local.program.main().body]
            .nodes
            .iter()
            .any(|n| matches!(&n.op, Op::Composite(c) if c.name == comp_name));
        assert!(kept, "{tag}: {comp_name} must stay whole without take_apart");
        let host = compile(alone(&prog), &Options::default(), &Target::default()).expect("host sinkhorn");
        let dev = compile(prog.clone(), &Options { partitions: 2, ..Options::default() }, &dev2).expect("dev sinkhorn");
        assert!(exchanges(&dev.steps).is_empty(), "{tag}: expected zero exchanges, got {:?}", exchanges(&dev.steps));
        if mode {
            assert_eq!(
                launch_names(&dev),
                vec!["rime.sinkhorn"],
                "{tag}: rime.sinkhorn must stay whole (no take_apart), got {:?}",
                launch_names(&dev)
            );
        }
        run_2gpu_vs_host(&prog, &dev, &host, 207423, 1e-4, tag);
    }

    // 3a. Stateful `Op::While` + `DynamicSlice`/`DynamicUpdateSlice` + captured operand composite
    //     keeps `Role::Each` batch (`B`) and head (`H`) dims intact (no `take_apart`).
    // 3b. Data-dependent `While` condition reading a state tensor bars that tensor so ranks never diverge.
    {
        let build_while_comp = |cond_reads_state: bool| {
            let mut m = Maker::new(207425);
            let x = m.param(Element::F32, &[4, 4, 4, 8]); // [B, T, H, D]
            let body = m.body(&[x]);
            let bx = m.program.bodies[body].args[0];
            let init_s = m.op(body, Op::Constant(Literal { bytes: 0.0f32.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[4, 4, 8]));
            let init_out = m.op(body, Op::Constant(Literal { bytes: 0.0f32.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[4, 4, 4, 8]));
            let z0 = m.splat(body, Element::S32, &[], 0);
            let cond_b = m.body(&[z0, init_s, init_out]);
            let [ci, cs, _co] = m.program.bodies[cond_b].args[..] else { unreachable!() };
            let lim = m.splat(cond_b, Element::S32, &[], 4);
            let lt = m.op(cond_b, Op::Compare(Compare::Lt), &[ci, lim], (Element::Pred, &[]));
            let pred = if cond_reads_state {
                let s_sum = m.reduce(cond_b, cs, &[0, 1, 2], Binary::Add, 0);
                let big = m.op(cond_b, Op::Constant(Literal { bytes: 1e9f32.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[]));
                let ok = m.op(cond_b, Op::Compare(Compare::Lt), &[s_sum, big], (Element::Pred, &[]));
                m.op(cond_b, Op::Binary(Binary::And), &[lt, ok], (Element::Pred, &[]))
            } else {
                lt
            };
            m.program.bodies[cond_b].results = vec![pred];
            let turn_b = m.body(&[z0, init_s, init_out]);
            let [ti, ts, to] = m.program.bodies[turn_b].args[..] else { unreachable!() };
            let tz = m.splat(turn_b, Element::S32, &[], 0);
            let slice = m.op(turn_b, Op::DynamicSlice, &[bx, tz, ti, tz, tz], (Element::F32, &[4, 1, 4, 8]));
            let step_x = m.op(turn_b, Op::Reshape, &[slice], (Element::F32, &[4, 4, 8]));
            let next_s = m.op(turn_b, Op::Binary(Binary::Add), &[ts, step_x], (Element::F32, &[4, 4, 8]));
            let next_row = m.op(turn_b, Op::Reshape, &[next_s], (Element::F32, &[4, 1, 4, 8]));
            let next_o = m.op(turn_b, Op::DynamicUpdateSlice, &[to, next_row, tz, ti, tz, tz], (Element::F32, &[4, 4, 4, 8]));
            let one = m.splat(turn_b, Element::S32, &[], 1);
            let next_i = m.op(turn_b, Op::Binary(Binary::Add), &[ti, one], (Element::S32, &[]));
            m.program.bodies[turn_b].results = vec![next_i, next_s, next_o];
            let wi = m.like(z0);
            let ws = m.like(init_s);
            let wo = m.like(init_out);
            m.node(body, Op::While { condition: cond_b, body: turn_b }, &[z0, init_s, init_out], vec![wi, ws, wo]);
            m.program.bodies[body].results = vec![wo];
            let func = m.program.functions.len();
            m.program.functions.push(Function {
                name: "scan_comp".into(), body, params: vec![Param::default()], results: vec![None], spaces: vec![Space::Device],
            });
            let out = m.op(
                0,
                Op::Composite(Composite { name: "test.scan_comp".into(), version: 1, attrs: Vec::new(), function: func }),
                &[x],
                (Element::F32, &[4, 4, 4, 8]),
            );
            let mut prog = m.returns(&[out]);
            prog.partitions = 2;
            prog.functions[0].params[0].sharding = Some(over2(vec![along(&[dp]), along(&[]), along(&[]), along(&[])]));
            prog.functions[0].results[0] = Some(over2(vec![along(&[dp]), along(&[]), along(&[]), along(&[])]));
            prog
        };
        let clean = build_while_comp(false);
        let local_clean = partition(&clean, &Options { partitions: 2, ..Options::default() }, &dev2, false).expect("part 3a");
        let kept = local_clean.program.bodies[local_clean.program.main().body]
            .nodes
            .iter()
            .any(|n| matches!(&n.op, Op::Composite(c) if c.name == "test.scan_comp"));
        assert!(kept, "counter-only While composite must stay whole without take_apart");
        let host = compile(alone(&clean), &Options::default(), &Target::default()).expect("host 3a");
        let dev = compile(clean.clone(), &Options { partitions: 2, ..Options::default() }, &dev2).expect("dev 3a");
        assert!(exchanges(&dev.steps).is_empty(), "3a: expected zero exchanges");
        run_2gpu_vs_host(&clean, &dev, &host, 207425, 1e-5, "while_clean");

        let data_cond = build_while_comp(true);
        let local_dc = partition(&data_cond, &Options { partitions: 2, ..Options::default() }, &dev2, false).expect("part 3b");
        let kept_dc = local_dc.program.bodies[local_dc.program.main().body]
            .nodes
            .iter()
            .any(|n| matches!(&n.op, Op::Composite(c) if c.name == "test.scan_comp"));
        assert!(!kept_dc, "data-dependent While condition must bar state dim and take composite apart");
        let host_dc = compile(alone(&data_cond), &Options::default(), &Target::default()).expect("host 3b");
        let dev_dc = compile(data_cond.clone(), &Options { partitions: 2, ..Options::default() }, &dev2).expect("dev 3b");
        run_2gpu_vs_host(&data_cond, &dev_dc, &host_dc, 207426, 1e-5, "while_data_cond");
    }

    // 3c. `Op::Case` inside a composite preserves `Role::Each` batch sharding across arms (no `take_apart`).
    {
        let mut m = Maker::new(207429);
        let idx = m.param(Element::S32, &[]);
        let x = m.param(Element::F32, &[4, 8]);
        let body = m.body(&[idx, x]);
        let [bidx, bx] = m.program.bodies[body].args[..] else { unreachable!() };
        let arm0 = m.body(&[]);
        let a0 = m.op(arm0, Op::Binary(Binary::Add), &[bx, bx], (Element::F32, &[4, 8]));
        m.program.bodies[arm0].results = vec![a0];
        let arm1 = m.body(&[]);
        let a1 = m.op(arm1, Op::Binary(Binary::Multiply), &[bx, bx], (Element::F32, &[4, 8]));
        m.program.bodies[arm1].results = vec![a1];
        let c_out = m.op(body, Op::Case { bodies: vec![arm0, arm1] }, &[bidx], (Element::F32, &[4, 8]));
        m.program.bodies[body].results = vec![c_out];
        let func = m.program.functions.len();
        m.program.functions.push(Function {
            name: "case_comp".into(), body, params: vec![Param::default(); 2], results: vec![None], spaces: vec![Space::Device],
        });
        let out = m.op(
            0,
            Op::Composite(Composite { name: "test.case_comp".into(), version: 1, attrs: Vec::new(), function: func }),
            &[idx, x],
            (Element::F32, &[4, 8]),
        );
        let mut prog = m.returns(&[out]);
        prog.partitions = 2;
        prog.functions[0].params[0].sharding = Some(over2(vec![]));
        prog.functions[0].params[1].sharding = Some(over2(vec![along(&[dp]), along(&[])]));
        prog.functions[0].results[0] = Some(over2(vec![along(&[dp]), along(&[])]));
        let local = partition(&prog, &Options { partitions: 2, ..Options::default() }, &dev2, false).expect("part 3c");
        let kept = local.program.bodies[local.program.main().body]
            .nodes
            .iter()
            .any(|n| matches!(&n.op, Op::Composite(c) if c.name == "test.case_comp"));
        assert!(kept, "3c: Case composite must stay whole without take_apart");
        let host = compile(alone(&prog), &Options::default(), &Target::default()).expect("host 3c");
        let dev = compile(prog.clone(), &Options { partitions: 2, ..Options::default() }, &dev2).expect("dev 3c");
        assert!(exchanges(&dev.steps).is_empty(), "3c: expected zero exchanges");
        run_2gpu_vs_host(&prog, &dev, &host, 207429, 1e-5, "case_comp");
    }

    // 4a. Stage 4 `rime.attention` (`bshd`, explicit `heads=4, gqa_ratio=2`) sharded along heads
    //     (TP=2): keeps `rime.attention` whole, scales `heads: 4 -> 2` (keeping `gqa_ratio=2`),
    //     compiles native B200 kernel with zero exchanges, and matches Host.
    {
        let mut m = Maker::new(207427);
        let q = m.param(Element::Bf16, &[2, 64, 4, 64]);
        let k = m.param(Element::Bf16, &[2, 64, 2, 64]);
        let v = m.param(Element::Bf16, &[2, 64, 2, 64]);
        let body = m.body(&[q, k, v]);
        let [bq, bk, bv] = m.program.bodies[body].args[..] else { unreachable!() };
        // Portable GQA causal attention in F32: expand K, V `[2, 64, 2, 64] -> [2, 64, 4, 64]`
        let qf = m.op(body, Op::Convert, &[bq], (Element::F32, &[2, 64, 4, 64]));
        let kf = m.op(body, Op::Convert, &[bk], (Element::F32, &[2, 64, 2, 64]));
        let vf = m.op(body, Op::Convert, &[bv], (Element::F32, &[2, 64, 2, 64]));
        let kb = m.op(body, Op::Broadcast { dims: vec![0, 1, 2, 4] }, &[kf], (Element::F32, &[2, 64, 2, 2, 64]));
        let ke = m.op(body, Op::Reshape, &[kb], (Element::F32, &[2, 64, 4, 64]));
        let vb = m.op(body, Op::Broadcast { dims: vec![0, 1, 2, 4] }, &[vf], (Element::F32, &[2, 64, 2, 2, 64]));
        let ve = m.op(body, Op::Reshape, &[vb], (Element::F32, &[2, 64, 4, 64]));
        // `[B, H, Sq, D]` x `[B, H, Sk, D]` -> `[B, H, Sq, Sk]`
        let scores = m.op(
            body,
            Op::Dot(Dot { batch: vec![(0, 0), (2, 2)], contract: vec![(3, 3)], ..Dot::default() }),
            &[qf, ke],
            (Element::F32, &[2, 4, 64, 64]),
        );
        let sc = m.op(body, Op::Constant(Literal { bytes: 0.125f32.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[2, 4, 64, 64]));
        let scaled = m.op(body, Op::Binary(Binary::Multiply), &[scores, sc], (Element::F32, &[2, 4, 64, 64]));
        let qi = m.op(body, Op::Iota { dim: 2 }, &[], (Element::S32, &[2, 4, 64, 64]));
        let ki = m.op(body, Op::Iota { dim: 3 }, &[], (Element::S32, &[2, 4, 64, 64]));
        let mask = m.op(body, Op::Compare(Compare::Ge), &[qi, ki], (Element::Pred, &[2, 4, 64, 64]));
        let neg_inf = m.op(body, Op::Constant(Literal { bytes: f32::NEG_INFINITY.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[2, 4, 64, 64]));
        let masked = m.op(body, Op::Select, &[mask, scaled, neg_inf], (Element::F32, &[2, 4, 64, 64]));
        let mx = reduce_max(&mut m, body, masked, 3);
        let mxb = m.op(body, Op::Broadcast { dims: vec![0, 1, 2] }, &[mx], (Element::F32, &[2, 4, 64, 64]));
        let diff = m.op(body, Op::Binary(Binary::Subtract), &[masked, mxb], (Element::F32, &[2, 4, 64, 64]));
        let ex = m.op(body, Op::Unary(Unary::Exp), &[diff], (Element::F32, &[2, 4, 64, 64]));
        let sum = m.reduce(body, ex, &[3], Binary::Add, 0);
        let sumb = m.op(body, Op::Broadcast { dims: vec![0, 1, 2] }, &[sum], (Element::F32, &[2, 4, 64, 64]));
        let probs = m.op(body, Op::Binary(Binary::Divide), &[ex, sumb], (Element::F32, &[2, 4, 64, 64]));
        let pv = m.op(
            body,
            Op::Dot(Dot { batch: vec![(0, 0), (1, 2)], contract: vec![(3, 1)], ..Dot::default() }),
            &[probs, ve],
            (Element::F32, &[2, 4, 64, 64]),
        );
        let out_bshd = m.op(body, Op::Transpose { dims: vec![0, 2, 1, 3] }, &[pv], (Element::F32, &[2, 64, 4, 64]));
        let log_sum = m.op(body, Op::Unary(Unary::Log), &[sum], (Element::F32, &[2, 4, 64]));
        let lse = m.op(body, Op::Binary(Binary::Add), &[mx, log_sum], (Element::F32, &[2, 4, 64]));
        m.program.bodies[body].results = vec![out_bshd, lse, mx];
        let func = m.program.functions.len();
        m.program.functions.push(Function {
            name: "attn_gqa_def".into(), body, params: vec![Param::default(); 3], results: vec![None; 3], spaces: vec![Space::Device],
        });
        let (o_v, lse_v, mx_v) = (
            m.value(Element::F32, &[2, 64, 4, 64]),
            m.value(Element::F32, &[2, 4, 64]),
            m.value(Element::F32, &[2, 4, 64]),
        );
        m.node(
            0,
            Op::Composite(Composite {
                name: "rime.attention".into(),
                version: 1,
                attrs: vec![
                    ("direction".into(), Setting::Text("forward".into())),
                    ("layout".into(), Setting::Text("bshd".into())),
                    ("heads".into(), Setting::Integer(4)),
                    ("gqa_ratio".into(), Setting::Integer(2)),
                    ("mask".into(), Setting::Text("causal".into())),
                    ("scale".into(), Setting::Float(0.125)),
                ],
                function: func,
            }),
            &[q, k, v],
            vec![o_v, lse_v, mx_v],
        );
        let mut prog = m.returns(&[o_v]);
        prog.partitions = 2;
        let h_sh = over2(vec![along(&[]), along(&[]), along(&[dp]), along(&[])]);
        prog.functions[0].params[0].sharding = Some(h_sh.clone());
        prog.functions[0].params[1].sharding = Some(h_sh.clone());
        prog.functions[0].params[2].sharding = Some(h_sh.clone());
        prog.functions[0].results[0] = Some(h_sh);

        let local = partition(&prog, &Options { partitions: 2, ..Options::default() }, &dev2, false).expect("part 4a");
        let attn_attrs = local.program.bodies[local.program.main().body]
            .nodes
            .iter()
            .find_map(|n| match &n.op {
                Op::Composite(c) if c.name == "rime.attention" => Some(&c.attrs),
                _ => None,
            })
            .expect("4a: rime.attention must stay whole under TP=2");
        assert!(
            attn_attrs.iter().any(|(k, v)| k == "heads" && matches!(v, Setting::Integer(2))),
            "4a: rime.attention heads must scale 4 -> 2, got {attn_attrs:?}"
        );
        assert!(
            attn_attrs.iter().any(|(k, v)| k == "gqa_ratio" && matches!(v, Setting::Integer(2))),
            "4a: rime.attention gqa_ratio must remain 2, got {attn_attrs:?}"
        );
        let host = compile(alone(&prog), &Options::default(), &Target::default()).expect("host 4a");
        let dev = compile(prog.clone(), &Options { partitions: 2, ..Options::default() }, &dev2).expect("dev 4a");
        assert!(exchanges(&dev.steps).is_empty(), "4a: expected zero exchanges, got {:?}", exchanges(&dev.steps));
        assert_eq!(launch_names(&dev), vec!["rime.attention"], "4a: must emit native rime.attention");
        run_2gpu_vs_host(&prog, &dev, &host, 207427, 2e-2, "attn_bshd_tp2");

        // Colliding invalid pin: global `heads=2` on global `Q=4` heads under TP=2 would match
        // local `Q=2` after sharding, so pre-partition validation must reject it with InvalidArgument.
        let mut bad_tp = prog.clone();
        let bad_tp_body = bad_tp.main().body;
        for node in &mut bad_tp.bodies[bad_tp_body].nodes {
            if let Op::Composite(c) = &mut node.op && c.name == "rime.attention" {
                for (k, v) in &mut c.attrs {
                    if k == "heads" {
                        *v = Setting::Integer(2);
                    }
                }
            }
        }
        let err = compile(bad_tp, &Options { partitions: 2, ..Options::default() }, &dev2)
            .expect_err("4a colliding global heads=2 on Q=4 under TP=2 must fail");
        assert_eq!(err.code, crate::Code::InvalidArgument, "expected InvalidArgument, got {err}");
    }

    // 4b. Flattened `bhsd` `[B*H, S, D]` with `B == H == 2` (`BH = 4`, `heads = 2`) where `H` is
    //     barred (reduced inside) and only `B` is sharded: `heads` must stay `2` (never misread
    //     the surviving `B` factor of size `2` as `H`).
    {
        let mut m = Maker::new(207428);
        let q = m.param(Element::F32, &[4, 8, 8]);
        let body = m.body(&[q]);
        let bq = m.program.bodies[body].args[0];
        let q4 = m.op(body, Op::Reshape, &[bq], (Element::F32, &[2, 2, 8, 8]));
        let hsum = m.reduce(body, q4, &[1], Binary::Add, 0);
        let hb = m.op(body, Op::Broadcast { dims: vec![0, 2, 3] }, &[hsum], (Element::F32, &[2, 2, 8, 8]));
        let out_bhsd = m.op(body, Op::Reshape, &[hb], (Element::F32, &[4, 8, 8]));
        m.program.bodies[body].results = vec![out_bhsd];
        let func = m.program.functions.len();
        m.program.functions.push(Function {
            name: "bhsd_b_eq_h".into(), body, params: vec![Param::default()], results: vec![None], spaces: vec![Space::Device],
        });
        let out = m.op(
            0,
            Op::Composite(Composite {
                name: "rime.attention".into(),
                version: 1,
                attrs: vec![
                    ("direction".into(), Setting::Text("forward".into())),
                    ("layout".into(), Setting::Text("bhsd".into())),
                    ("heads".into(), Setting::Integer(2)),
                ],
                function: func,
            }),
            &[q],
            (Element::F32, &[4, 8, 8]),
        );
        let mut prog = m.returns(&[out]);
        prog.partitions = 2;
        prog.functions[0].params[0].sharding = Some(over2(vec![along(&[dp]), along(&[]), along(&[])]));
        prog.functions[0].results[0] = Some(over2(vec![along(&[dp]), along(&[]), along(&[])]));
        let local = partition(&prog, &Options { partitions: 2, ..Options::default() }, &dev2, false).expect("part 4b");
        let attrs = local.program.bodies[local.program.main().body]
            .nodes
            .iter()
            .find_map(|n| match &n.op {
                Op::Composite(c) if c.name == "rime.attention" => Some(&c.attrs),
                _ => None,
            })
            .expect("4b: bhsd composite must stay whole when only B is sharded");
        assert!(
            attrs.iter().any(|(k, v)| k == "heads" && matches!(v, Setting::Integer(2))),
            "4b: heads must remain 2 when only B is sharded (even when B == H == 2), got {attrs:?}"
        );
    }

    // 4c. Global contract validation: invalid explicit `heads=8` or `gqa_ratio=4` on BSHD
    //     `Q=4, K=2` (both top-level and nested inside an outer composite) plus mismatched
    //     `rime.recurrence_bwd` `num_heads` vs `skip` must fail with typed `Code::InvalidArgument`,
    //     while identical valid controls pass `partition`.
    {
        let dev1 = Target { device: Some(B200), devices: vec![0], ..Target::default() };
        let make_bshd = |attrs: Vec<(String, Setting)>, nested: bool| {
            let mut m = Maker::new(207430);
            let q = m.param(Element::Bf16, &[2, 64, 4, 64]);
            let k = m.param(Element::Bf16, &[2, 64, 2, 64]);
            let v = m.param(Element::Bf16, &[2, 64, 2, 64]);
            let ib = m.body(&[q, k, v]);
            let [ibq, _, _] = m.program.bodies[ib].args[..] else { unreachable!() };
            let io = m.op(ib, Op::Convert, &[ibq], (Element::F32, &[2, 64, 4, 64]));
            m.program.bodies[ib].results = vec![io];
            let ifn = m.program.functions.len();
            m.program.functions.push(Function {
                name: "bshd_contract_inner".into(), body: ib, params: vec![Param::default(); 3], results: vec![None], spaces: vec![Space::Device],
            });
            let out = if nested {
                let ob = m.body(&[q, k, v]);
                let [obq, obk, obv] = m.program.bodies[ob].args[..] else { unreachable!() };
                let oo = m.op(
                    ob,
                    Op::Composite(Composite { name: "rime.attention".into(), version: 1, attrs, function: ifn }),
                    &[obq, obk, obv],
                    (Element::F32, &[2, 64, 4, 64]),
                );
                m.program.bodies[ob].results = vec![oo];
                let ofn = m.program.functions.len();
                m.program.functions.push(Function {
                    name: "bshd_contract_outer".into(), body: ob, params: vec![Param::default(); 3], results: vec![None], spaces: vec![Space::Device],
                });
                m.op(
                    0,
                    Op::Composite(Composite { name: "test.wrap".into(), version: 1, attrs: Vec::new(), function: ofn }),
                    &[q, k, v],
                    (Element::F32, &[2, 64, 4, 64]),
                )
            } else {
                m.op(
                    0,
                    Op::Composite(Composite { name: "rime.attention".into(), version: 1, attrs, function: ifn }),
                    &[q, k, v],
                    (Element::F32, &[2, 64, 4, 64]),
                )
            };
            m.returns(&[out])
        };
        let valid_attrs = vec![
            ("direction".into(), Setting::Text("forward".into())),
            ("layout".into(), Setting::Text("bshd".into())),
            ("heads".into(), Setting::Integer(4)),
            ("gqa_ratio".into(), Setting::Integer(2)),
            ("mask".into(), Setting::Text("causal".into())),
            ("scale".into(), Setting::Float(0.125)),
        ];
        for nested in [false, true] {
            partition(&make_bshd(valid_attrs.clone(), nested), &Options::default(), &dev1, false)
                .expect("valid BSHD control must pass partition");
            for (bad_attr, bad_val) in [("heads", 8i64), ("gqa_ratio", 4i64)] {
                let mut attrs = valid_attrs.clone();
                for (k, v) in &mut attrs {
                    if k == bad_attr {
                        *v = Setting::Integer(bad_val);
                    }
                }
                let err = partition(&make_bshd(attrs, nested), &Options::default(), &dev1, false)
                    .err()
                    .expect("invalid global attr must fail partition");
                assert_eq!(err.code, crate::Code::InvalidArgument, "nested={nested} {bad_attr}={bad_val}: {err}");
            }
        }

        // `rime.recurrence_bwd` `has_skip=true`: `num_heads` must match `skip[H]`.
        let make_rec_bwd = |num_heads: i64| {
            let mut m = Maker::new(207431);
            let q = m.param(Element::F32, &[8, 16, 8]);
            let skip = m.param(Element::F32, &[4]);
            let b = m.body(&[q, skip]);
            let [bq, _bs] = m.program.bodies[b].args[..] else { unreachable!() };
            m.program.bodies[b].results = vec![bq];
            let f = m.program.functions.len();
            m.program.functions.push(Function {
                name: "rec_bwd_skip".into(), body: b, params: vec![Param::default(); 2], results: vec![None], spaces: vec![Space::Device],
            });
            let out = m.op(
                0,
                Op::Composite(Composite {
                    name: "rime.recurrence_bwd".into(),
                    version: 1,
                    attrs: vec![
                        ("decay".into(), Setting::Text("scalar".into())),
                        ("delta_rule".into(), Setting::Bool(false)),
                        ("has_skip".into(), Setting::Bool(true)),
                        ("num_heads".into(), Setting::Integer(num_heads)),
                    ],
                    function: f,
                }),
                &[q, skip],
                (Element::F32, &[8, 16, 8]),
            );
            m.returns(&[out])
        };
        partition(&make_rec_bwd(4), &Options::default(), &dev1, false).expect("valid recurrence_bwd skip control");
        let err = partition(&make_rec_bwd(2), &Options::default(), &dev1, false)
            .err()
            .expect("mismatched recurrence_bwd num_heads=2 vs skip[4] must fail");
        assert_eq!(err.code, crate::Code::InvalidArgument, "expected InvalidArgument, got {err}");
    }

    // 4d. BSHD `direction="delta"` MQA (`Hq=4, Hkv=1`, explicit `heads=4, gqa_ratio=4`) under TP=2
    //     with replicated KV: must scale BOTH `heads: 4 -> 2` and `gqa_ratio: 4 -> 2`, emit native
    //     B200 `rime.attention`, and match Host.
    {
        let mut m = Maker::new(207432);
        let q = m.param(Element::Bf16, &[2, 64, 4, 64]);
        let k = m.param(Element::Bf16, &[2, 64, 1, 64]);
        let v = m.param(Element::Bf16, &[2, 64, 1, 64]);
        let d_o = m.param(Element::Bf16, &[2, 64, 4, 64]);
        let lse = m.param(Element::F32, &[2, 4, 64]);
        let lse_t = m.param(Element::F32, &[2, 4, 64]);
        let o = m.param(Element::Bf16, &[2, 64, 4, 64]);
        let d_in = m.param(Element::F32, &[2, 4, 64]);
        let body = m.body(&[q, k, v, d_o, lse, lse_t, o, d_in]);
        let [bq, bk, bv, bdo, blse, blset, bo, bdin] = m.program.bodies[body].args[..] else { unreachable!() };
        let qf = m.op(body, Op::Convert, &[bq], (Element::F32, &[2, 64, 4, 64]));
        let kf = m.op(body, Op::Convert, &[bk], (Element::F32, &[2, 64, 1, 64]));
        let vf = m.op(body, Op::Convert, &[bv], (Element::F32, &[2, 64, 1, 64]));
        let of = m.op(body, Op::Convert, &[bo], (Element::F32, &[2, 64, 4, 64]));
        let dof = m.op(body, Op::Convert, &[bdo], (Element::F32, &[2, 64, 4, 64]));
        // Link Q, K, V (MQA Hkv=1 broadcast to Hq=4), LSE, lse_tail, and D_in on the shared Hq axis
        // just as Dew's `_surface_delta_f32` walk does, contributing `sum_d(O * dO) + D_in`.
        let kv_sum = m.op(body, Op::Binary(Binary::Add), &[kf, vf], (Element::F32, &[2, 64, 1, 64]));
        let kv_sq = m.op(body, Op::Reshape, &[kv_sum], (Element::F32, &[2, 64, 64]));
        let kv_b = m.op(body, Op::Broadcast { dims: vec![0, 1, 3] }, &[kv_sq], (Element::F32, &[2, 64, 4, 64]));
        let qkv = m.op(body, Op::Binary(Binary::Multiply), &[qf, kv_b], (Element::F32, &[2, 64, 4, 64]));
        let zero4 = m.op(body, Op::Constant(Literal { bytes: 0.0f32.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[2, 64, 4, 64]));
        let qkv0 = m.op(body, Op::Binary(Binary::Multiply), &[qkv, zero4], (Element::F32, &[2, 64, 4, 64]));
        let prod = m.op(body, Op::Binary(Binary::Multiply), &[of, dof], (Element::F32, &[2, 64, 4, 64]));
        let prod_linked = m.op(body, Op::Binary(Binary::Add), &[prod, qkv0], (Element::F32, &[2, 64, 4, 64]));
        let sum_d = m.reduce(body, prod_linked, &[3], Binary::Add, 0);
        let d_base = m.op(body, Op::Transpose { dims: vec![0, 2, 1] }, &[sum_d], (Element::F32, &[2, 4, 64]));
        let lse_sum = m.op(body, Op::Binary(Binary::Add), &[blse, blset], (Element::F32, &[2, 4, 64]));
        let zero3 = m.op(body, Op::Constant(Literal { bytes: 0.0f32.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[2, 4, 64]));
        let lse0 = m.op(body, Op::Binary(Binary::Multiply), &[lse_sum, zero3], (Element::F32, &[2, 4, 64]));
        let d_with_lse = m.op(body, Op::Binary(Binary::Add), &[d_base, lse0], (Element::F32, &[2, 4, 64]));
        let delta_out = m.op(body, Op::Binary(Binary::Add), &[d_with_lse, bdin], (Element::F32, &[2, 4, 64]));
        m.program.bodies[body].results = vec![delta_out];
        let func = m.program.functions.len();
        m.program.functions.push(Function {
            name: "attn_delta_mqa".into(), body, params: vec![Param::default(); 8], results: vec![None], spaces: vec![Space::Device],
        });
        let out = m.op(
            0,
            Op::Composite(Composite {
                name: "rime.attention".into(),
                version: 1,
                attrs: vec![
                    ("direction".into(), Setting::Text("delta".into())),
                    ("layout".into(), Setting::Text("bshd".into())),
                    ("heads".into(), Setting::Integer(4)),
                    ("gqa_ratio".into(), Setting::Integer(4)),
                    ("mask".into(), Setting::Text("causal".into())),
                    ("scale".into(), Setting::Float(0.125)),
                ],
                function: func,
            }),
            &[q, k, v, d_o, lse, lse_t, o, d_in],
            (Element::F32, &[2, 4, 64]),
        );
        let mut prog = m.returns(&[out]);
        prog.partitions = 2;
        let q_sh = over2(vec![along(&[]), along(&[]), along(&[dp]), along(&[])]);
        let kv_rep = over2(vec![along(&[]), along(&[]), along(&[]), along(&[])]);
        let h_sh3 = over2(vec![along(&[]), along(&[dp]), along(&[])]);
        prog.functions[0].params[0].sharding = Some(q_sh.clone());
        prog.functions[0].params[1].sharding = Some(kv_rep.clone());
        prog.functions[0].params[2].sharding = Some(kv_rep);
        prog.functions[0].params[3].sharding = Some(q_sh.clone());
        prog.functions[0].params[4].sharding = Some(h_sh3.clone());
        prog.functions[0].params[5].sharding = Some(h_sh3.clone());
        prog.functions[0].params[6].sharding = Some(q_sh);
        prog.functions[0].params[7].sharding = Some(h_sh3.clone());
        prog.functions[0].results[0] = Some(h_sh3);

        let local = partition(&prog, &Options { partitions: 2, ..Options::default() }, &dev2, false).expect("part 4d");
        let attrs = local.program.bodies[local.program.main().body]
            .nodes
            .iter()
            .find_map(|n| match &n.op {
                Op::Composite(c) if c.name == "rime.attention" => Some(&c.attrs),
                _ => None,
            })
            .expect("4d: delta MQA must stay whole under TP=2");
        assert!(
            attrs.iter().any(|(k, v)| k == "heads" && matches!(v, Setting::Integer(2))),
            "4d: delta heads must scale 4 -> 2, got {attrs:?}"
        );
        assert!(
            attrs.iter().any(|(k, v)| k == "gqa_ratio" && matches!(v, Setting::Integer(2))),
            "4d: delta MQA gqa_ratio must scale 4 -> 2, got {attrs:?}"
        );
        let host = compile(alone(&prog), &Options::default(), &Target::default()).expect("host 4d");
        let dev = compile(prog.clone(), &Options { partitions: 2, ..Options::default() }, &dev2).expect("dev 4d");
        assert!(exchanges(&dev.steps).is_empty(), "4d: expected zero exchanges");
        assert_eq!(launch_names(&dev), vec!["rime.attention"], "4d: must emit native rime.attention delta");
        run_2gpu_vs_host(&prog, &dev, &host, 207432, 2e-2, "attn_delta_mqa_tp2");

        // Colliding invalid pin: global `gqa_ratio=2` on global `Hq=4, Hkv=1` (true ratio 4) would
        // accidentally match local `2/1 = 2` under TP=2; pre-partition validation must reject it.
        let mut bad_gqa = prog.clone();
        let bad_gqa_body = bad_gqa.main().body;
        for node in &mut bad_gqa.bodies[bad_gqa_body].nodes {
            if let Op::Composite(c) = &mut node.op && c.name == "rime.attention" {
                for (k, v) in &mut c.attrs {
                    if k == "gqa_ratio" {
                        *v = Setting::Integer(2);
                    }
                }
            }
        }
        let err = compile(bad_gqa, &Options { partitions: 2, ..Options::default() }, &dev2)
            .expect_err("4d colliding global gqa_ratio=2 on Hq=4,Hkv=1 under TP=2 must fail");
        assert_eq!(err.code, crate::Code::InvalidArgument, "expected InvalidArgument, got {err}");
    }

    // 4e. Ordinary unsplit flattened `bhsd` `rime.attention` (`BH=8, heads=4`, `B=2`) under DP=2
    //     where the portable body never reshapes `[8]` into `[2, 4]`: derives `[B=2, H=4]`, keeps
    //     `rime.attention` whole with `heads=4` and native B200 kernel (zero `take_apart`).
    {
        let mut m = Maker::new(207433);
        let q = m.param(Element::Bf16, &[8, 64, 64]);
        let k = m.param(Element::Bf16, &[8, 64, 64]);
        let v = m.param(Element::Bf16, &[8, 64, 64]);
        let body = m.body(&[q, k, v]);
        let [bq, bk, bv] = m.program.bodies[body].args[..] else { unreachable!() };
        let qf = m.op(body, Op::Convert, &[bq], (Element::F32, &[8, 64, 64]));
        let kf = m.op(body, Op::Convert, &[bk], (Element::F32, &[8, 64, 64]));
        let vf = m.op(body, Op::Convert, &[bv], (Element::F32, &[8, 64, 64]));
        let scores = m.op(
            body,
            Op::Dot(Dot { batch: vec![(0, 0)], contract: vec![(2, 2)], ..Dot::default() }),
            &[qf, kf],
            (Element::F32, &[8, 64, 64]),
        );
        let sc = m.op(body, Op::Constant(Literal { bytes: 0.125f32.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[8, 64, 64]));
        let scaled = m.op(body, Op::Binary(Binary::Multiply), &[scores, sc], (Element::F32, &[8, 64, 64]));
        let qi = m.op(body, Op::Iota { dim: 1 }, &[], (Element::S32, &[8, 64, 64]));
        let ki = m.op(body, Op::Iota { dim: 2 }, &[], (Element::S32, &[8, 64, 64]));
        let mask = m.op(body, Op::Compare(Compare::Ge), &[qi, ki], (Element::Pred, &[8, 64, 64]));
        let neg_inf = m.op(body, Op::Constant(Literal { bytes: f32::NEG_INFINITY.to_le_bytes().to_vec(), splat: true }), &[], (Element::F32, &[8, 64, 64]));
        let masked = m.op(body, Op::Select, &[mask, scaled, neg_inf], (Element::F32, &[8, 64, 64]));
        let mx = reduce_max(&mut m, body, masked, 2);
        let mxb = m.op(body, Op::Broadcast { dims: vec![0, 1] }, &[mx], (Element::F32, &[8, 64, 64]));
        let diff = m.op(body, Op::Binary(Binary::Subtract), &[masked, mxb], (Element::F32, &[8, 64, 64]));
        let ex = m.op(body, Op::Unary(Unary::Exp), &[diff], (Element::F32, &[8, 64, 64]));
        let sum = m.reduce(body, ex, &[2], Binary::Add, 0);
        let sumb = m.op(body, Op::Broadcast { dims: vec![0, 1] }, &[sum], (Element::F32, &[8, 64, 64]));
        let probs = m.op(body, Op::Binary(Binary::Divide), &[ex, sumb], (Element::F32, &[8, 64, 64]));
        let pv = m.op(
            body,
            Op::Dot(Dot { batch: vec![(0, 0)], contract: vec![(2, 1)], ..Dot::default() }),
            &[probs, vf],
            (Element::F32, &[8, 64, 64]),
        );
        let log_sum = m.op(body, Op::Unary(Unary::Log), &[sum], (Element::F32, &[8, 64]));
        let lse = m.op(body, Op::Binary(Binary::Add), &[mx, log_sum], (Element::F32, &[8, 64]));
        m.program.bodies[body].results = vec![pv, lse, mx];
        let func = m.program.functions.len();
        m.program.functions.push(Function {
            name: "attn_bhsd_unsplit".into(), body, params: vec![Param::default(); 3], results: vec![None; 3], spaces: vec![Space::Device],
        });
        let (o_v, lse_v, mx_v) = (
            m.value(Element::F32, &[8, 64, 64]),
            m.value(Element::F32, &[8, 64]),
            m.value(Element::F32, &[8, 64]),
        );
        m.node(
            0,
            Op::Composite(Composite {
                name: "rime.attention".into(),
                version: 1,
                attrs: vec![
                    ("direction".into(), Setting::Text("forward".into())),
                    ("heads".into(), Setting::Integer(4)),
                    ("mask".into(), Setting::Text("causal".into())),
                    ("scale".into(), Setting::Float(0.125)),
                ],
                function: func,
            }),
            &[q, k, v],
            vec![o_v, lse_v, mx_v],
        );
        let mut prog = m.returns(&[o_v]);
        prog.partitions = 2;
        let bh_sh = over2(vec![along(&[dp]), along(&[]), along(&[])]);
        prog.functions[0].params[0].sharding = Some(bh_sh.clone());
        prog.functions[0].params[1].sharding = Some(bh_sh.clone());
        prog.functions[0].params[2].sharding = Some(bh_sh.clone());
        prog.functions[0].results[0] = Some(bh_sh);

        let local = partition(&prog, &Options { partitions: 2, ..Options::default() }, &dev2, false).expect("part 4e");
        let attrs = local.program.bodies[local.program.main().body]
            .nodes
            .iter()
            .find_map(|n| match &n.op {
                Op::Composite(c) if c.name == "rime.attention" => Some(&c.attrs),
                _ => None,
            })
            .expect("4e: unsplit BH=8 heads=4 DP=2 must stay whole without take_apart");
        assert!(
            attrs.iter().any(|(k, v)| k == "heads" && matches!(v, Setting::Integer(4))),
            "4e: heads must stay 4 under DP=2, got {attrs:?}"
        );
        let host = compile(alone(&prog), &Options::default(), &Target::default()).expect("host 4e");
        let dev = compile(prog.clone(), &Options { partitions: 2, ..Options::default() }, &dev2).expect("dev 4e");
        assert!(exchanges(&dev.steps).is_empty(), "4e: expected zero exchanges");
        assert_eq!(launch_names(&dev), vec!["rime.attention"], "4e: must emit native rime.attention");
        run_2gpu_vs_host(&prog, &dev, &host, 207433, 2e-2, "attn_bhsd_unsplit_dp2");
    }

    // 4f. Omitted-layout `rime.attention_decode_direct` is always rank-4 BSHD (`Q: [B=2, 1, H=8, D]`):
    //     explicit `heads=8` must NOT bar batch `B=2` under DP=2 (stays whole with `heads=8`).
    {
        let mut m = Maker::new(207434);
        let q = m.param(Element::Bf16, &[2, 1, 8, 64]);
        let body = m.body(&[q]);
        let bq = m.program.bodies[body].args[0];
        let out_b = m.op(body, Op::Convert, &[bq], (Element::F32, &[2, 1, 8, 64]));
        m.program.bodies[body].results = vec![out_b];
        let func = m.program.functions.len();
        m.program.functions.push(Function {
            name: "decode_omitted_layout".into(), body, params: vec![Param::default()], results: vec![None], spaces: vec![Space::Device],
        });
        let out = m.op(
            0,
            Op::Composite(Composite {
                name: "rime.attention_decode_direct".into(),
                version: 1,
                attrs: vec![("heads".into(), Setting::Integer(8))],
                function: func,
            }),
            &[q],
            (Element::F32, &[2, 1, 8, 64]),
        );
        let mut prog = m.returns(&[out]);
        prog.partitions = 2;
        let dp_sh = over2(vec![along(&[dp]), along(&[]), along(&[]), along(&[])]);
        prog.functions[0].params[0].sharding = Some(dp_sh.clone());
        prog.functions[0].results[0] = Some(dp_sh);
        let local = partition(&prog, &Options { partitions: 2, ..Options::default() }, &dev2, false).expect("part 4f");
        let attrs = local.program.bodies[local.program.main().body]
            .nodes
            .iter()
            .find_map(|n| match &n.op {
                Op::Composite(c) if c.name == "rime.attention_decode_direct" => Some(&c.attrs),
                _ => None,
            })
            .expect("4f: decode_direct with omitted layout and heads=8 must keep batch unbarred under DP=2");
        assert!(
            attrs.iter().any(|(k, v)| k == "heads" && matches!(v, Setting::Integer(8))),
            "4f: decode_direct heads must stay 8 under DP=2, got {attrs:?}"
        );
    }
}

/// Verifies origin preservation in `copy_in` and unified decode head-count validation:
/// 1. `copy_in` preserves `Origin` (source/remat provenance and checkpoint labels) across retained
///    composite loop bodies under multi-GPU partitioning so `cost_analysis()` keeps `model_flops`
///    and checkpoint labels intact after inlining.
/// 2. Unified BSHD decode head validation declines mismatched `heads=8` on `Q [2, 1, 16, 128]`
///    with typed `Code::InvalidArgument` while accepting `heads=16`.
#[test]
fn composite_while_copy_in_preserves_origins_and_decode_heads_contract() {
    use crate::program::Origin;
    let dev2 = Target { device: Some(B200), devices: vec![0, 1], ..Target::default() };
    let dp = Axis { stride: 1, size: 2 };
    let over2 = |dims: Vec<Dim>| Sharding { devices: vec![0, 1], dims, ..Sharding::default() };

    // 1. Counted `Op::While` (3 turns) inside a retained `Op::Composite` holding a named BF16
    //    projection with shared weight carried as loop state, batch sharded across 2 GPUs.
    for (remat, expected_model_flops) in [(false, 3.0 * 2.0 * 16.0 * 16.0 * 16.0), (true, 0.0)] {
        let mut m = Maker::new(19020);
        let x = m.param(Element::Bf16, &[32, 16]);
        let w = m.param(Element::Bf16, &[16, 16]);
        let comp_body = m.body(&[x, w]);
        let [cx, cw] = m.program.bodies[comp_body].args[..] else { unreachable!() };
        let zero_i = m.op(
            comp_body,
            Op::Constant(Literal { bytes: 0i32.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::S32, &[]),
        );
        let cond = m.body(&[zero_i, cx, cw]);
        let ci = m.program.bodies[cond].args[0];
        let lim = m.op(
            cond,
            Op::Constant(Literal { bytes: 3i32.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::S32, &[]),
        );
        let more = m.op(cond, Op::Compare(Compare::Lt), &[ci, lim], (Element::Pred, &[]));
        m.program.bodies[cond].results = vec![more];

        let turn = m.body(&[zero_i, cx, cw]);
        let [ti, tx, tw] = m.program.bodies[turn].args[..] else { unreachable!() };
        let one = m.op(
            turn,
            Op::Constant(Literal { bytes: 1i32.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::S32, &[]),
        );
        let next_i = m.op(turn, Op::Binary(Binary::Add), &[ti, one], (Element::S32, &[]));
        let proj = m.op(
            turn,
            Op::Dot(Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() }),
            &[tx, tw],
            (Element::Bf16, &[32, 16]),
        );
        m.program.origins.insert(
            proj,
            Origin {
                name: Some(if remat { "jit(step)/rematted_computation/proj".into() } else { "jit(step)/proj".into() }),
                source: Some(("proj.py".into(), 42)),
                names: vec!["loop_proj".into()],
            },
        );
        m.program.bodies[turn].results = vec![next_i, proj, tw];
        let wi = m.value(Element::S32, &[]);
        let wx = m.value(Element::Bf16, &[32, 16]);
        let ww = m.value(Element::Bf16, &[16, 16]);
        m.node(comp_body, Op::While { condition: cond, body: turn }, &[zero_i, cx, cw], vec![wi, wx, ww]);
        m.program.bodies[comp_body].results = vec![wx];

        let func = m.program.functions.len();
        m.program.functions.push(Function {
            name: "test.counted_proj_loop".into(),
            body: comp_body,
            params: vec![Param::default(); 2],
            results: vec![None],
            spaces: vec![Space::Device],
        });
        let out = m.op(
            0,
            Op::Composite(Composite {
                name: "test.counted_proj_loop".into(),
                version: 1,
                attrs: Vec::new(),
                function: func,
            }),
            &[x, w],
            (Element::Bf16, &[32, 16]),
        );
        let mut prog = m.returns(&[out]);
        prog.partitions = 2;
        let dp_sh = over2(vec![along(&[dp]), along(&[])]);
        let rep_sh = over2(vec![along(&[]), along(&[])]);
        prog.functions[0].params[0].sharding = Some(dp_sh.clone());
        prog.functions[0].params[1].sharding = Some(rep_sh);
        prog.functions[0].results[0] = Some(dp_sh);

        let local = partition(&prog, &Options { partitions: 2, ..Options::default() }, &dev2, false)
            .expect("partition retained composite loop");
        assert!(
            local.program.origins.values().any(|o| o.names.iter().any(|n| n == "loop_proj")),
            "copy_in must preserve checkpoint label `loop_proj` inside retained composite loop"
        );
        let dev = compile(prog, &Options { partitions: 2, ..Options::default() }, &dev2)
            .expect("compile retained composite loop");
        let cost = crate::plan::cost_analysis(&dev);
        assert_eq!(
            cost.model_flops,
            Some(expected_model_flops),
            "copy_in must preserve remat={remat} origin into cost_analysis().model_flops, got {cost:?}"
        );
    }

    // 2. Unified decode head contract: valid `heads=16` passes, while mismatched `heads=8` and
    //    malformed/negative `heads=-4` or non-integer `heads="bad"` fail with InvalidArgument
    //    before `take_apart`.
    let make_decode = |heads_val: Setting| {
        let mut m = Maker::new(19021);
        let q = m.param(Element::Bf16, &[2, 1, 16, 128]);
        let body = m.body(&[q]);
        let bq = m.program.bodies[body].args[0];
        m.program.bodies[body].results = vec![bq];
        let f = m.program.functions.len();
        m.program.functions.push(Function {
            name: "decode_heads_contract".into(),
            body,
            params: vec![Param::default()],
            results: vec![None],
            spaces: vec![Space::Device],
        });
        let out = m.op(
            0,
            Op::Composite(Composite {
                name: "rime.attention_decode_direct".into(),
                version: 1,
                attrs: vec![("heads".into(), heads_val)],
                function: f,
            }),
            &[q],
            (Element::Bf16, &[2, 1, 16, 128]),
        );
        let mut prog = m.returns(&[out]);
        prog.partitions = 2;
        prog
    };
    partition(&make_decode(Setting::Integer(16)), &Options { partitions: 2, ..Options::default() }, &dev2, false)
        .expect("decode_direct heads=16 matching Q[2]=16 must pass");
    for bad in [Setting::Integer(8), Setting::Integer(-4), Setting::Text("bad".into())] {
        let err = partition(&make_decode(bad.clone()), &Options { partitions: 2, ..Options::default() }, &dev2, false)
            .err()
            .unwrap_or_else(|| panic!("decode_direct heads={bad:?} must fail before take_apart"));
        assert_eq!(err.code, crate::Code::InvalidArgument);
    }
}

/// Multi-operand `Op::Barrier` carries each operand's sharding and unreduced shares independently
/// (both top-level and inside a retained `Op::Composite`), `ahead::share` orders collectives EDF
/// so future-layer prefetches do not head-of-line block urgent small collectives while data-ready
/// collectives fire ASAP, and loop-carried / zero-seeded `RaggedAllToAll` updates in place.
#[test]
fn multi_operand_barrier_edf_collectives_and_inplace_ragged_updates() {
    let dev2 = Target {
        device: Some(rime_xla::wire::DeviceTarget { sm_count: 148, ..B200 }),
        devices: vec![0, 1],
        peers: [(0, 1), (1, 0)].into_iter().collect(),
        ..Target::default()
    };
    let dp = Axis { stride: 1, size: 2 };
    let over2 = |dims: Vec<Dim>| Sharding { devices: vec![0, 1], dims, ..Sharding::default() };
    let unreduced2 = |dims: Vec<Dim>| Sharding {
        devices: vec![0, 1],
        dims,
        unreduced: vec![dp],
        ..Sharding::default()
    };
    let sh0 = over2(vec![along(&[dp]), along(&[])]);
    let sh1 = over2(vec![along(&[]), along(&[dp])]);
    let rep = over2(vec![along(&[]), along(&[])]);

    // 1. Multi-operand `Op::Barrier` over 3 independently sharded tensors + 1 unreduced partial
    //    sum from a folded dot must keep all 4 operands sharded/unreduced with 0 AllGathers and
    //    0 premature AllReduces across the barrier, matching single-device semantics bit-exactly.
    {
        let mut m = Maker::new(207320);
        let x0 = m.param(Element::S32, &[8, 16]);
        let x1 = m.param(Element::S32, &[8, 16]);
        let x2 = m.param(Element::S32, &[16, 8]);
        let a = m.param(Element::S32, &[4, 8]);
        let b = m.param(Element::S32, &[8, 4]);
        let part_sum = m.op(
            0,
            Op::Dot(Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() }),
            &[a, b],
            (Element::S32, &[4, 4]),
        );
        let b0 = m.value(Element::S32, &[8, 16]);
        let b1 = m.value(Element::S32, &[8, 16]);
        let b2 = m.value(Element::S32, &[16, 8]);
        let b3 = m.value(Element::S32, &[4, 4]);
        m.node(0, Op::Barrier, &[x0, x1, x2, part_sum], vec![b0, b1, b2, b3]);
        let y0 = m.op(0, Op::Binary(Binary::Add), &[b0, b1], (Element::S32, &[8, 16]));
        let y2 = m.op(0, Op::Unary(Unary::Negate), &[b2], (Element::S32, &[16, 8]));
        let mut prog = m.returns(&[y0, y2, b3]);
        prog.partitions = 2;
        prog.functions[0].params[0].sharding = Some(sh0.clone());
        prog.functions[0].params[1].sharding = Some(sh0.clone());
        prog.functions[0].params[2].sharding = Some(sh1.clone());
        prog.functions[0].params[3].sharding = Some(sh1.clone());
        prog.functions[0].params[4].sharding = Some(sh0.clone());
        prog.functions[0].results[0] = Some(sh0.clone());
        prog.functions[0].results[1] = Some(sh1.clone());
        prog.functions[0].results[2] = Some(unreduced2(vec![along(&[]), along(&[])]));

        let opts = Options { partitions: 2, ..Options::default() };
        let dev = compile(prog.clone(), &opts, &dev2).expect("compile multi-operand barrier");
        assert!(
            exchanges(&dev.steps).is_empty(),
            "multi-operand barrier must preserve independent shardings + unreduced shares with 0 exchanges, got {:?}",
            exchanges(&dev.steps)
        );
        // Verify bit-exact 1-device vs 2-device parity on the 3 sharded outputs (and reduced sum).
        let mut prog_checked = prog.clone();
        prog_checked.functions[0].results[2] = Some(rep.clone());
        let reduced_dev = check(&prog_checked, &opts, &mut m, "multi_operand_barrier");
        assert_eq!(
            exchanges(&reduced_dev.steps),
            vec![Kind::AllReduce(Binary::Add)],
            "only the final AllReduce for replicated output 2 may remain; 0 AllGathers across barrier"
        );
    }

    // 2. Multi-operand `Op::Barrier` inside a retained `Op::Composite` keeps both operands sharded
    //    without forcing `take_apart`.
    {
        let mut m = Maker::new(207321);
        let x0 = m.param(Element::F32, &[8, 16]);
        let x1 = m.param(Element::F32, &[8, 16]);
        let cbody = m.body(&[x0, x1]);
        let [cx0, cx1] = m.program.bodies[cbody].args[..] else { unreachable!() };
        let cb0 = m.value(Element::F32, &[8, 16]);
        let cb1 = m.value(Element::F32, &[8, 16]);
        m.node(cbody, Op::Barrier, &[cx0, cx1], vec![cb0, cb1]);
        let csum = m.op(cbody, Op::Binary(Binary::Add), &[cb0, cb1], (Element::F32, &[8, 16]));
        m.program.bodies[cbody].results = vec![csum];
        let func = m.program.functions.len();
        m.program.functions.push(Function {
            name: "test.barrier_pair".into(),
            body: cbody,
            params: vec![Param::default(); 2],
            results: vec![None],
            spaces: vec![Space::Device],
        });
        let out = m.op(
            0,
            Op::Composite(Composite {
                name: "test.barrier_pair".into(),
                version: 1,
                attrs: Vec::new(),
                function: func,
            }),
            &[x0, x1],
            (Element::F32, &[8, 16]),
        );
        let mut prog = m.returns(&[out]);
        prog.partitions = 2;
        prog.functions[0].params[0].sharding = Some(sh0.clone());
        prog.functions[0].params[1].sharding = Some(sh0.clone());
        prog.functions[0].results[0] = Some(sh0.clone());
        let local = partition(&prog, &Options { partitions: 2, ..Options::default() }, &dev2, false)
            .expect("composite with multi-operand barrier");
        assert!(
            local.program.bodies[local.program.main().body]
                .nodes
                .iter()
                .any(|n| matches!(&n.op, Op::Composite(c) if c.name == "test.barrier_pair")),
            "multi-operand barrier inside composite must stay whole without take_apart"
        );
    }

    // 3. EDF collective ordering (`ahead::share`): a huge independent AllGather (needed late after
    //    several heavy GEMMs) declared BEFORE an urgent tiny AllGather (needed immediately) must
    //    yield the link to the urgent tiny AllGather and overlap behind the intervening GEMMs.
    {
        let mut m = Maker::new(207322);
        let huge_w = m.param(Element::Bf16, &[4096, 2048]);
        let tiny_w = m.param(Element::Bf16, &[256, 256]);
        let x = m.param(Element::Bf16, &[2048, 256]);
        let h_work = m.param(Element::Bf16, &[2048, 2048]);
        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
        // Declare `huge_w` AllGather constraint BEFORE `tiny_w` AllGather constraint.
        let huge_rep = m.op(0, Op::Constrain(rep.clone()), &[huge_w], (Element::Bf16, &[4096, 2048]));
        let tiny_rep = m.op(0, Op::Constrain(rep.clone()), &[tiny_w], (Element::Bf16, &[256, 256]));
        // Urgent consumer uses `tiny_rep` immediately, then runs 3 heavy GEMMs (`h_work`) before
        // finally consuming `huge_rep`.
        let mut cur = m.op(0, Op::Dot(dot.clone()), &[x, tiny_rep], (Element::Bf16, &[2048, 256]));
        let mut mid = m.op(0, Op::Dot(dot.clone()), &[h_work, h_work], (Element::Bf16, &[2048, 2048]));
        for _ in 0..3 {
            mid = m.op(0, Op::Dot(dot.clone()), &[mid, h_work], (Element::Bf16, &[2048, 2048]));
        }
        cur = m.op(0, Op::Dot(dot.clone()), &[mid, cur], (Element::Bf16, &[2048, 256]));
        let final_out = m.op(0, Op::Dot(dot), &[huge_rep, mid], (Element::Bf16, &[4096, 2048]));
        let mut prog = m.returns(&[cur, final_out]);
        prog.partitions = 2;
        prog.functions[0].params[0].sharding = Some(sh0.clone());
        prog.functions[0].params[1].sharding = Some(sh0.clone());
        prog.functions[0].params[2].sharding = Some(rep.clone());
        prog.functions[0].params[3].sharding = Some(rep.clone());
        prog.functions[0].results[0] = Some(rep.clone());
        prog.functions[0].results[1] = Some(rep.clone());

        let compiled = compile(prog, &Options { partitions: 2, ..Options::default() }, &dev2)
            .expect("compile EDF collective test");
        let speeds = Speeds::of(&dev2, &[]);
        let (waits, longest) = exposed(&compiled.steps, &compiled.tensors, &speeds);
        assert!(
            waits < 0.25 * longest,
            "urgent tiny AllGather must not be head-of-line blocked by late huge AllGather: exposed={waits:.6}s vs longest={longest:.6}s"
        );
        // `serial_compute` must keep collectives concurrent with compute: the two initial
        // AllGathers wait only on each other (network link), never on unrelated compute GEMMs.
        let root_plan = compiled.schedule.for_rank(0).unwrap().last().unwrap();
        let exch_ops: Vec<usize> = compiled
            .steps
            .iter()
            .enumerate()
            .filter_map(|(i, s)| matches!(s.action, Action::Exchange(..) | Action::Peer(..)).then_some(i))
            .collect();
        assert_eq!(exch_ops.len(), 2, "expected both AllGathers in EDF test");
        assert!(
            root_plan.local.waits[exch_ops[0]].is_empty(),
            "first AllGather must not wait on compute under serial_compute: {:?}",
            root_plan.local.waits[exch_ops[0]]
        );
        assert_eq!(
            root_plan.local.waits[exch_ops[1]],
            vec![exch_ops[0]],
            "second AllGather must wait only on the first AllGather, not on intervening compute GEMMs"
        );
    }

    let build_ragged_manual = |seed_rng: u64,
                               rows: usize,
                               cols: usize,
                               alias_seed: bool,
                               body_fn: &dyn Fn(&mut Maker, usize, [Value; 6]) -> Value|
     -> Program {
        let mut m = Maker::new(seed_rng);
        let x = m.param(Element::S32, &[2 * rows as u64, cols as u64]);
        let seed_in = m.param(Element::S32, &[2 * rows as u64, cols as u64]);
        let [starts, sizes, lands, recvs] = [0; 4].map(|_| m.param(Element::S32, &[4]));
        let parts = [
            m.value(Element::S32, &[rows as u64, cols as u64]),
            m.value(Element::S32, &[rows as u64, cols as u64]),
            m.value(Element::S32, &[2]),
            m.value(Element::S32, &[2]),
            m.value(Element::S32, &[2]),
            m.value(Element::S32, &[2]),
        ];
        let manual = m.body(&parts);
        let args: [Value; 6] = m.program.bodies[manual].args.clone().try_into().unwrap();
        let res = body_fn(&mut m, manual, args);
        m.program.bodies[manual].results = vec![res];
        let dp_slice = [dp];
        let split = |rank: usize| Sharding {
            devices: Vec::new(),
            dims: (0..rank).map(|d| along(if d == 0 { &dp_slice[..] } else { &[][..] })).collect(),
            ..Sharding::default()
        };
        let out = m.op(
            0,
            Op::Manual {
                body: manual,
                inputs: [2, 2, 1, 1, 1, 1].map(split).to_vec(),
                outputs: vec![split(2)],
                manual: vec![dp],
            },
            &[x, seed_in, starts, sizes, lands, recvs],
            (Element::S32, &[2 * rows as u64, cols as u64]),
        );
        let mut prog = m.returns(&[out]);
        prog.partitions = 2;
        for (p, r) in prog.functions[0].params.iter_mut().zip([2, 2, 1, 1, 1, 1]) {
            p.sharding = Some(split(r));
        }
        if alias_seed {
            prog.functions[0].params[1].alias = Some(0);
        }
        prog.functions[0].results[0] = Some(split(2));
        prog
    };

    // 4. Loop-carried `RaggedAllToAll` accumulator + zero-seeded `RaggedAllToAll` update in place:
    //    verify 0 `Action::Copy` steps, 1 direct `Action::Zero`, exact `reads[1] == writes[0]`
    //    aliasing on both `RaggedAllToAll` steps, and bit-exact 2-device execution on a partial
    //    landing where untouched rows preserve their prior non-zero values across turns.
    {
        let (rows, cols) = (8usize, 4usize);
        let prog = build_ragged_manual(207323, rows, cols, false, &|m, manual, [mx, mseed, ms, msz, ml, mr]| {
            let z0 = m.splat(manual, Element::S32, &[], 0);
            // Copy `mseed` into a private workspace accumulator (`mseed + 0`) so it is not caller-given.
            let zero_seed = m.splat(manual, Element::S32, &[rows as u64, cols as u64], 0);
            let init_acc = m.op(manual, Op::Binary(Binary::Add), &[mseed, zero_seed], (Element::S32, &[rows as u64, cols as u64]));
            let cond = m.body(&[z0, init_acc]);
            let [ci, _] = m.program.bodies[cond].args[..] else { unreachable!() };
            let lim = m.splat(cond, Element::S32, &[], 2);
            let more = m.op(cond, Op::Compare(Compare::Lt), &[ci, lim], (Element::Pred, &[]));
            m.program.bodies[cond].results = vec![more];

            let turn = m.body(&[z0, init_acc]);
            let [ti, tacc] = m.program.bodies[turn].args[..] else { unreachable!() };
            let ragged = Exchange { kind: Kind::RaggedAllToAll, groups: vec![vec![0, 1]] };
            let zero_tmp = m.splat(turn, Element::S32, &[rows as u64, cols as u64], 0);
            let staged = m.op(
                turn,
                Op::Exchange(ragged.clone()),
                &[mx, zero_tmp, ms, msz, ml, mr],
                (Element::S32, &[rows as u64, cols as u64]),
            );
            let next_acc = m.op(
                turn,
                Op::Exchange(ragged),
                &[staged, tacc, ms, msz, ml, mr],
                (Element::S32, &[rows as u64, cols as u64]),
            );
            let one = m.splat(turn, Element::S32, &[], 1);
            let next_i = m.op(turn, Op::Binary(Binary::Add), &[ti, one], (Element::S32, &[]));
            m.program.bodies[turn].results = vec![next_i, next_acc];

            let wi = m.value(Element::S32, &[]);
            let wacc = m.value(Element::S32, &[rows as u64, cols as u64]);
            m.node(manual, Op::While { condition: cond, body: turn }, &[z0, init_acc], vec![wi, wacc]);
            // Consume `wacc` after the loop so it stays a workspace loop accumulator (not caller-given).
            m.op(manual, Op::Unary(Unary::Negate), &[wacc], (Element::S32, &[rows as u64, cols as u64]))
        });
        let opts = Options { partitions: 2, ..Options::default() };
        let dev = compile(prog.clone(), &opts, &dev2)
            .expect("compile in-place RaggedAllToAll loop");
        let loop_steps = dev
            .steps
            .iter()
            .find_map(|s| match &s.action {
                Action::Loop { steps, .. } => Some(steps),
                _ => None,
            })
            .expect("counted RaggedAllToAll loop");
        let copies = loop_steps.iter().filter(|s| matches!(s.action, Action::Copy)).count();
        let zeros = loop_steps.iter().filter(|s| matches!(s.action, Action::Zero)).count();
        assert_eq!(copies, 0, "in-place RaggedAllToAll loop must emit 0 Action::Copy steps, got {loop_steps:#?}");
        assert_eq!(zeros, 1, "single-use zero-seeded RaggedAllToAll must lower to 1 direct Action::Zero");
        let ragged_steps: Vec<&Step> = loop_steps
            .iter()
            .filter(|s| {
                matches!(
                    &s.action,
                    Action::Exchange(what, _) | Action::Peer(what, _) if what.kind == Kind::RaggedAllToAll
                )
            })
            .collect();
        assert_eq!(ragged_steps.len(), 2, "expected both RaggedAllToAll steps in loop body");
        for (i, step) in ragged_steps.iter().enumerate() {
            assert_eq!(
                step.reads[1], step.writes[0],
                "RaggedAllToAll step {i} must alias output operand reads[1] to writes[0] in place"
            );
        }

        // Execute partial landing across 2 devices: rank 0 sends 1 row to rank 0 (@ row 2) & 2 rows
        // to rank 1 (@ row 3), rank 1 sends 2 rows to rank 0 (@ row 5) & 1 row to rank 1 (@ row 1),
        // leaving rows {0,1,3,4,7} on rank 0 and {0,2,5,6,7} on rank 1 untouched from `seed_acc`.
        let words = |v: Vec<i32>| -> Vec<u8> { v.into_iter().flat_map(i32::to_le_bytes).collect() };
        let mk_grid = |base: i32| -> Vec<i32> {
            (0..2 * rows)
                .flat_map(|r| (0..cols).map(move |c| base + (r as i32) * 10 + (c as i32)))
                .collect()
        };
        let x_vals = mk_grid(100);
        let seed_vals = mk_grid(500);
        let per_dev = |d: usize| -> Vec<Vec<u8>> {
            let x_slice = x_vals[d * rows * cols..(d + 1) * rows * cols].to_vec();
            let s_slice = seed_vals[d * rows * cols..(d + 1) * rows * cols].to_vec();
            let (st, sz, ln, rc) = if d == 0 {
                (vec![1, 3], vec![1, 2], vec![2, 3], vec![1, 2])
            } else {
                (vec![0, 4], vec![2, 1], vec![5, 1], vec![2, 1])
            };
            vec![words(x_slice), words(s_slice), words(st), words(sz), words(ln), words(rc)]
        };
        let inputs: Vec<Vec<Vec<u8>>> = (0..2).map(per_dev).collect();
        let host = compile(prog, &opts, &Target::default()).expect("compile host reference");
        let got_dev = run(&dev, &inputs);
        let got_host = run(&host, &inputs);
        assert_eq!(got_dev, got_host, "in-place RaggedAllToAll loop must match host reference bit-exactly");
        // Directly confirm untouched row 0 on rank 0 still equals `-seed_acc[0]` (never clobbered)
        // while landed row 5 on rank 0 reflects the double-hopped value (non-zero, != `-seed_acc[5]`).
        let r0: Vec<i32> = got_dev[0][0]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        for c in 0..cols {
            assert_eq!(r0[c], -seed_vals[c], "untouched row 0 col {c} must preserve negated seed_acc");
            assert_ne!(r0[5 * cols + c], -seed_vals[5 * cols + c], "landed row 5 col {c} must update");
        }
    }

    // 5. Row 21153: `Op::Barrier` must fence incoming local values/shares BEFORE emitting any
    //    resharding collective for fenced outputs, both straight-line and inside a loop (never
    //    hoisting an AllGather into an operand's defining scope ahead of the barrier).
    {
        let mut m = Maker::new(21153);
        let w = m.param(Element::F32, &[8, 4]);
        let x = m.param(Element::F32, &[8, 4]);
        let y = m.op(0, Op::Unary(Unary::Exp), &[x], (Element::F32, &[8, 4]));
        let wb = m.value(Element::F32, &[8, 4]);
        let yb = m.value(Element::F32, &[8, 4]);
        m.node(0, Op::Barrier, &[w, y], vec![wb, yb]);
        let w_rep = m.op(0, Op::Constrain(rep.clone()), &[wb], (Element::F32, &[8, 4]));
        let mut prog = m.returns(&[w_rep, yb]);
        prog.partitions = 2;
        prog.functions[0].params[0].sharding = Some(sh0.clone());
        prog.functions[0].params[1].sharding = Some(sh0.clone());
        prog.functions[0].results[0] = Some(rep.clone());
        prog.functions[0].results[1] = Some(sh0.clone());

        let opts = Options { partitions: 2, ..Options::default() };
        let dev = compile(prog.clone(), &opts, &dev2).expect("compile fenced reshard");
        let host = compile(prog, &opts, &Target::default()).expect("compile host reference");
        let nodes = &dev.program.body_of(dev.program.main).nodes;
        let bar_idx = nodes
            .iter()
            .position(|n| matches!(n.op, Op::Barrier))
            .expect("lowered main must retain Op::Barrier");
        let ag_idx = nodes
            .iter()
            .position(|n| matches!(&n.op, Op::Exchange(e) if matches!(e.kind, Kind::AllGather { .. })))
            .expect("lowered main must AllGather fenced w");
        assert!(
            bar_idx < ag_idx,
            "AllGather ({ag_idx}) must run strictly after Op::Barrier ({bar_idx})"
        );
        assert!(
            nodes[bar_idx].results.contains(&nodes[ag_idx].operands[0]),
            "AllGather must consume the fenced Op::Barrier result rather than pre-barrier w"
        );
        let step_bar = dev
            .steps
            .iter()
            .position(|s| matches!(s.action, Action::Barrier))
            .expect("steps must contain Action::Barrier");
        let step_ag = dev
            .steps
            .iter()
            .position(|s| {
                matches!(
                    &s.action,
                    Action::Exchange(e, _) | Action::Peer(e, _) if matches!(e.kind, Kind::AllGather { .. })
                )
            })
            .expect("steps must contain AllGather");
        assert!(step_bar < step_ag, "AllGather step ({step_ag}) must follow Barrier step ({step_bar})");

        let bytes = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let inputs = vec![
            vec![bytes(&[1.0; 16]), bytes(&[0.25; 16])],
            vec![bytes(&[2.0; 16]), bytes(&[0.5; 16])],
        ];
        assert_eq!(run(&dev, &inputs), run(&host, &inputs), "fenced AllGather must match Host");

        // Loop variant: `w` defined outside `While(2)` and fenced inside with `exp(cur_x)`.
        // No AllGather may be hoisted into the outer scope ahead of the loop's barrier.
        let mut ml = Maker::new(211530);
        let lw = ml.param(Element::F32, &[8, 4]);
        let lx = ml.param(Element::F32, &[8, 4]);
        let z0 = ml.splat(0, Element::S32, &[], 0);
        let acc0 = ml.splat(0, Element::F32, &[8, 4], 0);
        let cond = ml.body(&[z0, lx, acc0]);
        let [ci, _, _] = ml.program.bodies[cond].args[..] else { unreachable!() };
        let lim = ml.splat(cond, Element::S32, &[], 2);
        let more = ml.op(cond, Op::Compare(Compare::Lt), &[ci, lim], (Element::Pred, &[]));
        ml.program.bodies[cond].results = vec![more];
        let turn = ml.body(&[z0, lx, acc0]);
        let [ti, tx, tacc] = ml.program.bodies[turn].args[..] else { unreachable!() };
        let ty = ml.op(turn, Op::Unary(Unary::Exp), &[tx], (Element::F32, &[8, 4]));
        let twb = ml.value(Element::F32, &[8, 4]);
        let tyb = ml.value(Element::F32, &[8, 4]);
        ml.node(turn, Op::Barrier, &[lw, ty], vec![twb, tyb]);
        let tw_rep = ml.op(turn, Op::Constrain(rep.clone()), &[twb], (Element::F32, &[8, 4]));
        let next_acc = ml.op(turn, Op::Binary(Binary::Add), &[tacc, tw_rep], (Element::F32, &[8, 4]));
        let one = ml.splat(turn, Element::S32, &[], 1);
        let ni = ml.op(turn, Op::Binary(Binary::Add), &[ti, one], (Element::S32, &[]));
        ml.program.bodies[turn].results = vec![ni, tyb, next_acc];
        let wi = ml.value(Element::S32, &[]);
        let wx = ml.value(Element::F32, &[8, 4]);
        let wacc = ml.value(Element::F32, &[8, 4]);
        ml.node(0, Op::While { condition: cond, body: turn }, &[z0, lx, acc0], vec![wi, wx, wacc]);
        let mut lprog = ml.returns(&[wacc, wx]);
        lprog.partitions = 2;
        lprog.functions[0].params[0].sharding = Some(sh0.clone());
        lprog.functions[0].params[1].sharding = Some(sh0.clone());
        lprog.functions[0].results[0] = Some(rep.clone());
        lprog.functions[0].results[1] = Some(sh0.clone());

        let ldev = compile(lprog.clone(), &opts, &dev2).expect("compile looped fenced reshard");
        let lhost = compile(lprog, &opts, &Target::default()).expect("compile looped host reference");
        assert!(
            !ldev
                .program
                .body_of(ldev.program.main)
                .nodes
                .iter()
                .any(|n| matches!(&n.op, Op::Exchange(e) if matches!(e.kind, Kind::AllGather { .. }))),
            "AllGather of outer w fenced inside loop must not hoist outside the loop"
        );
        assert_eq!(run(&ldev, &inputs), run(&lhost, &inputs), "looped fenced AllGather must match Host");
    }

    // 6. Row 21155: cross-host `RaggedAllToAll` lowered to local `Action::Land` settles directly
    //    into the caller-given output tensor with zero workspace staging or trailing copy.
    {
        let (rows, cols) = (6usize, 4usize);
        let prog = build_ragged_manual(21155, rows, cols, true, &|m, manual, [mx, ms, mst, msz, mln, mrc]| {
            let ragged = Exchange { kind: Kind::RaggedAllToAll, groups: vec![vec![0, 1]] };
            m.op(
                manual,
                Op::Exchange(ragged),
                &[mx, ms, mst, msz, mln, mrc],
                (Element::S32, &[rows as u64, cols as u64]),
            )
        });

        let dev2_remote = Target {
            device: Some(rime_xla::wire::DeviceTarget { sm_count: 148, ..B200 }),
            devices: vec![0, 1],
            ..Target::default()
        };
        let opts = Options { partitions: 2, ..Options::default() };
        let dev = compile(prog.clone(), &opts, &dev2_remote).expect("compile cross-host Action::Land");
        let host = compile(prog, &opts, &Target::default()).expect("compile host reference");
        let out_tensor = dev.outputs[0];
        let land_step = dev
            .steps
            .iter()
            .find(|s| matches!(s.action, Action::Land { sources: 2, .. }))
            .expect("cross-host RaggedAllToAll must lower to Action::Land");
        assert_eq!(
            land_step.writes[0], out_tensor,
            "Action::Land must settle directly into caller-given output tensor"
        );
        assert!(
            !dev.tensors[out_tensor].in_workspace,
            "caller-given output settled by Action::Land must stay outside workspace"
        );
        assert!(
            !dev.steps.iter().any(|s| matches!(s.action, Action::Copy) && s.writes.contains(&out_tensor)),
            "in-place donated Action::Land must emit zero copies into output"
        );

        let words = |v: Vec<i32>| -> Vec<u8> { v.into_iter().flat_map(i32::to_le_bytes).collect() };
        let inputs = vec![
            vec![
                words((0..rows * cols).map(|i| 10 + i as i32).collect()),
                words((0..rows * cols).map(|i| -(i as i32) - 1).collect()),
                words(vec![0, 2]),
                words(vec![1, 2]),
                words(vec![1, 3]),
                words(vec![1, 2]),
            ],
            vec![
                words((0..rows * cols).map(|i| 100 + i as i32).collect()),
                words((0..rows * cols).map(|i| -(i as i32) - 50).collect()),
                words(vec![1, 3]),
                words(vec![2, 1]),
                words(vec![3, 0]),
                words(vec![2, 1]),
            ],
        ];
        assert_eq!(run(&dev, &inputs), run(&host, &inputs), "cross-host Action::Land must match Host");
    }

    // 7. Cross-epoch `beside` separation + `order_for_memory` + `serial_compute`:
    //    Two large (`1 MiB`) 4-operand `Concatenate` roots (`big0` for epoch 1, `big1` for epoch 2;
    //    nonempty=4 bypasses 2-way `side_by_side` so both materialize as 1 MiB `Doing::Loops` roots)
    //    are declared before two tiny `s32` scalars that coalesce into an early `AllReduce(Max)`
    //    (epoch 0). `consumer_fence_epoch` keeps `big1` out of epoch 0, `order_for_memory` delays
    //    `big1` until after `big0` dies at `y0_bar`, and `serial_compute` reuses the 1 MiB buffer
    //    across both epochs while preserving bit-exact 2-device execution against Host.
    {
        let mut m = Maker::new(207332);
        let x = m.param(Element::S32, &[128, 512]);
        let s0_in = m.param(Element::S32, &[2, 1]);
        let s1_in = m.param(Element::S32, &[2, 1]);
        let c1 = m.splat(0, Element::S32, &[128, 512], 1);
        let c2 = m.splat(0, Element::S32, &[128, 512], 2);
        let c3 = m.splat(0, Element::S32, &[128, 512], 3);
        let c4 = m.splat(0, Element::S32, &[128, 512], 4);
        let x1 = m.op(0, Op::Binary(Binary::Add), &[x, c1], (Element::S32, &[128, 512]));
        let x2 = m.op(0, Op::Binary(Binary::Add), &[x, c2], (Element::S32, &[128, 512]));
        let x3 = m.op(0, Op::Binary(Binary::Add), &[x, c3], (Element::S32, &[128, 512]));
        let x4 = m.op(0, Op::Binary(Binary::Add), &[x, c4], (Element::S32, &[128, 512]));
        let big0 = m.op(0, Op::Concatenate { dim: 0 }, &[x1, x2, x1, x2], (Element::S32, &[512, 512]));
        let big1 = m.op(0, Op::Concatenate { dim: 0 }, &[x3, x4, x3, x4], (Element::S32, &[512, 512]));
        // Two 4-byte scalar reductions over sharded inputs -> two small AllReduce(Max) coalesced early.
        let scalar_rep = over2(vec![]);
        let sc0 = m.reduce(0, s0_in, &[0, 1], Binary::Maximum, i64::from(i32::MIN));
        let sc1 = m.reduce(0, s1_in, &[0, 1], Binary::Maximum, i64::from(i32::MIN));
        let sc0_r = m.op(0, Op::Constrain(scalar_rep.clone()), &[sc0], (Element::S32, &[]));
        let sc1_r = m.op(0, Op::Constrain(scalar_rep.clone()), &[sc1], (Element::S32, &[]));
        // Epoch 1 consumes `big0` and collapses it to a scalar, then fences via `Op::Barrier`.
        let red0 = m.reduce(0, big0, &[0, 1], Binary::Add, 0);
        let y0 = m.op(0, Op::Binary(Binary::Add), &[red0, sc0_r], (Element::S32, &[]));
        let y0_bar = m.value(Element::S32, &[]);
        m.node(0, Op::Barrier, &[y0], vec![y0_bar]);
        // Epoch 2 consumes `big1` only AFTER the `y0_bar` fence (reusing `big0`'s 1 MiB buffer).
        let b_y0 = m.op(0, Op::Broadcast { dims: Vec::new() }, &[y0_bar], (Element::S32, &[512, 512]));
        let mix1 = m.op(0, Op::Binary(Binary::Add), &[big1, b_y0], (Element::S32, &[512, 512]));
        let red1 = m.reduce(0, mix1, &[0, 1], Binary::Add, 0);
        let y1 = m.op(0, Op::Binary(Binary::Add), &[red1, sc1_r], (Element::S32, &[]));

        let mut prog = m.returns(&[y0_bar, y1]);
        prog.partitions = 2;
        prog.functions[0].params[0].sharding = Some(rep.clone());
        prog.functions[0].params[1].sharding = Some(sh0.clone());
        prog.functions[0].params[2].sharding = Some(sh0.clone());
        prog.functions[0].results[0] = Some(scalar_rep.clone());
        prog.functions[0].results[1] = Some(scalar_rep);

        let opts = Options { partitions: 2, ..Options::default() };
        let dev = compile(prog.clone(), &opts, &dev2).expect("compile cross-epoch peak-memory test");
        let host = compile(prog, &opts, &Target::default()).expect("compile host reference");
        let one_mib = 512u64 * 512 * 4;
        assert!(
            dev.workspace >= one_mib && dev.workspace < 2 * one_mib,
            "expected big0 and big1 (1 MiB each) to materialize and share workspace across fence epochs, got ws={} B",
            dev.workspace
        );

        let words = |v: Vec<i32>| -> Vec<u8> { v.into_iter().flat_map(i32::to_le_bytes).collect() };
        let x_bytes = words((0i32..128 * 512).map(|i| i % 7).collect());
        let inputs = vec![
            vec![x_bytes.clone(), words(vec![3]), words(vec![5])],
            vec![x_bytes, words(vec![9]), words(vec![1])],
        ];
        assert_eq!(run(&dev, &inputs), run(&host, &inputs), "cross-epoch scheduled execution must match host");
    }

    // 8. `Frame::join` ancestor-only exchange coalescing:
    //    (a) Unrelated layer-1 `1 MiB` activation declared between two small `AllReduce(Max)` ops
    //        stays after layer 0's `Op::Barrier` while the 4-byte scalar ancestor still coalesces
    //        into 1 `AllReduce(Max)`, sharing the `1 MiB` workspace buffer;
    //    (b) An `Op::Barrier`-gated `AllReduce(Max)` refuses to hoist the barrier across `ar0` (2 ops);
    //    (c) A `1 MiB` ancestor exceeding `sent_at_start` (`100 KB` on a 10 GB/s link) refuses to
    //        hoist across `ar0` (2 `AllReduce(Max)` ops, sharing the `1 MiB` workspace buffer);
    //    (d) An expanding `1 MiB` `Op::Broadcast` ancestor (non-alias under `apart::renamed`) is
    //        charged against `most` and refuses to hoist across `ar0` (2 `AllReduce(Max)` ops).
    {
        let scalar_rep = over2(vec![]);
        let words = |v: Vec<i32>| -> Vec<u8> { v.into_iter().flat_map(i32::to_le_bytes).collect() };
        let max_reduces = |dev: &Compiled| {
            dev.steps
                .iter()
                .filter(|s| {
                    matches!(
                        &s.action,
                        Action::Exchange(what, _) | Action::Peer(what, _)
                            if what.kind == Kind::AllReduce(Binary::Maximum)
                    )
                })
                .count()
        };
        let one_mib = 512u64 * 512 * 4;
        let opts = Options { partitions: 2, ..Options::default() };

        for case in [
            "unrelated_stays_late",
            "barrier_gated_no_hoist",
            "oversized_ancestor_no_hoist",
            "expanding_broadcast_ancestor_no_hoist",
        ] {
            let mut m = Maker::new(207333);
            let x = m.param(Element::S32, &[128, 1024]);
            let s0_in = m.param(Element::S32, &[2, 1]);
            let s1_in = m.param(Element::S32, &[2, 1]);
            let c1 = m.splat(0, Element::S32, &[128, 1024], 1);
            let c2 = m.splat(0, Element::S32, &[128, 1024], 2);
            let sc0 = m.reduce(0, s0_in, &[0, 1], Binary::Maximum, i64::from(i32::MIN));
            let ar0 = m.op(0, Op::Constrain(scalar_rep.clone()), &[sc0], (Element::S32, &[]));
            let x1 = m.op(0, Op::Binary(Binary::Add), &[x, c1], (Element::S32, &[128, 1024]));
            let x2 = m.op(0, Op::Binary(Binary::Add), &[x, c2], (Element::S32, &[128, 1024]));
            let big0 = m.op(0, Op::Concatenate { dim: 0 }, &[x1, x2, x1, x2], (Element::S32, &[512, 1024]));
            let red0 = m.reduce(0, big0, &[0, 1], Binary::Add, 0);
            let red0_r = m.op(0, Op::Constrain(scalar_rep.clone()), &[red0], (Element::S32, &[]));
            let y0 = m.op(0, Op::Binary(Binary::Add), &[red0_r, ar0], (Element::S32, &[]));
            let y0_bar = m.value(Element::S32, &[]);
            m.node(0, Op::Barrier, &[y0], vec![y0_bar]);

            // Layer 1's 1 MiB activation does not depend on `ar0` or `y0_bar`.
            let (big1, sc1_src) = match case {
                "unrelated_stays_late" | "barrier_gated_no_hoist" | "oversized_ancestor_no_hoist" => {
                    let c3 = m.splat(0, Element::S32, &[128, 1024], 3);
                    let c4 = m.splat(0, Element::S32, &[128, 1024], 4);
                    let x3 = m.op(0, Op::Binary(Binary::Add), &[x, c3], (Element::S32, &[128, 1024]));
                    let x4 = m.op(0, Op::Binary(Binary::Add), &[x, c4], (Element::S32, &[128, 1024]));
                    let b = m.op(0, Op::Concatenate { dim: 0 }, &[x3, x4, x3, x4], (Element::S32, &[512, 1024]));
                    let s = match case {
                        "unrelated_stays_late" => m.reduce(0, s1_in, &[0, 1], Binary::Maximum, i64::from(i32::MIN)),
                        "barrier_gated_no_hoist" => {
                            let fenced = m.value(Element::S32, &[2, 1]);
                            m.node(0, Op::Barrier, &[s1_in], vec![fenced]);
                            let kept = m.op(0, Op::Constrain(sh0.clone()), &[fenced], (Element::S32, &[2, 1]));
                            m.reduce(0, kept, &[0, 1], Binary::Maximum, i64::from(i32::MIN))
                        }
                        "oversized_ancestor_no_hoist" => {
                            m.reduce(0, b, &[0, 1], Binary::Maximum, i64::from(i32::MIN))
                        }
                        _ => unreachable!(),
                    };
                    (b, s)
                }
                "expanding_broadcast_ancestor_no_hoist" => {
                    // Reads param `x` directly (2 KiB slice <= 100 KB) and pins the 1 MiB
                    // expanding broadcast to `sh1` so `ReduceMax(b)` emits a second `AllReduce(Max)`
                    // whose only oversized ancestor is the expanding broadcast itself.
                    let row = m.op(
                        0,
                        Op::Slice { start: vec![0, 0], stride: vec![1, 1] },
                        &[x],
                        (Element::S32, &[1, 1024]),
                    );
                    let row_1d = m.op(0, Op::Reshape, &[row], (Element::S32, &[1024]));
                    let b_raw = m.op(0, Op::Broadcast { dims: vec![1] }, &[row_1d], (Element::S32, &[512, 1024]));
                    let b = m.op(0, Op::Constrain(sh1.clone()), &[b_raw], (Element::S32, &[512, 1024]));
                    let s = m.reduce(0, b, &[0, 1], Binary::Maximum, i64::from(i32::MIN));
                    (b, s)
                }
                _ => unreachable!(),
            };
            let ar1 = m.op(0, Op::Constrain(scalar_rep.clone()), &[sc1_src], (Element::S32, &[]));
            let b_y0 = m.op(0, Op::Broadcast { dims: Vec::new() }, &[y0_bar], (Element::S32, &[512, 1024]));
            let mix1 = m.op(0, Op::Binary(Binary::Add), &[big1, b_y0], (Element::S32, &[512, 1024]));
            let red1 = m.reduce(0, mix1, &[0, 1], Binary::Add, 0);
            let red1_r = m.op(0, Op::Constrain(scalar_rep.clone()), &[red1], (Element::S32, &[]));
            let y1 = m.op(0, Op::Binary(Binary::Add), &[red1_r, ar1], (Element::S32, &[]));

            let mut prog = m.returns(&[y0_bar, y1]);
            prog.partitions = 2;
            prog.links = vec![(vec![0, 1], 1e10)]; // sent_at_start = 100 KB < 1 MiB
            prog.functions[0].params[0].sharding = Some(sh1.clone());
            prog.functions[0].params[1].sharding = Some(sh0.clone());
            prog.functions[0].params[2].sharding = Some(sh0.clone());
            prog.functions[0].results[0] = Some(scalar_rep.clone());
            prog.functions[0].results[1] = Some(scalar_rep.clone());

            let dev = compile(prog.clone(), &opts, &dev2).expect("compile Frame::join case");
            let host = compile(prog, &opts, &Target::default()).expect("compile Frame::join host");
            let want_max = if case == "unrelated_stays_late" { 1 } else { 2 };
            assert_eq!(
                max_reduces(&dev),
                want_max,
                "{case}: unexpected AllReduce(Max) count"
            );
            assert!(
                dev.workspace >= one_mib && dev.workspace < 2 * one_mib,
                "{case}: big0 and big1 must share workspace instead of overlapping, got ws={} B",
                dev.workspace
            );
            let x0_bytes = words((0i32..128 * 512).map(|i| (i % 7) - 3).collect());
            let x1_bytes = words((0i32..128 * 512).map(|i| (i % 5) + 1).collect());
            let inputs = vec![
                vec![x0_bytes, words(vec![3]), words(vec![5])],
                vec![x1_bytes, words(vec![9]), words(vec![1])],
            ];
            assert_eq!(run(&dev, &inputs), run(&host, &inputs), "{case}: device must match host");
        }
    }

    // 9. Stage 6 partition, `next::ahead`, `fusion::recognize`, `for_kernels`, and `Frame::join`
    //    linear-time / zero-alloc fast-path witnesses:
    //    (a) 4-device 2D `(dp=2, tp=2)` mesh combining a 16-hop `Reshape`/`Multiply(0.5)` float
    //        chain feeding BOTH a kept unreduced sum AND an escaping `Exp` consumer (exercising
    //        single-pass forward `sums` + reverse `apart` in `Floats::of`), folded `Reduce(Add)`
    //        with both 0.0 and non-zero init (`is_worth_nothing` map), a twice-called `Composite`
    //        wrapping an inner `AllReduce` (memoized `over_devices`), and repeated identical-shape
    //        reshardings (`Scope::known` + `reshards` cache);
    //    (b) 2-device sequential pipelined `While(4)` loops where loop 2 (and a nested `While(2)`
    //        inside loop 2) plus a trailing unpipelined `While(2)` all capture loop 1's output
    //        (exercising `next::ahead`'s worklist, incremental `populate_captures`, and lazy
    //        capture-guarded `body_same`), followed by interleaved `AllReduce(Max)`/`AllReduce(Add)`
    //        pairs where coalescing the `Max` pair shifts `Add`'s slot in `Frame::join`.
    {
        let dev4 = Target {
            device: Some(rime_xla::wire::DeviceTarget { sm_count: 148, ..B200 }),
            devices: vec![0, 1, 2, 3],
            peers: (0..4)
                .flat_map(|a| (0..4).filter(move |&b| a != b).map(move |b| (a, b)))
                .collect(),
            ..Target::default()
        };
        let dp4 = Axis { stride: 2, size: 2 };
        let tp4 = Axis { stride: 1, size: 2 };
        let over4 = |dims: Vec<Dim>| Sharding { devices: vec![0, 1, 2, 3], dims, ..Sharding::default() };
        let sh_dptp = over4(vec![along(&[dp4]), along(&[tp4])]);
        let sh_tpdp = over4(vec![along(&[tp4]), along(&[dp4])]);
        let sh_tp0 = over4(vec![along(&[tp4]), along(&[])]);
        let rep4_2d = over4(vec![along(&[]), along(&[])]);
        let rep4_1d = over4(vec![along(&[])]);

        let mut m = Maker::new(207334);
        let x = m.param(Element::Bf16, &[4, 4]);
        let w1 = m.param(Element::Bf16, &[4, 4]);
        let w2 = m.param(Element::Bf16, &[4, 4]);
        let grid_f = m.param(Element::F32, &[4, 4]);

        let dot = Dot { batch: Vec::new(), contract: vec![(1, 0)], ..Dot::default() };
        let p1 = m.op(0, Op::Dot(dot.clone()), &[x, w1], (Element::Bf16, &[4, 4]));
        let p2 = m.op(0, Op::Dot(dot), &[x, w2], (Element::Bf16, &[4, 4]));
        let p1_w_a = m.op(0, Op::Convert, &[p1], (Element::F32, &[4, 4]));
        let p1_w_b = m.op(0, Op::Convert, &[p1], (Element::F32, &[4, 4]));
        let p2_w = m.op(0, Op::Convert, &[p2], (Element::F32, &[4, 4]));
        let half = m.op(
            0,
            Op::Constant(Literal { bytes: 0.5f32.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::F32, &[4, 4]),
        );

        // Two 16-hop `Reshape` + `Multiply(0.5)` chains: `chain_a` ends in `Add` (stays in shares),
        // `chain_b` ends in `Exp` (`apart` propagates back through all 16 hops in one reverse pass).
        let mut scale_chain = |mut v: Value| {
            for _ in 0..8 {
                let flat = m.op(0, Op::Reshape, &[v], (Element::F32, &[16]));
                let mat = m.op(0, Op::Reshape, &[flat], (Element::F32, &[4, 4]));
                v = m.op(0, Op::Binary(Binary::Multiply), &[mat, half], (Element::F32, &[4, 4]));
            }
            v
        };
        let chain_a = scale_chain(p1_w_a);
        let chain_b = scale_chain(p1_w_b);
        let kept_sum = m.op(0, Op::Binary(Binary::Add), &[chain_a, p2_w], (Element::F32, &[4, 4]));
        let kept_rep = m.op(0, Op::Constrain(rep4_2d.clone()), &[kept_sum], (Element::F32, &[4, 4]));
        let esc_exp = m.op(0, Op::Unary(Unary::Exp), &[chain_b], (Element::F32, &[4, 4]));
        let esc_rep = m.op(0, Op::Constrain(rep4_2d.clone()), &[esc_exp], (Element::F32, &[4, 4]));

        // Folded `Reduce(Add)` with 0.0 (worth nothing) and 3.0 (non-zero init).
        let red_zero = m.reduce(0, grid_f, &[1], Binary::Add, 0);
        let red_three = m.reduce(0, grid_f, &[1], Binary::Add, 3);
        let red_sum = m.op(0, Op::Binary(Binary::Add), &[red_zero, red_three], (Element::F32, &[4]));
        let red_rep = m.op(0, Op::Constrain(rep4_1d.clone()), &[red_sum], (Element::F32, &[4]));

        // Nested `Op::Composite` (`outer` -> `inner` -> `AllReduce`) so `over_devices` visits the
        // inner body through both `outer` and `live(program)` and hits its memoization cache even
        // after `flat()` freshens each composite call site.
        let inner_arg = m.value(Element::F32, &[4, 4]);
        let inner_body = m.body(&[inner_arg]);
        let [ib_x] = m.program.bodies[inner_body].args[..] else { unreachable!() };
        let c_ex = Exchange { kind: Kind::AllReduce(Binary::Add), groups: vec![vec![0, 1, 2, 3]] };
        let ib_out = m.op(inner_body, Op::Exchange(c_ex), &[ib_x], (Element::F32, &[4, 4]));
        m.program.bodies[inner_body].results = vec![ib_out];
        let inner_fn = m.program.functions.len();
        m.program.functions.push(Function {
            name: "user.inner_all_reduce".into(),
            body: inner_body,
            params: vec![Param::default()],
            results: vec![None],
            spaces: vec![Space::Device],
        });
        let inner_comp =
            Composite { name: "user.inner_all_reduce".into(), version: 1, attrs: Vec::new(), function: inner_fn };
        let outer_arg = m.value(Element::F32, &[4, 4]);
        let outer_body = m.body(&[outer_arg]);
        let [ob_x] = m.program.bodies[outer_body].args[..] else { unreachable!() };
        let ob_out = m.op(outer_body, Op::Composite(inner_comp), &[ob_x], (Element::F32, &[4, 4]));
        m.program.bodies[outer_body].results = vec![ob_out];
        let outer_fn = m.program.functions.len();
        m.program.functions.push(Function {
            name: "user.outer_all_reduce".into(),
            body: outer_body,
            params: vec![Param::default()],
            results: vec![None],
            spaces: vec![Space::Device],
        });
        let outer_comp =
            Composite { name: "user.outer_all_reduce".into(), version: 1, attrs: Vec::new(), function: outer_fn };
        let c1 = m.op(0, Op::Composite(outer_comp.clone()), &[grid_f], (Element::F32, &[4, 4]));
        let c2 = m.op(0, Op::Composite(outer_comp), &[grid_f], (Element::F32, &[4, 4]));
        // Repeated identical `[dp, tp] -> [tp, dp] -> replicated` reshardings hitting `reshards` cache.
        let g2 = m.op(0, Op::Binary(Binary::Add), &[grid_f, grid_f], (Element::F32, &[4, 4]));
        let a1 = m.op(0, Op::Constrain(sh_tpdp.clone()), &[grid_f], (Element::F32, &[4, 4]));
        let a2 = m.op(0, Op::Constrain(sh_tpdp), &[g2], (Element::F32, &[4, 4]));
        let a_sum = m.op(0, Op::Binary(Binary::Add), &[a1, a2], (Element::F32, &[4, 4]));
        let c_sum = m.op(0, Op::Binary(Binary::Add), &[c1, c2], (Element::F32, &[4, 4]));
        let r_add = m.op(0, Op::Binary(Binary::Add), &[a_sum, c_sum], (Element::F32, &[4, 4]));
        let r_rep = m.op(0, Op::Constrain(rep4_2d.clone()), &[r_add], (Element::F32, &[4, 4]));

        let mut prog4 = m.returns(&[kept_rep, esc_rep, red_rep, r_rep]);
        prog4.partitions = 4;
        prog4.functions[0].params[0].sharding = Some(sh_dptp.clone());
        prog4.functions[0].params[1].sharding = Some(sh_tp0.clone());
        prog4.functions[0].params[2].sharding = Some(sh_tp0);
        prog4.functions[0].params[3].sharding = Some(sh_dptp);
        prog4.functions[0].results[0] = Some(rep4_2d.clone());
        prog4.functions[0].results[1] = Some(rep4_2d.clone());
        prog4.functions[0].results[2] = Some(rep4_1d);
        prog4.functions[0].results[3] = Some(rep4_2d);

        // Directly verify single-pass `Floats::of` sharing eligibility differs between the
        // 16-hop `Add`-terminated `p1_w_a` (keeps shares) and `Exp`-terminated `p1_w_b` (`apart`).
        let floats = super::rules::Floats::of(&prog4);
        let main_nodes = &prog4.body_of(prog4.main).nodes;
        let node_a = main_nodes.iter().find(|n| n.results == [p1_w_a]).expect("p1_w_a convert");
        let node_b = main_nodes.iter().find(|n| n.results == [p1_w_b]).expect("p1_w_b convert");
        assert_eq!(
            super::rules::shares(&prog4, node_a, &[Binary::Add], &floats),
            vec![vec![0]],
            "p1_w_a feeding Add through 16-hop chain must remain share-eligible"
        );
        assert!(
            super::rules::shares(&prog4, node_b, &[Binary::Add], &floats).is_empty(),
            "p1_w_b feeding Exp through 16-hop chain must be marked apart"
        );

        let opts4 = Options { partitions: 4, ..Options::default() };
        let dev = compile(prog4.clone(), &opts4, &dev4).expect("compile 4-device partition speed witness");
        let host = compile(prog4, &opts4, &Target::default()).expect("compile 4-device host witness");
        let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        };
        let f32_bytes = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let inputs4: Vec<Vec<Vec<u8>>> = (0..4)
            .map(|rank| {
                let r = rank as f32;
                vec![
                    bf16_bytes(&[1.0 + r * 0.25, -0.5, 0.5, 1.0]),
                    bf16_bytes(&[0.5, 1.0, -0.25, 0.75, 0.25, -0.5, 1.0, 0.5]),
                    bf16_bytes(&[-0.5, 0.25, 0.5, -0.25, 1.0, 0.5, -0.5, 0.25]),
                    f32_bytes(&[1.0 + r, 2.0 + r, -0.5, 0.25]),
                ]
            })
            .collect();
        // Independent exact ground truth over the unsharded global 4x4 matrices (never going
        // through `partition`/`lower`).
        let gx: [[f32; 4]; 4] = [
            [1.0, -0.5, 1.25, -0.5],
            [0.5, 1.0, 0.5, 1.0],
            [1.5, -0.5, 1.75, -0.5],
            [0.5, 1.0, 0.5, 1.0],
        ];
        let gw1: [[f32; 4]; 4] = [
            [0.5, 1.0, -0.25, 0.75],
            [0.25, -0.5, 1.0, 0.5],
            [0.5, 1.0, -0.25, 0.75],
            [0.25, -0.5, 1.0, 0.5],
        ];
        let gw2: [[f32; 4]; 4] = [
            [-0.5, 0.25, 0.5, -0.25],
            [1.0, 0.5, -0.5, 0.25],
            [-0.5, 0.25, 0.5, -0.25],
            [1.0, 0.5, -0.5, 0.25],
        ];
        let gg: [[f32; 4]; 4] = [
            [1.0, 2.0, 2.0, 3.0],
            [-0.5, 0.25, -0.5, 0.25],
            [3.0, 4.0, 4.0, 5.0],
            [-0.5, 0.25, -0.5, 0.25],
        ];
        let matmul = |a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]| -> Vec<f32> {
            (0..4)
                .flat_map(|i| (0..4).map(move |j| (0..4).map(|k| a[i][k] * b[k][j]).sum::<f32>()))
                .collect()
        };
        let gp1 = matmul(&gx, &gw1);
        let gp2 = matmul(&gx, &gw2);
        let scale8 = 0.5f32.powi(8);
        let expected: [Vec<f32>; 4] = [
            gp1.iter().zip(&gp2).map(|(a, b)| a * scale8 + b).collect(),
            gp1.iter().map(|a| (a * scale8).exp()).collect(),
            vec![19.0, 2.0, 35.0, 2.0],
            gg.iter().flatten().map(|&v| 11.0 * v).collect(),
        ];
        let got4 = run(&dev, &inputs4);
        let want4 = run(&host, &inputs4);
        for (rank, (g_rank, w_rank)) in got4.iter().zip(&want4).enumerate() {
            for (slot, ((g_bytes, w_bytes), exp)) in g_rank.iter().zip(w_rank).zip(&expected).enumerate() {
                assert_eq!(g_bytes.len(), w_bytes.len());
                assert_eq!(g_bytes.len(), exp.len() * 4);
                for (i, ((gb, wb), &e)) in g_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(w_bytes.as_chunks::<4>().0)
                    .zip(exp)
                    .enumerate()
                {
                    let g = f32::from_le_bytes(*gb);
                    let w = f32::from_le_bytes(*wb);
                    assert!(
                        (g - e).abs() <= 1e-2 * e.abs().max(1.0) && (g - w).abs() <= 1e-2 * w.abs().max(1.0),
                        "9a rank={rank} out={slot}[{i}]: got {g} host {w} expected {e}"
                    );
                }
            }
        }
    }
    {
        // (b) 2-device chained + nested `next::ahead` pipelining with capture-guarded `body_same`
        //     and interleaved `Frame::join` coalescing across shifted exchange indices.
        let scalar_rep = over2(vec![]);
        let sh_bank = over2(vec![along(&[]), along(&[dp]), along(&[])]);
        let mut m = Maker::new(207335);
        let ws1 = m.param(Element::F32, &[6, 4, 4]);
        let ws2 = m.param(Element::F32, &[6, 4, 4]);
        let s0 = m.param(Element::S32, &[2, 1]);
        let s1 = m.param(Element::S32, &[2, 1]);
        let s2 = m.param(Element::S32, &[2, 1]);
        let s3 = m.param(Element::S32, &[2, 1]);

        let make_cond = |m: &mut Maker, init_i: Value, init_acc: Value, limit: i64| {
            let cond = m.body(&[init_i, init_acc]);
            let [ci, _] = m.program.bodies[cond].args[..] else { unreachable!() };
            let lim = m.splat(cond, Element::S32, &[], limit);
            let more = m.op(cond, Op::Compare(Compare::Lt), &[ci, lim], (Element::Pred, &[]));
            m.program.bodies[cond].results = vec![more];
            cond
        };
        let slice_gather = |m: &mut Maker, body: usize, bank: Value, idx: Value, zero: Value| {
            let sl = m.op(body, Op::DynamicSlice, &[bank, idx, zero, zero], (Element::F32, &[1, 4, 4]));
            let sh = m.op(body, Op::Constrain(sh_bank.clone()), &[sl], (Element::F32, &[1, 4, 4]));
            let mat = m.op(body, Op::Reshape, &[sh], (Element::F32, &[4, 4]));
            m.op(body, Op::Constrain(rep.clone()), &[mat], (Element::F32, &[4, 4]))
        };

        // Loop 1 (`While(6)`): slices `ws1[i]`, constrains slice sharded then replicated (forces
        // an in-loop `AllGather` that `next::ahead` pipelines into `Until::Count(2)` + 2 peeled turns).
        let z0 = m.splat(0, Element::S32, &[], 0);
        let acc0 = m.splat(0, Element::F32, &[4, 4], 0);
        let c1 = make_cond(&mut m, z0, acc0, 6);
        let b1 = m.body(&[z0, acc0]);
        let [i1, a1] = m.program.bodies[b1].args[..] else { unreachable!() };
        let z1 = m.splat(b1, Element::S32, &[], 0);
        let sl1_rep = slice_gather(&mut m, b1, ws1, i1, z1);
        let na1 = m.op(b1, Op::Binary(Binary::Add), &[a1, sl1_rep], (Element::F32, &[4, 4]));
        let one1 = m.splat(b1, Element::S32, &[], 1);
        let ni1 = m.op(b1, Op::Binary(Binary::Add), &[i1, one1], (Element::S32, &[]));
        m.program.bodies[b1].results = vec![ni1, na1];
        let (wi1, wacc1) = (m.value(Element::S32, &[]), m.value(Element::F32, &[4, 4]));
        m.node(0, Op::While { condition: c1, body: b1 }, &[z0, acc0], vec![wi1, wacc1]);

        // Loop 2 (`While(6)`): slices & gathers `ws2[i]`, captures `wacc1` BOTH directly AND inside
        // a nested `While(4)` loop (verifies capture-guarded `body_same` + incremental `populate_captures`).
        let c2 = make_cond(&mut m, z0, acc0, 6);
        let b2 = m.body(&[z0, acc0]);
        let [i2, a2] = m.program.bodies[b2].args[..] else { unreachable!() };
        let z2 = m.splat(b2, Element::S32, &[], 0);
        let sl2_rep = slice_gather(&mut m, b2, ws2, i2, z2);
        let mix2 = m.op(b2, Op::Binary(Binary::Add), &[sl2_rep, wacc1], (Element::F32, &[4, 4]));
        let inner_c = make_cond(&mut m, z2, a2, 4);
        let inner_b = m.body(&[z2, a2]);
        let [ii, ia] = m.program.bodies[inner_b].args[..] else { unreachable!() };
        let ina = m.op(inner_b, Op::Binary(Binary::Add), &[ia, wacc1], (Element::F32, &[4, 4]));
        let ione = m.splat(inner_b, Element::S32, &[], 1);
        let ini = m.op(inner_b, Op::Binary(Binary::Add), &[ii, ione], (Element::S32, &[]));
        m.program.bodies[inner_b].results = vec![ini, ina];
        let (nwi, nwa) = (m.value(Element::S32, &[]), m.value(Element::F32, &[4, 4]));
        m.node(b2, Op::While { condition: inner_c, body: inner_b }, &[z2, a2], vec![nwi, nwa]);
        let na2 = m.op(b2, Op::Binary(Binary::Add), &[nwa, mix2], (Element::F32, &[4, 4]));
        let one2 = m.splat(b2, Element::S32, &[], 1);
        let ni2 = m.op(b2, Op::Binary(Binary::Add), &[i2, one2], (Element::S32, &[]));
        m.program.bodies[b2].results = vec![ni2, na2];
        let (wi2, wacc2) = (m.value(Element::S32, &[]), m.value(Element::F32, &[4, 4]));
        m.node(0, Op::While { condition: c2, body: b2 }, &[z0, acc0], vec![wi2, wacc2]);

        // Loop 3 (`While(3)`, unpipelined): captures BOTH `wacc1` and `wacc2`.
        let c3 = make_cond(&mut m, z0, acc0, 3);
        let b3 = m.body(&[z0, acc0]);
        let [i3, a3] = m.program.bodies[b3].args[..] else { unreachable!() };
        let sum3 = m.op(b3, Op::Binary(Binary::Add), &[wacc1, wacc2], (Element::F32, &[4, 4]));
        let na3 = m.op(b3, Op::Binary(Binary::Add), &[a3, sum3], (Element::F32, &[4, 4]));
        let one3 = m.splat(b3, Element::S32, &[], 1);
        let ni3 = m.op(b3, Op::Binary(Binary::Add), &[i3, one3], (Element::S32, &[]));
        m.program.bodies[b3].results = vec![ni3, na3];
        let (wi3, wacc3) = (m.value(Element::S32, &[]), m.value(Element::F32, &[4, 4]));
        m.node(0, Op::While { condition: c3, body: b3 }, &[z0, acc0], vec![wi3, wacc3]);

        // Interleaved `AllReduce(Max)`, `AllReduce(Add)`, `AllReduce(Max)`, `AllReduce(Add)`.
        let r_max0 = m.reduce(0, s0, &[0, 1], Binary::Maximum, i64::from(i32::MIN));
        let e_max0 = m.op(0, Op::Constrain(scalar_rep.clone()), &[r_max0], (Element::S32, &[]));
        let r_add0 = m.reduce(0, s1, &[0, 1], Binary::Add, 0);
        let e_add0 = m.op(0, Op::Constrain(scalar_rep.clone()), &[r_add0], (Element::S32, &[]));
        let r_max1 = m.reduce(0, s2, &[0, 1], Binary::Maximum, i64::from(i32::MIN));
        let e_max1 = m.op(0, Op::Constrain(scalar_rep.clone()), &[r_max1], (Element::S32, &[]));
        let r_add1 = m.reduce(0, s3, &[0, 1], Binary::Add, 0);
        let e_add1 = m.op(0, Op::Constrain(scalar_rep.clone()), &[r_add1], (Element::S32, &[]));
        let s_max = m.op(0, Op::Binary(Binary::Add), &[e_max0, e_max1], (Element::S32, &[]));
        let s_all = m.op(0, Op::Binary(Binary::Add), &[s_max, e_add0], (Element::S32, &[]));
        let s_out = m.op(0, Op::Binary(Binary::Add), &[s_all, e_add1], (Element::S32, &[]));

        let mut prog = m.returns(&[wacc3, s_out]);
        prog.partitions = 2;
        prog.functions[0].params[0].sharding = Some(sh_bank.clone());
        prog.functions[0].params[1].sharding = Some(sh_bank);
        prog.functions[0].params[2].sharding = Some(sh0.clone());
        prog.functions[0].params[3].sharding = Some(sh0.clone());
        prog.functions[0].params[4].sharding = Some(sh0.clone());
        prog.functions[0].params[5].sharding = Some(sh0);
        prog.functions[0].results[0] = Some(rep);
        prog.functions[0].results[1] = Some(scalar_rep);

        let opts = Options { partitions: 2, ..Options::default() };
        let dev = compile(prog.clone(), &opts, &dev2).expect("compile chained next::ahead + Frame::join witness");
        let host = compile(prog, &opts, &Target::default()).expect("compile host witness");
        let count_ex = |kind: Kind| {
            dev.steps
                .iter()
                .filter(|s| matches!(&s.action, Action::Exchange(w, _) | Action::Peer(w, _) if w.kind == kind))
                .count()
        };
        assert_eq!(count_ex(Kind::AllReduce(Binary::Maximum)), 1, "interleaved AllReduce(Max) pair must coalesce");
        assert_eq!(count_ex(Kind::AllReduce(Binary::Add)), 1, "shifted AllReduce(Add) pair must coalesce");
        let pipelined_loops = dev
            .steps
            .iter()
            .filter(|s| matches!(s.action, Action::Loop { until: Until::Count(2), .. }))
            .count();
        assert_eq!(pipelined_loops, 2, "both chained While(6) gather loops must pipeline to Count(2)");
        let trailing_loops = dev
            .steps
            .iter()
            .filter(|s| matches!(s.action, Action::Loop { until: Until::Count(3), .. }))
            .count();
        assert_eq!(trailing_loops, 1, "trailing unpipelined While(3) must survive");

        let f32_bytes = |vals: Vec<f32>| -> Vec<u8> { vals.into_iter().flat_map(f32::to_le_bytes).collect() };
        let i32_bytes = |v: i32| v.to_le_bytes().to_vec();
        let inputs = vec![
            vec![
                f32_bytes((0..48).map(|i| (i as f32) * 0.25 + 1.0).collect()),
                f32_bytes((0..48).map(|i| (i as f32) * 0.5 - 2.0).collect()),
                i32_bytes(7),
                i32_bytes(11),
                i32_bytes(13),
                i32_bytes(17),
            ],
            vec![
                f32_bytes((0..48).map(|i| (i as f32) * 0.25 + 5.0).collect()),
                f32_bytes((0..48).map(|i| (i as f32) * 0.5 + 3.0).collect()),
                i32_bytes(19),
                i32_bytes(23),
                i32_bytes(29),
                i32_bytes(31),
            ],
        ];
        assert_eq!(run(&dev, &inputs), run(&host, &inputs), "9b chained next::ahead + Frame::join must match Host");
    }
}
