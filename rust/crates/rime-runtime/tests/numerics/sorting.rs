//! Kernels whose threads depend on each other's elements: those that sort, and those that multiply what others multiply too.

use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::loops::{
    self, Binary, Buffer, Compare, Index, Loops, Node, Part, Sort, Store, Ty,
};
use rime_runtime::{BufferDType, Gpu, Stream, Tensor};

use crate::common::load;
use crate::device;

/// Whether the first of two floats comes before the second in the order that has a place for every one of them, as
/// `rime-pjrt` writes it for sorts: by their bits as integers, of which those below zero are turned around. A number
/// for each goes along.
fn before() -> Loops {
    let element = |input| Node::Load { input, at: Index::default() };
    let mut nodes = vec![Node::Const(Ty::S32, 31), Node::Const(Ty::S32, 0x7fff_ffff)];
    let keys = [0, 1].map(|input| {
        let first = nodes.len();
        nodes.push(element(input));
        nodes.push(Node::Bitcast(Ty::S32, first));
        nodes.push(Node::Binary(Binary::ShiftRightArithmetic, first + 1, 0));
        nodes.push(Node::Binary(Binary::And, first + 2, 1));
        nodes.push(Node::Binary(Binary::Xor, first + 1, first + 3));
        first + 4
    });
    nodes.push(Node::Compare(Compare::Lt, keys[0], keys[1]));
    let stores = vec![Store::new(0, Index::default(), nodes.len() - 1)];
    let one = |ty| Buffer { ty, count: 1 };
    Loops {
        inputs: vec![one(Ty::F32), one(Ty::F32), one(Ty::S32), one(Ty::S32)],
        outputs: vec![one(Ty::Pred)],
        parts: vec![Part { nodes, stores, ..Part::default() }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    }
}

/// `words` of 32 bits on the device, as the kernels here take them.
fn upload(gpu: &Gpu, stream: &mut Stream, words: &[u32]) -> Tensor {
    gpu.from_host(stream, BufferDType::F32, &[words.len() as u64], words).unwrap()
}

fn run(gpu: &Gpu, stream: &mut Stream, kernel: &GeneratedKernel, args: &[&Tensor], results: &[&Tensor]) {
    let kernel = load(gpu, kernel);
    stream.run(kernel.launch(args, results, &[]).unwrap()).unwrap();
}

/// Lines of one element less than a tile sorts, of as many, of one more, and of one more than two of them, whose last run
/// has no other to be merged with. Their keys are of few values, among them all that comparisons of numbers take for the
/// same or for none, and what goes along with each says where it was.
#[test]
fn lines_are_sorted_in_tiles_and_across_them() {
    let (gpu, mut stream, target) = device();
    let facts = NvidiaTargetFacts::for_sm(target).unwrap();
    let tile = loops::passes(1 << 20, 1 << 20, 8, &facts).unwrap()[0].to;
    let values = [
        0.0, -0.0, 1.5, -1.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -f32::NAN, f32::MIN_POSITIVE / 4.0, 3.0, 1e30,
    ];
    let lines = 2;
    for (length, passes) in [(tile - 1, 1), (tile, 1), (tile + 1, 2), (2 * tile + 1, 3)] {
        let count = (lines * length) as usize;
        // Neighbours are of no order, and each value is there some hundred times.
        let keys: Vec<f32> = (0..count).map(|nth| values[(nth * 7919 + nth / 97) % values.len()]).collect();
        let places: Vec<u32> = (0..length as u32).cycle().take(count).collect();
        let mut want: [Vec<u32>; 2] = Default::default();
        for line in keys.chunks_exact(length as usize) {
            let mut order: Vec<u32> = (0..length as u32).collect();
            order.sort_by(|a, b| line[*a as usize].total_cmp(&line[*b as usize]));
            want[0].extend(order.iter().map(|at| line[*at as usize].to_bits()));
            want[1].extend(order);
        }
        let bits: Vec<u32> = keys.iter().map(|key| key.to_bits()).collect();
        let mut tensors = [&bits, &places].map(|words| upload(&gpu, &mut stream, words));
        let all = loops::passes(length, length, 8, &facts).unwrap();
        assert_eq!(all.len(), passes, "lines of {length} in tiles of {tile}");
        for pass in all {
            let sort = Sort { of: vec![Ty::F32, Ty::S32], lines, length, pass, before: before() };
            let kernel = loops::emit_sort(&sort, &facts).unwrap();
            let next = [0, 1].map(|_| gpu.zeros(&mut stream, BufferDType::F32, &[count as u64]).unwrap());
            run(&gpu, &mut stream, &kernel, &tensors.each_ref(), &next.each_ref());
            tensors = next;
        }
        for (tensor, want) in tensors.iter().zip(&want) {
            let found = tensor.to_host::<u32>(&mut stream).unwrap();
            let wrong = found.iter().zip(want).position(|(found, want)| found != want);
            assert_eq!(wrong, None, "lines of {length} in tiles of {tile}");
        }
    }
}

/// Threads of many warps multiply the same three elements, by odd integers, whose products are the same in any order and
/// another if one is lost; and by floats that change the sign, a few of them by 2 or a half as well, of which that is true
/// too: there are too few of those to leave the numbers there are in any order.
#[test]
fn no_factor_is_lost_where_threads_multiply_one_element() {
    let (gpu, mut stream, target) = device();
    const ELEMENTS: usize = 3;
    const FACTORS: usize = 1500;
    let places: Vec<u32> = (0..FACTORS).map(|nth| (nth * 5 % 7 % ELEMENTS) as u32).collect();
    for ty in [Ty::S32, Ty::F32] {
        let factor = |nth: usize| match ty {
            Ty::S32 => 2 * nth as u32 + 3,
            _ => match nth % 25 {
                0 => -2.0f32,
                1 => -0.5,
                _ => -1.0,
            }
            .to_bits(),
        };
        let product = |a: u32, b: u32| match ty {
            Ty::S32 => a.wrapping_mul(b),
            _ => (f32::from_bits(a) * f32::from_bits(b)).to_bits(),
        };
        let first: Vec<u32> = [1, 5, 7].map(|val: u32| if ty == Ty::S32 { val } else { (val as f32).to_bits() }).into();
        let factors: Vec<u32> = (0..FACTORS).map(factor).collect();
        let mut want = first.clone();
        for (place, factor) in places.iter().zip(&factors) {
            want[*place as usize] = product(want[*place as usize], *factor);
        }
        let buffer = |ty, count: usize| Buffer { ty, count: count as u64 };
        let nodes = vec![
            Node::Load { input: 1, at: Index::dim(0) },
            Node::Start { of: 0, most: ELEMENTS as u64 - 1 },
            Node::Load { input: 2, at: Index::dim(0) },
        ];
        let store = Store { by: Some(Binary::Multiply), ..Store::new(0, Index::start(1, ELEMENTS as u64 - 1), 2) };
        let kernel = Loops {
            inputs: vec![buffer(ty, ELEMENTS), buffer(Ty::S32, FACTORS), buffer(ty, FACTORS)],
            outputs: vec![buffer(ty, ELEMENTS)],
            parts: vec![Part { dims: vec![FACTORS as u64], nodes, stores: vec![store], ..Part::default() }],
            in_place: vec![(0, 0)],
            scalars: Vec::new(),
        };
        let kernel = loops::emit(&kernel, target).unwrap();
        let [own, places, factors] = [&first, &places, &factors].map(|words| upload(&gpu, &mut stream, words));
        run(&gpu, &mut stream, &kernel, &[&own, &places, &factors], &[&own]);
        assert_eq!(own.to_host::<u32>(&mut stream).unwrap(), want, "{ty:?}");
    }
}
