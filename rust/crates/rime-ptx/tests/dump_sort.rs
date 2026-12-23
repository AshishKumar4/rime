use rime_facts::TargetSm;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::loops::{self, Buffer, Compare, Index, Loops, Node, Part, Sort, Store, Ty};

#[test]
fn dump() {
    let to = std::env::var("DUMP").expect("where to");
    let types = vec![Ty::Pred, Ty::S8, Ty::S16, Ty::S32, Ty::S64, Ty::U8, Ty::U16, Ty::U32, Ty::U64, Ty::F16, Ty::Bf16, Ty::F32, Ty::F64];
    for (sm, name) in [(TargetSm::Sm80, "sm_80"), (TargetSm::Sm100a, "sm_100a"), (TargetSm::Sm120a, "sm_120a")] {
        let facts = NvidiaTargetFacts::for_sm(sm).expect("facts");
        for (label, of, (lines, length, wanted)) in [
            ("pairs", vec![Ty::F32, Ty::S32], (3, 20_000, 20_000)),
            ("first", vec![Ty::Bf16, Ty::S32], (70, 32_000, 50)),
            ("types", types.clone(), (1, 3000, 3000)),
        ] {
            let mut left = length;
            for (nth, pass) in loops::passes(length, wanted, of.iter().map(|ty| ty.bytes()).sum(), &facts).expect("passes").into_iter().enumerate() {
                let nodes = vec![Node::Load { input: 0, at: Index::default() }, Node::Load { input: 1, at: Index::default() }, Node::Compare(Compare::Lt, 0, 1)];
                let part = Part { nodes, stores: vec![Store::new(0, Index::default(), 2)], ..Part::default() };
                let one = |ty: Ty| Buffer { ty, count: 1 };
                let before = Loops { inputs: of.iter().flat_map(|ty| [one(*ty); 2]).collect(), outputs: vec![one(Ty::Pred)], parts: vec![part], in_place: Vec::new() };
                let sort = Sort { of: of.clone(), lines, length: left, pass, before };
                let clock = std::time::Instant::now();
                let kernel = loops::emit_sort(&sort, &facts).expect("a kernel");
                println!("{label} {name} {pass:?}: {} threads, audited in {:?}", kernel.threads_per_block, clock.elapsed());
                std::fs::write(format!("{to}/{label}-{nth}.{name}.ptx"), &kernel.ptx_text).expect("written");
                left = pass.left(left);
            }
        }
    }
}
