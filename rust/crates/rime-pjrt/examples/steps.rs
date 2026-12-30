//! The steps a program compiles to for one GPU, a line each, with the shapes each reads and writes, and how many launches
//! of each kind of kernel it makes:
//!
//!     cargo run --release --example steps -p rime-pjrt -- PROGRAM [MAJOR MINOR MULTIPROCESSORS]
//!
//! PROGRAM is StableHLO as text or bytecode; the GPU is an H100 (9 0 132) unless another is named. Each tensor is shown
//! by its number, as `#7 16xi32`, so that the steps that read what one writes can be found.

use std::collections::BTreeMap;

use rime_pjrt::compile::{Action, Compiled, Step, Target, compile};
use rime_pjrt::options::Options;
use rime_pjrt::program::Program;
use rime_xla::wire::{ArchSuffix, DeviceTarget};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = std::fs::read(&args[0]).expect("a program");
    let number = |nth: usize, or: u32| args.get(nth).map_or(or, |arg| arg.parse().expect("a number"));
    let (major, minor, processors) = (number(1, 9), number(2, 0), number(3, 132));
    let device = DeviceTarget {
        sm_major: major as u16,
        sm_minor: minor as u16,
        arch_suffix: if major >= 9 { ArchSuffix::Accelerated } else { ArchSuffix::Base },
        sm_count: processors,
        clock_mhz: 0,
        smem_per_block_optin: 227 * 1024,
        l2_bytes: 0,
        driver_ptx_major: 9,
        driver_ptx_minor: 0,
    };
    // The second-level cache that rime-facts has of the GPU, as its driver would say.
    let l2 = device.to_target_sm().and_then(|sm| rime_facts::catalog::target_for_sm(sm).ok()).and_then(|spec| spec.l2_bytes);
    let device = DeviceTarget { l2_bytes: l2.map_or(0, i64::unsigned_abs), ..device };
    let program = Program::read(&code).expect("a program Rime reads");
    let options = Options { partitions: program.partitions, ..Options::default() };
    let target = Target { device: Some(device), devices: (0..program.partitions as i64).collect(), ..Target::default() };
    let compiled = compile(program, &options, &target).expect("a program Rime compiles");
    let mut launches = BTreeMap::new();
    show(&compiled, &compiled.steps, 0, &mut launches);
    println!("workspace {} bytes", compiled.workspace);
    for (name, count) in launches {
        println!("{count:6} launches of {name}");
    }
}

/// Prints `steps`, `depth` loops deep, and counts their launches by kernel.
fn show(compiled: &Compiled, steps: &[Step], depth: usize, launches: &mut BTreeMap<String, usize>) {
    let shapes = |tensors: &[usize]| -> String {
        let shown = tensors.iter().map(|tensor| {
            let shape = &compiled.tensors[*tensor].shape;
            let dims: String = shape.dims.iter().map(|size| format!("{size}x")).collect();
            format!("#{tensor} {dims}{}", shape.element)
        });
        shown.collect::<Vec<_>>().join(", ")
    };
    for step in steps {
        let indent = "  ".repeat(depth);
        let (reads, writes) = (shapes(&step.reads), shapes(&step.writes));
        match &step.action {
            Action::Launch(kernel) => {
                *launches.entry(kernel.name.clone()).or_default() += kernel.launches.len();
                let symbols: Vec<&str> = kernel.launches.iter().map(|launch| launch.code.symbol.as_str()).collect();
                println!("{indent}{} {symbols:?}: [{reads}] -> [{writes}]", kernel.name);
                // The code of the kernels whose names have what `RIME_STEPS_CODE` says, once each.
                let wanted = std::env::var("RIME_STEPS_CODE").unwrap_or_default();
                for launch in kernel.launches.iter().filter(|launch| !wanted.is_empty() && launch.code.symbol.contains(&wanted)) {
                    if launches.insert(format!("code of {}", launch.code.symbol), 1).is_none() {
                        println!("{}", launch.code.ptx);
                    }
                }
            }
            Action::Loop { until, steps, .. } => {
                println!("{indent}loop {until:?}: [{reads}] -> [{writes}]");
                show(compiled, steps, depth + 1, launches);
            }
            Action::Define(node) => println!("{indent}define {:?}: [{reads}] -> [{writes}]", node.op),
            Action::Copy => println!("{indent}copy: [{reads}] -> [{writes}]"),
            Action::Zero => println!("{indent}zero: [{writes}]"),
            Action::Barrier => println!("{indent}barrier: [{reads}]"),
            Action::Exchange(exchange, _) => println!("{indent}exchange {:?}: [{reads}] -> [{writes}]", exchange.kind),
            Action::Land { sources, .. } => println!("{indent}land rows from {sources} sources [{reads}] -> [{writes}]"),
            Action::Peer(exchange, _) => println!("{indent}peer {:?}: [{reads}] -> [{writes}]", exchange.kind),
            Action::Transfer { channel, to_host } => {
                let way = if *to_host { "to" } else { "from" };
                println!("{indent}transfer {way} the host on {channel}: [{reads}] -> [{writes}]");
            }
            Action::CustomCall(call) => {
                println!("{indent}custom_call {}: [{reads}] -> [{writes}]", call.target);
            }
        }
    }
}
