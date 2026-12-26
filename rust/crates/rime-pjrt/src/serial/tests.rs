//! Executables come back from their bytes as they were, and compute what they did; bytes from another build or device,
//! or that are not whole, are refused.

use super::*;
use crate::compile::{Target, compile};
use crate::fixtures;
use crate::fuse::tests::{B200, Held, Random, run};
use crate::options::{Options, Which};
use crate::{Code as ErrorCode, Error};

/// `compiled`, made of `code` under its options for its devices of `target`, written and read back, which is what it was.
fn again(compiled: &Compiled, target: Option<&DeviceTarget>) -> Compiled {
    let devices: Vec<i64> = (0..i64::from(compiled.program.partitions)).collect();
    let bytes = write(compiled, (b"its code", b"its options"), &devices, target).expect("bytes");
    let (back, made) = read(&bytes, target).expect("an executable");
    assert_eq!(made, Made { code: b"its code".to_vec(), options: b"its options".to_vec(), devices });
    assert_eq!(format!("{back:?}"), format!("{compiled:?}"));
    back
}

/// Arguments for each device of `compiled`.
fn arguments(compiled: &Compiled, random: &mut Random) -> Held {
    let each = |_| compiled.inputs.iter().map(|tensor| random.tensor(&compiled.tensors[*tensor].shape)).collect();
    (0..compiled.program.partitions).map(each).collect()
}

/// JAX's programs, on one device and on eight, compiled by definition and for a device with Rime's kernels: steps that
/// define, copy, zero, exchange, loop and launch kernels with scratch, and kernels that steps share.
#[test]
fn executables_come_back_from_their_bytes_and_compute_the_same() {
    let mut random = Random(11);
    let (mut launches, mut exchanges) = (0, 0);
    for name in fixtures::NAMES {
        let program = Program::read(&fixtures::read(&format!("{name}.1.27.3.mixed.mlirbc"))).expect(name);
        let partitions = program.partitions;
        let options = if partitions > 1 {
            Options { partitions, inputs: Which(vec![true]), outputs: Which(vec![true]), ..Options::default() }
        } else {
            Options::default()
        };
        let mut on = Target { device: Some(B200), devices: (0..i64::from(partitions)).collect(), ..Target::default() };
        for &a in &on.devices {
            for &b in &on.devices {
                if a != b { on.peers.insert((a, b)); }
            }
        }
        // A composite of Rime's that no kernel takes (`composite`'s `rime.gemm_bf16_leaf`) is refused on a device.
        let targets = if *name == "composite" { vec![Target::default()] } else { vec![Target::default(), on] };
        for target in targets {
            let compiled = compile(program.clone(), &options, &target).unwrap_or_else(|why| panic!("{name}: {why}"));
            let back = again(&compiled, target.device.as_ref());
            let given = arguments(&compiled, &mut random);
            assert_eq!(run(&back, &given), run(&compiled, &given), "{name} on {:?}", target.device);
            let count = |is: fn(&Action) -> bool| {
                let mut found = 0;
                visit(&back.steps, &mut |step| found += usize::from(is(&step.action)));
                found
            };
            launches += count(|action| matches!(action, Action::Launch(_)));
            exchanges += count(|action| matches!(action, Action::Exchange(..) | Action::Peer(..)));
        }
    }
    // They are no test if nothing they compile is of use.
    assert!(launches > 20 && exchanges > 0, "{launches} launches, {exchanges} exchanges");
}

/// Calls `visit` with each of `steps` and those of the loops among them.
fn visit(steps: &[Step], visit_one: &mut impl FnMut(&Step)) {
    for step in steps {
        visit_one(step);
        if let Action::Loop { steps, .. } = &step.action {
            visit(steps, visit_one);
        }
    }
}

/// A kernel that several steps launch comes back as one kernel, and each step launches its own: steps launching
/// one kernel twice and then another.
#[test]
fn kernels_that_steps_share_stay_shared() {
    let program = Program::read(&fixtures::read("mlp.1.27.3.mixed.mlirbc")).expect("a program");
    let on = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let mut compiled = compile(program, &Options::default(), &on).expect("a program");
    let mut launched: Vec<Step> = Vec::new();
    visit(&compiled.steps, &mut |step| {
        if let Action::Launch(kernel) = &step.action
            && launched.iter().all(|seen| !matches!(&seen.action, Action::Launch(other) if Arc::ptr_eq(other, kernel)))
        {
            launched.push(step.clone());
        }
    });
    let [first, second, ..] = &launched[..] else { panic!("the program launches fewer than two kernels") };
    compiled.steps = vec![first.clone(), first.clone(), second.clone()];
    let back = again(&compiled, on.device.as_ref());
    let kernel = |nth: usize| match &back.steps[nth].action {
        Action::Launch(kernel) => Arc::clone(kernel),
        other => panic!("step {nth} is {other:?}"),
    };
    assert!(Arc::ptr_eq(&kernel(0), &kernel(1)) && !Arc::ptr_eq(&kernel(1), &kernel(2)));
}

/// Bytes that another build, format or device made, or that are cut short or run on, are refused as invalid, not read
/// as a program.
#[test]
fn bytes_from_elsewhere_are_refused() {
    let program = Program::read(&fixtures::read("mlp.1.27.3.mixed.mlirbc")).expect("a program");
    let on = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let compiled = compile(program, &Options::default(), &on).expect("a program");
    let bytes = write(&compiled, (b"", b""), &[0], Some(&B200)).expect("bytes");
    let refused = |bytes: &[u8], target: Option<&DeviceTarget>| {
        let found: Result<_, Error> = read(bytes, target);
        assert_eq!(found.err().map(|why| why.code), Some(ErrorCode::InvalidArgument));
    };
    // The format follows the domain, then the version and the build, each text after its length.
    let format = 8 + DOMAIN.len();
    let build = format + 4 + 8 + env!("CARGO_PKG_VERSION").len();
    for at in [0, 8, format, build, build + 8, build + 8 + BUILD.len() - 1] {
        let mut other = bytes.clone();
        other[at] ^= 1;
        refused(&other, Some(&B200));
    }
    refused(&bytes, None);
    refused(&bytes, Some(&DeviceTarget { sm_count: B200.sm_count + 1, ..B200 }));
    for end in [build, bytes.len() / 2, bytes.len() - 1] {
        refused(&bytes[..end], Some(&B200));
    }
    refused(&[&bytes[..], &[0]].concat(), Some(&B200));
}
