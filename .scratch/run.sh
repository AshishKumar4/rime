#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

python3 - <<'PY'
p = "rust/crates/rime-pjrt/src/fusion.rs"
s = open(p).read()
old = '            "F16->BF16->Convert(F16)->F16 chain must fuse into rime.tiled_fused with explicit round bf16 hook"\n        );'
new = '            "F16->BF16->Convert(F16)->F16 chain must fuse into rime.tiled_fused; round_opt_nodes={:?}; steps={:?}",\n            round_opt_dbg,\n            round_compiled.steps.iter().map(|s| format!("{:?}", s.action)).collect::<Vec<_>>()\n        );'
s = s.replace(
    '        let round_compiled = compile(round_opt, &Options::default(), &target).expect("compile round witness");',
    '        let round_opt_dbg = round_opt.bodies[round_opt.main().body].nodes.clone();\n        let round_compiled = compile(round_opt, &Options::default(), &target).expect("compile round witness");'
).replace(old, new)
open(p, "w").write(s)
PY

timeout -k 10 180 cargo test --manifest-path rust/Cargo.toml -p rime-pjrt --lib -- \
  stage6_recognizes_compiles_and_runs_tiled_fused_gemm_chain_with_exact_parity --nocapture 2>&1 | tee .scratch/out/dbg.log || true
git checkout -- rust/crates/rime-pjrt/src/fusion.rs
