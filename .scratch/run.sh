#!/bin/bash
set -euo pipefail
out=$PWD/.scratch/out
mkdir -p "$out"
sha=7c041ef780129f1afe67306d4983a876bba4e27e
git fetch -q --depth=1 origin "$sha"
git worktree add -q --detach "$RUNNER_TEMP/candidate" "$sha"
cd "$RUNNER_TEMP/candidate"
python3 - <<'PY'
from pathlib import Path
p=Path('rust/crates/rime-ptx/src/codegen/opt')
def insert(name,needle,code):
    path=p/(name+'.rs');s=path.read_text();assert s.count(needle)==1,needle
    path.write_text(s.replace(needle,code+'\n'+needle))
for name,needle,event in [
    ('gvn','return Some(Op::scalar(shift,','paired'),('gvn','let product = regs.fresh(ty);','quotients'),
    ('gvn','if s.reads.iter().any(|&r| copy(r).is_some()) {','seen'),
    ('addresses','return Some(end);','thread_last'),('addresses','return Some(if diff == 0 {','sum_sharer'),('addresses','addr.offset = offset;','fold_offset'),
    ('arith','return Some(Op::scalar(S::SelpU16,','half_select'),('arith','replace(if same { S::MovPred','boolean'),
    ('arith','let reciprocal =','exact_reciprocal'),('arith','return Some(Op::scalar(mov(regs.ty[*dst])?','packs'),
    ('placement','pre.push(s);','hoisted'),('placement','let acc = regs.fresh(ty);','stride'),
    ('convergence','let prefix: Vec<_>','branch_prefix'),('convergence','let comparison =','test_ahead'),
    ('coalesce','rename.insert(r, name);','coalesced'),('memory','return Some(Op::scalar(op,','load_reuse'),
    ('analysis','if s.copy(&code.regs)','visited')]:
    if event not in ('seen','visited'):insert(name,needle,'eprintln!("EFFECT '+event+'");')
insert('memory','std::mem::take(&mut busy)', 'if !busy && !(cuts == 0 && enters_loop) {eprintln!("EFFECT idle_barrier");}')
insert('coalesce','*prev = Op::map(', 'eprintln!("EFFECT {}",if half {"half_load"} else {"share_output"});')
insert('placement','slot = consumer;', 'eprintln!("EFFECT {}",if code.regs.descriptors.contains(dst) {"descriptor_sink"} else {"address_sink"});')
insert('gvn','return Some(Op::scalar(mov(ty)?, *dst, vec![Arg::Reg(previous.0)]));','eprintln!("EFFECT gvn_{op:?}");')
insert('gvn','*s = Op::scalar(copy, dst, vec![Arg::Reg(source)]);','eprintln!("EFFECT cross_{op:?}");')
insert('mod','code.lower(&mut kernel);','eprintln!("EFFECT total_kernels");')
PY
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-ptx --lib --no-fail-fast -- --nocapture --skip codegen::opt::tests:: > "$RUNNER_TEMP/firings.txt" 2>&1 || { tail -50 "$RUNNER_TEMP/firings.txt"; exit 1; }
grep 'EFFECT ' "$RUNNER_TEMP/firings.txt" | sed 's/^.*EFFECT //' | sort | uniq -c | sort -rn > "$out/fires.txt"
grep 'test result:' "$RUNNER_TEMP/firings.txt" >> "$out/fires.txt"
cat "$out/fires.txt"
