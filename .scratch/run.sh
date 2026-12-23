# The audit corpus: rime-ptx's library tests with RIME_AUDIT_DUMP set, every certification's PTX and audit records kept.
set -u
mkdir -p .scratch/out/dump
export RIME_AUDIT_DUMP="$PWD/.scratch/out/dump"
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-ptx --release --locked --lib > .scratch/out/test.log 2>&1
echo "tests exit $?"
tail -30 .scratch/out/test.log
echo "dumped $(ls .scratch/out/dump | wc -l) files"
tar czf .scratch/out/dump.tgz -C .scratch/out dump && rm -rf .scratch/out/dump
