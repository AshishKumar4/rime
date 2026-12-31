#!/usr/bin/env bash
# Writes rust/crates/rime-ptx/data/ptx_ops.json: how nvgpu-lean's PTX checker types each ScalarOp spelling
# (`nvgpu-lean-ptx-ops`, NV.PTX.ScalarTypes.project), which rime-ptx's codegen/typing.rs reads every operand count,
# width, signedness and comparison from. Run it where the bundle runs (Linux x86_64: a lane's scratch workflow) after
# adding a ScalarOp or moving BUNDLE, whose SHA256 moves with it.
set -euo pipefail
BUNDLE=bundle-eb6e90ad4d3e
SHA256=c565753dcd1f707789eb494cd1a17c1e2dadbcfed2636710e284ae6036a2c54a
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -fsSL --retry 3 -o "$work/bundle.tar.gz" \
  "https://github.com/AshishKumar4/nvgpu-lean/releases/download/$BUNDLE/nvgpu-lean-bundle.tar.gz"
echo "$SHA256  $work/bundle.tar.gz" | sha256sum -c - >&2
tar xzf "$work/bundle.tar.gz" -C "$work"
# The spellings, in the order ScalarOp declares them (typing.rs refuses a file that misses one or types another).
python3 - "$root/rust/crates/rime-ptx/src/codegen/inst.rs" > "$work/spellings" <<'EOF'
import re
import sys

text = open(sys.argv[1]).read()
block = text[text.index("    ScalarOp {"):]
print("\n".join(re.findall(r'^\s+\w+ = "([^"]+)",$', block[: block.index("\n    }\n")], re.MULTILINE)))
EOF
. "$work/nvgpu-lean/env.sh"
"$work/nvgpu-lean/bin/nvgpu-lean-ptx-ops" "$work/spellings" > "$root/rust/crates/rime-ptx/data/ptx_ops.json"
