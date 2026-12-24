//! Programs that JAX 0.12.2 exported, for tests (`tests/fixtures`, written by `tests/fixtures/export.py`).

/// What each file starts with. Each program is there in MLIR's generic text, and in bytecode of three StableHLO
/// versions, with Shardy's attributes both as they are and as strings.
pub(crate) const NAMES: &[&str] = &[
    "add_one", "composite", "consts", "loop", "loss_grad", "manual", "mlp", "offload", "quantized", "rnd", "shapes", "sharded",
];

pub(crate) fn read(file: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{file}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|why| panic!("{path}: {why}"))
}
