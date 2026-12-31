//! Computes deterministic, cross-platform Rust source digests at build time so Python-side
//! derivation, verdict, and generator caches invalidate automatically whenever any Rust compiler
//! source changes — without relying on manual `Cargo.toml` version bumps or platform-specific
//! compiled binary hashes.

use std::fs;
use std::path::{Path, PathBuf};

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
        .filter_map(|res| res.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_files(root, &path, out);
        } else if matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("rs" | "toml" | "json" | "bin")
        ) {
            let rel = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
}

fn hash_paths(files: &[(String, PathBuf)]) -> String {
    let mut sorted: Vec<(String, PathBuf)> = files.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    sorted.dedup_by(|a, b| a.0 == b.0);
    let mut hasher = blake3::Hasher::new();
    for (rel, path) in &sorted {
        println!("cargo:rerun-if-changed={}", path.display());
        let bytes = fs::read(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        hasher.update(rel.as_bytes());
        hasher.update(&[0]);
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
        hasher.update(&[0]);
    }
    hasher.finalize().to_hex().to_string()
}

fn push_file(root: &Path, rel: &str, out: &mut Vec<(String, PathBuf)>) {
    let path = root.join(rel);
    if path.is_file() {
        out.push((rel.replace('\\', "/"), path));
    }
}

fn collect_crate(root: &Path, crate_name: &str, out: &mut Vec<(String, PathBuf)>) {
    let src_dir = root.join("crates").join(crate_name).join("src");
    if !src_dir.is_dir() {
        return;
    }
    push_file(root, &format!("crates/{crate_name}/Cargo.toml"), out);
    push_file(root, &format!("crates/{crate_name}/build.rs"), out);
    collect_files(root, &src_dir, out);
    let data_dir = root.join("crates").join(crate_name).join("data");
    if data_dir.is_dir() {
        collect_files(root, &data_dir, out);
    }
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let rust_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("rime-py must sit under rust/crates/rime-py")
        .to_path_buf();

    let mut algebra_files: Vec<(String, PathBuf)> = Vec::new();
    push_file(&rust_root, "Cargo.toml", &mut algebra_files);
    push_file(&rust_root, "Cargo.lock", &mut algebra_files);
    for crate_name in ["rime-algebra", "rime-facts", "rime-canon", "rime-fs", "rime-highs"] {
        collect_crate(&rust_root, crate_name, &mut algebra_files);
    }
    for highs_rel in [
        "crates/rime-highs/highs_pin.txt",
        "crates/rime-highs/highs_archive.py",
    ] {
        assert!(
            rust_root.join(highs_rel).is_file(),
            "missing required HiGHS resolver input {highs_rel}"
        );
        push_file(&rust_root, highs_rel, &mut algebra_files);
    }
    push_file(&rust_root, "crates/rime-py/src/algebra_py.rs", &mut algebra_files);
    push_file(&rust_root, "crates/rime-py/src/algebra_proofs_py.rs", &mut algebra_files);
    push_file(&rust_root, "crates/rime-py/src/canon_py.rs", &mut algebra_files);
    push_file(&rust_root, "crates/rime-py/src/digests.rs", &mut algebra_files);
    push_file(&rust_root, "crates/rime-py/src/errors.rs", &mut algebra_files);
    push_file(&rust_root, "crates/rime-py/src/native_algebra_py.rs", &mut algebra_files);
    push_file(&rust_root, "crates/rime-py/src/remat_py.rs", &mut algebra_files);
    push_file(&rust_root, "crates/rime-py/src/sharding_py.rs", &mut algebra_files);
    push_file(&rust_root, "crates/rime-py/src/facts_py.rs", &mut algebra_files);
    push_file(&rust_root, "crates/rime-py/src/online_cal_py.rs", &mut algebra_files);

    let mut all_files = algebra_files.clone();
    for crate_name in ["rime-schedule", "rime-ptx", "rime-mosaic-tpu", "rime-ffi", "rime-xla"] {
        collect_crate(&rust_root, crate_name, &mut all_files);
    }
    push_file(&rust_root, "crates/rime-py/Cargo.toml", &mut all_files);
    push_file(&rust_root, "crates/rime-py/build.rs", &mut all_files);
    push_file(&rust_root, "crates/rime-py/src/lib.rs", &mut all_files);
    push_file(&rust_root, "crates/rime-py/src/schedule_py.rs", &mut all_files);
    push_file(&rust_root, "crates/rime-py/src/codegen_py.rs", &mut all_files);

    let algebra_digest = hash_paths(&algebra_files);
    let source_digest = hash_paths(&all_files);
    println!("cargo:rustc-env=RIME_ALGEBRA_SOURCE_DIGEST={algebra_digest}");
    println!("cargo:rustc-env=RIME_SOURCE_DIGEST={source_digest}");
}
