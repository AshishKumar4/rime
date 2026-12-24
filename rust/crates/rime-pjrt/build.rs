//! The build of this crate as what it is compiled from (`RIME_PJRT_BUILD`): a digest of every crate beside it, of
//! each its manifest, build script, sources and the data it compiles in (`src`, `data`), each file named by its
//! crate's directory and its place there, so that two builds of the same sources have one build wherever and however
//! they are compiled, and any change to a type a serialized executable holds (`serial`), or to what chose its kernels,
//! is another build.

use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let crates = manifest.parent().expect("a crate lies in the directory of its workspace's crates");
    let mut files = Vec::new();
    for entry in fs::read_dir(crates).unwrap_or_else(|why| panic!("{}: {why}", crates.display())) {
        let dir = entry.unwrap_or_else(|why| panic!("{}: {why}", crates.display())).path();
        if !dir.join("Cargo.toml").is_file() {
            continue;
        }
        let name = dir.file_name().and_then(|name| name.to_str()).expect("a crate's directory has a name").to_owned();
        for file in ["Cargo.toml", "build.rs"] {
            let path = dir.join(file);
            if path.is_file() {
                files.push((format!("{name}/{file}"), path));
            }
        }
        for part in ["src", "data"] {
            walk(&dir.join(part), &format!("{name}/{part}"), &mut files);
        }
    }
    files.sort();
    let mut bytes = Vec::new();
    for (name, path) in &files {
        println!("cargo:rerun-if-changed={}", path.display());
        let content = fs::read(path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
        for part in [name.as_bytes(), &content] {
            bytes.extend_from_slice(&(part.len() as u64).to_le_bytes());
            bytes.extend_from_slice(part);
        }
    }
    let digest = rime_canon::framing::blake3_domain(b"rime.pjrt.build", &bytes);
    println!("cargo:rustc-env=RIME_PJRT_BUILD={}", rime_canon::framing::to_hex(&digest));
}

/// Every file under `dir`, where there is one, each named `named` and its place below `dir`, in `files`.
fn walk(dir: &Path, named: &str, files: &mut Vec<(String, PathBuf)>) {
    if !dir.is_dir() {
        return;
    }
    println!("cargo:rerun-if-changed={}", dir.display());
    for entry in fs::read_dir(dir).unwrap_or_else(|why| panic!("{}: {why}", dir.display())) {
        let path = entry.unwrap_or_else(|why| panic!("{}: {why}", dir.display())).path();
        let name = path.file_name().and_then(|name| name.to_str()).expect("a file's name is text");
        let named = format!("{named}/{name}");
        if path.is_dir() {
            walk(&path, &named, files);
        } else {
            files.push((named, path));
        }
    }
}
