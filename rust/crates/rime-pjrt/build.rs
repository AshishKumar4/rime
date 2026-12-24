//! The build of this crate as what it is compiled from (`RIME_PJRT_BUILD`): a digest of the sources of this crate and
//! of every crate it depends on by path, their manifests among them, each named by its crate's directory, so that two
//! builds of the same sources have one build wherever and however they are compiled, and any change to a type a
//! serialized executable holds (`serial`) is another build.

use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let mut crates = Vec::new();
    collect(&manifest, &mut crates);
    let mut files = Vec::new();
    for dir in &crates {
        let name = dir.file_name().and_then(|name| name.to_str()).expect("a crate's directory has a name");
        files.push((format!("{name}/Cargo.toml"), dir.join("Cargo.toml")));
        sources(&dir.join("src"), &format!("{name}/src"), &mut files);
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

/// `dir`, a crate's, and those its manifest names by path (`name = { path = "../name" }`), each once.
fn collect(dir: &Path, crates: &mut Vec<PathBuf>) {
    let dir = dir.canonicalize().unwrap_or_else(|why| panic!("{}: {why}", dir.display()));
    if crates.contains(&dir) {
        return;
    }
    crates.push(dir.clone());
    let manifest = dir.join("Cargo.toml");
    let text = fs::read_to_string(&manifest).unwrap_or_else(|why| panic!("{}: {why}", manifest.display()));
    for line in text.lines() {
        if let Some((_, rest)) = line.split_once("path = \"")
            && let Some((path, _)) = rest.split_once('"')
        {
            collect(&dir.join(path), crates);
        }
    }
}

/// The Rust sources under `dir`, each named `named` and its place below `dir`, in `files`.
fn sources(dir: &Path, named: &str, files: &mut Vec<(String, PathBuf)>) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let entries = fs::read_dir(dir).unwrap_or_else(|why| panic!("{}: {why}", dir.display()));
    for entry in entries {
        let path = entry.unwrap_or_else(|why| panic!("{}: {why}", dir.display())).path();
        let name = path.file_name().and_then(|name| name.to_str()).expect("a source's name is text");
        let named = format!("{named}/{name}");
        if path.is_dir() {
            sources(&path, &named, files);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            files.push((named, path));
        }
    }
}
