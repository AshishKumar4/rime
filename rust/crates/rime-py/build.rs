//! Content identities used by Python derivation, verdict and compiler caches.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3).unwrap();
    let inventory = root.join("rust/packaging/sources.py");
    let output = Command::new("python3")
        .args(["-I", "-B"])
        .arg(inventory)
        .output()
        .expect("run the wheel source inventory");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let mut digests = BTreeMap::new();
    let files = String::from_utf8(output.stdout).unwrap();
    for line in files.lines() {
        let (name, relative) = line.split_once(' ').unwrap();
        let path = root.join(relative);
        println!("cargo:rerun-if-changed={}", path.display());
        if name == "watch" {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let hasher = digests.entry(name).or_insert_with(blake3::Hasher::new);
        hasher.update(relative.as_bytes());
        hasher.update(&[0]);
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
        hasher.update(&[0]);
    }
    for (name, digest) in digests {
        println!("cargo:rustc-env={name}={}", digest.finalize().to_hex());
    }
}
