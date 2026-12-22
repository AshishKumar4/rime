use std::path::PathBuf;

fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
        let ver_script = manifest_dir.join("rime_xla.ver");
        println!("cargo:rerun-if-changed={}", ver_script.display());
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,librime_xla.so");
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
            ver_script.display()
        );
    }
}
