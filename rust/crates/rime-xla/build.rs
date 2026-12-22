use std::path::PathBuf;

fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let has_c_api = std::env::var_os("CARGO_FEATURE_C_API").is_some();
    if target_os == "linux" && has_c_api {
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
