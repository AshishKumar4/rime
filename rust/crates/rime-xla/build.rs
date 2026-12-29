// For the features Cargo.toml asks of them alone.
use proc_macro2 as _;
use syn as _;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    // rustc's own version script exports the `no_mangle` functions, which are those of `c_api`. GNU ld takes no second.
    if target_os == "linux" && std::env::var_os("CARGO_FEATURE_C_API").is_some() {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,librime_xla.so");
    }
}
