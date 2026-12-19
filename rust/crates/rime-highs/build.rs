//! Build script for `rime-highs`: builds pinned MIT-licensed HiGHS statically via CMake with
//! `BUILD_SHARED_EXTRAS_LIB=OFF` (unconditional static stubs, zero `dlopen`, zero `hipo`/BLAS)
//! and compile-time verifies every C API constant and function signature against `highs_c_api.h`
//! without requiring `bindgen` or host `libclang`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const HIGHS_COMMIT: &str = "ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da";
const HIGHS_ARCHIVE_URL: &str =
    "https://github.com/ERGO-Code/HiGHS/archive/ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da.tar.gz";
const HIGHS_ARCHIVE_SHA256: &str =
    "81142211554d2bd0c78e4bb10096fd2b017d85a8043f6825e012fd54d2f07de0";
const HIGHS_TOP_DIR: &str = "HiGHS-ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da";

/// Minimal pure-Rust FIPS 180-4 SHA-256 (avoids OS-specific `sha256sum`/`shasum` tooling and extra deps).
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            *word = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for (&k_i, &w_i) in K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    out
}

fn cache_root() -> PathBuf {
    if let Ok(rust_home) = env::var("DEW_RUST_HOME") {
        return PathBuf::from(rust_home).join("highs");
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home).join(".cache/dew/rust/highs");
    }
    PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set")).join("highs-cache")
}

fn resolve_highs_source() -> PathBuf {
    // Sanity-check pure-Rust SHA-256 against NIST "abc" vector before trusting verification.
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    let root = cache_root();
    fs::create_dir_all(&root).expect("create HiGHS cache directory");
    let src_dir = root.join(HIGHS_TOP_DIR);
    let ready_marker = src_dir.join(".rime_ready");
    if ready_marker.is_file() && src_dir.join("CMakeLists.txt").is_file() {
        return src_dir;
    }

    let pid = std::process::id();
    let archive = root.join(format!("highs-{HIGHS_COMMIT}.{pid}.tar.gz"));
    let status = Command::new("curl")
        .args(["-fsSL", "--retry", "3", "-o"])
        .arg(&archive)
        .arg(HIGHS_ARCHIVE_URL)
        .status()
        .expect("invoke curl to fetch pinned HiGHS source archive");
    assert!(
        status.success(),
        "curl failed downloading {HIGHS_ARCHIVE_URL} (status={status})"
    );

    let bytes = fs::read(&archive).expect("read downloaded HiGHS archive");
    let got_sha = sha256_hex(&bytes);
    if got_sha != HIGHS_ARCHIVE_SHA256 {
        let _ = fs::remove_file(&archive);
        panic!(
            "HiGHS archive SHA-256 mismatch: expected {HIGHS_ARCHIVE_SHA256}, got {got_sha}"
        );
    }

    let stage = root.join(format!("stage-{HIGHS_COMMIT}.{pid}"));
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(&stage).expect("create staging dir");
    let tar_status = Command::new("tar")
        .arg("-xzf")
        .arg(&archive)
        .arg("-C")
        .arg(&stage)
        .status()
        .expect("invoke tar to unpack HiGHS archive");
    let _ = fs::remove_file(&archive);
    assert!(
        tar_status.success(),
        "tar failed unpacking HiGHS archive (status={tar_status})"
    );

    let unpacked = stage.join(HIGHS_TOP_DIR);
    assert!(
        unpacked.join("CMakeLists.txt").is_file(),
        "unpacked HiGHS archive missing CMakeLists.txt at {}",
        unpacked.display()
    );
    fs::write(unpacked.join(".rime_ready"), b"ok\n").expect("write ready marker");

    // Atomic publish into cache; if a concurrent build published first, discard our stage cleanly.
    if fs::rename(&unpacked, &src_dir).is_err() {
        assert!(
            ready_marker.is_file() && src_dir.join("CMakeLists.txt").is_file(),
            "failed to publish HiGHS source at {}",
            src_dir.display()
        );
    }
    let _ = fs::remove_dir_all(&stage);
    src_dir
}

fn verify_c_api_abi(include_dir: &Path) {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set"));
    let check_c = out_dir.join("highs_abi_check.c");
    fs::write(
        &check_c,
        r#"
#include <stddef.h>
#include "interfaces/highs_c_api.h"

_Static_assert(sizeof(HighsInt) == sizeof(int), "HighsInt must match c_int");

int rime_highs_abi_check(void) {
    void* (*p_create)(void) = Highs_create;
    void (*p_destroy)(void*) = Highs_destroy;
    HighsInt (*p_maj)(void) = Highs_versionMajor;
    HighsInt (*p_min)(void) = Highs_versionMinor;
    HighsInt (*p_pat)(void) = Highs_versionPatch;
    HighsInt (*p_run)(void*) = Highs_run;
    HighsInt (*p_status)(const void*) = Highs_getModelStatus;
    HighsInt (*p_pass)(void*, const HighsInt, const HighsInt, const HighsInt, const HighsInt,
                       const HighsInt, const double, const double*, const double*, const double*,
                       const double*, const double*, const HighsInt*, const HighsInt*,
                       const double*, const HighsInt*) = Highs_passMip;
    HighsInt (*p_sol)(const void*, double*, double*, double*, double*) = Highs_getSolution;
    HighsInt (*p_dinfo)(const void*, const char*, double*) = Highs_getDoubleInfoValue;
    HighsInt (*p_otype)(const void*, const char*, HighsInt*) = Highs_getOptionType;
    HighsInt (*p_sb)(void*, const char*, const HighsInt) = Highs_setBoolOptionValue;
    HighsInt (*p_si)(void*, const char*, const HighsInt) = Highs_setIntOptionValue;
    HighsInt (*p_sd)(void*, const char*, const double) = Highs_setDoubleOptionValue;
    HighsInt (*p_ss)(void*, const char*, const char*) = Highs_setStringOptionValue;
    HighsInt (*p_gb)(const void*, const char*, HighsInt*) = Highs_getBoolOptionValue;
    HighsInt (*p_gi)(const void*, const char*, HighsInt*) = Highs_getIntOptionValue;
    HighsInt (*p_gd)(const void*, const char*, double*) = Highs_getDoubleOptionValue;
    HighsInt (*p_gs)(const void*, const char*, char*) = Highs_getStringOptionValue;
    return (p_create && p_destroy && p_maj && p_min && p_pat && p_run && p_status && p_pass &&
            p_sol && p_dinfo && p_otype && p_sb && p_si && p_sd && p_ss && p_gb && p_gi && p_gd &&
            p_gs &&
            kHighsStatusError == -1 &&
            kHighsStatusOk == 0 &&
            kHighsStatusWarning == 1 &&
            kHighsVarTypeContinuous == 0 &&
            kHighsVarTypeInteger == 1 &&
            kHighsOptionTypeBool == 0 &&
            kHighsOptionTypeInt == 1 &&
            kHighsOptionTypeDouble == 2 &&
            kHighsOptionTypeString == 3 &&
            kHighsObjSenseMinimize == 1 &&
            kHighsMatrixFormatRowwise == 2 &&
            kHighsModelStatusOptimal == 7 &&
            kHighsModelStatusInfeasible == 8) ? 1 : 0;
}
"#,
    )
    .expect("write highs_abi_check.c");

    cc::Build::new()
        .file(&check_c)
        .include(include_dir)
        .flag_if_supported("-std=c11")
        .flag_if_supported("-Werror=incompatible-pointer-types")
        .compile("rime_highs_abi_check");
}

fn invalidate_stale_cmake_build(target: &str, out_dir: &Path) {
    let target_us = target.replace('-', "_");
    let env_keys = [
        "CMAKE_TOOLCHAIN_FILE".to_owned(),
        format!("CMAKE_TOOLCHAIN_FILE_{target}"),
        format!("CMAKE_TOOLCHAIN_FILE_{target_us}"),
        "CC".to_owned(),
        "CXX".to_owned(),
        format!("CC_{target_us}"),
        format!("CXX_{target_us}"),
    ];
    let mut stamp = String::new();
    for key in &env_keys {
        println!("cargo:rerun-if-env-changed={key}");
        let val = env::var(key).unwrap_or_default();
        stamp.push_str(key);
        stamp.push('=');
        stamp.push_str(&val);
        stamp.push('\n');
    }
    let stamp_path = out_dir.join("rime_highs_toolchain.stamp");
    let prev = fs::read_to_string(&stamp_path).unwrap_or_default();
    if prev != stamp {
        let _ = fs::remove_dir_all(out_dir.join("build"));
        let _ = fs::write(&stamp_path, stamp);
    }
}

fn verify_highs_license(src_dir: &Path) {
    let upstream_path = src_dir.join("LICENSE.txt");
    let upstream = fs::read_to_string(&upstream_path).unwrap_or_else(|e| {
        panic!(
            "pinned HiGHS archive missing LICENSE.txt at {}: {e}",
            upstream_path.display()
        )
    });
    let repo_license = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("licenses")
        .join("highs-LICENSE");
    println!("cargo:rerun-if-changed={}", repo_license.display());
    let shipped = fs::read_to_string(&repo_license).unwrap_or_else(|e| {
        panic!(
            "shipped HiGHS license notice missing or unreadable at {}: {e}",
            repo_license.display()
        )
    });
    assert_eq!(
        shipped.replace("\r\n", "\n").trim(),
        upstream.replace("\r\n", "\n").trim(),
        "licenses/highs-LICENSE must match pinned HiGHS LICENSE.txt verbatim"
    );
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_FEATURE");

    let target = env::var("TARGET").expect("TARGET set");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set"));
    invalidate_stale_cmake_build(&target, &out_dir);
    let crt_static = env::var("CARGO_CFG_TARGET_FEATURE")
        .unwrap_or_default()
        .split(',')
        .any(|f| f == "crt-static");

    let src_dir = resolve_highs_source();
    verify_highs_license(&src_dir);
    let mut cfg = cmake::Config::new(&src_dir);
    cfg.profile("Release")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("BUILD_SHARED_EXTRAS_LIB", "OFF")
        .define("FAST_BUILD", "ON")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        .define("CMAKE_INTERPROCEDURAL_OPTIMIZATION", "FALSE")
        .define("ZLIB", "OFF")
        .define("BUILD_TESTING", "OFF")
        .define("ALL_TESTS", "OFF")
        .define("BUILD_EXAMPLES", "OFF")
        .define("BUILD_CXX_EXE", "OFF")
        .define("HUGEPAGES", "OFF")
        .define(
            "CMAKE_MSVC_RUNTIME_LIBRARY",
            if crt_static {
                "MultiThreaded"
            } else {
                "MultiThreadedDLL"
            },
        );
    let dst = cfg.build();

    let include_dir = dst.join("include").join("highs");
    verify_c_api_abi(&include_dir);

    println!("cargo:rustc-link-search=native={}/lib", dst.display());
    println!("cargo:rustc-link-search=native={}/lib64", dst.display());
    println!("cargo:rustc-link-lib=static=highs");
    println!("cargo:rustc-link-lib=static=highs_extras");

    if target.contains("apple") || target.contains("freebsd") || target.contains("openbsd") {
        println!("cargo:rustc-link-lib=c++");
    } else if target.contains("linux") || target.contains("gnu") {
        println!("cargo:rustc-link-lib=stdc++");
    }
}
