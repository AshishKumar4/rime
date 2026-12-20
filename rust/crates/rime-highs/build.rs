//! Build script for `rime-highs`: builds pinned MIT-licensed HiGHS statically via CMake with
//! `BUILD_SHARED_EXTRAS_LIB=OFF` (unconditional static stubs, zero `dlopen`, zero `hipo`/BLAS)
//! and compile-time verifies every C API constant and function signature against `highs_c_api.h`
//! without requiring `bindgen` or host `libclang`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[path = "src/archive.rs"]
mod archive;

const HIGHS_COMMIT: &str = "ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da";
const HIGHS_ARCHIVE_URL: &str =
    "https://github.com/ERGO-Code/HiGHS/archive/ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da.tar.gz";
const HIGHS_ARCHIVE_SHA256: &str =
    "81142211554d2bd0c78e4bb10096fd2b017d85a8043f6825e012fd54d2f07de0";
const HIGHS_TOP_DIR: &str = "HiGHS-ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da";

fn cache_root() -> PathBuf {
    if let Ok(rust_home) = env::var("DEW_RUST_HOME") {
        return PathBuf::from(rust_home).join("highs");
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home).join(".cache/dew/rust/highs");
    }
    PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set")).join("highs-cache")
}

fn resolve_highs_source(out_dir: &Path) -> PathBuf {
    let root = cache_root();
    let (cached_archive, src_dir) = archive::resolve_verified_archive(
        &root,
        out_dir,
        HIGHS_COMMIT,
        HIGHS_TOP_DIR,
        HIGHS_ARCHIVE_SHA256,
        |tmp_archive| {
            let max_str = archive::MAX_HIGHS_ARCHIVE_BYTES.to_string();
            let mut child = Command::new("curl")
                .args(["-fsSL", "--retry", "3", "--max-filesize", &max_str, HIGHS_ARCHIVE_URL])
                .stdout(Stdio::piped())
                .spawn()
                .map_err(|e| format!("invoke curl to fetch pinned HiGHS source archive: {e}"))?;
            let mut stdout = child
                .stdout
                .take()
                .ok_or_else(|| "curl stdout pipe missing".to_owned())?;
            let stream_res = archive::stream_bounded_to_file(
                &mut stdout,
                HIGHS_ARCHIVE_URL,
                tmp_archive,
                archive::MAX_HIGHS_ARCHIVE_BYTES,
            );
            drop(stdout);
            if let Err(err) = stream_res {
                let _ = child.kill();
                let _ = child.wait();
                return Err(err);
            }
            let status = child
                .wait()
                .map_err(|e| format!("wait for curl fetching {HIGHS_ARCHIVE_URL}: {e}"))?;
            if !status.success() {
                return Err(format!(
                    "curl failed downloading {HIGHS_ARCHIVE_URL} (status={status})"
                ));
            }
            Ok(())
        },
    )
    .unwrap_or_else(|err| panic!("{err}"));
    println!("cargo:rerun-if-changed={}", cached_archive.display());
    src_dir
}

fn verify_c_api_abi(include_dir: &Path) {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set"));
    let check_cpp = out_dir.join("highs_abi_check.cpp");
    fs::write(
        &check_cpp,
        r#"
#include <cstddef>
#include "interfaces/highs_c_api.h"

// Compile-time checks against the installed HiGHS C header on every build (not test-only).
static_assert(sizeof(HighsInt) == sizeof(int), "HighsInt must match c_int");
static_assert(kHighsStatusError == -1, "kHighsStatusError mismatch");
static_assert(kHighsStatusOk == 0, "kHighsStatusOk mismatch");
static_assert(kHighsStatusWarning == 1, "kHighsStatusWarning mismatch");
static_assert(kHighsVarTypeContinuous == 0, "kHighsVarTypeContinuous mismatch");
static_assert(kHighsVarTypeInteger == 1, "kHighsVarTypeInteger mismatch");
static_assert(kHighsOptionTypeBool == 0, "kHighsOptionTypeBool mismatch");
static_assert(kHighsOptionTypeInt == 1, "kHighsOptionTypeInt mismatch");
static_assert(kHighsOptionTypeDouble == 2, "kHighsOptionTypeDouble mismatch");
static_assert(kHighsOptionTypeString == 3, "kHighsOptionTypeString mismatch");
static_assert(kHighsObjSenseMinimize == 1, "kHighsObjSenseMinimize mismatch");
static_assert(kHighsMatrixFormatRowwise == 2, "kHighsMatrixFormatRowwise mismatch");
static_assert(kHighsModelStatusOptimal == 7, "kHighsModelStatusOptimal mismatch");
static_assert(kHighsModelStatusInfeasible == 8, "kHighsModelStatusInfeasible mismatch");
static_assert(kHighsMaximumStringLength == 512, "kHighsMaximumStringLength mismatch");

extern "C" int rime_highs_abi_check(void) {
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
            p_gs) ? 1 : 0;
}
"#,
    )
    .expect("write highs_abi_check.cpp");

    cc::Build::new()
        .cpp(true)
        .file(&check_cpp)
        .include(include_dir)
        .flag_if_supported("-std=c++17")
        .compile("rime_highs_abi_check");
}

fn prepare_cmake_prefix(target: &str, out_dir: &Path) -> PathBuf {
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
    let mut env_vals: Vec<(String, String)> = Vec::with_capacity(env_keys.len());
    for key in env_keys {
        println!("cargo:rerun-if-env-changed={key}");
        let val = env::var(&key).unwrap_or_default();
        env_vals.push((key, val));
    }
    let pairs: Vec<(&str, &str)> = env_vals
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let (prefix, _) = archive::prepare_cmake_prefix(
        out_dir,
        target,
        HIGHS_COMMIT,
        HIGHS_ARCHIVE_SHA256,
        &pairs,
    )
    .unwrap_or_else(|err| panic!("{err}"));
    prefix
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
    println!("cargo:rerun-if-changed=src/archive.rs");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_FEATURE");
    println!("cargo:rerun-if-env-changed=DEW_RUST_HOME");

    let target = env::var("TARGET").expect("TARGET set");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set"));
    let cmake_prefix = prepare_cmake_prefix(&target, &out_dir);
    let crt_static = env::var("CARGO_CFG_TARGET_FEATURE")
        .unwrap_or_default()
        .split(',')
        .any(|f| f == "crt-static");

    let src_dir = resolve_highs_source(&out_dir);
    verify_highs_license(&src_dir);
    let mut cfg = cmake::Config::new(&src_dir);
    cfg.out_dir(&cmake_prefix)
        .profile("Release")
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
