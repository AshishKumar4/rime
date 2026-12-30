//! Build script for `rime-highs`: builds pinned MIT-licensed HiGHS statically via CMake with
//! `BUILD_SHARED_EXTRAS_LIB=OFF` (unconditional static stubs, zero `dlopen`, zero `hipo`/BLAS)
//! and compile-time verifies every C API constant and function signature against `highs_c_api.h`
//! without requiring `bindgen` or host `libclang`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[path = "src/archive.rs"]
mod archive;

fn cache_home(out_dir: &Path) -> PathBuf {
    if let Ok(rust_home) = env::var("DEW_RUST_HOME")
        && !rust_home.is_empty()
    {
        return PathBuf::from(rust_home);
    }
    if let Ok(home) = env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home).join(".cache/dew/rust");
    }
    out_dir.join("highs-home")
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

fn toolchain_env_pairs(target: &str) -> Vec<(String, String)> {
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
    env_vals
}

fn prepare_cmake_prefix(
    pin: &archive::ResolvedPinArchive,
    target: &str,
    out_dir: &Path,
    env_vals: &[(String, String)],
) -> PathBuf {
    let pairs: Vec<(&str, &str)> = env_vals
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let (prefix, _) =
        archive::prepare_cmake_prefix(out_dir, target, &pin.commit, &pin.sha256, &pairs)
            .unwrap_or_else(|err| panic!("{err}"));
    prefix
}

fn prebuilt_highs_dir(
    home_dir: &Path,
    pin: &archive::ResolvedPinArchive,
    target: &str,
    crt_static: bool,
    env_vals: &[(String, String)],
) -> PathBuf {
    println!("cargo:rerun-if-env-changed=DEW_RUST_GLIBC");
    let mut key_input = String::new();
    key_input.push_str("HIGHS_PREBUILT_V1\n");
    key_input.push_str("HIGHS_COMMIT=");
    key_input.push_str(&pin.commit);
    key_input.push('\n');
    key_input.push_str("HIGHS_ARCHIVE_SHA256=");
    key_input.push_str(&pin.sha256);
    key_input.push('\n');
    key_input.push_str("TARGET=");
    key_input.push_str(target);
    key_input.push('\n');
    key_input.push_str("CRT_STATIC=");
    key_input.push_str(if crt_static { "1" } else { "0" });
    key_input.push('\n');
    key_input.push_str("OPT_LEVEL=");
    key_input.push_str(&env::var("OPT_LEVEL").unwrap_or_default());
    key_input.push('\n');
    key_input.push_str("DEW_RUST_GLIBC=");
    key_input.push_str(&env::var("DEW_RUST_GLIBC").unwrap_or_default());
    key_input.push('\n');
    for (k, v) in env_vals {
        key_input.push_str(k);
        key_input.push('=');
        key_input.push_str(v);
        key_input.push('\n');
        if !v.is_empty()
            && let Ok(bytes) = fs::read(Path::new(v))
        {
            key_input.push_str(k);
            key_input.push_str("_SHA256=");
            key_input.push_str(&archive::sha256_hex(&bytes));
            key_input.push('\n');
        }
    }
    let key_hash = archive::sha256_hex(key_input.as_bytes());
    home_dir
        .join("highs")
        .join("prebuilt")
        .join(&key_hash[..24])
}

fn has_prebuilt_highs(dir: &Path) -> bool {
    if !dir.join("READY").is_file() {
        return false;
    }
    if !dir
        .join("include")
        .join("highs")
        .join("interfaces")
        .join("highs_c_api.h")
        .is_file()
    {
        return false;
    }
    let has_lib = |name: &str| dir.join("lib").join(name).is_file() || dir.join("lib64").join(name).is_file();
    has_lib("libhighs.a") && has_lib("libhighs_extras.a")
}

fn copy_tree_regular(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        let ty = entry.file_type()?;
        if ty.is_dir() {
            copy_tree_regular(&src_path, &dst_path)?;
        } else if ty.is_file() {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

fn publish_prebuilt_highs(dst: &Path, prebuilt_dir: &Path) {
    let Some(parent) = prebuilt_dir.parent() else {
        return;
    };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    let stage = parent.join(format!(".stage-{}", std::process::id()));
    let _ = fs::remove_dir_all(&stage);
    let ok = (|| -> std::io::Result<()> {
        fs::create_dir_all(&stage)?;
        for sub in ["lib", "lib64", "include"] {
            let src_sub = dst.join(sub);
            if src_sub.is_dir() {
                copy_tree_regular(&src_sub, &stage.join(sub))?;
            }
        }
        fs::write(stage.join("READY"), b"ok\n")?;
        Ok(())
    })();
    if ok.is_ok() && has_prebuilt_highs(&stage) {
        if fs::rename(&stage, prebuilt_dir).is_err() {
            let _ = fs::remove_dir_all(&stage);
        }
    } else {
        let _ = fs::remove_dir_all(&stage);
    }
}

fn verify_highs_license(manifest_dir: &Path, src_dir: &Path) {
    let upstream_path = src_dir.join("LICENSE.txt");
    let upstream = fs::read_to_string(&upstream_path).unwrap_or_else(|e| {
        panic!(
            "pinned HiGHS archive missing LICENSE.txt at {}: {e}",
            upstream_path.display()
        )
    });
    let repo_license = manifest_dir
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
    println!("cargo:rerun-if-changed=highs_pin.txt");
    println!("cargo:rerun-if-changed=highs_archive.py");
    println!("cargo:rerun-if-changed=src/archive.rs");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_FEATURE");
    println!("cargo:rerun-if-env-changed=CARGO_MANIFEST_DIR");
    println!("cargo:rerun-if-env-changed=DEW_RUST_HOME");
    println!("cargo:rerun-if-env-changed=DEW_RUST_KEPT");
    println!("cargo:rerun-if-env-changed=DEW_HIGHS_LOCAL_ONLY");

    // Read runtime CARGO_MANIFEST_DIR (never compile-time env!()) so a cached build_script_build
    // reused from shared CARGO_TARGET_DIR across checkouts resolves the active checkout's files.
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR set"));
    let resolver_script = manifest_dir.join("highs_archive.py");
    let pin_file = manifest_dir.join("highs_pin.txt");
    let target = env::var("TARGET").expect("TARGET set");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set"));
    let home_dir = cache_home(&out_dir);
    let local_only = env::var("DEW_HIGHS_LOCAL_ONLY").as_deref() == Ok("1");
    let kept_dir = if local_only {
        None
    } else {
        env::var("DEW_RUST_KEPT")
            .ok()
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };

    let extracted = archive::resolve_and_extract(
        &resolver_script,
        &pin_file,
        &home_dir,
        kept_dir.as_deref(),
        &out_dir,
        local_only,
        None,
    )
    .unwrap_or_else(|err| panic!("{err}"));
    for warning in &extracted.pin.warnings {
        println!("cargo:warning={warning}");
    }
    println!("cargo:rerun-if-changed={}", extracted.pin.archive_path.display());

    let env_vals = toolchain_env_pairs(&target);
    let crt_static = env::var("CARGO_CFG_TARGET_FEATURE")
        .unwrap_or_default()
        .split(',')
        .any(|f| f == "crt-static");

    verify_highs_license(&manifest_dir, &extracted.src_dir);
    let prebuilt_dir = prebuilt_highs_dir(&home_dir, &extracted.pin, &target, crt_static, &env_vals);
    let dst = if has_prebuilt_highs(&prebuilt_dir) {
        verify_c_api_abi(&prebuilt_dir.join("include").join("highs"));
        prebuilt_dir
    } else {
        let cmake_prefix = prepare_cmake_prefix(&extracted.pin, &target, &out_dir, &env_vals);
        let mut cfg = cmake::Config::new(&extracted.src_dir);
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
        let built_dst = cfg.build();
        verify_c_api_abi(&built_dst.join("include").join("highs"));
        publish_prebuilt_highs(&built_dst, &prebuilt_dir);
        if has_prebuilt_highs(&prebuilt_dir) {
            prebuilt_dir
        } else {
            built_dst
        }
    };

    // Re-run this build script if the linked static archives are absent or replaced in a restored
    // Cargo target cache (e.g. when `target` is restored without the matching prebuilt HiGHS dir).
    for lib_name in ["libhighs.a", "libhighs_extras.a"] {
        for sub in ["lib", "lib64"] {
            let candidate = dst.join(sub).join(lib_name);
            if candidate.is_file() {
                println!("cargo:rerun-if-changed={}", candidate.display());
            }
        }
    }

    if let Ok(exe) = env::current_exe() {
        println!("cargo:rustc-env=RIME_HIGHS_BUILD_SCRIPT={}", exe.display());
    }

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
