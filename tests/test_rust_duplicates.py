"""Behavioral tests for Rime's Rust duplicate-code checker (`tools/duplicates.py`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "rime_duplicates", Path(__file__).resolve().parent.parent / "tools" / "duplicates.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_detects_exact_text_and_renamed_structural_rust_duplicates():
    fn_a = """
pub fn swizzle_alpha(base: u32, row: u32, stride: u32) -> u32 {
    let mut acc = base;
    let mask = 0x70u32;
    let shifted = (row * stride) >> 3;
    let mixed = acc ^ (shifted & mask);
    acc = mixed.wrapping_add(row);
    if acc > 1024 {
        acc -= 1024;
    }
    acc
}
"""
    fn_b_renamed = """
pub fn swizzle_beta(ptr: u32, idx: u32, pitch: u32) -> u32 {
    let mut total = ptr;
    let bits = 0x30u32;
    let hi = (idx * pitch) >> 4;
    let out = total ^ (hi & bits);
    total = out.wrapping_add(idx);
    if total > 2048 {
        total -= 2048;
    }
    total
}
"""
    fn_distinct = """
pub fn totally_different(xs: &[u64]) -> u64 {
    let mut prod = 1u64;
    for &x in xs {
        prod = prod.saturating_mul(x);
    }
    prod
}
"""
    # Exact text copy across two files triggers both text and structure.
    exact = _MOD.scan_files({"a.rs": fn_a, "b.rs": fn_a}, reading="all")
    assert any(kind == "text" for kind, _ in exact), exact
    assert any(kind == "fn" for kind, _ in exact), exact

    # Renamed variables + different numeric literals triggers structure while text stays clean.
    renamed = _MOD.scan_files({"a.rs": fn_a, "b.rs": fn_b_renamed}, reading="all")
    assert not any(kind == "text" for kind, _ in renamed), renamed
    assert any(kind == "fn" for kind, _ in renamed), renamed

    # Distinct functions produce zero duplicate groups.
    clean = _MOD.scan_files({"a.rs": fn_a, "b.rs": fn_distinct}, reading="all")
    assert clean == {}, clean

    # `#[cfg(test)]` modules are excluded from structural duplication noise.
    in_tests = f"#[cfg(test)]\nmod tests {{\n{fn_a}\n{fn_b_renamed}\n}}\n"
    assert _MOD.scan_files({"a.rs": in_tests}, reading="structure") == {}
