"""Rust duplicate detection across files and revisions."""

from unittest import TestCase

from tools.duplicates import scan_files


class RustCopies(TestCase):
    def test_detects_exact_and_renamed_copies(self):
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
        exact = scan_files({"a.rs": fn_a, "b.rs": fn_a}, reading="all")
        self.assertIn("text", {kind for kind, _ in exact})
        self.assertIn("fn", {kind for kind, _ in exact})

        # Renamed variables + different numeric literals triggers structure while text stays clean.
        renamed = scan_files({"a.rs": fn_a, "b.rs": fn_b_renamed}, reading="all")
        self.assertNotIn("text", {kind for kind, _ in renamed})
        self.assertIn("fn", {kind for kind, _ in renamed})

        # Moving code preserves the copy count. A second occurrence
        # of a formerly unique block or a third copy is a regression.
        base = {"a.rs": fn_a, "b.rs": fn_b_renamed}
        moved = {"new.rs": fn_a, "b.rs": fn_b_renamed}
        self.assertFalse(scan_files(moved, base=base))
        self.assertTrue(scan_files(moved, base={"b.rs": fn_b_renamed}))
        self.assertTrue(scan_files({**moved, "c.rs": fn_a}, base=base))

        # Instruction and callee changes perform different work.
        def emit(op):
            return 'fn step() {' + ''.join(f'emit("{op}", lane, {i});' for i in range(6)) + '}'

        self.assertFalse(scan_files({"a.rs": emit("min.u32"), "b.rs": emit("max.u32")}))
        self.assertFalse(scan_files({"a.rs": fn_a, "b.rs": fn_b_renamed.replace("wrapping_add", "wrapping_sub")}))

        # Distinct functions produce zero duplicate groups.
        clean = scan_files({"a.rs": fn_a, "b.rs": fn_distinct}, reading="all")
        self.assertFalse(clean)

        # `#[cfg(test)]` modules are excluded from structural duplication noise.
        in_tests = f"#[cfg(test)]\nmod tests {{\n{fn_a}\n{fn_b_renamed}\n}}\n"
        self.assertFalse(scan_files({"a.rs": in_tests}, reading="structure"))
