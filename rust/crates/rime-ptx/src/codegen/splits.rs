//! Into how many parts a kernel splits its longest axis (`#![forbid(unsafe_code)]`).
//!
//! Where a launch has fewer outputs than programs fit on the device, the rest stand idle. Splitting the steps of each
//! output among several programs puts them to work, but every one of them then writes a whole output.

use std::num::NonZeroU64;

use rime_facts::work::waved_spans;

/// The fewest parts to split `steps` steps into, for each of `outputs` outputs, that take the least time where `wave`
/// programs run at once. A part takes `output_steps` steps' time besides, to write its output.
pub fn derive_splits(outputs: u64, steps: u32, output_steps: u64, wave: u32) -> u32 {
    match NonZeroU64::new(wave as u64) {
        // At most `steps`, or one.
        Some(wave) => waved_spans(steps as u64, output_steps, outputs, wave, 1).get() as u32,
        None => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::derive_splits;

    #[test]
    fn splits_fill_a_wave_and_stop_there() {
        // One output on 148 programs: every step apart.
        assert_eq!(derive_splits(1, 64, 2, 148), 64);
        // 32 outputs: 4 parts fill 128 of 148 places, and a fifth would start a second wave.
        assert_eq!(derive_splits(32, 64, 2, 148), 4);
        // Halves of 100 outputs would take two waves, 68 steps where whole ones take 66. Quarters take three, and 54.
        assert_eq!(derive_splits(100, 64, 2, 148), 4);
        assert_eq!(derive_splits(148, 64, 2, 148), 1);
        // Outputs as long to write as to compute.
        assert_eq!(derive_splits(2, 2, 100, 148), 2);
        assert_eq!(derive_splits(0, 64, 2, 148), 1);
        assert_eq!(derive_splits(1, 64, 2, 0), 1);
    }
}
