//! Into how many parts a kernel splits its longest axis (`#![forbid(unsafe_code)]`).
//!
//! Where a launch has fewer outputs than programs fit on the device, the rest stand idle. Splitting the steps of each
//! output among several programs puts them to work, but every one of them then writes a whole output, and the parts have
//! to be brought together.

use std::num::NonZeroU64;

use rime_facts::work::{cheaper, spans_price, waved_spans};

/// The fewest parts to split `steps` steps into, for each of `outputs` outputs, that take the least time where `wave`
/// programs run at once, or one if no split is faster. A part takes `output_steps` steps' time besides, to write its
/// output. Bringing the parts together is taken to cost what writing whole outputs does, so those count as free.
pub fn derive_splits(outputs: u64, steps: u32, output_steps: u64, wave: u32) -> u32 {
    let wave = match NonZeroU64::new(wave as u64) {
        Some(v) => v,
        None => return 1,
    };
    if steps < 2 {
        return 1;
    }
    let parts = waved_spans(steps as u64, output_steps, outputs, wave, 2);
    let split = spans_price(steps as u64, output_steps, outputs, wave, parts);
    let whole = spans_price(steps as u64, 0, outputs, wave, NonZeroU64::MIN);
    // At most `steps` parts.
    if cheaper(split, whole) { parts.get() as u32 } else { 1 }
}

#[cfg(test)]
mod tests {
    use super::derive_splits;

    #[test]
    fn splits_fill_waves_where_that_is_faster() {
        // One output on 148 programs: every step apart.
        assert_eq!(derive_splits(1, 64, 2, 148), 64);
        // 32 outputs: 4 parts fill 128 of 148 places, and a fifth would start a second wave.
        assert_eq!(derive_splits(32, 64, 2, 148), 4);
        // Halves of 100 outputs take two waves, 68 steps where whole ones take 64. Quarters take three, and 54.
        assert_eq!(derive_splits(100, 64, 2, 148), 4);
        // A full wave gains nothing, nor do ten and one output more.
        assert_eq!(derive_splits(148, 64, 2, 148), 1);
        assert_eq!(derive_splits(1481, 64, 2, 148), 1);
        // Outputs that take longer to write than to compute stay whole.
        assert_eq!(derive_splits(2, 2, 100, 148), 1);
        assert_eq!(derive_splits(0, 64, 2, 148), 1);
        assert_eq!(derive_splits(1, 64, 2, 0), 1);
    }
}
