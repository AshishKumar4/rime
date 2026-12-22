#![feature(proc_macro_hygiene)]

//! Unbounded Verus SMT verification harness for `rime-algebra`'s peak live-memory evaluator
//! (`rust/crates/rime-algebra/src/remat/live.rs`), which every rematerialization plan is priced and
//! accepted by.
//!
//! Includes the production file directly via `#[path]` (zero shadow model). What it proves of
//! `live_profile` quantifies over every time, not the times the sweep visits; the callers below are
//! what a planner concludes from it.

#[path = "../crates/rime-algebra/src/remat/live.rs"]
pub mod live;

use vstd::prelude::*;

use live::*;

verus! {

/// A plan accepted because its profile's peak fits the budget never has more than the budget live,
/// and one refused has a time at which it does.
fn verify_acceptance_is_the_budget_at_every_time(slots: &[Vec<Interval>], budget: u64) {
    let profile = live_profile(slots, Some(budget));
    if profile.peak_bytes <= budget as u128 {
        assert(forall|t: int| #[trigger] live(slots@, t) <= budget);
        assert(profile.over_budget@.len() == 0);
    } else {
        assert(live(slots@, profile.peak_time as int) > budget);
        assert(profile.over_budget@.len() > 0);
        assert(live(slots@, profile.over_budget@[0] as int) > budget);
    }
}

/// The peak is the maximum, whatever budget is asked about.
fn verify_peak_is_independent_of_the_budget(slots: &[Vec<Interval>], budget: Option<u64>) {
    let asked = live_profile(slots, budget);
    let plain = live_profile(slots, None);
    assert(live(slots@, asked.peak_time as int) <= plain.peak_bytes);
    assert(live(slots@, plain.peak_time as int) <= asked.peak_bytes);
    assert(asked.peak_bytes == plain.peak_bytes);
    assert(plain.over_budget@.len() == 0);
}

/// No buffers, nothing live.
fn verify_no_buffers_take_nothing(slots: &[Vec<Interval>])
    requires
        slots@.len() == 0,
{
    let profile = live_profile(slots, None);
    assert(live(slots@, profile.peak_time as int) == 0);
    assert(profile.peak_bytes == 0);
}

fn main() {}

} // verus!
