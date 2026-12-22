//! Peak live memory of a set of buffer intervals, verified (Verus, `rust/verus/rime_remat_live.rs`,
//! which includes this file itself).
//!
//! The one evaluator every rematerialization plan is priced and accepted by: the schedule sweep
//! ([`super::sweep`]) and the expanded DAG replay ([`super::liveness`]) both hand it their
//! intervals. Buffers of one slot share its memory, so a slot takes its largest live buffer's bytes
//! and the memory live at a time is the slots' sum. [`live_profile`] sweeps the intervals' ends in
//! time order, each slot's live buffers in a tournament tree (`O(N log N)`), and proves of what it
//! returns, for every time and not only the ones it visits:
//! - no time has more than `peak_bytes` live, `peak_time` has exactly that, and no earlier time does;
//! - each time in `over_budget` is over the budget, and there are none exactly where the peak fits it.
//!
//! Trusted beside Verus itself: the standard library's sort (`sort_events`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(not(verus_keep_ghost))]
macro_rules! proof {
    ($($tt:tt)*) => {};
}

#[cfg(not(verus_keep_ghost))]
macro_rules! proof_decl {
    ($($tt:tt)*) => {};
}

/// A buffer of `bytes` bytes live from `start` until before `end` (never, where `start >= end`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub start: u64,
    pub end: u64,
    pub bytes: u64,
}

/// What [`live_profile`] finds.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveProfile {
    /// The most bytes live at any time.
    pub peak_bytes: u128,
    /// The first time they are (`0` where nothing is ever live).
    pub peak_time: u64,
    /// The times an interval starts or ends at which more than the budget is live, ascending.
    pub over_budget: Vec<u64>,
}

/// Buffer `entry` of slot `slot` opening or closing at `time`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Event {
    time: u64,
    opens: bool,
    slot: usize,
    entry: usize,
}

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    pub open spec fn covers(iv: Interval, t: int) -> bool {
        iv.start <= t && t < iv.end
    }

    /// The bytes slot `slot`'s first `n` buffers take at time `t`: the largest live one's.
    pub open spec fn slot_live(slot: Seq<Interval>, t: int, n: int) -> int
        decreases n,
    {
        if n <= 0 {
            0
        } else {
            let before = slot_live(slot, t, n - 1);
            if covers(slot[n - 1], t) && slot[n - 1].bytes > before {
                slot[n - 1].bytes as int
            } else {
                before
            }
        }
    }

    /// The bytes the first `n` slots take at time `t`.
    pub open spec fn live_at(slots: Seq<Vec<Interval>>, t: int, n: int) -> int
        decreases n,
    {
        if n <= 0 {
            0
        } else {
            live_at(slots, t, n - 1) + slot_live(slots[n - 1]@, t, slots[n - 1]@.len() as int)
        }
    }

    /// The bytes live at time `t`.
    pub open spec fn live(slots: Seq<Vec<Interval>>, t: int) -> int {
        live_at(slots, t, slots.len() as int)
    }

    /// `bytes` is over the budget; nothing is over none.
    pub open spec fn exceeds(budget: Option<u64>, bytes: int) -> bool {
        match budget {
            Some(limit) => bytes > limit,
            None => false,
        }
    }

    /// Each slot's `2 * m` tree nodes lie apart, in slot order, below `len`.
    spec fn laid_out(base: Seq<usize>, slots: Seq<Vec<Interval>>, n: int, len: int) -> bool {
        base.len() == n
            && (forall|s: int| 0 <= s < n ==>
                #[trigger] base[s] + 2 * slots[s]@.len() <= len)
            && (forall|s: int, r: int| 0 <= s < r < n ==>
                #[trigger] base[s] + 2 * slots[s]@.len() <= #[trigger] base[r])
    }

    /// Node `k` of the tree of `m` leaves at `b` holds its two children's larger value. The leaves
    /// are nodes `m..2 * m`, the root node `1`.
    spec fn node_ok(tree: Seq<u64>, b: int, k: int) -> bool {
        tree[b + k] == if tree[b + 2 * k] >= tree[b + 2 * k + 1] {
            tree[b + 2 * k]
        } else {
            tree[b + 2 * k + 1]
        }
    }

    spec fn heap(tree: Seq<u64>, b: int, m: int) -> bool {
        forall|k: int| 1 <= k < m ==> #[trigger] node_ok(tree, b, k)
    }

    /// The root of a slot's tree, `0` for a slot of no buffers.
    spec fn root(tree: Seq<u64>, base: Seq<usize>, slots: Seq<Vec<Interval>>, s: int) -> int {
        if slots[s]@.len() == 0 { 0 } else { tree[base[s] + 1] as int }
    }

    spec fn roots(tree: Seq<u64>, base: Seq<usize>, slots: Seq<Vec<Interval>>, n: int) -> int
        decreases n,
    {
        if n <= 0 { 0 } else { roots(tree, base, slots, n - 1) + root(tree, base, slots, n - 1) }
    }

    spec fn is_event(e: Event, opens: bool, s: int, j: int) -> bool {
        e.opens == opens && e.slot == s && e.entry == j
    }

    /// One of the first `p` events opens (or closes) buffer `j` of slot `s`.
    spec fn happened(events: Seq<Event>, p: int, opens: bool, s: int, j: int) -> bool {
        exists|k: int| 0 <= k < p && #[trigger] is_event(events[k], opens, s, j)
    }

    /// An event is one of a buffer's that is live at some time.
    spec fn event_ok(e: Event, slots: Seq<Vec<Interval>>, n: int) -> bool {
        e.slot < n && e.entry < slots[e.slot as int]@.len() && ({
            let iv = slots[e.slot as int]@[e.entry as int];
            iv.start < iv.end && e.time == if e.opens { iv.start } else { iv.end }
        })
    }

    spec fn events_ok(events: Seq<Event>, slots: Seq<Vec<Interval>>, n: int) -> bool {
        forall|k: int| 0 <= k < events.len() ==> event_ok(#[trigger] events[k], slots, n)
    }

    /// Every buffer of the first `n` slots (and the first `m` of slot `n`) that is live at some time
    /// opens and closes.
    spec fn complete(events: Seq<Event>, slots: Seq<Vec<Interval>>, n: int, m: int) -> bool {
        forall|s: int, j: int|
            0 <= s && (s < n || (s == n && j < m)) && s < slots.len() && 0 <= j < slots[s]@.len()
                && (#[trigger] slots[s]@[j]).start < slots[s]@[j].end ==>
                happened(events, events.len() as int, true, s, j)
                    && happened(events, events.len() as int, false, s, j)
    }

    spec fn ascending(events: Seq<Event>) -> bool {
        forall|i: int, j: int| 0 <= i <= j < events.len() ==>
            (#[trigger] events[i]).time <= (#[trigger] events[j]).time
    }

    /// What buffer `j` of slot `s` takes after the first `p` events.
    spec fn taken(events: Seq<Event>, p: int, slots: Seq<Vec<Interval>>, s: int, j: int) -> u64 {
        if happened(events, p, true, s, j) && !happened(events, p, false, s, j) {
            slots[s]@[j].bytes
        } else {
            0
        }
    }

    /// Every slot's tree is over what its buffers take after the first `p` events.
    spec fn trees_ok(
        tree: Seq<u64>,
        base: Seq<usize>,
        slots: Seq<Vec<Interval>>,
        events: Seq<Event>,
        p: int,
    ) -> bool {
        (forall|s: int| 0 <= s < slots.len() ==>
            heap(tree, #[trigger] base[s] as int, slots[s]@.len() as int))
            && (forall|s: int, j: int| 0 <= s < slots.len() && 0 <= j < slots[s]@.len() ==>
                tree[base[s] + slots[s]@.len() + j] == #[trigger] taken(events, p, slots, s, j))
    }

    proof fn lemma_slot_live(slot: Seq<Interval>, t: int, n: int)
        requires
            0 <= n <= slot.len(),
        ensures
            0 <= slot_live(slot, t, n),
            forall|j: int| 0 <= j < n && covers(#[trigger] slot[j], t) ==>
                slot[j].bytes <= slot_live(slot, t, n),
            slot_live(slot, t, n) == 0 || exists|j: int|
                0 <= j < n && covers(#[trigger] slot[j], t) && slot[j].bytes == slot_live(slot, t, n),
        decreases n,
    {
        if n > 0 {
            lemma_slot_live(slot, t, n - 1);
            let before = slot_live(slot, t, n - 1);
            if covers(slot[n - 1], t) && slot[n - 1].bytes > before {
                assert(slot[n - 1].bytes == slot_live(slot, t, n));
            } else if before != 0 {
                let j = choose|j: int| 0 <= j < n - 1 && covers(#[trigger] slot[j], t)
                    && slot[j].bytes == before;
                assert(covers(slot[j], t) && slot[j].bytes == slot_live(slot, t, n));
            }
        }
    }

    /// The root is no smaller than any node.
    proof fn lemma_below_root(tree: Seq<u64>, b: int, m: int, k: int)
        requires
            heap(tree, b, m),
            1 <= k < 2 * m,
        ensures
            tree[b + k] <= tree[b + 1],
        decreases k,
    {
        if k > 1 {
            let up = k / 2;
            assert(node_ok(tree, b, up));
            assert(k == 2 * up || k == 2 * up + 1);
            lemma_below_root(tree, b, m, up);
        }
    }

    /// Some leaf holds node `k`'s value.
    proof fn lemma_leaf_of(tree: Seq<u64>, b: int, m: int, k: int) -> (j: int)
        requires
            heap(tree, b, m),
            1 <= k < 2 * m,
        ensures
            0 <= j < m,
            tree[b + m + j] == tree[b + k],
        decreases 2 * m - k,
    {
        if k >= m {
            k - m
        } else {
            assert(node_ok(tree, b, k));
            if tree[b + 2 * k] >= tree[b + 2 * k + 1] {
                lemma_leaf_of(tree, b, m, 2 * k)
            } else {
                lemma_leaf_of(tree, b, m, 2 * k + 1)
            }
        }
    }

    /// The slots' roots sum to no less than any one of them, and to at most `u64::MAX` a slot.
    proof fn lemma_roots_bounds(
        tree: Seq<u64>,
        base: Seq<usize>,
        slots: Seq<Vec<Interval>>,
        n: int,
    )
        requires
            0 <= n <= slots.len(),
        ensures
            0 <= roots(tree, base, slots, n) <= n * u64::MAX,
            forall|s: int| 0 <= s < n ==>
                0 <= #[trigger] root(tree, base, slots, s) <= roots(tree, base, slots, n),
        decreases n,
    {
        if n > 0 {
            lemma_roots_bounds(tree, base, slots, n - 1);
            assert(n * u64::MAX == (n - 1) * u64::MAX + u64::MAX) by (nonlinear_arith);
        }
    }

    proof fn lemma_live_nonnegative(slots: Seq<Vec<Interval>>, t: int, n: int)
        requires
            0 <= n <= slots.len(),
        ensures
            0 <= live_at(slots, t, n),
        decreases n,
    {
        if n > 0 {
            lemma_live_nonnegative(slots, t, n - 1);
            lemma_slot_live(slots[n - 1]@, t, slots[n - 1]@.len() as int);
        }
    }

    /// Changing slot `s`'s root alone changes the sum by as much.
    proof fn lemma_roots_change(
        old_tree: Seq<u64>,
        new_tree: Seq<u64>,
        base: Seq<usize>,
        slots: Seq<Vec<Interval>>,
        s: int,
        n: int,
    )
        requires
            0 <= n <= slots.len(),
            0 <= s < slots.len(),
            forall|r: int| 0 <= r < slots.len() && r != s ==>
                #[trigger] root(new_tree, base, slots, r) == root(old_tree, base, slots, r),
        ensures
            roots(new_tree, base, slots, n) == roots(old_tree, base, slots, n) + if s < n {
                root(new_tree, base, slots, s) - root(old_tree, base, slots, s)
            } else {
                0
            },
        decreases n,
    {
        if n > 0 {
            lemma_roots_change(old_tree, new_tree, base, slots, s, n - 1);
            assert(root(new_tree, base, slots, n - 1) == root(new_tree, base, slots, n - 1));
        }
    }

    /// Slots whose trees are over buffers none of which is taken sum to nothing.
    proof fn lemma_roots_zero(
        tree: Seq<u64>,
        base: Seq<usize>,
        slots: Seq<Vec<Interval>>,
        n: int,
    )
        requires
            0 <= n <= slots.len(),
            laid_out(base, slots, slots.len() as int, tree.len() as int),
            forall|i: int| 0 <= i < tree.len() ==> #[trigger] tree[i] == 0,
        ensures
            roots(tree, base, slots, n) == 0,
        decreases n,
    {
        if n > 0 {
            lemma_roots_zero(tree, base, slots, n - 1);
            assert(base[n - 1] + 2 * slots[n - 1]@.len() <= tree.len());
        }
    }

    /// At a time after the first `p` events and before the rest, a buffer takes its bytes exactly
    /// where it is live.
    proof fn lemma_taken(
        events: Seq<Event>,
        p: int,
        slots: Seq<Vec<Interval>>,
        s: int,
        j: int,
        t: int,
    )
        requires
            0 <= p <= events.len(),
            0 <= s < slots.len(),
            0 <= j < slots[s]@.len(),
            events_ok(events, slots, slots.len() as int),
            complete(events, slots, slots.len() as int, 0),
            forall|k: int| 0 <= k < p ==> (#[trigger] events[k]).time <= t,
            forall|k: int| p <= k < events.len() ==> t < (#[trigger] events[k]).time,
        ensures
            taken(events, p, slots, s, j) == if covers(slots[s]@[j], t) { slots[s]@[j].bytes } else { 0 },
    {
        let iv = slots[s]@[j];
        let all = events.len() as int;
        if iv.start < iv.end {
            assert(happened(events, all, true, s, j) && happened(events, all, false, s, j));
            let o = choose|k: int| 0 <= k < all && #[trigger] is_event(events[k], true, s, j);
            let c = choose|k: int| 0 <= k < all && #[trigger] is_event(events[k], false, s, j);
            assert(event_ok(events[o], slots, slots.len() as int));
            assert(event_ok(events[c], slots, slots.len() as int));
            if iv.start <= t {
                assert(o < p);
                assert(happened(events, p, true, s, j));
            }
            if iv.end <= t {
                assert(c < p);
                assert(happened(events, p, false, s, j));
            }
        }
        if happened(events, p, true, s, j) {
            let k = choose|k: int| 0 <= k < p && #[trigger] is_event(events[k], true, s, j);
            assert(event_ok(events[k], slots, slots.len() as int));
            assert(iv.start <= t && iv.start < iv.end);
        }
        if happened(events, p, false, s, j) {
            let k = choose|k: int| 0 <= k < p && #[trigger] is_event(events[k], false, s, j);
            assert(event_ok(events[k], slots, slots.len() as int));
            assert(iv.end <= t);
        }
    }

    /// At such a time the slots' roots sum to the bytes live.
    proof fn lemma_roots_live(
        tree: Seq<u64>,
        base: Seq<usize>,
        slots: Seq<Vec<Interval>>,
        events: Seq<Event>,
        p: int,
        t: int,
        n: int,
    )
        requires
            0 <= n <= slots.len(),
            0 <= p <= events.len(),
            laid_out(base, slots, slots.len() as int, tree.len() as int),
            events_ok(events, slots, slots.len() as int),
            complete(events, slots, slots.len() as int, 0),
            trees_ok(tree, base, slots, events, p),
            forall|k: int| 0 <= k < p ==> (#[trigger] events[k]).time <= t,
            forall|k: int| p <= k < events.len() ==> t < (#[trigger] events[k]).time,
        ensures
            roots(tree, base, slots, n) == live_at(slots, t, n),
        decreases n,
    {
        if n > 0 {
            lemma_roots_live(tree, base, slots, events, p, t, n - 1);
            let s = n - 1;
            let slot = slots[s]@;
            let m = slot.len() as int;
            let b = base[s] as int;
            lemma_slot_live(slot, t, m);
            if m > 0 {
                assert(heap(tree, b, m));
                let top = tree[b + 1];
                // The root is some leaf's: nothing, or a live buffer's bytes.
                let j = lemma_leaf_of(tree, b, m, 1);
                assert(tree[base[s] + slots[s]@.len() + j] == taken(events, p, slots, s, j));
                lemma_taken(events, p, slots, s, j, t);
                assert(top <= slot_live(slot, t, m));
                // The largest live buffer's leaf is below it.
                if slot_live(slot, t, m) != 0 {
                    let i = choose|i: int| 0 <= i < m && covers(#[trigger] slot[i], t)
                        && slot[i].bytes == slot_live(slot, t, m);
                    assert(tree[base[s] + slots[s]@.len() + i] == taken(events, p, slots, s, i));
                    lemma_taken(events, p, slots, s, i, t);
                    lemma_below_root(tree, b, m, m + i);
                    assert(b + (m + i) == b + m + i);
                }
            }
        }
    }

    /// Replacing one leaf of slot `s` as event `p` has it keeps every tree over what is taken.
    proof fn lemma_event_applied(
        old_tree: Seq<u64>,
        new_tree: Seq<u64>,
        base: Seq<usize>,
        slots: Seq<Vec<Interval>>,
        events: Seq<Event>,
        p: int,
    )
        requires
            0 <= p < events.len(),
            new_tree.len() == old_tree.len(),
            laid_out(base, slots, slots.len() as int, old_tree.len() as int),
            events_ok(events, slots, slots.len() as int),
            ascending(events),
            trees_ok(old_tree, base, slots, events, p),
            ({
                let e = events[p];
                let b = base[e.slot as int] as int;
                let m = slots[e.slot as int]@.len() as int;
                &&& heap(new_tree, b, m)
                &&& new_tree[b + m + e.entry] == if e.opens {
                    slots[e.slot as int]@[e.entry as int].bytes
                } else {
                    0
                }
                &&& forall|i: int| 0 <= i < m && i != e.entry ==>
                    #[trigger] new_tree[b + m + i] == old_tree[b + m + i]
                &&& forall|i: int| 0 <= i < old_tree.len() && !(b <= i < b + 2 * m) ==>
                    #[trigger] new_tree[i] == old_tree[i]
            }),
        ensures
            trees_ok(new_tree, base, slots, events, p + 1),
    {
        let e = events[p];
        let es = e.slot as int;
        let ej = e.entry as int;
        let count = slots.len() as int;
        assert(event_ok(e, slots, count));
        assert forall|s: int| 0 <= s < count implies
            heap(new_tree, #[trigger] base[s] as int, slots[s]@.len() as int)
        by {
            if s != es {
                let b = base[s] as int;
                let m = slots[s]@.len() as int;
                assert(heap(old_tree, b, m));
                assert(b + 2 * m <= old_tree.len());
                if s < es {
                    assert(base[s] + 2 * slots[s]@.len() <= base[es]);
                } else {
                    assert(base[es] + 2 * slots[es]@.len() <= base[s]);
                }
                assert forall|k: int| 1 <= k < m implies #[trigger] node_ok(new_tree, b, k) by {
                    assert(node_ok(old_tree, b, k));
                }
            }
        }
        assert forall|s: int, j: int| 0 <= s < count && 0 <= j < slots[s]@.len() implies
            new_tree[base[s] + slots[s]@.len() + j] == #[trigger] taken(events, p + 1, slots, s, j)
        by {
            assert(old_tree[base[s] + slots[s]@.len() + j] == taken(events, p, slots, s, j));
            assert(base[s] + 2 * slots[s]@.len() <= old_tree.len());
            if s == es && j == ej {
                assert(is_event(events[p], e.opens, s, j));
                assert(happened(events, p + 1, e.opens, s, j));
                if e.opens && happened(events, p + 1, false, s, j) {
                    // A buffer closes after it opens.
                    let k = choose|k: int| 0 <= k < p + 1 && #[trigger] is_event(events[k], false, s, j);
                    assert(event_ok(events[k], slots, count));
                    assert(events[k].time <= events[p].time);
                    assert(false);
                }
            } else {
                assert forall|opens: bool| #[trigger] happened(events, p + 1, opens, s, j)
                    == happened(events, p, opens, s, j)
                by {
                    if happened(events, p + 1, opens, s, j) {
                        let k = choose|k: int| 0 <= k < p + 1 && #[trigger] is_event(events[k], opens, s, j);
                        assert(k != p);
                        assert(happened(events, p, opens, s, j));
                    }
                    if happened(events, p, opens, s, j) {
                        let k = choose|k: int| 0 <= k < p && #[trigger] is_event(events[k], opens, s, j);
                        assert(happened(events, p + 1, opens, s, j));
                    }
                }
                assert(taken(events, p + 1, slots, s, j) == taken(events, p, slots, s, j));
                if s < es {
                    assert(base[s] + 2 * slots[s]@.len() <= base[es]);
                } else if s > es {
                    assert(base[es] + 2 * slots[es]@.len() <= base[s]);
                }
            }
        }
    }

    /// An event list longer by one keeps what had happened.
    proof fn lemma_happened_push(events: Seq<Event>, e: Event)
        ensures
            forall|opens: bool, s: int, j: int|
                happened(events, events.len() as int, opens, s, j) ==>
                    #[trigger] happened(events.push(e), events.push(e).len() as int, opens, s, j),
            happened(
                events.push(e),
                events.push(e).len() as int,
                e.opens,
                e.slot as int,
                e.entry as int,
            ),
    {
        let longer = events.push(e);
        assert forall|opens: bool, s: int, j: int|
            happened(events, events.len() as int, opens, s, j) implies
                #[trigger] happened(longer, longer.len() as int, opens, s, j)
        by {
            let k = choose|k: int| 0 <= k < events.len() && #[trigger] is_event(events[k], opens, s, j);
            assert(is_event(longer[k], opens, s, j));
        }
        assert(is_event(longer[events.len() as int], e.opens, e.slot as int, e.entry as int));
    }
}

/// Sorts `events` by time (the standard library's sort): the same events, ascending.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ensures
        final(events)@.len() == old(events)@.len(),
        ascending(final(events)@),
        forall|e: Event| #[trigger] final(events)@.contains(e) <==> old(events)@.contains(e),
))]
#[cfg_attr(verus_keep_ghost, verifier::external_body)]
fn sort_events(events: &mut [Event]) {
    events.sort_unstable_by_key(|e| e.time);
}

/// Sets leaf `entry` of the tree of `m` leaves at `b` to `value`, and the nodes above it to match.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    requires
        entry < m,
        b + 2 * m <= old(tree).len(),
        heap(old(tree)@, b as int, m as int),
    ensures
        final(tree)@.len() == old(tree)@.len(),
        heap(final(tree)@, b as int, m as int),
        final(tree)@[b + m + entry] == value,
        forall|i: int| 0 <= i < m && i != entry ==>
            #[trigger] final(tree)@[b + m + i] == old(tree)@[b + m + i],
        forall|i: int| 0 <= i < old(tree)@.len() && !(b <= i < b + 2 * m) ==>
            #[trigger] final(tree)@[i] == old(tree)@[i],
))]
fn set_leaf(tree: &mut [u64], b: usize, m: usize, entry: usize, value: u64) {
    proof_decl! {
        let ghost before = tree@;
        assert(b + 2 * m <= usize::MAX);
    }
    let mut k = m + entry;
    tree[b + k] = value;
    proof! {
        assert forall|i: int| 1 <= i < m && i != k as int / 2 implies
            #[trigger] node_ok(tree@, b as int, i)
        by {
            assert(node_ok(before, b as int, i));
        }
    }
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            1 <= k < 2 * m,
            entry < m,
            b + 2 * m <= tree@.len(),
            b + 2 * m <= usize::MAX,
            tree@.len() == before.len(),
            forall|i: int| 1 <= i < m && i != k as int / 2 ==> #[trigger] node_ok(tree@, b as int, i),
            tree@[b + m + entry] == value,
            forall|i: int| 0 <= i < m && i != entry ==>
                #[trigger] tree@[b + m + i] == before[b + m + i],
            forall|i: int| 0 <= i < before.len() && !(b <= i < b + 2 * m) ==>
                #[trigger] tree@[i] == before[i],
        decreases k,
    ))]
    while k > 1 {
        k /= 2;
        proof_decl! {
            let ghost prior = tree@;
        }
        let left = tree[b + 2 * k];
        let right = tree[b + 2 * k + 1];
        tree[b + k] = if left >= right { left } else { right };
        proof! {
            assert forall|i: int| 1 <= i < m && i != k as int / 2 implies
                #[trigger] node_ok(tree@, b as int, i)
            by {
                if i != k {
                    assert(node_ok(prior, b as int, i));
                }
            }
        }
    }
}

/// The most bytes `slots`' buffers have live at any time, the first time they do, and the times the
/// bytes live pass `budget` (none looked for without one).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        forall|t: int| #[trigger] live(slots@, t) <= ret.peak_bytes,
        live(slots@, ret.peak_time as int) == ret.peak_bytes,
        forall|t: int| 0 <= t < ret.peak_time ==> #[trigger] live(slots@, t) < ret.peak_bytes,
        ret.over_budget@.len() == 0 <==> !exceeds(budget, ret.peak_bytes as int),
        forall|k: int| 0 <= k < ret.over_budget@.len() ==>
            exceeds(budget, live(slots@, (#[trigger] ret.over_budget@[k]) as int)),
))]
pub fn live_profile(slots: &[Vec<Interval>], budget: Option<u64>) -> LiveProfile {
    let mut base: Vec<usize> = Vec::new();
    let mut tree: Vec<u64> = Vec::new();
    let mut events: Vec<Event> = Vec::new();
    let count = slots.len();
    let mut s: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            s <= count,
            count == slots@.len(),
            laid_out(base@, slots@, s as int, tree@.len() as int),
            forall|i: int| 0 <= i < tree@.len() ==> #[trigger] tree@[i] == 0,
            events_ok(events@, slots@, s as int),
            complete(events@, slots@, s as int, 0),
        decreases count - s,
    ))]
    while s < count {
        proof_decl! {
            let ghost placed = base@;
        }
        base.push(tree.len());
        proof! {
            assert(base@.take(s as int) =~= placed);
        }
        let m = slots[s].len();
        let mut j: usize = 0;
        #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
            invariant
                s < count,
                count == slots@.len(),
                m == slots@[s as int]@.len(),
                j <= m,
                base@.len() == s + 1,
                tree@.len() == base@[s as int] + 2 * j,
                laid_out(base@.take(s as int), slots@, s as int, base@[s as int] as int),
                forall|i: int| 0 <= i < tree@.len() ==> #[trigger] tree@[i] == 0,
                events_ok(events@, slots@, s + 1),
                complete(events@, slots@, s as int, j as int),
            decreases m - j,
        ))]
        while j < m {
            tree.push(0);
            tree.push(0);
            let iv = slots[s][j];
            if iv.start < iv.end {
                let opening = Event {
                    time: iv.start,
                    opens: true,
                    slot: s,
                    entry: j,
                };
                let closing = Event {
                    time: iv.end,
                    opens: false,
                    slot: s,
                    entry: j,
                };
                proof! {
                    lemma_happened_push(events@, opening);
                    lemma_happened_push(events@.push(opening), closing);
                }
                events.push(opening);
                events.push(closing);
            }
            j += 1;
        }
        proof! {
            assert forall|r: int| 0 <= r < s implies base@.take(s as int)[r] == #[trigger] base@[r] by {}
        }
        s += 1;
    }

    proof_decl! {
        let ghost built = events@;
    }
    sort_events(events.as_mut_slice());
    proof! {
        let n = slots@.len() as int;
        assert forall|k: int| 0 <= k < events@.len() implies event_ok(#[trigger] events@[k], slots@, n) by {
            assert(events@.contains(events@[k]));
            let i = choose|i: int| 0 <= i < built.len() && built[i] == events@[k];
            assert(event_ok(built[i], slots@, n));
        }
        assert forall|opens: bool, r: int, j: int| happened(built, built.len() as int, opens, r, j) implies
            #[trigger] happened(events@, events@.len() as int, opens, r, j)
        by {
            let k = choose|k: int| 0 <= k < built.len() && #[trigger] is_event(built[k], opens, r, j);
            assert(built.contains(built[k]));
            assert(events@.contains(built[k]));
            let i = choose|i: int| 0 <= i < events@.len() && events@[i] == built[k];
            assert(is_event(events@[i], opens, r, j));
        }
        assert(complete(events@, slots@, n, 0));
        assert(trees_ok(tree@, base@, slots@, events@, 0)) by {
            assert forall|r: int| 0 <= r < n implies
                heap(tree@, #[trigger] base@[r] as int, slots@[r]@.len() as int)
            by {
                assert forall|k: int| 1 <= k < slots@[r]@.len() implies
                    #[trigger] node_ok(tree@, base@[r] as int, k) by {}
            }
        }
        lemma_roots_zero(tree@, base@, slots@, n);
    }

    let mut live_bytes: u128 = 0;
    let mut peak_bytes: u128 = 0;
    let mut peak_time: u64 = 0;
    let mut over_budget: Vec<u64> = Vec::new();
    let total = events.len();
    let mut p: usize = 0;
    proof! {
        assert forall|t: int| (total > 0 ==> t < events@[0].time) implies #[trigger] live(slots@, t) == 0 by {
            lemma_roots_live(tree@, base@, slots@, events@, 0, t, slots@.len() as int);
        }
    }
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            p <= total,
            total == events@.len(),
            count == slots@.len(),
            laid_out(base@, slots@, slots@.len() as int, tree@.len() as int),
            events_ok(events@, slots@, slots@.len() as int),
            complete(events@, slots@, slots@.len() as int, 0),
            ascending(events@),
            trees_ok(tree@, base@, slots@, events@, p as int),
            live_bytes == roots(tree@, base@, slots@, slots@.len() as int),
            forall|k: int| 0 <= k < p && p < total ==>
                (#[trigger] events@[k]).time < events@[p as int].time,
            // Every time before the events left:
            forall|t: int| (p < total ==> t < events@[p as int].time) ==>
                #[trigger] live(slots@, t) <= peak_bytes,
            peak_bytes == 0 || live(slots@, peak_time as int) == peak_bytes,
            forall|t: int| 0 <= t < peak_time ==> #[trigger] live(slots@, t) < peak_bytes,
            peak_bytes == 0 ==> peak_time == 0,
            over_budget@.len() == 0 <==> !exceeds(budget, peak_bytes as int),
            forall|k: int| 0 <= k < over_budget@.len() ==>
                exceeds(budget, live(slots@, (#[trigger] over_budget@[k]) as int)),
        decreases total - p,
    ))]
    while p < total {
        let t = events[p].time;
        proof_decl! {
            let ghost first = p as int;
        }
        #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
            invariant
                first <= p <= total,
                first < total,
                total == events@.len(),
                t == events@[first].time,
                count == slots@.len(),
                laid_out(base@, slots@, slots@.len() as int, tree@.len() as int),
                events_ok(events@, slots@, slots@.len() as int),
                ascending(events@),
                trees_ok(tree@, base@, slots@, events@, p as int),
                live_bytes == roots(tree@, base@, slots@, slots@.len() as int),
                forall|k: int| 0 <= k < p ==> (#[trigger] events@[k]).time <= t,
            decreases total - p,
        ))]
        while p < total && events[p].time == t {
            let e = events[p];
            proof! {
                assert(event_ok(events@[p as int], slots@, slots@.len() as int));
            }
            let b = base[e.slot];
            let m = slots[e.slot].len();
            let value = if e.opens { slots[e.slot][e.entry].bytes } else { 0 };
            proof! {
                assert(base@[e.slot as int] + 2 * slots@[e.slot as int]@.len() <= tree.len());
                assert(heap(tree@, base@[e.slot as int] as int, m as int));
            }
            proof_decl! {
                let ghost prior = tree@;
            }
            let before = tree[b + 1];
            set_leaf(tree.as_mut_slice(), b, m, e.entry, value);
            let after = tree[b + 1];
            proof! {
                let n = slots@.len() as int;
                let es = e.slot as int;
                lemma_event_applied(prior, tree@, base@, slots@, events@, p as int);
                assert forall|r: int| 0 <= r < n && r != es implies
                    #[trigger] root(tree@, base@, slots@, r) == root(prior, base@, slots@, r)
                by {
                    assert(base@[r] + 2 * slots@[r]@.len() <= prior.len());
                    if r < es {
                        assert(base@[r] + 2 * slots@[r]@.len() <= base@[es]);
                    } else {
                        assert(base@[es] + 2 * slots@[es]@.len() <= base@[r]);
                    }
                }
                lemma_roots_change(prior, tree@, base@, slots@, es, n);
                lemma_roots_bounds(prior, base@, slots@, n);
                lemma_roots_bounds(tree@, base@, slots@, n);
                assert(root(prior, base@, slots@, es) == before);
                assert(root(tree@, base@, slots@, es) == after);
                assert(n * u64::MAX <= u64::MAX * u64::MAX) by (nonlinear_arith)
                    requires n <= u64::MAX;
            }
            live_bytes = live_bytes - before as u128 + after as u128;
            p += 1;
        }
        proof! {
            assert forall|u: int| t <= u && (p < total ==> u < events@[p as int].time) implies
                #[trigger] live(slots@, u) == live_bytes
            by {
                lemma_roots_live(tree@, base@, slots@, events@, p as int, u, slots@.len() as int);
            }
            assert(live(slots@, t as int) == live_bytes);
        }
        if live_bytes > peak_bytes {
            peak_bytes = live_bytes;
            peak_time = t;
        }
        let over = match budget {
            Some(limit) => live_bytes > limit as u128,
            None => false,
        };
        if over {
            over_budget.push(t);
        }
    }
    proof! {
        lemma_live_nonnegative(slots@, 0, slots@.len() as int);
    }
    LiveProfile {
        peak_bytes,
        peak_time,
        over_budget,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, evaluated at one time.
    fn live(slots: &[Vec<Interval>], t: u64) -> u128 {
        slots
            .iter()
            .map(|slot| {
                let largest = slot
                    .iter()
                    .filter(|iv| iv.start <= t && t < iv.end)
                    .map(|iv| iv.bytes)
                    .max();
                u128::from(largest.unwrap_or(0))
            })
            .sum()
    }

    /// The profile of slots of nested, abutting, empty and never-live intervals is the definition's
    /// at every time, whichever buffer of a slot opens or closes first.
    #[test]
    fn profile_is_the_definition_at_every_time() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut draw = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for _ in 0..400 {
            let slots: Vec<Vec<Interval>> = (0..draw(6))
                .map(|_| {
                    (0..draw(6))
                        .map(|_| Interval {
                            start: draw(12),
                            end: draw(12),
                            bytes: draw(5) * (u64::MAX / 4),
                        })
                        .collect()
                })
                .collect();
            let budget = draw(5) * (u64::MAX / 4);
            let found = live_profile(&slots, Some(budget));
            let peak = (0..13).map(|t| live(&slots, t)).max().unwrap();
            assert_eq!(found.peak_bytes, peak, "{slots:?}");
            let first = (0..13).find(|&t| live(&slots, t) == peak).unwrap();
            assert_eq!(found.peak_time, first, "{slots:?}");
            let edge = |t: u64| {
                slots
                    .iter()
                    .flatten()
                    .any(|iv| iv.start < iv.end && (iv.start == t || iv.end == t))
            };
            let over: Vec<u64> = (0..13)
                .filter(|&t| edge(t) && live(&slots, t) > u128::from(budget))
                .collect();
            assert_eq!(found.over_budget, over, "{slots:?}");
            assert!(live_profile(&slots, None).over_budget.is_empty());
        }
    }
}
