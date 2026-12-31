//! Who wrote and read each word of memory, for deciding races by happens-before (`#![forbid(unsafe_code)]`).
//!
//! One instruction touches many words: 32 lanes a few each, a copy or a product kilobytes. So [`Shadow`] keeps
//! memory in pages of 64 words, and for each page a short list of [`Touch`]es: an access, the words it touched
//! as a set of bits, and the lane that touched each. What an instruction may do to a page, and what it leaves
//! there, is then decided for all its words at once.

use std::ops::Range;

use super::values::{ALL_LANES, LANES, Val};

/// Which path an access takes to shared memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Proxy {
    /// Loads, stores, `cp.async`, `ldmatrix`.
    Generic,
    /// TMA, `clusterlaunchcontrol` responses and `wgmma` operands, whose completion includes a fence
    /// towards the generic proxy.
    Async,
    /// `tcgen05` operands: the async proxy without that implicit fence.
    Tensor,
}

/// An engine that runs the operations one warp (or warpgroup) issues to it in issue order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Queue {
    /// Of `tcgen05` products, by their clock component.
    Products(u32),
    TensorMemory(u32),
    Wgmma(u32),
}

/// A completed access, or a ticket for one still in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Event {
    pub(super) comp: u32,
    pub(super) time: u32,
    /// Warp epoch and lane, which order lanes of one warp.
    pub(super) epoch: u32,
    pub(super) lane: u8,
    pub(super) proxy: Proxy,
    /// The statement that made the access.
    pub(super) pc: u32,
    /// Of a ticket, the queue its operation is in.
    pub(super) queue: Option<Queue>,
}

/// `Event::comp` of an access whose ticket is `Event::time`.
pub(super) const TICKET: u32 = u32::MAX;
/// `Event::lane` of an access by several lanes: no single lane has observed all of it.
pub(super) const MANY_LANES: u8 = LANES as u8;

/// An [`Event`] by its place in [`Events`] and its lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Access {
    /// The place in [`Events`], which is the same for all lanes of an access.
    pub(super) class: u32,
    pub(super) lane: u8,
}

impl Access {
    /// The same access by `lane`.
    pub(super) const fn by_lane(self, lane: usize) -> Self {
        Self { lane: lane as u8, ..self }
    }

    pub(super) const fn by_many(self) -> Self {
        Self { lane: MANY_LANES, ..self }
    }
}

/// The accesses made so far, but for their lanes.
#[derive(Debug, Default)]
pub(super) struct Events(Vec<Event>);

impl Events {
    pub(super) fn add(&mut self, event: Event) -> Access {
        self.0.push(event);
        Access { class: self.0.len() as u32 - 1, lane: event.lane }
    }

    pub(super) fn get(&self, access: Access) -> Event {
        Event { lane: access.lane, ..self.0[access.class as usize] }
    }

    fn class(&self, class: u32) -> &Event {
        &self.0[class as usize]
    }
}

/// Every byte of a word or cell.
pub(super) const WHOLE: u8 = 0xf;
/// Words in a page.
pub(super) const PAGE: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Write,
    Read,
}

/// The lane that touched each word of a page.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Who {
    /// This one, or [`MANY_LANES`], all of them.
    One(u8),
    /// The words that were not touched have [`Self::NOBODY`].
    Each([u8; PAGE]),
}

impl Who {
    const NOBODY: u8 = u8::MAX;

    fn of(&self, word: usize) -> u8 {
        match self {
            Self::One(lane) => *lane,
            Self::Each(lanes) => lanes[word],
        }
    }

    /// Of `words`, those that the same single lane touched here and in `other`, or several did in both.
    fn agree(&self, other: &Self, words: u64) -> u64 {
        match (self, other) {
            (Self::One(a), Self::One(b)) => if a == b { words } else { 0 },
            (Self::Each(a), Self::Each(b)) if a == b => words,
            _ => bits(words).filter(|word| self.of(*word) == other.of(*word)).fold(0, |all, word| all | 1 << word),
        }
    }

    /// Whether whoever touched each of `words` in `other` did here too, alone or among several.
    fn covers(&self, other: &Self, words: u64) -> bool {
        *self == Self::One(MANY_LANES)
            || self == other
            || bits(words).all(|word| self.of(word) == MANY_LANES || self.of(word) == other.of(word))
    }

    /// Adds `more`, touched by `lane`, to `words`, whose lanes these are. What it touched too is of several.
    fn add(&mut self, words: &mut u64, more: u64, lane: u8) {
        if *self != Self::One(lane) {
            let touched = *words;
            let lanes = self.each(touched);
            for word in bits(more) {
                let again = touched >> word & 1 == 1 && lanes[word] != lane;
                lanes[word] = if again { MANY_LANES } else { lane };
            }
        }
        *words |= more;
    }

    /// The lane of each of `words`, one by one.
    fn each(&mut self, words: u64) -> &mut [u8; PAGE] {
        if let Self::One(all) = *self {
            let mut lanes = [Self::NOBODY; PAGE];
            bits(words).for_each(|word| lanes[word] = all);
            *self = Self::Each(lanes);
        }
        match self {
            Self::Each(lanes) => lanes,
            Self::One(_) => unreachable!("it was just written out"),
        }
    }

    /// Makes `lane` the one that touched each of `words`, all of which are among those touched, or none.
    fn set(&mut self, touched: u64, words: u64, lane: impl Fn(usize) -> u8) {
        if let Self::One(all) = self
            && bits(words).all(|word| lane(word) == *all)
        {
            return;
        }
        let lanes = self.each(touched);
        bits(words).for_each(|word| lanes[word] = lane(word));
    }

    /// Forgets who touched `words`.
    fn clear(&mut self, words: u64) {
        if let Self::Each(lanes) = self {
            bits(words).for_each(|word| lanes[word] = Self::NOBODY);
        }
    }
}

/// The members of a set of words.
pub(super) fn bits(mut words: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let word = (words != 0).then_some(words.trailing_zeros() as usize);
        words &= words.wrapping_sub(1);
        word
    })
}

/// Words of one page that one access touches, the same bytes of each.
#[derive(Debug, Clone)]
pub(super) struct Part {
    pub(super) page: usize,
    pub(super) words: u64,
    pub(super) bytes: u8,
    who: Who,
}

/// The parts of `span`, all touched by `lane`.
pub(super) fn parts(span: Range<usize>, bytes: u8, lane: u8) -> impl Iterator<Item = Part> {
    (span.start / PAGE..span.end.div_ceil(PAGE)).map(move |page| {
        let start = page * PAGE;
        let (from, to) = (span.start.max(start) - start, span.end.min(start + PAGE) - start);
        let words = (((1u128 << (to - from)) - 1) as u64) << from;
        Part { page, words, bytes, who: Who::One(lane) }
    })
}

impl Part {
    /// `bytes` of each of `words`, all touched by `lane`.
    pub(super) const fn new(page: usize, words: u64, bytes: u8, lane: u8) -> Self {
        Self { page, words, bytes, who: Who::One(lane) }
    }
}

/// What the lanes of a warp touch in one instruction.
#[derive(Debug, Default)]
pub(super) struct Footprint {
    pub(super) parts: Vec<Part>,
    /// Whether two lanes touch the same bytes.
    pub(super) shared: bool,
}

impl Footprint {
    /// Adds the words of `span`, of each of which `lane` touches `bytes`.
    pub(super) fn add(&mut self, span: Range<usize>, bytes: u8, lane: u8) {
        for new in parts(span, bytes, lane) {
            match self.parts.iter_mut().rev().find(|part| part.page == new.page && part.bytes == bytes) {
                Some(part) => {
                    self.shared |= part.words & new.words != 0;
                    part.who.add(&mut part.words, new.words, lane);
                }
                None => self.parts.push(new),
            }
        }
    }

    /// Adds the words of `span`, of each of which `lane` touches `bytes`; [`MANY_LANES`] if all lanes do.
    pub(super) fn add_all(&mut self, span: Range<usize>, bytes: u8, lane: u8) {
        self.shared |= lane == MANY_LANES;
        self.parts.extend(parts(span, bytes, lane));
    }
}

/// An access to some words of a page, and the bytes of each that it touched.
#[derive(Debug, Clone)]
pub(super) struct Touch {
    pub(super) class: u32,
    pub(super) words: u64,
    pub(super) bytes: u8,
    who: Who,
}

impl Touch {
    /// The access that touched `word`.
    fn by(&self, word: usize) -> Access {
        Access { class: self.class, lane: self.who.of(word) }
    }

    /// Of `words`, those that this touched too.
    pub(super) const fn on(&self, words: u64, bytes: u8) -> u64 {
        if self.bytes & bytes == 0 { 0 } else { self.words & words }
    }

    /// The lanes whose accesses to any of `words` these are.
    pub(super) fn lanes(&self, words: u64) -> u32 {
        let of = |lane: u8| if lane == MANY_LANES { ALL_LANES } else { 1 << lane };
        match &self.who {
            Who::One(lane) => of(*lane),
            Who::Each(lanes) => bits(words).fold(0, |all, word| all | of(lanes[word])),
        }
    }

    /// The accesses that touched any of `words`, each with the words it did.
    fn accesses(&self, words: u64) -> impl Iterator<Item = (u64, Access)> + '_ {
        let (all, each) = match self.who {
            Who::One(_) => (words, 0),
            Who::Each(_) => (0, words),
        };
        let all = (all != 0).then(|| (all, self.by(0)));
        all.into_iter().chain(bits(each).map(|word| (1 << word, self.by(word))))
    }

    /// Forgets the words for which `new`, a later touch, stands for this one.
    fn give_way(&mut self, new: &mut Self, events: &Events) {
        let on = self.words & new.words;
        if on == 0 || self.bytes & !new.bytes != 0 {
            return;
        }
        let (old, event) = (events.class(self.class), events.class(new.class));
        if old.comp != event.comp || old.proxy != event.proxy {
            return;
        }
        // Only what comes later stands for something, and only an operation that ends later shows that another ended.
        let in_order = if event.comp == TICKET {
            event.queue.is_some() && event.queue == old.queue && old.time <= event.time
        } else {
            old.time <= event.time && old.epoch <= event.epoch
        };
        let mut replaced = 0;
        if in_order && event.comp != TICKET || old.time == event.time && event.comp == TICKET {
            replaced = self.who.agree(&new.who, on);
            if self.bytes == new.bytes && old.epoch == event.epoch {
                new.who.set(new.words, on & !replaced, |_| MANY_LANES);
                replaced = on;
            }
        }
        if old.pc == event.pc && in_order && replaced != on {
            let covers = |word: &usize| event.comp == TICKET || new.who.of(*word) == MANY_LANES;
            replaced |= bits(on & !replaced).filter(covers).fold(0, |all, word| all | 1 << word);
        }
        self.remove(replaced);
    }

    fn remove(&mut self, words: u64) {
        self.words &= !words;
        self.who.clear(words);
    }
}

/// Writes to one word that do not race with each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Overlap {
    Atomic,
    /// Stores of one statement at addresses tensor data decides: the audit cannot tell their
    /// targets apart, so it does not judge them against each other.
    Scatter(u32),
}

#[derive(Debug, Clone)]
enum Vals {
    Alike(Val),
    Each(Box<[Val; PAGE]>),
}

/// 64 words: what they hold, and the accesses a later one must be ordered after.
#[derive(Debug, Clone)]
pub(super) struct Page {
    vals: Vals,
    /// For each byte of a word, the words where something wrote it.
    written: [u64; 4],
    /// Words of mbarriers.
    pub(super) barrier: u64,
    /// How the last writes of some words may overlap each other.
    overlap: Vec<(Overlap, u64)>,
    /// Of each kind, in the order they were first made.
    touches: [Vec<Touch>; 2],
    /// How many touches of each kind were left when it was last looked which stand for others.
    pruned: [usize; 2],
    /// Writes so far.
    pub(super) version: u32,
}

impl Page {
    const UNTOUCHED: Self = Self {
        vals: Vals::Alike(Val::NEVER_WRITTEN),
        written: [0; 4],
        barrier: 0,
        overlap: Vec::new(),
        touches: [Vec::new(), Vec::new()],
        pruned: [0; 2],
        version: 0,
    };

    pub(super) fn val(&self, word: usize) -> Val {
        match &self.vals {
            Vals::Alike(val) => *val,
            Vals::Each(vals) => vals[word],
        }
    }

    /// What every word holds, where that is one value.
    pub(super) const fn only_val(&self) -> Option<Val> {
        match &self.vals {
            Vals::Alike(val) => Some(*val),
            Vals::Each(_) => None,
        }
    }

    /// Of `words`, those that `overlap` may write at any time.
    pub(super) fn together(&self, words: u64, overlap: Option<Overlap>) -> u64 {
        let known = overlap.and_then(|overlap| self.overlap.iter().find(|(known, _)| *known == overlap));
        known.map_or(0, |(_, on)| on & words)
    }

    /// The words of which something wrote all of `bytes`.
    pub(super) fn written(&self, bytes: u8) -> u64 {
        let each = self.written.iter().enumerate().filter(|(byte, _)| bytes >> byte & 1 == 1);
        each.fold(u64::MAX, |all, (_, words)| all & words)
    }

    /// The words of which something wrote a byte.
    pub(super) fn begun(&self) -> u64 {
        self.written.iter().fold(0, |any, words| any | words)
    }

    /// The bytes of `word` that something wrote.
    pub(super) fn bytes_of(&self, word: usize) -> u8 {
        self.written.iter().enumerate().fold(0, |all, (byte, words)| all | ((words >> word & 1) as u8) << byte)
    }

    pub(super) fn touches(&self, kind: Kind) -> &[Touch] {
        &self.touches[kind as usize]
    }

    /// The accesses of `kind` to `bytes` of any of `words`, each with the words it touched.
    pub(super) fn accesses(
        &self,
        kind: Kind,
        words: u64,
        bytes: u8,
    ) -> impl Iterator<Item = (u64, Access)> + '_ {
        self.touches(kind).iter().flat_map(move |touch| touch.accesses(touch.on(words, bytes)))
    }

    /// First word index in `words` (`0..PAGE`) having any byte in `bytes` not covered by a
    /// recorded read touch satisfying `ordered_read`, or `None` when every byte of every word is
    /// covered. Because every write clears prior reads on overwritten bytes and reads are recorded
    /// only after validating all earlier writes, full read coverage proves those earlier writes
    /// completed before the covering reads finished.
    pub(super) fn first_uncovered_by_read(
        &self,
        words: u64,
        bytes: u8,
        mut ordered_read: impl FnMut(Access) -> bool,
    ) -> Option<usize> {
        let mut uncovered = [0u64; 4];
        for (b, slot) in uncovered.iter_mut().enumerate() {
            if (bytes >> b) & 1 == 1 {
                *slot = words;
            }
        }
        for touch in self.touches(Kind::Read) {
            let hit_bytes = touch.bytes & bytes;
            if hit_bytes == 0 {
                continue;
            }
            for (r_words, access) in touch.accesses(touch.on(words, hit_bytes)) {
                if ordered_read(access) {
                    for (b, slot) in uncovered.iter_mut().enumerate() {
                        if (hit_bytes >> b) & 1 == 1 {
                            *slot &= !r_words;
                        }
                    }
                }
            }
        }
        let any = uncovered[0] | uncovered[1] | uncovered[2] | uncovered[3];
        (any != 0).then(|| any.trailing_zeros() as usize)
    }

    /// Adds the access of class `class` to the words of `part`.
    fn note(&mut self, kind: Kind, part: &Part, class: u32, events: &Events) {
        let touches = &mut self.touches[kind as usize];
        match touches.iter_mut().rev().find(|touch| touch.class == class && touch.bytes == part.bytes) {
            Some(touch) if touch.who.covers(&part.who, part.words) && part.words & !touch.words == 0 => {}
            Some(touch) => {
                let again = touch.words & part.words;
                let apart = again & !touch.who.agree(&part.who, again);
                touch.words |= part.words;
                touch.who.set(touch.words & !part.words | again, part.words, |word| {
                    if apart >> word & 1 == 1 { MANY_LANES } else { part.who.of(word) }
                });
            }
            None => {
                touches.push(Touch { class, words: part.words, bytes: part.bytes, who: part.who.clone() });
                self.prune(kind, events);
            }
        }
    }

    /// Notes that `lane` read `bytes` of `words` in the access of class `class`.
    pub(super) fn note_lane(&mut self, words: u64, bytes: u8, lane: u8, class: u32, events: &Events) {
        let reads = &mut self.touches[Kind::Read as usize];
        match reads.iter_mut().rev().find(|touch| touch.class == class && touch.bytes == bytes) {
            Some(touch) => touch.who.add(&mut touch.words, words, lane),
            None => {
                reads.push(Touch { class, words, bytes, who: Who::One(lane) });
                self.prune(Kind::Read, events);
            }
        }
    }

    /// Once there are twice as many touches of `kind` as were left last time, drops those that later ones stand for:
    /// whoever observes the later one observed them too. Those are the same lane's, and those at the same time by
    /// other lanes, when the later touch becomes one of several. Another lane's from an earlier epoch stays apart:
    /// the later lane has observed it, but only its own lane can fence it, unless they are all of one statement and
    /// the later touch is of several lanes.
    fn prune(&mut self, kind: Kind, events: &Events) {
        let touches = &mut self.touches[kind as usize];
        if touches.len() <= 2 * self.pruned[kind as usize] + 2 {
            return;
        }
        for at in (1..touches.len()).rev() {
            let (older, newer) = touches.split_at_mut(at);
            older.iter_mut().for_each(|old| old.give_way(&mut newer[0], events));
        }
        touches.retain(|touch| touch.words != 0);
        self.pruned[kind as usize] = touches.len();
    }

    /// Notes a read of the words of `part`.
    pub(super) fn note_read(&mut self, part: &Part, class: u32, events: &Events) {
        self.note(Kind::Read, part, class, events);
    }

    /// Notes a write to the words of `part`. It takes the place of all accesses to what it writes, unless `overlap`
    /// says that it may happen at the same time as the last ones.
    pub(super) fn note_write(&mut self, part: &Part, class: u32, overlap: Option<Overlap>, events: &Events) {
        self.version += 1;
        let over = part.words & !self.together(part.words, overlap);
        for touches in &mut self.touches {
            let hit = |touch: &&Touch| touch.on(over, part.bytes) != 0;
            if !touches.iter().filter(hit).any(|touch| touch.bytes & !part.bytes != 0) {
                touches.iter_mut().filter(|touch| hit(&&**touch)).for_each(|touch| touch.remove(over));
                touches.retain(|touch| touch.words != 0);
                continue;
            }
            // What is left of each stays where it is among the others.
            let mut left = Vec::with_capacity(touches.len() + 1);
            for mut touch in touches.drain(..) {
                if touch.on(over, part.bytes) != 0 {
                    let bytes = touch.bytes & !part.bytes;
                    if bytes != 0 {
                        let mut kept = Touch { bytes, ..touch.clone() };
                        kept.remove(!over);
                        left.push(kept);
                    }
                    touch.remove(over);
                }
                if touch.words != 0 {
                    left.push(touch);
                }
            }
            *touches = left;
        }
        self.note(Kind::Write, part, class, events);
        for (byte, words) in self.written.iter_mut().enumerate() {
            *words |= if part.bytes >> byte & 1 == 1 { part.words } else { 0 };
        }
        if overlap.is_some() || !self.overlap.is_empty() {
            self.overlap.iter_mut().for_each(|(_, words)| *words &= !part.words);
            if let Some(overlap) = overlap {
                match self.overlap.iter_mut().find(|(known, _)| *known == overlap) {
                    Some((_, words)) => *words |= part.words,
                    None => self.overlap.push((overlap, part.words)),
                }
            }
            self.overlap.retain(|(_, words)| *words != 0);
        }
    }

    pub(super) fn set_val(&mut self, word: usize, val: Val) {
        if let Vals::Alike(all) = &self.vals {
            if *all == val {
                return;
            }
            self.vals = Vals::Each(Box::new([*all; PAGE]));
        }
        if let Vals::Each(vals) = &mut self.vals {
            vals[word] = val;
        }
    }

    /// Makes `val` what each of `words` holds.
    pub(super) fn fill(&mut self, words: u64, val: Val) {
        if words == u64::MAX {
            self.vals = Vals::Alike(val);
        } else {
            bits(words).for_each(|word| self.set_val(word, val));
        }
    }
}

/// Memory in pages.
#[derive(Debug)]
pub(super) struct Shadow {
    pub(super) pages: Vec<Page>,
}

impl Shadow {
    pub(super) fn new(words: usize) -> Self {
        Self { pages: vec![Page::UNTOUCHED; words.div_ceil(PAGE)] }
    }

    pub(super) fn val(&self, word: usize) -> Val {
        self.pages[word / PAGE].val(word % PAGE)
    }

    /// The accesses of `kind` to `word`.
    pub(super) fn to(&self, word: usize, kind: Kind) -> impl Iterator<Item = Access> + '_ {
        self.pages[word / PAGE].accesses(kind, 1 << (word % PAGE), WHOLE).map(|(_, access)| access)
    }

    /// The first of the words of `parts` that an access of one of `kinds` keeps from being touched, because it is
    /// not `ordered` before, with that access.
    pub(super) fn blocked(
        &self,
        parts: impl IntoIterator<Item = Part>,
        kinds: &[Kind],
        overlap: Option<Overlap>,
        mut ordered: impl FnMut(Access) -> bool,
    ) -> Option<(usize, Kind, Access)> {
        let mut first: Option<(usize, Kind, Access)> = None;
        // Most pages in a row were last touched by the same access.
        let mut last = [None; 2];
        for part in parts {
            let page = &self.pages[part.page];
            for kind in kinds {
                let apart = if *kind == Kind::Write { page.together(part.words, overlap) } else { 0 };
                for (words, access) in page.accesses(*kind, part.words & !apart, part.bytes) {
                    let last = &mut last[*kind as usize];
                    if *last == Some(access) || ordered(access) {
                        *last = Some(access);
                        continue;
                    }
                    let word = part.page * PAGE + words.trailing_zeros() as usize;
                    if first.is_none_or(|(known, _, _)| word < known) {
                        first = Some((word, *kind, access));
                    }
                }
            }
        }
        first
    }

    /// Like [`Self::blocked`] for writes, allowing `first_uncovered(page, words, bytes, access)`
    /// to discharge a write transitively (returning `None`) or pinpoint the first unordered word
    /// within the page (`Some(word_in_page)`).
    pub(super) fn blocked_writes(
        &self,
        parts: impl IntoIterator<Item = Part>,
        overlap: Option<Overlap>,
        mut ordered: impl FnMut(Access) -> bool,
        mut first_uncovered: impl FnMut(usize, u64, u8, Access) -> Option<usize>,
    ) -> Option<(usize, Kind, Access)> {
        let mut first: Option<(usize, Kind, Access)> = None;
        let mut last = None;
        for part in parts {
            let page = &self.pages[part.page];
            let apart = page.together(part.words, overlap);
            for touch in page.touches(Kind::Write) {
                let hit_bytes = touch.bytes & part.bytes;
                if hit_bytes == 0 {
                    continue;
                }
                for (words, access) in touch.accesses(touch.on(part.words & !apart, hit_bytes)) {
                    if last == Some(access) || ordered(access) {
                        last = Some(access);
                        continue;
                    }
                    let Some(word_in_page) = first_uncovered(part.page, words, hit_bytes, access) else {
                        continue;
                    };
                    let word = part.page * PAGE + word_in_page;
                    if first.is_none_or(|(known, _, _)| word < known) {
                        first = Some((word, Kind::Write, access));
                    }
                }
            }
        }
        first
    }

    pub(super) fn note_read(&mut self, part: &Part, class: u32, events: &Events) {
        self.pages[part.page].note_read(part, class, events);
    }

    /// Makes every word of `part` one that this access wrote `val` to.
    pub(super) fn overwrite(&mut self, part: &Part, val: Val, class: u32) {
        let page = &mut self.pages[part.page];
        page.version += 1;
        if part.words == u64::MAX {
            page.touches.iter_mut().for_each(Vec::clear);
            page.overlap.clear();
            (page.written, page.barrier) = ([u64::MAX; 4], 0);
        } else {
            for touches in &mut page.touches {
                touches.iter_mut().for_each(|touch| touch.remove(part.words));
                touches.retain(|touch| touch.words != 0);
            }
            page.overlap.iter_mut().for_each(|(_, words)| *words &= !part.words);
            page.overlap.retain(|(_, words)| *words != 0);
            page.written.iter_mut().for_each(|words| *words |= part.words);
        }
        let writes = &mut page.touches[Kind::Write as usize];
        match writes.iter_mut().find(|touch| touch.class == class && touch.bytes == WHOLE) {
            Some(touch) => {
                touch.words |= part.words;
                touch.who.set(touch.words & !part.words, part.words, |word| part.who.of(word));
            }
            None => writes.push(Touch { class, words: part.words, bytes: WHOLE, who: part.who.clone() }),
        }
        page.fill(part.words, val);
    }

    /// Invalidate only a word's contents. Its physical write must
    /// still participate in ordering and race detection.
    pub(super) fn undefine(&mut self, word: usize) {
        let page = &mut self.pages[word / PAGE];
        let in_page = word % PAGE;
        for written in &mut page.written {
            *written &= !(1 << in_page);
        }
        page.set_val(in_page, Val::NEVER_WRITTEN);
    }

    /// The words that something wrote.
    pub(super) fn written(&self) -> impl Iterator<Item = usize> + '_ {
        let pages = self.pages.iter().enumerate();
        pages.flat_map(|(at, page)| bits(page.begun() | page.barrier).map(move |word| at * PAGE + word))
    }
}

/// Which lanes of a warp have seen the accesses of one class.
#[derive(Debug, Clone, Copy)]
pub(super) struct Seen {
    pub(super) class: u32,
    /// Those for which it does not matter who made them: all lanes, or none.
    pub(super) open: bool,
    /// Whether each has seen its own.
    pub(super) own: bool,
}

impl Seen {
    pub(super) const NOTHING: Self = Self { class: u32::MAX, open: false, own: false };

    /// Whether every lane has seen what `touch` did to its words of `part`.
    pub(super) fn lets(self, part: &Part, touch: &Touch, words: u64) -> bool {
        let mine = |word: usize| touch.who.of(word) == part.who.of(word) && part.who.of(word) != MANY_LANES;
        self.open || self.own && bits(words).all(mine)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(comp: u32, time: u32, epoch: u32) -> Event {
        Event { comp, time, epoch, lane: 0, proxy: Proxy::Generic, pc: 7, queue: None }
    }

    /// Word `word` read by each lane of `lanes`.
    fn by_lanes(word: usize, lanes: Range<u8>) -> Part {
        let mut footprint = Footprint::default();
        lanes.for_each(|lane| footprint.add(word..word + 1, WHOLE, lane));
        footprint.parts.remove(0)
    }

    fn readers(shadow: &Shadow, word: usize, events: &Events) -> Vec<Event> {
        shadow.to(word, Kind::Read).map(|access| events.get(access)).collect()
    }

    /// Reads by many lanes of one statement, epoch after epoch, are as many facts as the last of them.
    #[test]
    fn a_word_read_forever_remembers_its_last_readers() {
        let (mut events, mut shadow) = (Events::default(), Shadow::new(64));
        for epoch in 1..500 {
            let access = events.add(read(0, epoch, epoch));
            shadow.note_read(&by_lanes(3, 0..32), access.class, &events);
            let left = readers(&shadow, 3, &events);
            assert!(left.len() <= 4, "{} accesses are kept", left.len());
            assert_eq!(left.last(), Some(&Event { lane: MANY_LANES, ..read(0, epoch, epoch) }));
        }
    }

    /// A lane's own read from an earlier epoch is kept beside another lane's later one, however often it is looked.
    #[test]
    fn another_lanes_earlier_read_stays() {
        let (mut events, mut shadow) = (Events::default(), Shadow::new(64));
        let mut note = |shadow: &mut Shadow, time: u32, lane: u8| {
            let access = events.add(read(0, time, time));
            shadow.note_read(&by_lanes(9, lane..lane + 1), access.class, &events);
            shadow.pages[0].pruned = [0; 2];
            shadow.pages[0].prune(Kind::Read, &events);
            readers(shadow, 9, &events).iter().map(|event| (event.time, event.lane)).collect::<Vec<_>>()
        };
        note(&mut shadow, 1, 3);
        note(&mut shadow, 2, 5);
        // Two lanes' at one time are one of several.
        assert_eq!(note(&mut shadow, 2, 7), [(1, 3), (2, MANY_LANES)]);
        // The same lane's later read replaces its own.
        assert_eq!(note(&mut shadow, 3, 3), [(2, MANY_LANES), (3, 3)]);
    }

    /// What a store leaves of a wide read is still older than a narrow one made since.
    #[test]
    fn a_split_read_does_not_stand_for_a_later_one() {
        let (mut events, mut shadow) = (Events::default(), Shadow::new(64));
        let half = |bytes| Part::new(0, 1, bytes, 0);
        let mut at = |time| events.add(read(0, time, time)).class;
        let (wide, narrow, store) = (at(1), at(2), at(2));
        shadow.note_read(&half(WHOLE), wide, &events);
        shadow.note_read(&half(0b0011), narrow, &events);
        shadow.pages[0].note_write(&half(0b1100), store, None, &events);
        shadow.pages[0].pruned = [0; 2];
        shadow.note_read(&Part::new(0, 2, WHOLE, 0), narrow, &events);
        let left = readers(&shadow, 0, &events);
        assert!(left.iter().any(|event| event.time == 2), "{left:?}");
    }

    /// Against a list of every access for every byte: whatever mix of sizes, lanes and statements touches a page, a
    /// write is all that is left of what it covers, and no read is lost that nothing later stands for.
    #[test]
    fn pages_know_the_accesses_to_each_byte() {
        let (mut events, mut shadow) = (Events::default(), Shadow::new(128));
        type By = (u32, u8);
        // Per byte: its last write, and the reads since, each as its class and lane.
        let mut model: Vec<(Option<By>, Vec<By>)> = vec![(None, Vec::new()); 512];
        let mut seed = 5u64;
        let mut random = |n: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize % n
        };
        for time in 1..16_000u32 {
            let size = [1, 2, 4, 4, 16][random(5)];
            // Every other thousand works on a few words, where accesses of all sizes meet.
            let (spread, most) = if time / 1000 % 2 == 0 { (16, 12) } else { (2, 3) };
            let (first, step) = (random(spread) * 16, [size, size, 16][random(3)].max(size));
            let access = events.add(Event { pc: random(3) as u32, ..read(random(2) as u32, time, time / 3) });
            let mut footprint = Footprint::default();
            let lanes = 1 + random(most);
            let places: Vec<(u8, Range<usize>)> =
                (0..lanes).map(|lane| (lane as u8, first + lane * step..first + lane * step + size)).collect();
            for (lane, place) in &places {
                let bytes = if size < 4 { ((1u8 << size) - 1) << (place.start % 4) } else { WHOLE };
                footprint.add(place.start / 4..place.end.div_ceil(4), bytes, *lane);
            }
            let writes = random(3) == 0;
            for part in &footprint.parts {
                if !writes && lanes == 1 {
                    let page = &mut shadow.pages[part.page];
                    page.note_lane(part.words, part.bytes, 0, access.class, &events);
                } else if !writes {
                    shadow.note_read(part, access.class, &events);
                } else if part.bytes == WHOLE && random(2) == 0 {
                    shadow.overwrite(part, Val::known(time.into()), access.class);
                } else {
                    shadow.pages[part.page].note_write(part, access.class, None, &events);
                }
            }
            for (lane, place) in places {
                for byte in place {
                    let (write, reads) = &mut model[byte];
                    if writes {
                        (*write, *reads) = (Some((access.class, lane)), Vec::new());
                    } else {
                        reads.push((access.class, lane));
                    }
                }
            }
            for (byte, (write, reads)) in model.iter().enumerate() {
                let (page, word) = (&shadow.pages[byte / 256], byte / 4 % 64);
                let known = |kind| -> Vec<(u32, u8)> {
                    let accesses = page.accesses(kind, 1 << word, 1 << (byte % 4));
                    accesses.map(|(_, access)| (access.class, access.lane)).collect()
                };
                assert_eq!(known(Kind::Write), write.iter().copied().collect::<Vec<_>>(), "byte {byte}");
                assert_eq!(page.bytes_of(word) >> (byte % 4) & 1 == 1, write.is_some());
                let left = known(Kind::Read);
                assert!(left.iter().all(|(class, lane)| *lane == MANY_LANES || reads.contains(&(*class, *lane))));
                for (class, lane) in reads {
                    let old = events.class(*class);
                    let stands_for = |(by, who): &(u32, u8)| {
                        let new = events.class(*by);
                        let later = new.comp == old.comp && new.time >= old.time && new.epoch >= old.epoch;
                        later && (who == lane || *who == MANY_LANES)
                    };
                    assert!(left.iter().any(stands_for), "byte {byte} forgot {old:?} by {lane}");
                }
            }
        }
    }

    #[test]
    fn values_are_kept_word_by_word() {
        let mut shadow = Shadow::new(200);
        let mut model = vec![Val::NEVER_WRITTEN; 256];
        for (i, span) in [0..200, 3..4, 0..128, 60..70, 64..128, 127..129, 190..200].into_iter().enumerate() {
            let val = Val::known(i as u64);
            parts(span.clone(), WHOLE, 0).for_each(|part| shadow.overwrite(&part, val, i as u32));
            model[span].fill(val);
            assert!((0..256).all(|word| shadow.val(word) == model[word]));
        }
        assert_eq!(shadow.written().collect::<Vec<_>>(), (0..200).collect::<Vec<_>>());
    }
}
