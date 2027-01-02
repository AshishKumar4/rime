//! Unified `Work`, `Chain`, `Rates`, `UnitSeconds`, `Serial`, schedule pricing (`FusedSchedule`,
//! `WalkSchedule`, `cheaper`), `launch_seconds`, `product_mode`, and `operation_work` rules.
//!
//! Single Rust source of truth shared directly by `rime-algebra`, `rime-schedule`, and Python
//! consumers via `dew._rime.facts` (retiring `templates/cost.py`, `operation_work.py`,
//! `product_modes.py`, and `algebra/cost.py` pricing duplication).

use std::num::{NonZeroU32, NonZeroU64};

use crate::FactsError;
use crate::catalog::TargetSpec;

pub use ratio::{Divisor, Rate};

/// Rates and divisors, made only by their checked constructors: every division pricing takes is by
/// a literal, a rate (positive, `+∞` where unlimited) or a divisor (anything but `±0`).
mod ratio {
    use std::num::{NonZeroU32, NonZeroU64};

    /// A throughput: positive, `+∞` where unlimited.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Rate(f64);

    impl Rate {
        /// The unlimited rate.
        pub const UNLIMITED: Rate = Rate(f64::INFINITY);

        /// `value` as a rate, where it is positive (not zero, negative or NaN).
        pub fn new(value: f64) -> Option<Rate> {
            if value > 0.0 { Some(Rate(value)) } else { None }
        }

        pub fn get(self) -> f64 {
            self.0
        }

        /// The seconds `amount` takes at this rate.
        pub fn per(self, amount: f64) -> f64 {
            amount / self.0
        }

        /// This rate `each` times a second (a per-clock rate at a clock), where the product is a
        /// rate: positive, and infinite only where a factor is (a finite product rounding to zero
        /// or overflowing is none).
        pub fn times(self, each: Rate) -> Option<Rate> {
            let product = self.0 * each.0;
            if product > 0.0
                && (product.is_finite() || self.0.is_infinite() || each.0.is_infinite())
            {
                Some(Rate(product))
            } else {
                None
            }
        }

        /// A count of units each running at one a second: at least one.
        pub fn count(count: NonZeroU32) -> Rate {
            Rate(f64::from(count.get()))
        }

        /// This rate shared by `count`, where the share is a rate (no underflow to zero).
        pub fn shared(self, count: NonZeroU32) -> Option<Rate> {
            Rate::new(Divisor::count(NonZeroU64::from(count)).quotient(self.0))
        }
    }

    /// A divisor: any value but `±0`.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Divisor(f64);

    impl From<Rate> for Divisor {
        fn from(rate: Rate) -> Divisor {
            Divisor(rate.0)
        }
    }

    impl Divisor {
        /// `value` as a divisor, where it is not `±0`.
        pub fn new(value: f64) -> Option<Divisor> {
            if value != 0.0 {
                Some(Divisor(value))
            } else {
                None
            }
        }

        /// A count as a divisor: at least one.
        pub fn count(count: NonZeroU64) -> Divisor {
            Divisor(count.get() as f64)
        }

        /// A ring's stages as a divisor: at least one.
        pub fn stages(stages: NonZeroU32) -> Divisor {
            Divisor(f64::from(stages.get()))
        }

        pub fn get(self) -> f64 {
            self.0
        }

        /// `numerator` over this divisor.
        pub fn quotient(self, numerator: f64) -> f64 {
            numerator / self.0
        }
    }
}

pub const SUMMED_UNITS: &[&str] = &[
    "flops",
    "operations",
    "exponentials",
    "conversions",
    "device_bytes",
    "l2_bytes",
    "compulsory_l2_bytes",
    "shared_bytes",
    "tf32_flops",
    "fp8_flops",
    "nvfp4_flops",
    "nvfp4_k96_flops",
    "kernels",
    "kept_bytes",
    "integer_operations",
    "integer_multiply_adds",
    "unpriced_operations",
    "fused_multiply_adds",
    "issue_excess",
    "shuffles",
    "global_reductions",
    "partial_reductions",
    "whole_reductions",
    "pair_reductions",
    "quad_reductions",
    "bulk_reductions",
    "control",
];

pub const ISSUED_UNITS: &[&str] = &[
    "flops",
    "operations",
    "exponentials",
    "conversions",
    "shared_bytes",
    "tf32_flops",
    "fp8_flops",
    "nvfp4_flops",
    "nvfp4_k96_flops",
    "integer_operations",
    "integer_multiply_adds",
    "unpriced_operations",
    "fused_multiply_adds",
    "issue_excess",
    "shuffles",
    "global_reductions",
    "partial_reductions",
    "whole_reductions",
    "pair_reductions",
    "quad_reductions",
    "bulk_reductions",
    "control",
];

/// `f64::max` and `f64::min` with a `+0`/`-0` tie settled on the receiver. Rust's may return either
/// zero of a tie, each evaluation; these return the receiver, so every price is a function of its
/// inputs. Otherwise they are `max` and `min`: a NaN operand gives the other.
trait Settled {
    fn larger(self, other: f64) -> f64;
    fn smaller(self, other: f64) -> f64;
}

impl Settled for f64 {
    fn larger(self, other: f64) -> f64 {
        if self < other || self.is_nan() {
            other
        } else {
            self
        }
    }

    fn smaller(self, other: f64) -> f64 {
        if other < self || self.is_nan() {
            other
        } else {
            self
        }
    }
}

/// One dependent path through a tile walk, counted for latency pricing (`chained`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Chain {
    pub span: f64,
    pub products: f64,
    pub columns: f64,
    pub mma_products: f64,
    pub mma_columns: f64,
    pub fences: f64,
    pub fence_bytes: f64,
    pub barriers: f64,
    pub copies: f64,
    pub copy_bytes: f64,
    pub whole_copies: f64,
    pub whole_copy_bytes: f64,
    pub stores: f64,
    pub store_bytes: f64,
    pub reduced_stores: f64,
    pub reduced_store_bytes: f64,
    pub exposed: f64,
    pub seconds: f64,
    pub stages: NonZeroU32,
}

impl Default for Chain {
    fn default() -> Self {
        Self {
            span: 0.0,
            products: 0.0,
            columns: 0.0,
            mma_products: 0.0,
            mma_columns: 0.0,
            fences: 0.0,
            fence_bytes: 0.0,
            barriers: 0.0,
            copies: 0.0,
            copy_bytes: 0.0,
            whole_copies: 0.0,
            whole_copy_bytes: 0.0,
            stores: 0.0,
            store_bytes: 0.0,
            reduced_stores: 0.0,
            reduced_store_bytes: 0.0,
            exposed: 0.0,
            seconds: 0.0,
            stages: NonZeroU32::MIN,
        }
    }
}

impl Chain {
    pub fn validate(&self) -> Result<(), FactsError> {
        if self.copied() && self.stages.get() < 2 {
            return Err(FactsError::InvalidRingStages {
                stages: i64::from(self.stages.get()),
            });
        }
        Ok(())
    }

    pub fn copied(&self) -> bool {
        self.copies != 0.0 || self.copy_bytes != 0.0
    }

    pub fn then(&self, other: &Self) -> Self {
        let stages = if self.copied() && other.copied() {
            self.stages.min(other.stages)
        } else if self.copied() {
            self.stages
        } else {
            other.stages
        };
        Self {
            span: self.span + other.span,
            products: self.products + other.products,
            columns: self.columns + other.columns,
            mma_products: self.mma_products + other.mma_products,
            mma_columns: self.mma_columns + other.mma_columns,
            fences: self.fences + other.fences,
            fence_bytes: self.fence_bytes + other.fence_bytes,
            barriers: self.barriers + other.barriers,
            copies: self.copies + other.copies,
            copy_bytes: self.copy_bytes + other.copy_bytes,
            whole_copies: self.whole_copies + other.whole_copies,
            whole_copy_bytes: self.whole_copy_bytes + other.whole_copy_bytes,
            stores: self.stores + other.stores,
            store_bytes: self.store_bytes + other.store_bytes,
            reduced_stores: self.reduced_stores + other.reduced_stores,
            reduced_store_bytes: self.reduced_store_bytes + other.reduced_store_bytes,
            exposed: self.exposed + other.exposed,
            seconds: self.seconds + other.seconds,
            stages,
        }
    }

    pub fn whole(&self) -> Self {
        Self {
            copies: 0.0,
            copy_bytes: 0.0,
            stages: NonZeroU32::MIN,
            whole_copies: self.whole_copies + self.copies,
            whole_copy_bytes: self.whole_copy_bytes + self.copy_bytes,
            ..*self
        }
    }

    pub fn times(&self, count: f64) -> Self {
        Self {
            span: self.span * count,
            products: self.products * count,
            columns: self.columns * count,
            mma_products: self.mma_products * count,
            mma_columns: self.mma_columns * count,
            fences: self.fences * count,
            fence_bytes: self.fence_bytes * count,
            barriers: self.barriers * count,
            copies: self.copies * count,
            copy_bytes: self.copy_bytes * count,
            whole_copies: self.whole_copies * count,
            whole_copy_bytes: self.whole_copy_bytes * count,
            stores: self.stores * count,
            store_bytes: self.store_bytes * count,
            reduced_stores: self.reduced_stores * count,
            reduced_store_bytes: self.reduced_store_bytes * count,
            exposed: self.exposed * count,
            seconds: self.seconds * count,
            stages: self.stages,
        }
    }

    pub fn outlasts(&self, other: &Self) -> bool {
        self.span >= other.span
            && self.products >= other.products
            && self.columns >= other.columns
            && self.mma_products >= other.mma_products
            && self.mma_columns >= other.mma_columns
            && self.fences >= other.fences
            && self.fence_bytes >= other.fence_bytes
            && self.barriers >= other.barriers
            && self.copies >= other.copies
            && self.copy_bytes >= other.copy_bytes
            && self.whole_copies >= other.whole_copies
            && self.whole_copy_bytes >= other.whole_copy_bytes
            && self.stores >= other.stores
            && self.store_bytes >= other.store_bytes
            && self.reduced_stores >= other.reduced_stores
            && self.reduced_store_bytes >= other.reduced_store_bytes
            && self.exposed >= other.exposed
            && self.seconds >= other.seconds
            && (self.stages <= other.stages || !other.copied())
    }
}

/// Whether a chain of `kept` outlasts `chain`.
fn outlasted(kept: &[Chain], chain: &Chain) -> bool {
    let mut found = false;
    let mut i = 0;
    while !found && i < kept.len() {
        found = kept[i].outlasts(chain);
        i += 1;
    }
    found
}

/// The chains no other outlasts, in order: each chain is kept unless one already kept outlasts it,
/// and keeping it drops those it outlasts.
pub fn kept_chains(chains: &[Chain]) -> Vec<Chain> {
    let mut kept: Vec<Chain> = Vec::with_capacity(chains.len());
    let mut c = 0;
    while c < chains.len() {
        let chain = chains[c];
        if !outlasted(&kept, &chain) {
            kept = without_outlasted(kept, &chain);
            kept.push(chain);
        }
        c += 1;
    }
    kept
}

/// `kept` without the chains `chain` outlasts, its survivors moved down in place (`Vec::retain`'s
/// compaction, as a loop).
fn without_outlasted(mut kept: Vec<Chain>, chain: &Chain) -> Vec<Chain> {
    let mut held = 0;
    let mut i = 0;
    while i < kept.len() {
        let survivor = kept[i];
        if !chain.outlasts(&survivor) {
            kept[held] = survivor;
            held += 1;
        }
        i += 1;
    }
    kept.truncate(held);
    kept
}

/// Room for `count` chains (`None`: more than a `usize` counts). One allocation spans at most
/// `isize::MAX` bytes (`Layout::array`), so a list of chains whose bytes pass that cannot exist,
/// and asking for one is `UnrepresentableChains` rather than `Vec`'s capacity-overflow panic.
pub fn chain_room(count: Option<usize>) -> Result<Vec<Chain>, FactsError> {
    let Some(count) = count else {
        return Err(FactsError::UnrepresentableChains);
    };
    match count.checked_mul(size_of::<Chain>()) {
        Some(bytes) if bytes <= isize::MAX as usize => Ok(Vec::with_capacity(count)),
        _ => Err(FactsError::UnrepresentableChains),
    }
}

/// The chains of two works run beside each other: both lists, kept (`kept_chains`).
pub fn parallel_chains(left: &[Chain], right: &[Chain]) -> Result<Vec<Chain>, FactsError> {
    if left.is_empty() {
        return Ok(right.to_vec());
    }
    if right.is_empty() {
        return Ok(left.to_vec());
    }
    let mut combined = chain_room(left.len().checked_add(right.len()))?;
    combined.extend_from_slice(left);
    combined.extend_from_slice(right);
    Ok(kept_chains(&combined))
}

/// The chains of one work followed by another's: every chain of `first` then every one of `then`,
/// kept (`kept_chains`).
pub fn followed_chains(first: &[Chain], then: &[Chain]) -> Result<Vec<Chain>, FactsError> {
    if first.is_empty() {
        return Ok(then.to_vec());
    }
    if then.is_empty() {
        return Ok(first.to_vec());
    }
    let mut product = chain_room(first.len().checked_mul(then.len()))?;
    let mut i = 0;
    while i < first.len() {
        let mut j = 0;
        while j < then.len() {
            product.push(first[i].then(&then[j]));
            j += 1;
        }
        i += 1;
    }
    Ok(kept_chains(&product))
}

/// Buffer `i`'s read in `reads`, 0 past its end.
fn read_at(reads: &[f64], i: usize) -> f64 {
    if i < reads.len() { reads[i] } else { 0.0 }
}

pub fn by_buffer_add(left: &[f64], right: &[f64]) -> Vec<f64> {
    if left.is_empty() {
        return right.to_vec();
    }
    if right.is_empty() {
        return left.to_vec();
    }
    let len = left.len().max(right.len());
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        out.push(read_at(left, i) + read_at(right, i));
        i += 1;
    }
    out
}

/// Each buffer's largest device read across `works`, 0 where a work reads fewer buffers.
fn read_maxima(works: &[Work]) -> Vec<f64> {
    let mut len = 0;
    let mut w = 0;
    while w < works.len() {
        len = len.max(works[w].device_reads.len());
        w += 1;
    }
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        out.push(read_maximum(works, i));
        i += 1;
    }
    out
}

/// Buffer `i`'s largest device read across `works`, the first work's where none reads more.
fn read_maximum(works: &[Work], i: usize) -> f64 {
    let mut best = read_at(&works[0].device_reads, i);
    let mut w = 1;
    while w < works.len() {
        best = exceeding(best, read_at(&works[w].device_reads, i));
        w += 1;
    }
    best
}

/// `read` where it exceeds `best`, else `best`: a NaN never exceeds, so a NaN `best` stays.
fn exceeding(best: f64, read: f64) -> f64 {
    if read > best { read } else { best }
}

fn repeated_reads(reads: &[f64], count: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(reads.len());
    let mut i = 0;
    while i < reads.len() {
        out.push(reads[i] * count);
        i += 1;
    }
    out
}

fn repeated_chains(chains: &[Chain], count: f64) -> Vec<Chain> {
    let mut out = Vec::with_capacity(chains.len());
    let mut i = 0;
    while i < chains.len() {
        out.push(chains[i].times(count));
        i += 1;
    }
    out
}

/// The scalar amounts of a `Work` its units price: a copy `rime-algebra`'s branch-and-bound prices
/// without allocating (`units_seconds_scalars`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ScalarWork {
    pub flops: f64,
    pub operations: f64,
    pub exponentials: f64,
    pub conversions: f64,
    pub device_bytes: f64,
    pub l2_bytes: f64,
    pub compulsory_l2_bytes: f64,
    pub shared_bytes: f64,
    pub tf32_flops: f64,
    pub fp8_flops: f64,
    pub nvfp4_flops: f64,
    pub nvfp4_k96_flops: f64,
    pub kernels: f64,
    pub kept_bytes: f64,
    pub integer_operations: f64,
    pub integer_multiply_adds: f64,
    pub fused_multiply_adds: f64,
    pub issue_excess: f64,
    pub shuffles: f64,
    pub global_reductions: f64,
    pub partial_reductions: f64,
    pub whole_reductions: f64,
    pub pair_reductions: f64,
    pub bulk_reductions: f64,
    pub control: f64,
}

impl ScalarWork {
    /// The instructions issued: every counted operation, less the excess a schedule hides.
    pub fn issued(&self) -> f64 {
        self.operations
            + self.conversions
            + self.integer_operations
            + self.integer_multiply_adds
            + self.exponentials
            + self.shuffles
            + self.control
            - self.issue_excess
    }
}

/// Unified work vocabulary shared by algebra terms and kernel schedule/emission pricing.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Work {
    pub flops: f64,
    pub operations: f64,
    pub exponentials: f64,
    pub conversions: f64,
    pub device_bytes: f64,
    pub l2_bytes: f64,
    /// Distinct L2 bytes that cannot be eliminated by cache reuse (`<= l2_bytes`), used as the
    /// physical L2 lower bound in `quote` / `extract_residual_features`. `0.0` means unset (all
    /// `l2_bytes` are compulsory via [`Self::compulsory_l2`]).
    pub compulsory_l2_bytes: f64,
    pub device_reads: Vec<f64>,
    pub shared_bytes: f64,
    pub tf32_flops: f64,
    pub span: f64,
    pub fp8_flops: f64,
    pub nvfp4_flops: f64,
    pub nvfp4_k96_flops: f64,
    pub kernels: f64,
    pub kept_bytes: f64,
    pub integer_operations: f64,
    pub integer_multiply_adds: f64,
    pub unpriced_operations: f64,
    pub fused_multiply_adds: f64,
    pub issue_excess: f64,
    pub shuffles: f64,
    pub global_reductions: f64,
    pub partial_reductions: f64,
    pub whole_reductions: f64,
    pub pair_reductions: f64,
    pub quad_reductions: f64,
    pub bulk_reductions: f64,
    pub control: f64,
    pub chains: Vec<Chain>,
}

impl Work {
    /// Distinct compulsory L2 traffic (`<= l2_bytes`) for physical lower bounds. Falls back to
    /// `l2_bytes` when `compulsory_l2_bytes` is `0.0` (unset by non-tiled builders).
    pub fn compulsory_l2(&self) -> f64 {
        if self.compulsory_l2_bytes > 0.0 {
            self.compulsory_l2_bytes.smaller(self.l2_bytes)
        } else {
            self.l2_bytes
        }
    }

    fn joined(&self, other: &Self, chains: Vec<Chain>) -> Self {
        let compulsory_l2_bytes =
            if self.compulsory_l2_bytes == 0.0 && other.compulsory_l2_bytes == 0.0 {
                0.0
            } else {
                self.compulsory_l2() + other.compulsory_l2()
            };
        Self {
            flops: self.flops + other.flops,
            operations: self.operations + other.operations,
            exponentials: self.exponentials + other.exponentials,
            conversions: self.conversions + other.conversions,
            device_bytes: self.device_bytes + other.device_bytes,
            l2_bytes: self.l2_bytes + other.l2_bytes,
            compulsory_l2_bytes,
            device_reads: by_buffer_add(&self.device_reads, &other.device_reads),
            shared_bytes: self.shared_bytes + other.shared_bytes,
            tf32_flops: self.tf32_flops + other.tf32_flops,
            span: self.span.larger(other.span),
            fp8_flops: self.fp8_flops + other.fp8_flops,
            nvfp4_flops: self.nvfp4_flops + other.nvfp4_flops,
            nvfp4_k96_flops: self.nvfp4_k96_flops + other.nvfp4_k96_flops,
            kernels: self.kernels + other.kernels,
            kept_bytes: self.kept_bytes + other.kept_bytes,
            integer_operations: self.integer_operations + other.integer_operations,
            integer_multiply_adds: self.integer_multiply_adds + other.integer_multiply_adds,
            unpriced_operations: self.unpriced_operations + other.unpriced_operations,
            fused_multiply_adds: self.fused_multiply_adds + other.fused_multiply_adds,
            issue_excess: self.issue_excess + other.issue_excess,
            shuffles: self.shuffles + other.shuffles,
            global_reductions: self.global_reductions + other.global_reductions,
            partial_reductions: self.partial_reductions + other.partial_reductions,
            whole_reductions: self.whole_reductions + other.whole_reductions,
            pair_reductions: self.pair_reductions + other.pair_reductions,
            quad_reductions: self.quad_reductions + other.quad_reductions,
            bulk_reductions: self.bulk_reductions + other.bulk_reductions,
            control: self.control + other.control,
            chains,
        }
    }

    pub fn add_parallel(&self, other: &Self) -> Result<Self, FactsError> {
        Ok(self.joined(other, parallel_chains(&self.chains, &other.chains)?))
    }

    pub fn then(&self, other: &Self) -> Result<Self, FactsError> {
        Ok(self.joined(other, followed_chains(&self.chains, &other.chains)?))
    }

    pub fn repeated(&self, count: f64) -> Self {
        Self {
            flops: self.flops * count,
            operations: self.operations * count,
            exponentials: self.exponentials * count,
            conversions: self.conversions * count,
            device_bytes: self.device_bytes * count,
            l2_bytes: self.l2_bytes * count,
            compulsory_l2_bytes: self.compulsory_l2_bytes * count,
            device_reads: repeated_reads(&self.device_reads, count),
            shared_bytes: self.shared_bytes * count,
            tf32_flops: self.tf32_flops * count,
            span: self.span * count,
            fp8_flops: self.fp8_flops * count,
            nvfp4_flops: self.nvfp4_flops * count,
            nvfp4_k96_flops: self.nvfp4_k96_flops * count,
            kernels: self.kernels,
            kept_bytes: self.kept_bytes * count,
            integer_operations: self.integer_operations * count,
            integer_multiply_adds: self.integer_multiply_adds * count,
            unpriced_operations: self.unpriced_operations * count,
            fused_multiply_adds: self.fused_multiply_adds * count,
            issue_excess: self.issue_excess * count,
            shuffles: self.shuffles * count,
            global_reductions: self.global_reductions * count,
            partial_reductions: self.partial_reductions * count,
            whole_reductions: self.whole_reductions * count,
            pair_reductions: self.pair_reductions * count,
            quad_reductions: self.quad_reductions * count,
            bulk_reductions: self.bulk_reductions * count,
            control: self.control * count,
            chains: repeated_chains(&self.chains, count),
        }
    }

    /// The scalar amounts its units price.
    pub fn scalars(&self) -> ScalarWork {
        ScalarWork {
            flops: self.flops,
            operations: self.operations,
            exponentials: self.exponentials,
            conversions: self.conversions,
            device_bytes: self.device_bytes,
            l2_bytes: self.l2_bytes,
            compulsory_l2_bytes: self.compulsory_l2_bytes,
            shared_bytes: self.shared_bytes,
            tf32_flops: self.tf32_flops,
            fp8_flops: self.fp8_flops,
            nvfp4_flops: self.nvfp4_flops,
            nvfp4_k96_flops: self.nvfp4_k96_flops,
            kernels: self.kernels,
            kept_bytes: self.kept_bytes,
            integer_operations: self.integer_operations,
            integer_multiply_adds: self.integer_multiply_adds,
            fused_multiply_adds: self.fused_multiply_adds,
            issue_excess: self.issue_excess,
            shuffles: self.shuffles,
            global_reductions: self.global_reductions,
            partial_reductions: self.partial_reductions,
            whole_reductions: self.whole_reductions,
            pair_reductions: self.pair_reductions,
            bulk_reductions: self.bulk_reductions,
            control: self.control,
        }
    }

    pub fn issued(&self) -> f64 {
        self.scalars().issued()
    }

    /// Whether `self` carries any positive hardware-resource demand extractable by
    /// `extract_residual_features` (memory traffic, tensor FLOPs, MUFU exponentials, or positive
    /// net issued instructions).
    pub fn has_lean_work(&self) -> bool {
        self.device_bytes > 0.0
            || self.l2_bytes > 0.0
            || self.shared_bytes > 0.0
            || self.flops > 0.0
            || self.tf32_flops > 0.0
            || self.fp8_flops > 0.0
            || self.nvfp4_flops > 0.0
            || self.nvfp4_k96_flops > 0.0
            || self.exponentials > 0.0
            || self.scalars().issued() > 0.0
    }

    pub fn with_scalar_field(&self, field: &str, value: f64) -> Result<Self, FactsError> {
        let mut out = self.clone();
        match field {
            "flops" => out.flops = value,
            "operations" => out.operations = value,
            "exponentials" => out.exponentials = value,
            "conversions" => out.conversions = value,
            "device_bytes" => out.device_bytes = value,
            "l2_bytes" => out.l2_bytes = value,
            "compulsory_l2_bytes" => out.compulsory_l2_bytes = value,
            "shared_bytes" => out.shared_bytes = value,
            "tf32_flops" => out.tf32_flops = value,
            "span" => out.span = value,
            "fp8_flops" => out.fp8_flops = value,
            "nvfp4_flops" => out.nvfp4_flops = value,
            "nvfp4_k96_flops" => out.nvfp4_k96_flops = value,
            "kernels" => out.kernels = value,
            "kept_bytes" => out.kept_bytes = value,
            "integer_operations" => out.integer_operations = value,
            "integer_multiply_adds" => out.integer_multiply_adds = value,
            "unpriced_operations" => out.unpriced_operations = value,
            "fused_multiply_adds" => out.fused_multiply_adds = value,
            "issue_excess" => out.issue_excess = value,
            "shuffles" => out.shuffles = value,
            "global_reductions" => out.global_reductions = value,
            "partial_reductions" => out.partial_reductions = value,
            "whole_reductions" => out.whole_reductions = value,
            "pair_reductions" => out.pair_reductions = value,
            "quad_reductions" => out.quad_reductions = value,
            "bulk_reductions" => out.bulk_reductions = value,
            "control" => out.control = value,
            other => return Err(FactsError::UnknownWorkField(other.to_string())),
        }
        Ok(out)
    }

    /// Each count raised to the other's where the other's is larger, and the other's chains run
    /// beside these: `most_works`' fold. The device reads and issue excess are the caller's.
    fn widened(mut self, other: &Self) -> Result<Self, FactsError> {
        self.flops = self.flops.larger(other.flops);
        self.operations = self.operations.larger(other.operations);
        self.exponentials = self.exponentials.larger(other.exponentials);
        self.conversions = self.conversions.larger(other.conversions);
        self.device_bytes = self.device_bytes.larger(other.device_bytes);
        if self.compulsory_l2_bytes > 0.0 || other.compulsory_l2_bytes > 0.0 {
            self.compulsory_l2_bytes = self.compulsory_l2().larger(other.compulsory_l2());
        }
        self.l2_bytes = self.l2_bytes.larger(other.l2_bytes);
        self.shared_bytes = self.shared_bytes.larger(other.shared_bytes);
        self.tf32_flops = self.tf32_flops.larger(other.tf32_flops);
        self.span = self.span.larger(other.span);
        self.fp8_flops = self.fp8_flops.larger(other.fp8_flops);
        self.nvfp4_flops = self.nvfp4_flops.larger(other.nvfp4_flops);
        self.nvfp4_k96_flops = self.nvfp4_k96_flops.larger(other.nvfp4_k96_flops);
        self.kernels = self.kernels.larger(other.kernels);
        self.kept_bytes = self.kept_bytes.larger(other.kept_bytes);
        self.integer_operations = self.integer_operations.larger(other.integer_operations);
        self.integer_multiply_adds = self
            .integer_multiply_adds
            .larger(other.integer_multiply_adds);
        self.unpriced_operations = self.unpriced_operations.larger(other.unpriced_operations);
        self.fused_multiply_adds = self.fused_multiply_adds.larger(other.fused_multiply_adds);
        self.shuffles = self.shuffles.larger(other.shuffles);
        self.global_reductions = self.global_reductions.larger(other.global_reductions);
        self.partial_reductions = self.partial_reductions.larger(other.partial_reductions);
        self.whole_reductions = self.whole_reductions.larger(other.whole_reductions);
        self.pair_reductions = self.pair_reductions.larger(other.pair_reductions);
        self.quad_reductions = self.quad_reductions.larger(other.quad_reductions);
        self.bulk_reductions = self.bulk_reductions.larger(other.bulk_reductions);
        self.control = self.control.larger(other.control);
        self.chains = parallel_chains(&self.chains, &other.chains)?;
        Ok(self)
    }

    /// The work of one of `programs` programs sharing this one.
    pub fn scaled_per_program(&self, programs: NonZeroU64) -> Self {
        let count = Divisor::count(programs);
        Self {
            flops: count.quotient(self.flops),
            operations: count.quotient(self.operations),
            exponentials: count.quotient(self.exponentials),
            conversions: count.quotient(self.conversions),
            device_bytes: count.quotient(self.device_bytes),
            l2_bytes: self.l2_bytes,
            compulsory_l2_bytes: self.compulsory_l2_bytes,
            device_reads: self.device_reads.clone(),
            shared_bytes: count.quotient(self.shared_bytes),
            tf32_flops: count.quotient(self.tf32_flops),
            span: self.span,
            fp8_flops: count.quotient(self.fp8_flops),
            nvfp4_flops: count.quotient(self.nvfp4_flops),
            nvfp4_k96_flops: count.quotient(self.nvfp4_k96_flops),
            kernels: 0.0,
            kept_bytes: self.kept_bytes,
            integer_operations: count.quotient(self.integer_operations),
            integer_multiply_adds: count.quotient(self.integer_multiply_adds),
            unpriced_operations: count.quotient(self.unpriced_operations),
            fused_multiply_adds: count.quotient(self.fused_multiply_adds),
            issue_excess: count.quotient(self.issue_excess),
            shuffles: count.quotient(self.shuffles),
            global_reductions: count.quotient(self.global_reductions),
            partial_reductions: count.quotient(self.partial_reductions),
            whole_reductions: count.quotient(self.whole_reductions),
            pair_reductions: count.quotient(self.pair_reductions),
            quad_reductions: count.quotient(self.quad_reductions),
            bulk_reductions: count.quotient(self.bulk_reductions),
            control: count.quotient(self.control),
            chains: self.chains.clone(),
        }
    }
}

pub fn most_works(works: &[Work]) -> Result<Work, FactsError> {
    if works.is_empty() {
        return Ok(Work::default());
    }
    let first = &works[0];
    let mut acc = Work {
        issue_excess: 0.0,
        device_reads: Vec::new(),
        chains: first.chains.clone(),
        ..first.clone()
    };
    let mut max_issued = first.issued();
    let mut next = 1;
    while next < works.len() {
        let w = &works[next];
        next += 1;
        acc = acc.widened(w)?;
        max_issued = max_issued.larger(w.issued());
    }
    acc.device_reads = read_maxima(works);
    let excess = acc.issued() - max_issued;
    acc.issue_excess = excess.larger(0.0);
    Ok(acc)
}

pub fn multiplied(field: &str, flops: f64) -> Result<Work, FactsError> {
    if field == "operations" {
        return Ok(Work {
            operations: flops / 2.0,
            fused_multiply_adds: flops / 2.0,
            ..Work::default()
        });
    }
    Work::default().with_scalar_field(field, flops)
}

/// An NVFP4 product's FLOPs, `2 · rows_columns · depth`, the 96-deep share apart where `wide`. The
/// products are i128 (two i64 factors never overflow it) rounded once to f64; doubling is exact.
pub fn nvfp4_product(rows_columns: i64, depth: i64, wide: bool) -> Work {
    let extended = if wide { (depth / 256) * 192 } else { 0 };
    nvfp4_product_depths(rows_columns, depth, extended)
}

/// Work for a launch whose split and tail schedule determines exactly
/// how much of its depth runs on the K96 tensor instructions.
pub fn nvfp4_product_depths(rows_columns: i64, depth: i64, extended: i64) -> Work {
    Work {
        nvfp4_flops: 2.0 * (rows_columns as i128 * (depth - extended) as i128) as f64,
        nvfp4_k96_flops: 2.0 * (rows_columns as i128 * extended as i128) as f64,
        ..Work::default()
    }
}

/// Per-second unit throughput rates for a target (either per-SM or whole-device).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rates {
    pub tensor: Option<Rate>,
    pub tf32: Option<Rate>,
    pub eight: Option<Rate>,
    pub nvfp4: Option<Rate>,
    pub nvfp4_k96: Option<Rate>,
    pub cuda: Option<Rate>,
    pub special: Option<Rate>,
    pub shared: Option<Rate>,
    pub kept: Option<Rate>,
    pub integer: Option<Rate>,
    pub multiply_adds: Option<Rate>,
    pub device: Option<Rate>,
    pub l2: Option<Rate>,
    pub reductions: Option<Rate>,
    pub partial_reductions: Rate,
    pub whole_reductions: Rate,
    pub pair_reductions: Option<Rate>,
    pub bulk_reductions: Option<Rate>,
    pub issue: Option<Rate>,
    pub fused: Option<Rate>,
}

/// A stated rate or clock: `InvalidRate` where it is not positive.
fn stated(rate: &'static str, value: Option<f64>) -> Result<Option<Rate>, FactsError> {
    match value {
        None => Ok(None),
        Some(v) => match Rate::new(v) {
            Some(r) => Ok(Some(r)),
            None => Err(FactsError::InvalidRate { rate }),
        },
    }
}

/// A stated per-clock rate at `each` clocks a second, where both are stated: `InvalidRate` where the
/// per-clock rate is not positive, `UnrepresentableRate` where the product is no rate
/// (`Rate::times`).
fn per_second(
    rate: &'static str,
    per_clock: Option<f64>,
    each: Option<Rate>,
) -> Result<Option<Rate>, FactsError> {
    match (stated(rate, per_clock)?, each) {
        (Some(p), Some(e)) => match p.times(e) {
            Some(r) => Ok(Some(r)),
            None => Err(FactsError::UnrepresentableRate { rate }),
        },
        _ => Ok(None),
    }
}

/// The per-clock rate of the reductions a slower request path takes beside the `fast` one, where it
/// is slower: `1 / (1/slower - 1/fast)`, as `slower / ((fast - slower) / fast)` (no product of
/// the two to overflow), and `slower` itself where the fast path is unlimited.
fn residual(
    rate: &'static str,
    slower: Option<Rate>,
    fast: Option<Rate>,
) -> Result<Option<Rate>, FactsError> {
    let (Some(s), Some(f)) = (slower, fast) else {
        return Ok(None);
    };
    if s.get() >= f.get() {
        return Ok(None);
    }
    if f.get().is_infinite() {
        return Ok(Some(s));
    }
    let slack = Divisor::from(f).quotient(f.get() - s.get());
    match Divisor::new(slack) {
        Some(slack) => match Rate::new(slack.quotient(s.get())) {
            Some(r) if r.get().is_finite() => Ok(Some(r)),
            _ => Err(FactsError::UnrepresentableRate { rate }),
        },
        None => Err(FactsError::UnrepresentableRate { rate }),
    }
}

/// The clocks a second `target`'s rates are per: its clock on one multiprocessor, times its
/// multiprocessors on the whole device.
fn clocks_each(target: &TargetSpec, device: bool) -> Result<Option<Rate>, FactsError> {
    let clock = stated("clock", target.loaded_clock_hz())?;
    if !device {
        return Ok(clock);
    }
    match (clock, target.multiprocessors) {
        (Some(c), Some(m)) => match c.times(Rate::count(m)) {
            Some(r) => Ok(Some(r)),
            None => Err(FactsError::UnrepresentableRate { rate: "device clock" }),
        },
        _ => Ok(None),
    }
}

/// The 16-bit and 8-bit tensor units' rates (`tensor_rates`).
struct TensorRates {
    tensor: Option<Rate>,
    eight: Option<Rate>,
}

/// The 16-bit and 8-bit tensor rates: on the device, its stated peaks where no per-clock rate is
/// stated; the 8-bit path the 16-bit one where none is stated.
fn tensor_rates(
    target: &TargetSpec,
    device: bool,
    each: Option<Rate>,
) -> Result<TensorRates, FactsError> {
    let tensor = per_second("tensor", target.tensor_rate("16bit"), each)?;
    let eight = per_second("eight-bit tensor", target.tensor_rate("8bit"), each)?;
    if !device {
        return Ok(TensorRates {
            tensor,
            eight: eight.or(tensor),
        });
    }
    let tensor = tensor.or(stated("bf16 peak", target.bf16_peak())?);
    let eight = eight.or(stated("fp8 peak", target.fp8_peak())?);
    Ok(TensorRates {
        tensor,
        eight: eight.or(tensor),
    })
}

/// The other tensor units' rates: TF32, NVFP4 and its 96-deep products (`narrow_tensor_rates`).
struct NarrowTensorRates {
    tf32: Option<Rate>,
    nvfp4: Option<Rate>,
    nvfp4_k96: Option<Rate>,
}

fn narrow_tensor_rates(
    target: &TargetSpec,
    each: Option<Rate>,
) -> Result<NarrowTensorRates, FactsError> {
    Ok(NarrowTensorRates {
        tf32: per_second("tf32 tensor", target.tensor_rate("tf32"), each)?,
        nvfp4: per_second("nvfp4 tensor", target.tensor_rate("nvfp4"), each)?,
        nvfp4_k96: per_second("nvfp4 k96 tensor", target.tensor_rate("nvfp4_k96"), each)?,
    })
}

/// The memory rates (`memory_rates`): a TPU's vector memory keeps and stages its work; a GPU's
/// shared memory stages a multiprocessor's, and its L2 and device memory bound the whole device's.
struct MemoryRates {
    kept: Option<Rate>,
    shared: Option<Rate>,
    device: Option<Rate>,
    l2: Option<Rate>,
}

fn memory_rates(
    target: &TargetSpec,
    device: bool,
    each: Option<Rate>,
) -> Result<MemoryRates, FactsError> {
    let is_tpu = target.is_tpu();
    let vmem = stated("vmem", target.vmem_rate)?;
    if !device {
        let shared = if is_tpu {
            vmem
        } else {
            match target.architecture().multiprocessor {
                Some(h) => per_second("shared", Some(h.shared_bytes_per_clock as f64), each)?,
                None => None,
            }
        };
        return Ok(MemoryRates {
            kept: Some(Rate::UNLIMITED),
            shared,
            device: Some(Rate::UNLIMITED),
            l2: Some(Rate::UNLIMITED),
        });
    }
    let memory = stated("memory", target.memory_rate())?;
    if is_tpu {
        return Ok(MemoryRates {
            kept: vmem,
            shared: Some(Rate::UNLIMITED),
            device: memory,
            l2: memory,
        });
    }
    let l2 = stated("l2", target.l2_rate())?;
    Ok(MemoryRates {
        kept: Some(Rate::UNLIMITED),
        shared: Some(Rate::UNLIMITED),
        device: memory,
        l2: Some(l2.unwrap_or(Rate::UNLIMITED)),
    })
}

/// The reduction rates (`reduction_rates`): requests at the faster of the global and whole paths,
/// each slower path's residual beside it (`Rate::UNLIMITED` where none).
struct ReductionRates {
    reductions: Option<Rate>,
    partial: Rate,
    whole: Rate,
    pair: Option<Rate>,
    bulk: Option<Rate>,
}

fn reduction_rates(target: &TargetSpec, each: Option<Rate>) -> Result<ReductionRates, FactsError> {
    let rates = &target.architecture().rates;
    let half = stated("global reduction requests", rates.global_reduction_requests_per_clock)?;
    let whole = stated("whole reduction requests", rates.whole_reduction_requests_per_clock)?;
    let fast = match (half, whole) {
        (Some(h), Some(w)) => Some(if h.get() < w.get() { w } else { h }),
        (h, None) => h,
        (None, w) => w,
    };
    let partial = residual("partial reductions", half, fast)?;
    let filled = residual("whole reductions", whole, fast)?;
    Ok(ReductionRates {
        reductions: per_second_of("reductions", fast, each)?,
        partial: per_second_of("partial reductions", partial, each)?.unwrap_or(Rate::UNLIMITED),
        whole: per_second_of("whole reductions", filled, each)?.unwrap_or(Rate::UNLIMITED),
        pair: per_second(
            "pair reduction requests",
            rates.pair_reduction_requests_per_clock,
            each,
        )?,
        bulk: per_second("bulk reductions", rates.l2_reduction_bytes_per_clock, each)?,
    })
}

/// The vector and integer units' rates (`vector_rates`): a multiprocessor's vector lanes are its two
/// pipes' halves, and it issues at its width.
struct VectorRates {
    cuda: Option<Rate>,
    special: Option<Rate>,
    integer: Option<Rate>,
    multiply_adds: Option<Rate>,
    issue: Option<Rate>,
    fused: Option<Rate>,
}

fn vector_rates(
    target: &TargetSpec,
    device: bool,
    each: Option<Rate>,
) -> Result<VectorRates, FactsError> {
    let arch = target.architecture();
    let held = arch.multiprocessor;
    let vector = arch.rates.vector_per_clock;
    let lanes = match (vector, held) {
        (Some(v), Some(_)) => Some(v / 2.0),
        (v, None) => v,
        (None, Some(_)) => None,
    };
    let issue = match held {
        Some(h) if !device => per_second("issue", Some(h.issue_per_clock as f64), each)?,
        _ => Some(Rate::UNLIMITED),
    };
    let fused = match held {
        None => per_second("vector", vector, each)?,
        Some(_) => Some(Rate::UNLIMITED),
    };
    Ok(VectorRates {
        cuda: per_second("vector", lanes, each)?,
        special: per_second("exponentials", arch.rates.exponentials_per_clock, each)?,
        integer: per_second("integer", arch.rates.integer_per_clock, each)?,
        multiply_adds: per_second(
            "integer multiply-adds",
            arch.rates.integer_multiply_adds_per_clock,
            each,
        )?,
        issue,
        fused,
    })
}

/// The per-second rates of `target`'s units, on one multiprocessor or the whole device: each stated
/// fact a positive rate (`InvalidRate`), each derived rate one too (`UnrepresentableRate`), and
/// `Rate::UNLIMITED` where a unit does not bound the work.
fn derived_rates(target: &TargetSpec, device: bool) -> Result<Rates, FactsError> {
    let each = clocks_each(target, device)?;
    let tensor = tensor_rates(target, device, each)?;
    let narrow = narrow_tensor_rates(target, each)?;
    let memory = memory_rates(target, device, each)?;
    let reduction = reduction_rates(target, each)?;
    let vector = vector_rates(target, device, each)?;
    Ok(Rates {
        tensor: tensor.tensor,
        tf32: narrow.tf32,
        eight: tensor.eight,
        nvfp4: narrow.nvfp4,
        nvfp4_k96: narrow.nvfp4_k96,
        cuda: vector.cuda,
        special: vector.special,
        shared: memory.shared,
        kept: memory.kept,
        integer: vector.integer,
        multiply_adds: vector.multiply_adds,
        device: memory.device,
        l2: memory.l2,
        reductions: reduction.reductions,
        partial_reductions: reduction.partial,
        whole_reductions: reduction.whole,
        pair_reductions: reduction.pair,
        bulk_reductions: reduction.bulk,
        issue: vector.issue,
        fused: vector.fused,
    })
}

/// A per-clock rate already a rate, at `each` clocks a second (`per_second`).
fn per_second_of(
    rate: &'static str,
    per_clock: Option<Rate>,
    each: Option<Rate>,
) -> Result<Option<Rate>, FactsError> {
    match (per_clock, each) {
        (Some(p), Some(e)) => match p.times(e) {
            Some(r) => Ok(Some(r)),
            None => Err(FactsError::UnrepresentableRate { rate }),
        },
        _ => Ok(None),
    }
}

/// A target prepared for pricing: its facts, and the rates of its units on one multiprocessor
/// (`rates(false)`), on the whole device (`rates(true)`) and on one of its cores (`core_rates`),
/// derived once (`PricedTarget::new`), each a rate (`Rate`).
#[derive(Debug, Clone, PartialEq)]
pub struct PricedTarget {
    spec: TargetSpec,
    multiprocessor: Rates,
    device: Rates,
    core: Rates,
    fused_scale: f64,
}

impl PricedTarget {
    /// `spec` prepared for pricing: `InvalidRate` where a fact its rates rest on is not a positive
    /// rate, `UnrepresentableRate` where a rate derived from them is none.
    pub fn new(spec: TargetSpec) -> Result<Self, FactsError> {
        let multiprocessor = derived_rates(&spec, false)?;
        let device = derived_rates(&spec, true)?;
        let mut core = multiprocessor;
        if spec.is_tpu()
            && let Some(whole) = device.device
        {
            core.device = match spec.multiprocessors {
                Some(m) => match whole.shared(m) {
                    Some(r) => Some(r),
                    None => {
                        return Err(FactsError::UnrepresentableRate {
                            rate: "core memory",
                        });
                    }
                },
                None => Some(whole),
            };
        }
        let fused_scale = spec.fused_scale();
        Ok(Self {
            spec,
            multiprocessor,
            device,
            core,
            fused_scale,
        })
    }

    pub fn spec(&self) -> &TargetSpec {
        &self.spec
    }

    /// Per-SKU multiplicative calibration factor for [`FusedSchedule`] (`exp(bias)` of the shipped
    /// calibrator's `(sku, "fused")` pair cell, or `1.0` where absent), resolved once in [`Self::new`].
    pub fn fused_scale(&self) -> f64 {
        self.fused_scale
    }

    /// Returns a copy with an explicit finite positive `fused_scale` (for evaluating an explicit
    /// calibrator's `(sku, "fused")` pair cell).
    pub fn with_fused_scale(mut self, scale: f64) -> Result<Self, FactsError> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FactsError::InvalidRate { rate: "fused_scale" });
        }
        self.fused_scale = scale;
        Ok(self)
    }

    /// The units' rates on one multiprocessor, or on the whole device.
    pub fn rates(&self, device: bool) -> &Rates {
        if device {
            &self.device
        } else {
            &self.multiprocessor
        }
    }

    /// The units' rates on one of a TPU's cores (its device rate shared by them); a GPU's
    /// multiprocessor's otherwise.
    pub fn core_rates(&self) -> &Rates {
        &self.core
    }
}

/// Seconds priced on each unit (`units`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UnitSeconds {
    pub tensor: f64,
    pub cuda: f64,
    pub special: f64,
    pub on_chip: f64,
    pub device: f64,
    pub integer: f64,
    pub reductions: f64,
    pub issue: f64,
    pub unpriced: f64,
}

impl UnitSeconds {
    pub fn as_array(self) -> [f64; 9] {
        [
            self.tensor,
            self.cuda,
            self.special,
            self.on_chip,
            self.device,
            self.integer,
            self.reductions,
            self.issue,
            self.unpriced,
        ]
    }

    /// The units' seconds summed in order, as `Iterator::sum` sums them.
    pub fn sum(self) -> f64 {
        self.tensor
            + self.cuda
            + self.special
            + self.on_chip
            + self.device
            + self.integer
            + self.reductions
            + self.issue
            + self.unpriced
    }

    /// The busiest unit's seconds.
    pub fn max_unit(self) -> f64 {
        f64::NEG_INFINITY
            .larger(self.tensor)
            .larger(self.cuda)
            .larger(self.special)
            .larger(self.on_chip)
            .larger(self.device)
            .larger(self.integer)
            .larger(self.reductions)
            .larger(self.issue)
            .larger(self.unpriced)
    }
}

/// Each unit's amounts and their rates, unit by unit (`UNIT_ITEM_RANGES`): the one table read by
/// canonical pricing (`units_seconds_scalars`), unpriced reporting (`units`), and MILP lower bounds.
/// `quad_reductions` and `unpriced_operations` price at no rate.
pub fn unit_items(
    work: &ScalarWork,
    quad_reductions: f64,
    unpriced_operations: f64,
    at: &Rates,
) -> [(f64, Option<Rate>); 22] {
    [
        (work.flops, at.tensor),
        (work.tf32_flops, at.tf32),
        (work.fp8_flops, at.eight),
        (work.nvfp4_flops, at.nvfp4),
        (work.nvfp4_k96_flops, at.nvfp4_k96),
        (work.operations + work.conversions, at.cuda),
        (work.fused_multiply_adds, at.fused),
        (work.integer_multiply_adds, at.multiply_adds),
        (work.exponentials, at.special),
        (work.shared_bytes, at.shared),
        (work.kept_bytes, at.kept),
        (work.device_bytes, at.device),
        (work.l2_bytes, at.l2),
        (work.integer_operations, at.integer),
        (work.global_reductions, at.reductions),
        (work.partial_reductions, Some(at.partial_reductions)),
        (work.whole_reductions, Some(at.whole_reductions)),
        (work.pair_reductions, at.pair_reductions),
        (quad_reductions, None),
        (work.bulk_reductions, at.bulk_reductions),
        (work.issued(), at.issue),
        (unpriced_operations, None),
    ]
}

/// The seconds `items[from..to]` take at their rates; an item with no rate takes none.
fn priced(items: &[(f64, Option<Rate>); 22], from: usize, to: usize) -> f64 {
    let mut sum = 0.0;
    let mut i = from;
    while i < to {
        let (amount, rate) = items[i];
        if let Some(ps) = rate
            && amount != 0.0
        {
            sum += ps.per(amount);
        }
        i += 1;
    }
    sum
}

/// Each unit's seconds over `unit_items`' table (`UNIT_ITEM_RANGES`).
fn seconds_of(items: &[(f64, Option<Rate>); 22]) -> UnitSeconds {
    UnitSeconds {
        tensor: priced(
            items,
            const { UNIT_ITEM_RANGES[0].0 },
            const { UNIT_ITEM_RANGES[0].1 },
        ),
        cuda: priced(
            items,
            const { UNIT_ITEM_RANGES[1].0 },
            const { UNIT_ITEM_RANGES[1].1 },
        ),
        special: priced(
            items,
            const { UNIT_ITEM_RANGES[2].0 },
            const { UNIT_ITEM_RANGES[2].1 },
        ),
        on_chip: priced(
            items,
            const { UNIT_ITEM_RANGES[3].0 },
            const { UNIT_ITEM_RANGES[3].1 },
        ),
        device: priced(
            items,
            const { UNIT_ITEM_RANGES[4].0 },
            const { UNIT_ITEM_RANGES[4].1 },
        ),
        integer: priced(
            items,
            const { UNIT_ITEM_RANGES[5].0 },
            const { UNIT_ITEM_RANGES[5].1 },
        ),
        reductions: priced(
            items,
            const { UNIT_ITEM_RANGES[6].0 },
            const { UNIT_ITEM_RANGES[6].1 },
        ),
        issue: priced(
            items,
            const { UNIT_ITEM_RANGES[7].0 },
            const { UNIT_ITEM_RANGES[7].1 },
        ),
        unpriced: priced(
            items,
            const { UNIT_ITEM_RANGES[8].0 },
            const { UNIT_ITEM_RANGES[8].1 },
        ),
    }
}

/// A scalar work's seconds in each unit, without allocating (its unpriced amounts take none).
pub fn units_seconds_scalars(work: &ScalarWork, at: &Rates) -> UnitSeconds {
    seconds_of(&unit_items(work, 0.0, 0.0, at))
}

/// A work's seconds in each unit, and each amount its units leave unpriced (`unit_items`' order;
/// `0.0` where priced).
pub fn units(work: &Work, at: &Rates) -> (UnitSeconds, Vec<f64>) {
    let items = unit_items(
        &work.scalars(),
        work.quad_reductions,
        work.unpriced_operations,
        at,
    );
    let mut unpriced = Vec::with_capacity(items.len());
    let mut i = 0;
    while i < items.len() {
        let (amount, rate) = items[i];
        unpriced.push(match rate {
            Some(_) => 0.0,
            None => amount,
        });
        i += 1;
    }
    (seconds_of(&items), unpriced)
}

pub fn latency_bound(work: &Work, at: &Rates, target: &TargetSpec, held: f64) -> f64 {
    let Some(mp) = target.architecture().multiprocessor else {
        return 0.0;
    };
    let Some(interval) = mp.issue_interval else {
        return 0.0;
    };
    // `held` warps hide the issue interval, `interval / (held / schedulers)`, as
    // `interval * schedulers / held`: no quotient of the two to round to zero. None hold none.
    let held = match Divisor::new(held) {
        Some(h) if h.get().is_nan() || h.get() > 0.0 => h,
        _ => return 0.0,
    };
    let Some(issue_rate) = at.issue else {
        return 0.0;
    };
    if issue_rate.get().is_infinite() {
        return 0.0;
    }
    let schedulers = (mp.issue_per_clock as f64) / 32.0;
    issue_rate.per(work.issued()) * held.quotient(interval * schedulers).larger(1.0)
}

pub fn spanned(work: &Work, latency: Option<f64>) -> (f64, f64) {
    if work.span == 0.0 {
        return (0.0, 0.0);
    }
    match latency {
        None => (0.0, work.span),
        Some(lat) => (work.span * lat, 0.0),
    }
}

pub fn step_latency(target: &TargetSpec, device: bool) -> Option<f64> {
    if device {
        target.step_seconds()
    } else {
        target.kernel_step_seconds()
    }
}

/// The latencies a chain's steps wait on a target (`chained`), 0 where it states none.
struct Latencies {
    step: f64,
    fixed: f64,
    per_column: f64,
    mma_fixed: f64,
    mma_per_column: f64,
    fence: f64,
    per_fenced: f64,
    stored: f64,
    per_stored: f64,
    reduced: f64,
    per_reduced: f64,
    barrier: f64,
    copied: f64,
    per_byte: f64,
}

impl Latencies {
    fn of(target: &TargetSpec) -> Self {
        let (fixed, per_column) = target.product_latency().unwrap_or((0.0, 0.0));
        let (mma_fixed, mma_per_column) = target.mma_latency().unwrap_or((0.0, 0.0));
        let (fence, per_fenced) = target.fence_latency().unwrap_or((0.0, 0.0));
        let (stored, per_stored) = target.store_latency().unwrap_or((0.0, 0.0));
        let (reduced, per_reduced) = target.store_reduce_latency().unwrap_or((0.0, 0.0));
        let (copied, per_byte) = target.copy_latency().unwrap_or((0.0, 0.0));
        Self {
            step: target.kernel_step_seconds().unwrap_or(0.0),
            fixed,
            per_column,
            mma_fixed,
            mma_per_column,
            fence,
            per_fenced,
            stored,
            per_stored,
            reduced,
            per_reduced,
            barrier: target.barrier_seconds().unwrap_or(0.0),
            copied,
            per_byte,
        }
    }

    /// The seconds `chain` waits: its steps' latencies, or its ring's copies spread over its stages.
    fn waited(&self, chain: &Chain) -> f64 {
        let waited = chain.span * self.step
            + chain.products * self.fixed
            + chain.columns * self.per_column
            + chain.mma_products * self.mma_fixed
            + chain.mma_columns * self.mma_per_column
            + chain.fences * self.fence
            + chain.fence_bytes * self.per_fenced
            + chain.stores * self.stored
            + chain.store_bytes * self.per_stored
            + chain.reduced_stores * self.reduced
            + chain.reduced_store_bytes * self.per_reduced
            + chain.barriers * self.barrier
            + chain.exposed
            + (chain.whole_copies * self.copied + chain.whole_copy_bytes * self.per_byte)
                .larger(0.0);
        if !chain.copied() {
            return waited + chain.seconds;
        }
        let ring = Divisor::stages(chain.stages)
            .quotient(chain.copies * self.copied + chain.copy_bytes * self.per_byte + waited);
        waited.larger(ring) + chain.seconds
    }
}

pub fn chained(work: &Work, target: &TargetSpec) -> f64 {
    let latencies = Latencies::of(target);
    let mut longest = 0.0f64;
    let mut i = 0;
    while i < work.chains.len() {
        longest = longest.larger(latencies.waited(&work.chains[i]));
        i += 1;
    }
    longest
}

pub fn path(work: &Work, target: &TargetSpec) -> f64 {
    spanned(work, step_latency(target, false))
        .0
        .larger(chained(work, target))
}

pub fn waited_whole(work: &Work, target: &TargetSpec) -> f64 {
    let (copied, per_byte) = target.copy_latency().unwrap_or((0.0, 0.0));
    let mut longest = 0.0f64;
    let mut i = 0;
    while i < work.chains.len() {
        let chain = &work.chains[i];
        longest = longest.larger(
            chain.whole_copies * copied + chain.whole_copy_bytes * per_byte + chain.exposed,
        );
        i += 1;
    }
    longest
}

/// The units' seconds as a target runs them together: a TPU's special unit on its vector unit;
/// elsewhere, reductions on the device memory where the L2 serves them.
pub fn grouped_for_flags(
    on_units: UnitSeconds,
    is_tpu: bool,
    l2_shares_reductions: bool,
) -> UnitSeconds {
    if !is_tpu {
        if l2_shares_reductions {
            return UnitSeconds {
                device: on_units.device + on_units.reductions,
                ..on_units
            };
        }
        return on_units;
    }
    UnitSeconds {
        cuda: on_units.cuda + on_units.special,
        special: 0.0,
        ..on_units
    }
}

pub fn grouped(on_units: UnitSeconds, target: &TargetSpec) -> UnitSeconds {
    grouped_for_flags(
        on_units,
        target.is_tpu(),
        target.architecture().rates.l2_shares_reductions,
    )
}

pub fn overlapped(on_units: UnitSeconds, target: &TargetSpec, waited: f64) -> f64 {
    let mut issued = grouped(on_units, target);
    if !target.is_tpu() {
        return issued.max_unit();
    }
    issued.device = (issued.device - waited).larger(0.0);
    issued.max_unit() + waited
}

pub fn core_computed(work: &Work, target: &PricedTarget) -> f64 {
    let ran = grouped(units(work, target.core_rates()).0, target.spec());
    ran.tensor.larger(ran.cuda)
}

pub fn copy_exposed(copied: f64, ran: f64, target: &PricedTarget) -> f64 {
    match target.core_rates().device {
        Some(rate) => (rate.per(copied) - ran).larger(0.0),
        None => 0.0,
    }
}

pub fn walked(work: &Work, target: &PricedTarget) -> f64 {
    let spec = target.spec();
    overlapped(units(work, target.rates(false)).0, spec, 0.0).larger(path(work, spec))
}

pub fn seconds(work: &Work, target: &PricedTarget) -> f64 {
    let spec = target.spec();
    let launch = spec.launch_seconds().unwrap_or(0.0);
    let worked = overlapped(units(work, target.rates(true)).0, spec, 0.0).larger(path(work, spec));
    worked + work.kernels * launch
}

/// `count`, or one where it is below one, as the nonzero count a divisor takes.
const fn at_least_one(count: i64) -> NonZeroU64 {
    NonZeroU64::MIN.saturating_add(if count > 1 {
        count.unsigned_abs() - 1
    } else {
        0
    })
}

/// The programs one wave of a launch holds: `resident` programs (at least one) on each of the
/// target's multiprocessors (one where it states none), saturating at `u64::MAX`.
pub fn wave(multiprocessors: Option<NonZeroU32>, resident: i64) -> NonZeroU64 {
    let held = at_least_one(resident);
    match multiprocessors {
        Some(sms) => held.saturating_mul(NonZeroU64::from(sms)),
        None => held,
    }
}

/// `⌈programs / over⌉`, exact for every `programs`: the quotient never exceeds `programs`'s
/// magnitude (or one), so it is computed in `i128` and returned without loss.
pub const fn spread(programs: i64, over: NonZeroU64) -> i64 {
    let whole = programs as i128 / over.get() as i128;
    let rest = programs as i128 % over.get() as i128;
    (if rest > 0 { whole + 1 } else { whole }) as i64
}

/// The base of `wide_product`'s low digit.
const DIGIT: u128 = u64::MAX as u128 + 1;

/// `a · b` exactly, as `(high, low)` with `a · b = high · 2^64 + low` and `low < 2^64`: the product
/// of a `u128` and a `u64` needs 192 bits, and each partial product, and `high`, stays below 2^128.
const fn wide_product(a: u128, b: u64) -> (u128, u64) {
    let low = (a % DIGIT) * b as u128;
    ((a / DIGIT) * b as u128 + low / DIGIT, (low % DIGIT) as u64)
}

/// `⌈x / d⌉`, for a nonzero `d`.
const fn ceil_quotient(x: u128, d: u128) -> u128 {
    x / d + !x.is_multiple_of(d) as u128
}

/// Whether the wide price `a` is below `b`.
const fn cheaper(a: (u128, u64), b: (u128, u64)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
}

/// The time `count` splits of `programs` take, counted in blocks: their waves, times each split's blocks, the `each`
/// it costs besides, and a block for every `joined` splits that are then brought together (none where `joined` is 0),
/// `⌈programs · count / wave_size⌉ · (⌈blocks / count⌉ + each + ⌈count / joined⌉)`. It is exact (`wide_product`) while
/// `blocks + each + count` fits a `u64`.
fn spans_price(
    blocks: u64,
    each: u64,
    joined: u64,
    programs: u64,
    wave_size: NonZeroU64,
    count: NonZeroU64,
) -> (u128, u64) {
    let split = count.get() as u128;
    let waves = ceil_quotient(programs as u128 * split, wave_size.get() as u128);
    let join = if joined == 0 { 0 } else { ceil_quotient(split, joined as u128) as u64 };
    let span = ceil_quotient(blocks as u128, split) as u64;
    wide_product(waves, span.saturating_add(each).saturating_add(join))
}

/// The fewest splits, at least `fewest` (and one) and at most `most`, whose `spans_price` is least.
pub fn waved_spans_bounded(
    blocks: u64,
    each: u64,
    joined: u64,
    programs: u64,
    wave_size: NonZeroU64,
    fewest: u64,
    most: u64,
) -> NonZeroU64 {
    let mut count = NonZeroU64::MIN.saturating_add(fewest.saturating_sub(1));
    let mut best_count = count;
    let mut best_price = spans_price(blocks, each, joined, programs, wave_size, count);
    while count.get() < most {
        count = count.saturating_add(1);
        let price = spans_price(blocks, each, joined, programs, wave_size, count);
        if cheaper(price, best_price) {
            best_price = price;
            best_count = count;
        }
    }
    best_count
}

/// The fewest splits, at least `fewest` (and one) and at most `blocks`, whose `spans_price` is least.
pub fn waved_spans(
    blocks: u64,
    each: u64,
    joined: u64,
    programs: u64,
    wave_size: NonZeroU64,
    fewest: u64,
) -> NonZeroU64 {
    waved_spans_bounded(blocks, each, joined, programs, wave_size, fewest, blocks)
}

/// The fewest parts (at most `max_parts`) to split `steps` steps into, for each of `outputs`
/// outputs, that take the least time where `wave` programs run at once, or one if no split is faster.
pub fn split_parts_at_most(
    outputs: u64,
    steps: u32,
    output_steps: u32,
    joined: u32,
    wave: u32,
    max_parts: u32,
) -> u32 {
    let cap = if max_parts < steps { max_parts } else { steps };
    if wave == 0 || cap < 2 {
        return 1;
    }
    let wave_size = at_least_one(wave as i64);
    let (steps, each, joined) = (steps as u64, output_steps as u64, joined as u64);
    let parts = waved_spans_bounded(steps, each, joined, outputs, wave_size, 2, cap as u64);
    let split = spans_price(steps, each, joined, outputs, wave_size, parts);
    let whole = spans_price(steps, 0, 0, outputs, wave_size, NonZeroU64::MIN);
    // At most `cap` parts.
    if cheaper(split, whole) { parts.get() as u32 } else { 1 }
}

/// The fewest parts to split `steps` steps into, for each of `outputs` outputs, that take the least time where `wave`
/// programs run at once, or one if no split is faster. A part takes `output_steps` steps' time besides, to write its
/// output. Where a launch of its own then brings the parts together, `joined` of them take it a step's time; where the
/// parts add themselves to one output, `joined` is 0. Writing whole outputs counts as free.
pub fn split_parts(outputs: u64, steps: u32, output_steps: u32, joined: u32, wave: u32) -> u32 {
    split_parts_at_most(outputs, steps, output_steps, joined, wave, steps)
}

/// The parts `split_parts` takes where they add themselves to one output that a launch of its own then reads again, in
/// as many steps' time for each output as a part takes to write it (`output_steps`): one where the parts and that
/// reading are not faster than the steps whole. The reading is a wave of the outputs, each `output_steps` long, which
/// the steps whole are spared.
pub fn finished_parts(outputs: u64, steps: u32, output_steps: u32, wave: u32) -> u32 {
    let parts = split_parts(outputs, steps, output_steps, 0, wave);
    if parts == 1 || steps <= output_steps {
        return 1;
    }
    let wave_size = at_least_one(wave as i64);
    let count = NonZeroU64::MIN.saturating_add(parts as u64 - 1);
    let split = spans_price(steps as u64, output_steps as u64, 0, outputs, wave_size, count);
    let spared = spans_price((steps - output_steps) as u64, 0, 0, outputs, wave_size, NonZeroU64::MIN);
    if cheaper(split, spared) { parts } else { 1 }
}

pub fn sharing(programs: i64, resident: i64, target: &TargetSpec) -> i64 {
    match target.multiprocessors {
        None => resident,
        Some(sms) => resident.min(spread(programs, NonZeroU64::from(sms))),
    }
}

/// The programs a launch's busiest multiprocessor runs: each of `programs`'s waves of `wave_size`
/// spread over `multiprocessors`, saturating at `i64::MAX`.
pub fn busiest_programs(programs: i64, wave_size: NonZeroU64, multiprocessors: NonZeroU32) -> i64 {
    let count = programs.max(1);
    let first_wave = if count.unsigned_abs() < wave_size.get() {
        count
    } else {
        wave_size.get() as i64
    };
    spread(count, wave_size).saturating_mul(spread(first_wave, NonZeroU64::from(multiprocessors)))
}

pub fn streamed(
    per_program_bytes: f64,
    busiest: i64,
    bandwidth: Rate,
    multiprocessors: NonZeroU32,
) -> f64 {
    bandwidth.per((busiest as f64) * per_program_bytes * f64::from(multiprocessors.get()))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Serial {
    pub consumers: i64,
    pub ahead: f64,
}

impl Default for Serial {
    fn default() -> Self {
        Self {
            consumers: 1,
            ahead: 0.0,
        }
    }
}

impl Serial {
    pub fn hidden(self, tensor: f64, issue: f64) -> f64 {
        if self.consumers < 3 {
            return 0.0;
        }
        Divisor::count(at_least_one(self.consumers - 1))
            .quotient((tensor * self.ahead).smaller(issue) * ((self.consumers - 2) as f64))
    }
}

/// What one wave of a launch's programs resident on a multiprocessor is priced from (`launch_seconds`).
struct ResidentWave<'a> {
    per_program: &'a Work,
    at: &'a Rates,
    target: &'a TargetSpec,
    share: f64,
    warps: f64,
    turns: bool,
    throughput: f64,
    taken: f64,
    chain: f64,
    exposed: f64,
    lone: f64,
}

impl ResidentWave<'_> {
    /// The seconds a wave of `held` resident programs takes.
    fn seconds(&self, held: i64) -> f64 {
        let bound = latency_bound(
            self.per_program,
            self.at,
            self.target,
            (1.0 + self.share * ((held - 1) as f64)) * self.warps,
        );
        if !self.turns {
            return ((held as f64) * self.throughput.larger(bound)).larger(self.lone);
        }
        let alone = self.chain + if held == 1 { self.exposed } else { 0.0 };
        ((held as f64) * self.taken.larger(bound)).larger(alone)
    }
}

/// Work local to one independently scheduled program. Converting to
/// launch totals replicates traffic and operations, while the critical
/// path and dependency chains remain those of one parallel program.
pub struct PerProgramWork<'a>(pub &'a Work);

pub struct LaunchWork {
    pub total: Work,
    pub programs: i64,
}

impl PerProgramWork<'_> {
    pub fn across(self, programs: i64) -> LaunchWork {
        let mut total = self.0.repeated(programs as f64);
        total.span = self.0.span;
        total.chains.clone_from(&self.0.chains);
        LaunchWork { total, programs }
    }
}

impl LaunchWork {
    pub fn seconds(&self, priced: &PricedTarget, resident: i64, warps: f64, serial: Option<Serial>) -> f64 {
        launch_seconds(&self.total, self.programs, priced, resident, warps, serial)
    }
}

pub fn launch_seconds(
    work: &Work,
    programs: i64,
    priced: &PricedTarget,
    resident: i64,
    warps: f64,
    serial: Option<Serial>,
) -> f64 {
    launch_seconds_with_slots(work, programs, priced, resident, warps, serial, None)
}

/// A placement constraint can reduce a wave, never increase the number of
/// simultaneously resident CTAs beyond the hardware's capacity.
pub(crate) fn wave_geometry(
    sms: NonZeroU32,
    resident: u64,
    slots: Option<u64>,
) -> (NonZeroU32, NonZeroU64) {
    let resident = NonZeroU64::new(resident).unwrap_or(NonZeroU64::MIN);
    let full = NonZeroU64::from(sms).saturating_mul(resident);
    let cap = slots.and_then(NonZeroU64::new).map_or(full, |n| n.min(full));
    let active = cap.get().div_ceil(resident.get());
    (NonZeroU32::new(active as u32).expect("between one and the device SM count"), cap)
}

/// [`launch_seconds`] with optional explicit chip-wide simultaneous CTA slots (`wave_slots`),
/// e.g. `33 * 4 = 132` for GPC-limited 4-CTA Blackwell clusters on 148 SMs.
pub fn launch_seconds_with_slots(
    work: &Work,
    programs: i64,
    priced: &PricedTarget,
    resident: i64,
    warps: f64,
    serial: Option<Serial>,
    wave_slots: Option<i64>,
) -> f64 {
    let target = priced.spec();
    let count = programs.max(1);
    let per_program = work.scaled_per_program(at_least_one(count));
    let (sms, wave_cap) = wave_geometry(
        target.multiprocessors.unwrap_or(NonZeroU32::MIN),
        resident.max(1) as u64,
        wave_slots.and_then(|n| u64::try_from(n).ok()),
    );
    let per_sm = spread(count, NonZeroU64::from(sms));
    let waves = spread(count, wave_cap);
    let at = priced.core_rates();
    let on_units = units(&per_program, at).0;
    let turns = serial.is_some() && target.clocks().copy.is_some();
    let exposed = if turns {
        waited_whole(&per_program, target)
    } else {
        0.0
    };
    let tpu_waited = if target.is_tpu() {
        waited_whole(&per_program, target)
    } else {
        0.0
    };
    let taken = overlapped(on_units, target, tpu_waited);
    let chain = match serial {
        None => 0.0,
        Some(s) => on_units.tensor + on_units.issue - s.hidden(on_units.tensor, on_units.issue),
    };
    let throughput = taken.larger(chain);
    let mp = target.architecture().multiprocessor;
    let share = match mp {
        Some(m) => m.resident_issue_share,
        None => 1.0,
    };
    let walked = path(&per_program, target);
    let lone = match mp {
        Some(m) if warps > 0.0 && warps <= (m.issue_per_clock as f64) / 32.0 => {
            throughput.larger(latency_bound(&per_program, at, target, warps)) + walked
        }
        _ => 0.0,
    };

    let one_wave = ResidentWave {
        per_program: &per_program,
        at,
        target,
        share,
        warps,
        turns,
        throughput,
        taken,
        chain,
        exposed,
        lone,
    };

    let chunk = resident.min(per_sm).max(1);
    let full = per_sm / chunk;
    let left = per_sm % chunk;
    let busiest = (full as f64) * one_wave.seconds(chunk)
        + if left > 0 {
            one_wave.seconds(left)
        } else {
            0.0
        };
    let wave_secs = busiest
        .larger((waves as f64) * walked)
        .larger(streamed_busiest(&per_program, count, priced, sms, wave_cap));
    (wave_secs + target.launch_seconds().unwrap_or(0.0)).larger(seconds(work, priced))
}

/// The seconds a GPU launch's busiest multiprocessor streams its programs' device bytes at its
/// share of the device's rate (`streamed`, `busiest_programs`): a launch of programs its
/// multiprocessors take unevenly waits on its busiest's, past the whole launch's bytes at the
/// device's rate (a B200's decode step at 192 programs, two on some of its 148, ran 200 us, at 256
/// 164, priced alike at the device bound); 0 where the target states no multiprocessors or device
/// rate, or is a TPU's, whose cores' copies its programs' price holds (`overlapped`).
fn streamed_busiest(
    per_program: &Work,
    programs: i64,
    priced: &PricedTarget,
    sms: NonZeroU32,
    cap: NonZeroU64,
) -> f64 {
    let target = priced.spec();
    if target.is_tpu() || target.multiprocessors.is_none() {
        return 0.0;
    }
    priced.rates(true).device.map_or(0.0, |bandwidth| {
        streamed(per_program.device_bytes, busiest_programs(programs, cap, sms), bandwidth, sms)
    })
}

/// The largest of `first` and every piece of `rest` (`Settled::larger`).
fn largest_of(first: f64, rest: &[f64]) -> f64 {
    let mut largest = first;
    let mut i = 0;
    while i < rest.len() {
        largest = largest.larger(rest[i]);
        i += 1;
    }
    largest
}

/// XLA fusion schedule (`dew.algebra.cost.Fused`).
#[derive(Debug, Clone, Copy)]
pub struct FusedSchedule<'a> {
    pub facts: &'a PricedTarget,
}

impl FusedSchedule<'_> {
    /// Unscaled analytic pieces (never multiplied by `fused_scale`), used as the invariant
    /// physics baseline when recording timing observations for future calibrator refits.
    pub fn analytic_pieces(&self, done: &Work) -> Vec<f64> {
        let fixed = self.facts.spec().fixed_seconds().unwrap_or(0.0);
        vec![units(done, self.facts.rates(true)).0.sum() + done.kernels * fixed]
    }

    /// Unscaled analytic span seconds (never multiplied by `fused_scale`).
    pub fn analytic_spanned(&self, done: &Work) -> f64 {
        spanned(done, step_latency(self.facts.spec(), true)).0
    }

    pub fn pieces(&self, done: &Work) -> Vec<f64> {
        let scale = self.facts.fused_scale();
        self.analytic_pieces(done).into_iter().map(|v| v * scale).collect()
    }

    pub fn spanned(&self, done: &Work) -> f64 {
        self.analytic_spanned(done) * self.facts.fused_scale()
    }

    pub fn price(&self, done: &Work) -> f64 {
        largest_of(self.spanned(done), &self.pieces(done))
    }

    pub fn tiebreak(&self, _done: &Work) -> f64 {
        0.0
    }

    pub fn unpriced(&self, done: &Work) -> Vec<f64> {
        let mut out = units(done, self.facts.rates(true)).1;
        out.push(spanned(done, step_latency(self.facts.spec(), true)).1);
        out.push(if self.facts.spec().fixed_seconds().is_none() {
            done.kernels
        } else {
            0.0
        });
        out
    }
}

/// Template tile-walk schedule (`dew.algebra.cost.Walk`).
#[derive(Debug, Clone, Copy)]
pub struct WalkSchedule<'a> {
    pub facts: &'a PricedTarget,
}

impl WalkSchedule<'_> {
    pub fn pieces(&self, done: &Work) -> Vec<f64> {
        let on_units = units(done, self.facts.rates(false)).0;
        grouped(on_units, self.facts.spec()).as_array().to_vec()
    }

    pub fn spanned(&self, done: &Work) -> f64 {
        path(done, self.facts.spec())
    }

    pub fn price(&self, done: &Work) -> f64 {
        walked(done, self.facts)
    }

    pub fn tiebreak(&self, done: &Work) -> f64 {
        units(done, self.facts.rates(false)).0.sum()
    }

    pub fn unpriced(&self, done: &Work) -> Vec<f64> {
        let mut out = units(done, self.facts.rates(false)).1;
        out.push(spanned(done, step_latency(self.facts.spec(), false)).1);
        out
    }
}

pub fn cheaper_values(
    form_value: f64,
    form_unpriced: &[f64],
    than_value: f64,
    than_unpriced: &[f64],
) -> bool {
    if !(form_value < than_value && form_unpriced.len() == than_unpriced.len()) {
        return false;
    }
    let mut within = true;
    let mut i = 0;
    while within && i < form_unpriced.len() {
        within = form_unpriced[i] <= than_unpriced[i];
        i += 1;
    }
    within
}

// === Shared operation work & product-mode tables (retiring operation_work.py & product_modes.py) ===

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelFormsKind {
    None,
    Approximate,
    Accurate,
}

pub fn mosaic_division() -> Work {
    Work {
        exponentials: 1.0,
        operations: 7.0,
        ..Work::default()
    }
}

pub fn ieee_division() -> Work {
    Work {
        exponentials: 1.0,
        operations: 6.0,
        ..Work::default()
    }
}

pub fn polynomial_form(prim_name: &str) -> Option<Work> {
    match prim_name {
        "erf" => Some(Work {
            exponentials: 1.0,
            operations: 21.0,
            integer_operations: 2.0,
            ..Work::default()
        }),
        // Mosaic's division (`mosaic_division`: 1 exponential, 7 operations) beside the polynomial's
        // 1 exponential, 30 operations and 3 integer operations; neither has chains.
        "atan2" => Some(Work {
            exponentials: 2.0,
            operations: 37.0,
            integer_operations: 3.0,
            ..Work::default()
        }),
        _ => None,
    }
}

pub fn kernel_form(kind: KernelFormsKind, prim_name: &str) -> Option<Work> {
    match kind {
        KernelFormsKind::None => None,
        KernelFormsKind::Approximate => match prim_name {
            "exp" | "log" => Some(Work {
                exponentials: 1.0,
                operations: 1.0,
                ..Work::default()
            }),
            "exp2" | "log2" | "tanh" | "sin" | "cos" => Some(Work {
                exponentials: 1.0,
                ..Work::default()
            }),
            "sqrt" | "rsqrt" => Some(Work {
                exponentials: 1.0,
                operations: 3.0,
                ..Work::default()
            }),
            "logistic" => Some(Work {
                exponentials: 2.0,
                operations: 3.0,
                ..Work::default()
            }),
            "div" => Some(mosaic_division()),
            other => polynomial_form(other),
        },
        KernelFormsKind::Accurate => match prim_name {
            "exp" => Some(Work {
                exponentials: 1.0,
                operations: 7.0,
                conversions: 1.0,
                integer_operations: 1.0,
                ..Work::default()
            }),
            "exp2" => Some(Work {
                exponentials: 1.0,
                ..Work::default()
            }),
            "log" => Some(Work {
                operations: 21.0,
                conversions: 1.0,
                integer_operations: 4.0,
                ..Work::default()
            }),
            "log2" => Some(Work {
                operations: 23.0,
                conversions: 1.0,
                integer_operations: 4.0,
                ..Work::default()
            }),
            "tanh" => Some(Work {
                exponentials: 2.0,
                operations: 13.0,
                integer_operations: 3.0,
                ..Work::default()
            }),
            "logistic" => Some(Work {
                exponentials: 2.0,
                operations: 9.0,
                conversions: 1.0,
                integer_operations: 1.0,
                ..Work::default()
            }),
            "sqrt" | "rsqrt" => Some(Work {
                exponentials: 1.0,
                operations: 3.0,
                ..Work::default()
            }),
            "div" => Some(mosaic_division()),
            other => polynomial_form(other),
        },
    }
}

pub fn xla_form(prim_name: &str) -> Option<Work> {
    match prim_name {
        "exp" => Some(Work {
            exponentials: 1.0,
            operations: 6.0,
            integer_operations: 1.0,
            ..Work::default()
        }),
        "exp2" => Some(Work {
            exponentials: 1.0,
            operations: 7.0,
            integer_operations: 1.0,
            ..Work::default()
        }),
        "log" => Some(Work {
            operations: 19.0,
            conversions: 1.0,
            integer_operations: 4.0,
            ..Work::default()
        }),
        "log2" => Some(Work {
            operations: 20.0,
            conversions: 1.0,
            integer_operations: 4.0,
            ..Work::default()
        }),
        "log1p" => Some(Work {
            operations: 19.0,
            conversions: 1.0,
            integer_operations: 6.0,
            ..Work::default()
        }),
        "sqrt" | "rsqrt" => Some(Work {
            exponentials: 1.0,
            operations: 3.0,
            ..Work::default()
        }),
        _ => None,
    }
}

pub fn conversion_form(src_dtype: &str, dst_dtype: &str) -> Option<Work> {
    match (src_dtype, dst_dtype) {
        ("float32", "bfloat16") | ("float32", "float16") | ("float32", "float8_e4m3fn") => {
            Some(Work {
                conversions: 0.5,
                ..Work::default()
            })
        }
        ("bfloat16", "float32") => Some(Work {
            integer_operations: 1.0,
            ..Work::default()
        }),
        ("float16", "float32") => Some(Work {
            operations: 1.0,
            ..Work::default()
        }),
        ("float8_e4m3fn", "float32") => Some(Work {
            conversions: 0.5,
            operations: 1.0,
            ..Work::default()
        }),
        ("float32", "int32") => Some(Work {
            conversions: 1.0,
            operations: 2.0,
            ..Work::default()
        }),
        ("int32", "float32") => Some(Work {
            conversions: 1.0,
            ..Work::default()
        }),
        ("bfloat16", "float16") => Some(Work {
            integer_operations: 1.0,
            conversions: 0.5,
            ..Work::default()
        }),
        _ => None,
    }
}

pub fn software_division_work(is_cuda_mp: bool, kind: KernelFormsKind) -> Work {
    match (is_cuda_mp, kind) {
        (true, KernelFormsKind::None) => Work {
            conversions: 6.0,
            exponentials: 3.0,
            fused_multiply_adds: 10.0,
            integer_operations: 95.0,
            operations: 82.0,
            ..Work::default()
        },
        (false, KernelFormsKind::None) => Work {
            conversions: 6.0,
            integer_operations: 95.0,
            operations: 77.0,
            ..Work::default()
        },
        (true, KernelFormsKind::Approximate | KernelFormsKind::Accurate) => Work {
            conversions: 6.0,
            exponentials: 3.0,
            fused_multiply_adds: 10.0,
            integer_operations: 95.0,
            operations: 89.0,
            ..Work::default()
        },
        (false, KernelFormsKind::Approximate | KernelFormsKind::Accurate) => Work {
            conversions: 6.0,
            integer_operations: 95.0,
            operations: 81.0,
            ..Work::default()
        },
    }
}

pub fn tpu_passes(precision_name: &str) -> Option<i64> {
    match precision_name {
        "DEFAULT" => Some(1),
        "HIGH" => Some(3),
        "HIGHEST" => Some(6),
        _ => None,
    }
}

pub fn tpu_algorithm_precision(preset_name: &str) -> Option<&'static str> {
    match preset_name {
        "BF16_BF16_F32" => Some("DEFAULT"),
        "BF16_BF16_F32_X3" => Some("HIGH"),
        "BF16_BF16_F32_X6" => Some("HIGHEST"),
        _ => None,
    }
}

pub fn mode_work_field(mode: &str) -> &'static str {
    match mode {
        "16bit" => "flops",
        "tf32" => "tf32_flops",
        "8bit" => "fp8_flops",
        "fp32" => "operations",
        _ => "unpriced_operations",
    }
}

/// Slice ranges `(from, to)` partitioning `unit_items` into the 9 `UnitSeconds` buckets.
pub const UNIT_ITEM_RANGES: [(usize, usize); 9] = [
    (0, 5),
    (5, 8),
    (8, 9),
    (9, 11),
    (11, 13),
    (13, 14),
    (14, 20),
    (20, 21),
    (21, 22),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::target_by_generation;

    #[test]
    fn chain_ring_validation_and_pruning() {
        let bad = Chain {
            copies: 1.0,
            ..Chain::default()
        };
        assert!(bad.validate().is_err());

        let c1 = Chain {
            products: 2.0,
            columns: 128.0,
            copies: 1.0,
            stages: NonZeroU32::new(3).unwrap(),
            ..Chain::default()
        };
        let c2 = Chain {
            products: 1.0,
            columns: 64.0,
            copies: 1.0,
            stages: NonZeroU32::new(3).unwrap(),
            ..Chain::default()
        };
        assert!(c1.outlasts(&c2));
        assert_eq!(kept_chains(&[c1, c2]).len(), 1);
    }

    #[test]
    fn every_catalog_target_prepares_for_pricing() {
        for (generation, spec) in crate::catalog::catalog_targets() {
            let priced = PricedTarget::new(spec);
            assert!(priced.is_ok(), "{generation}: {priced:?}");
        }
    }

    #[test]
    fn a_target_whose_clock_is_zero_prices_nothing_for_free() {
        let mut h100 = target_by_generation("sm90").unwrap();
        h100.clock_hz = Some(0.0);
        h100.measured.clear();
        assert_eq!(
            PricedTarget::new(h100),
            Err(FactsError::InvalidRate { rate: "clock" })
        );
    }

    #[test]
    fn rates_are_positive_and_unlimited_is_infinite() {
        assert_eq!(Rate::new(0.0), None);
        assert_eq!(Rate::new(-0.0), None);
        assert_eq!(Rate::new(-1.0), None);
        assert_eq!(Rate::new(f64::NAN), None);
        assert_eq!(Rate::new(f64::INFINITY), Some(Rate::UNLIMITED));
        // Per-clock 2^-600 at 2^-600 clocks rounds to zero: no rate, never a free price.
        let tiny = Rate::new(2f64.powi(-600)).unwrap();
        assert_eq!(tiny.times(tiny), None);
        let huge = Rate::new(2f64.powi(600)).unwrap();
        assert_eq!(huge.times(huge), None);
        assert_eq!(huge.times(Rate::UNLIMITED), Some(Rate::UNLIMITED));
    }

    #[test]
    fn a_slower_request_path_keeps_its_residual_rate_where_the_product_would_overflow() {
        let slower = Rate::new(2f64.powi(600));
        let fast = Rate::new(2f64.powi(601));
        assert_eq!(residual("x", slower, fast), Ok(Rate::new(2f64.powi(601))));
        assert_eq!(residual("x", slower, Some(Rate::UNLIMITED)), Ok(slower));
        assert_eq!(residual("x", fast, slower), Ok(None));
    }

    #[test]
    fn a_chain_list_past_one_allocation_is_an_error_not_a_panic() {
        let most = isize::MAX as usize / size_of::<Chain>();
        assert_eq!(
            chain_room(Some(most + 1)),
            Err(FactsError::UnrepresentableChains)
        );
        assert_eq!(chain_room(None), Err(FactsError::UnrepresentableChains));
        assert_eq!(chain_room(Some(2)).map(|v| v.capacity() >= 2), Ok(true));
    }

    #[test]
    fn a_wide_nvfp4_product_counts_its_flops_without_i64_overflow() {
        let product = nvfp4_product(1 << 32, 1 << 30, false);
        assert_eq!(product.nvfp4_flops, 2f64.powi(63));
        assert_eq!(product.nvfp4_k96_flops, 0.0);
    }

    #[test]
    fn a_nan_device_read_stays_the_most() {
        let nan = Work {
            device_reads: vec![f64::NAN],
            ..Work::default()
        };
        let one = Work {
            device_reads: vec![1.0],
            ..Work::default()
        };
        assert!(most_works(&[nan, one]).unwrap().device_reads[0].is_nan());
    }

    #[test]
    fn a_chain_without_copies_waits_its_steps_without_a_ring() {
        let h100 = target_by_generation("sm90").unwrap();
        let exposed = Work {
            chains: vec![Chain {
                exposed: 1.0,
                ..Chain::default()
            }],
            ..Work::default()
        };
        assert_eq!(chained(&exposed, &h100), 1.0);
    }

    #[test]
    fn work_pricing_parity_on_hopper_and_tpu() {
        let h100 = target_by_generation("sm90").unwrap();
        let w = Work {
            flops: 4096.0 * 1000.0,
            operations: 128.0 * 1000.0,
            device_bytes: 1e9,
            kernels: 1.0,
            ..Work::default()
        };
        let priced_h100 = PricedTarget::new(h100.clone()).unwrap();
        let s = launch_seconds(&w, 132, &priced_h100, 1, 4.0, None);
        assert!(s > 0.0);

        let v5e = target_by_generation("v5e").unwrap();
        let v5e = PricedTarget::new(v5e).unwrap();
        let ws = WalkSchedule { facts: &v5e };
        let tpu_w = Work {
            flops: 131072.0 * 10.0,
            operations: 1000.0,
            exponentials: 500.0,
            ..Work::default()
        };
        assert!(ws.price(&tpu_w) > 0.0);
        let wave_296 = NonZeroU64::new(296).unwrap();
        assert_eq!(waved_spans(192, 0, 0, 32, wave_296, 1).get(), 64);
        assert_eq!(waved_spans(192, 0, 0, 32, wave_296, 65).get(), 192);
        // A split that costs 2 blocks besides: 9 splits of 32 programs fill a wave, and more take a second one.
        assert_eq!(waved_spans(192, 2, 0, 32, wave_296, 1).get(), 9);
        // One output on 148 programs: every step apart. 32: 4 parts fill 128 of 148 places, and a fifth would start a
        // second wave. 100: halves take two waves, 68 steps where whole ones take 64; quarters take three, and 54.
        assert_eq!(split_parts(1, 64, 2, 0, 148), 64);
        assert_eq!(split_parts(32, 64, 2, 0, 148), 4);
        assert_eq!(split_parts(100, 64, 2, 0, 148), 4);
        // A full wave gains nothing, nor do ten and one output more, nor outputs slower to write than to compute.
        assert_eq!(split_parts(148, 64, 2, 0, 148), 1);
        assert_eq!(split_parts(1481, 64, 2, 0, 148), 1);
        assert_eq!(split_parts(2, 2, 100, 0, 148), 1);
        assert_eq!(split_parts(1, 64, 2, 0, 0), 1);
        // Eight parts are brought together in a step's time: 32 of them take 4 + 1 + 4 steps where the whole takes 128.
        assert_eq!(split_parts(1, 128, 1, 8, 296), 32);
        // Three steps apart take 1 + 1 + 1, no less than whole.
        assert_eq!(split_parts(1, 3, 1, 8, 296), 1);
        // Both splits of 2^62 + 2 programs cost 2^62 + 2 exactly: the first is the fewest.
        let two = NonZeroU64::new(2).unwrap();
        assert_eq!(waved_spans(2, 0, 0, (1 << 62) + 2, two, 1).get(), 1);

        let store_w = Work {
            chains: vec![Chain {
                stores: 1.0,
                store_bytes: 16384.0,
                reduced_stores: 1.0,
                reduced_store_bytes: 8192.0,
                ..Chain::default()
            }],
            ..Work::default()
        };
        let expected_store = 32.5e-9 + 16384.0 * 15.8e-12 + 36.7e-9 + 8192.0 * 19.74e-12;
        assert!((chained(&store_w, &h100) - expected_store).abs() < 1e-15);

        let shared_l2 = grouped(
            UnitSeconds {
                device: 2.0,
                reductions: 3.0,
                ..UnitSeconds::default()
            },
            &h100,
        );
        assert_eq!(shared_l2.device, 5.0);
        assert_eq!(shared_l2.reductions, 3.0);

        let b200 = target_by_generation("sm100").unwrap();
        let unshared_l2 = grouped(
            UnitSeconds {
                device: 2.0,
                reductions: 3.0,
                ..UnitSeconds::default()
            },
            &b200,
        );
        assert_eq!(unshared_l2.device, 2.0);

        let lone_w = Work {
            flops: 4096.0 * 100.0 * 132.0,
            chains: vec![Chain {
                products: 100.0,
                columns: 6400.0,
                ..Chain::default()
            }],
            ..Work::default()
        };
        let s_4w = launch_seconds(&lone_w, 132, &priced_h100, 1, 4.0, None);
        let s_8w = launch_seconds(&lone_w, 132, &priced_h100, 1, 8.0, None);
        assert!(s_4w > s_8w);
    }

    #[test]
    fn fused_schedule_scales_pieces_and_spanned_and_isolates_fused_calibrator_rows() {
        use crate::bounds::{FitConfig, ResidualCalibrator, ResidualObservation};
        use crate::quote::fused_scale_for_calibrator;

        let native_rows = vec![
            ResidualObservation {
                sku: "h100".into(),
                family: "gemm".into(),
                physics_seconds: 1e-4,
                observed_seconds: 1.5e-4,
                features: None,
                base_is_rime: false,
                group_id: None,
            },
            ResidualObservation {
                sku: "b200".into(),
                family: "attention".into(),
                physics_seconds: 2e-4,
                observed_seconds: 2.2e-4,
                features: None,
                base_is_rime: false,
                group_id: None,
            },
        ];
        let mut combined_rows = native_rows.clone();
        for _ in 0..8 {
            combined_rows.push(ResidualObservation {
                sku: "h100".into(),
                family: "fused".into(),
                physics_seconds: 1e-4,
                observed_seconds: 2.5e-4,
                features: None,
                base_is_rime: false,
                group_id: None,
            });
        }
        let cfg = FitConfig::default();
        let cal_native = ResidualCalibrator::fit(&native_rows, &cfg).unwrap();
        let cal_both = ResidualCalibrator::fit(&combined_rows, &cfg).unwrap();

        // Fused rows never perturb native global, SKU, native family, native pair, or native predictions.
        assert_eq!(cal_both.global_bias(), cal_native.global_bias());
        assert_eq!(cal_both.global_var(), cal_native.global_var());
        assert_eq!(cal_both.global_count(), cal_native.global_count());
        assert_eq!(cal_both.sku_cells(), cal_native.sku_cells());
        for (fam, cell) in cal_native.family_cells() {
            assert_eq!(cal_both.family_cells().get(fam), Some(cell));
        }
        for ((sku, fam), cell) in cal_native.pair_cells_iter() {
            assert_eq!(cal_both.pair_cell(sku, fam), Some(cell));
        }
        assert_eq!(
            cal_both.predict(1e-4, Some("h100"), Some("gemm")).unwrap(),
            cal_native.predict(1e-4, Some("h100"), Some("gemm")).unwrap()
        );
        assert_eq!(
            cal_both.predict(1e-4, Some("h100"), Some("unseen")).unwrap(),
            cal_native.predict(1e-4, Some("h100"), Some("unseen")).unwrap()
        );

        // Missing `(sku, "fused")` pair cell returns exact 1.0 with zero backoff to native SKU/global.
        assert_eq!(fused_scale_for_calibrator(&cal_native, "h100"), 1.0);
        assert_eq!(fused_scale_for_calibrator(&cal_both, "b200"), 1.0);
        let h100_scale = fused_scale_for_calibrator(&cal_both, "h100");
        assert!(h100_scale > 1.5 && h100_scale < 2.5, "unexpected h100 fused scale {h100_scale}");

        // `FusedSchedule::{pieces, spanned, price}` scale linearly by `fused_scale`.
        let h100 = target_by_generation("sm90").unwrap();
        let base_t = PricedTarget::new(h100).unwrap();
        assert_eq!(base_t.fused_scale(), 1.0);
        let scaled_t = base_t.clone().with_fused_scale(h100_scale).unwrap();
        let w = Work {
            flops: 1e9,
            device_bytes: 1e7,
            kernels: 2.0,
            span: 100.0,
            ..Work::default()
        };
        let base_sched = FusedSchedule { facts: &base_t };
        let scaled_sched = FusedSchedule { facts: &scaled_t };
        assert!((scaled_sched.pieces(&w)[0] - base_sched.pieces(&w)[0] * h100_scale).abs() < 1e-15);
        assert!((scaled_sched.spanned(&w) - base_sched.spanned(&w) * h100_scale).abs() < 1e-15);
        assert!((scaled_sched.price(&w) - base_sched.price(&w) * h100_scale).abs() < 1e-15);
        // `analytic_pieces` / `analytic_spanned` stay unscaled regardless of `fused_scale`.
        assert_eq!(scaled_sched.analytic_pieces(&w), base_sched.pieces(&w));
        assert_eq!(scaled_sched.analytic_spanned(&w), base_sched.spanned(&w));

        // Compulsory L2 traffic (`compulsory_l2`) composes additively across tiled + untiled work,
        // scales on repetition, and preserves the maximum compulsory demand across `most_works`.
        let tiled = Work {
            device_bytes: 100.0,
            l2_bytes: 400.0,
            compulsory_l2_bytes: 100.0,
            ..Work::default()
        };
        let untiled = Work { device_bytes: 50.0, l2_bytes: 50.0, ..Work::default() };
        assert_eq!(tiled.compulsory_l2(), 100.0);
        assert_eq!(untiled.compulsory_l2(), 50.0);
        let joined = tiled.add_parallel(&untiled).unwrap();
        assert_eq!(joined.l2_bytes, 450.0);
        assert_eq!(joined.compulsory_l2_bytes, 150.0);
        assert_eq!(joined.compulsory_l2(), 150.0);
        let both_untiled = untiled.add_parallel(&untiled).unwrap();
        assert_eq!(both_untiled.compulsory_l2_bytes, 0.0);
        assert_eq!(both_untiled.compulsory_l2(), 100.0);
        assert_eq!(tiled.repeated(3.0).compulsory_l2(), 300.0);
        let wide_untiled = Work { device_bytes: 150.0, l2_bytes: 150.0, ..Work::default() };
        let widened = most_works(&[tiled.clone(), wide_untiled]).unwrap();
        assert_eq!(widened.l2_bytes, 400.0);
        assert_eq!(widened.compulsory_l2(), 150.0);
        let capped = tiled.with_scalar_field("compulsory_l2_bytes", 999.0).unwrap();
        assert_eq!(capped.compulsory_l2(), 400.0);
    }
}
