//! Schedule resource planning: register liveness estimate, derived-limit tile splitting/staging,
//! occupancy budgeting, and wave/tail pricing delegating exclusively to `rime-facts`.
//!
//! Note: Register liveness here is an **estimate** for pre-emission budgeting and tile derivation;
//! compiled CUBIN ELF64 `.nv.info` (`EIATTR_REGCOUNT`/`EIATTR_FRAME_SIZE`) remains authoritative.

use std::collections::{BTreeMap, BTreeSet};

use rime_facts::catalog::{Multiprocessor, TargetSpec};
use rime_facts::bounds::BoundsError;
use rime_facts::gbdt::LaunchFeatureInput;
use rime_facts::neural_ranker::ScheduleGraph;
use rime_facts::quote::sku_of_spec;
use rime_facts::work::{PerProgramWork, PricedTarget, Serial, Work, wave};

use crate::ir::{KernelFamily, KernelSchedule, MemorySpace, PrecisionMode, ScheduleOp, TargetCapabilities};

pub const WARPGROUP_THREADS: u32 = 128;
pub const COPIED_REGISTERS: u32 = 32;
pub const SMEM_ALIGNMENT: u64 = 128;

/// Highest power of two `<= x` (at least 1).
#[inline]
const fn floor_pow2_u32(x: u32) -> u32 {
    if x <= 1 {
        1
    } else {
        1u32 << (31 - x.leading_zeros())
    }
}

/// Checked power-of-two TMEM column allocation (`tcgen05.alloc`, min 32 columns; 0 for 0).
/// Fails cleanly if `columns > (1 << 31)` instead of panicking in `next_power_of_two()`.
#[inline]
pub const fn checked_tmem_alloc_ncols(columns: u32) -> Result<u32, &'static str> {
    if columns == 0 {
        Ok(0)
    } else if columns <= 32 {
        Ok(32)
    } else {
        match columns.checked_next_power_of_two() {
            Some(n) => Ok(n),
            None => Err("TMEM column request overflows u32 power-of-two allocation"),
        }
    }
}

/// Exact power-of-two TMEM column allocation (`tcgen05.alloc`, min 32 columns; 0 for 0).
#[inline]
pub const fn tmem_alloc_ncols(columns: u32) -> u32 {
    match checked_tmem_alloc_ncols(columns) {
        Ok(n) => n,
        Err(_) => 1u32 << 31,
    }
}

/// Widest bank-conflict-free TMA/SMEM swizzle in bytes for a row of `columns` elements of `elem_bits`.
#[inline]
pub const fn widest_swizzle_bytes(columns: u32, elem_bits: u32) -> u32 {
    let row_bits = (columns as u64).saturating_mul(elem_bits as u64);
    if row_bits >= 1024 && row_bits.is_multiple_of(1024) {
        128
    } else if row_bits >= 512 && row_bits.is_multiple_of(512) {
        64
    } else if row_bits >= 256 && row_bits.is_multiple_of(256) {
        32
    } else {
        16
    }
}

/// Most rows of `columns` elements of `elem_bytes` moved in one register copy pass (`resources.copied_rows`).
#[inline]
pub const fn copied_rows(columns: u32, elem_bytes: u32) -> u32 {
    let denom = columns.saturating_mul(elem_bytes);
    if denom == 0 {
        return 1;
    }
    let rows = (COPIED_REGISTERS * 4 * WARPGROUP_THREADS) / denom;
    floor_pow2_u32(rows)
}

/// Shared memory each of `programs` concurrent CTAs may stage (`resources.program_shared`).
#[inline]
pub const fn program_shared(block: u64, programs: u32, reserved_shared: u64) -> u64 {
    if programs <= 1 {
        block
    } else {
        let total = (block as u128) + (reserved_shared as u128);
        let share = (total / (programs as u128)).saturating_sub(reserved_shared as u128);
        if share > u64::MAX as u128 {
            u64::MAX
        } else {
            share as u64
        }
    }
}

/// Max concurrent CTAs (up to `most`) whose shared memory fits in `block` (`resources.shared_programs`).
#[inline]
pub const fn shared_programs(most: u32, shared: u64, block: u64, reserved_shared: u64) -> u32 {
    if shared > block || most == 0 {
        return 0;
    }
    if shared == 0 || most == 1 {
        return most;
    }
    let numer = (block as u128) + (reserved_shared as u128);
    let denom = (shared as u128) + (reserved_shared as u128);
    let fit = numer / denom;
    if fit < most as u128 {
        fit as u32
    } else {
        most
    }
}

const fn at_least_one(n: u32) -> u32 {
    if n > 0 { n } else { 1 }
}

/// The widest power of two within `best` columns and the tiles there are, one at least.
const fn band_within(best: u64, column_tiles: u32) -> u32 {
    let cap = at_least_one(column_tiles);
    floor_pow2_u32(if best < cap as u64 { best as u32 } else { cap })
}

/// L2-balanced planar snake band width (`resources.band`), always a power of two when ungrouped.
/// Exact pure-integer identity: `floor(sqrt(p * r / c)) == isqrt(floor(p * r / c))` and
/// `floor(max(a, b)) == max(floor(a), floor(b))` for all non-negative reals.
pub const fn snake_band(
    multiprocessors: u32,
    rows: u32,
    columns: u32,
    column_tiles: u32,
    row_tiles: u32,
    grouped: bool,
    cluster: u32,
) -> u32 {
    if grouped {
        return column_tiles;
    }
    let programs = (multiprocessors / at_least_one(cluster)) as u64;
    let balanced = (programs * rows as u64 / at_least_one(columns) as u64).isqrt();
    let spanning = programs / at_least_one(row_tiles) as u64;
    band_within(if balanced >= spanning { balanced } else { spanning }, column_tiles)
}

/// Per-thread launch register share for `threads` threads at `programs` residency (`resources.thread_share`).
#[inline]
pub const fn thread_share(mp: &Multiprocessor, threads: u32, programs: u32) -> u32 {
    let denom = (programs as u64).saturating_mul(threads as u64);
    if denom == 0 || mp.registers <= 0 {
        return 0;
    }
    let step = if mp.register_step > 0 { mp.register_step as u64 } else { 1 };
    let share = (mp.registers as u64) / denom;
    let aligned = (share / step) * step;
    let max_t = if mp.thread_registers > 0 {
        let raw = mp.thread_registers as u64;
        if raw < u32::MAX as u64 { raw } else { u32::MAX as u64 }
    } else {
        255
    };
    if aligned < max_t { aligned as u32 } else { max_t as u32 }
}

/// Launch register share for `warpgroups` warpgroups at `programs` residency (`resources.entry_registers`).
#[inline]
pub const fn entry_registers(mp: &Multiprocessor, warpgroups: u32, programs: u32) -> u32 {
    thread_share(mp, warpgroups.saturating_mul(WARPGROUP_THREADS), programs)
}

/// Resident blocks for a uniform allocation of `registers` per thread (`resources.thread_programs`).
#[inline]
pub const fn thread_programs(mp: &Multiprocessor, threads: u32, registers: u32) -> u32 {
    if threads == 0 || mp.resident_blocks <= 0 || mp.resident_threads <= 0 {
        return 0;
    }
    let by_threads_u64 = (mp.resident_threads as u64) / (threads as u64);
    let rb_u64 = mp.resident_blocks as u64;
    let cap_u64 = if rb_u64 < by_threads_u64 { rb_u64 } else { by_threads_u64 };
    let cap = if cap_u64 < u32::MAX as u64 {
        cap_u64 as u32
    } else {
        u32::MAX
    };
    if registers == 0 {
        return cap;
    }
    let step = if mp.register_step > 0 { mp.register_step as u64 } else { 1 };
    let aligned = (registers as u64).div_ceil(step).saturating_mul(step);
    let alloc = aligned.saturating_mul(threads as u64);
    let regs_pool = if mp.registers > 0 {
        mp.registers as u64
    } else {
        0
    };
    match regs_pool.checked_div(alloc) {
        None => cap,
        Some(by_regs) => {
            if by_regs < cap as u64 {
                by_regs as u32
            } else {
                cap
            }
        }
    }
}

/// Largest `setmaxnreg` step within `mp.thread_registers` (`resources.raise_ceiling`).
pub fn raise_ceiling(mp: &Multiprocessor) -> Result<u32, &'static str> {
    let raises = mp.raises()?;
    Ok(raises.below(mp.thread_registers).max(0) as u32)
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Exact continued-fraction `Fraction(weight).limit_denominator(max_den)` for finite `weight >= 0`.
/// Avoids floating-point ULP rounding in `role_registers` (e.g. `64.0 / 144.0 == 4 / 9`).
fn f64_limit_denominator(weight: f64, max_den: u128) -> Option<(u128, u128)> {
    if !weight.is_finite() || weight < 0.0 || max_den == 0 {
        return None;
    }
    if weight == 0.0 {
        return Some((0, 1));
    }
    let bits = weight.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mut mant, mut exp) = if raw_exp == 0 {
        (frac, -1074i32)
    } else {
        ((1u64 << 52) | frac, raw_exp - 1075)
    };
    let tz = mant.trailing_zeros();
    mant >>= tz;
    exp += tz as i32;
    if exp >= 0 {
        if exp > 64 {
            return None;
        }
        return (mant as u128).checked_shl(exp as u32).map(|n| (n, 1));
    }
    let shift = (-exp) as u32;
    if shift > 70 {
        return Some((0, 1));
    }
    let mut n = mant as u128;
    let mut d = 1u128 << shift;
    let (mut p0, mut q0, mut p1, mut q1) = (0u128, 1u128, 1u128, 0u128);
    loop {
        let a = n / d;
        let Some(q2) = a.checked_mul(q1).and_then(|v| q0.checked_add(v)) else {
            break;
        };
        if q2 > max_den {
            break;
        }
        let p2 = a.checked_mul(p1).and_then(|v| p0.checked_add(v))?;
        p0 = p1;
        q0 = q1;
        p1 = p2;
        q1 = q2;
        let rem = n - a * d;
        if rem == 0 {
            return Some((p1, q1));
        }
        n = d;
        d = rem;
    }
    let k = (max_den - q0) / q1;
    let bound_p = p0.checked_add(k.checked_mul(p1)?)?;
    let bound_q = q0 + k * q1;
    let lhs = (n - k * d).checked_mul(q1)?;
    let rhs = d.checked_mul(bound_q)?;
    if lhs < rhs {
        Some((bound_p, bound_q))
    } else {
        Some((p1, q1))
    }
}

/// Exact `setmaxnreg` per-warpgroup register budgets across `weights` (`resources._role_split`),
/// using exact rational arithmetic (`limit_denominator(1 << 16)`) with zero float ULP drift.
pub fn role_registers(
    mp: &Multiprocessor,
    weights: &[f64],
    programs: u32,
    floor: Option<u32>,
) -> Result<Vec<u32>, &'static str> {
    if programs == 0 {
        return Err("programs must be >= 1");
    }
    for &w in weights {
        if !w.is_finite() || w < 0.0 {
            return Err("role register weights must be finite and non-negative");
        }
    }
    let raises = mp.raises()?;
    if raises.step <= 0 {
        return Err("multiprocessor register raise step must be positive");
    }
    let step = raises.step as u128;
    let lowest = raises.lowest.max(0) as u128;
    let highest = raises.highest.max(0) as u128;
    let ceiling = raises.below(mp.thread_registers).max(0) as u128;
    let floor_regs = floor.unwrap_or(raises.lowest.max(0) as u32) as u128;
    let n = weights.len();
    let n_u32 = u32::try_from(n).map_err(|_| "role count exceeds u32::MAX")?;
    let zero_count = weights.iter().filter(|&&w| w == 0.0).count() as u128;
    let entry = entry_registers(mp, n_u32, programs) as u128;
    let total_entry_regs = entry
        .checked_mul(n as u128)
        .ok_or("entry register pool overflow")?;
    let floor_total = floor_regs
        .checked_mul(zero_count)
        .ok_or("producer register floor overflow")?;
    if floor_total > total_entry_regs {
        return Err("producer register floor exceeds CTA launch register pool");
    }
    let mut pool = (total_entry_regs - floor_total)
        .checked_mul(WARPGROUP_THREADS as u128)
        .ok_or("register pool overflow")?;

    let mut active: Vec<(usize, u128, u128)> = Vec::with_capacity(n);
    for (idx, &w) in weights.iter().enumerate() {
        if w != 0.0 {
            let (wn, wd) = f64_limit_denominator(w, 1u128 << 16)
                .ok_or("role register weight out of representable rational range")?;
            if wn == 0 {
                return Err("non-zero role register weight rounded below 1/65536");
            }
            active.push((idx, wn, wd));
        }
    }
    let mut held = vec![floor_regs; n];
    while !active.is_empty() {
        let mut sum_n = 0u128;
        let mut sum_d = 1u128;
        for &(_, wn, wd) in &active {
            let g = gcd_u128(sum_d, wd);
            let lcm_left = sum_d / g;
            let lcm_right = wd / g;
            let next_n = sum_n
                .checked_mul(lcm_right)
                .and_then(|a| wn.checked_mul(lcm_left).and_then(|b| a.checked_add(b)))
                .ok_or("role register weight sum overflow")?;
            let next_d = lcm_left
                .checked_mul(wd)
                .ok_or("role register weight denominator overflow")?;
            let g2 = gcd_u128(next_n, next_d);
            sum_n = next_n / g2;
            sum_d = next_d / g2;
        }
        if sum_n == 0 {
            return Err("role register weight sum non-positive");
        }
        let raw_share_num = pool
            .checked_mul(sum_d)
            .ok_or("role register share numerator overflow")?;
        let raw_share_den = sum_n
            .checked_mul(WARPGROUP_THREADS as u128)
            .ok_or("role register share denominator overflow")?;
        let g_share = gcd_u128(raw_share_num, raw_share_den);
        let share_num = raw_share_num / g_share;
        let share_den = raw_share_den / g_share;

        let mut capped_any = false;
        let mut remaining = Vec::with_capacity(active.len());
        for (idx, wn, wd) in active {
            let lhs = share_num
                .checked_mul(wn)
                .ok_or("role register cap numerator overflow")?;
            let rhs = ceiling
                .checked_mul(wd)
                .and_then(|v| v.checked_mul(share_den))
                .ok_or("role register cap denominator overflow")?;
            let is_capped = lhs >= rhs;
            if is_capped {
                held[idx] = ceiling;
                let deduct = ceiling
                    .checked_mul(WARPGROUP_THREADS as u128)
                    .ok_or("ceiling deduction overflow")?;
                let Some(next_pool) = pool.checked_sub(deduct) else {
                    return Err("role register split exceeds CTA launch register pool");
                };
                pool = next_pool;
                capped_any = true;
            } else {
                remaining.push((idx, wn, wd));
            }
        }
        if !capped_any {
            for (idx, wn, wd) in remaining {
                let numer = share_num
                    .checked_mul(wn)
                    .ok_or("role register budget overflow")?;
                let denom = share_den
                    .checked_mul(wd)
                    .and_then(|v| v.checked_mul(step))
                    .ok_or("role register step overflow")?;
                let steps_taken = numer / denom;
                held[idx] = steps_taken
                    .checked_mul(step)
                    .ok_or("role register budget overflow")?
                    .min(ceiling);
            }
            break;
        }
        active = remaining;
    }

    let mut total_held = 0u128;
    let mut out = Vec::with_capacity(n);
    for &b in &held {
        if !b.is_multiple_of(step) || b < lowest || b > highest {
            return Err("role register split outside setmaxnreg step or range");
        }
        total_held = total_held
            .checked_add(b)
            .ok_or("role register total overflow")?;
        let b_u32 = u32::try_from(b).map_err(|_| "role register budget exceeds u32::MAX")?;
        out.push(b_u32);
    }
    if total_held > total_entry_regs {
        return Err("role register split exceeds CTA launch register pool");
    }
    Ok(out)
}

/// Whether a `setmaxnreg` split across `weights` holds at `programs` residency (`resources.role_split_holds`).
pub fn role_split_holds(
    mp: &Multiprocessor,
    weights: &[f64],
    programs: u32,
    floor: Option<u32>,
) -> bool {
    role_registers(mp, weights, programs, floor).is_ok()
}

/// Consumer warpgroup raised registers beside producer + optional joined roles (`resources.raised_registers`).
pub fn raised_registers(
    mp: &Multiprocessor,
    consumers: usize,
    programs: u32,
    producer: Option<u32>,
    joined: &[(f64, usize)],
) -> Result<u32, &'static str> {
    if consumers == 0 {
        return Err("consumers must be >= 1");
    }
    let mut total_wgs = consumers
        .checked_add(1)
        .ok_or("warpgroup count overflow")?;
    for &(w, count) in joined {
        if !w.is_finite() || w < 0.0 {
            return Err("joined role register weights must be finite and non-negative");
        }
        total_wgs = total_wgs
            .checked_add(count)
            .ok_or("warpgroup count overflow")?;
    }
    let max_wgs = (mp.block_threads.max(128) as usize / WARPGROUP_THREADS as usize).max(1);
    if total_wgs > max_wgs.max(64) {
        return Err("warpgroup count exceeds multiprocessor CTA capacity");
    }
    let mut weights = Vec::with_capacity(total_wgs);
    weights.resize(consumers, 1.0);
    for &(w, count) in joined {
        for _ in 0..count {
            weights.push(w);
        }
    }
    weights.push(0.0);
    let regs = role_registers(mp, &weights, programs, producer)?;
    Ok(regs[0])
}

/// Highest producer `setmaxnreg` step leaving consumers at least `registers` (`resources.stated_producer`).
pub fn stated_producer(
    mp: &Multiprocessor,
    registers: Option<u32>,
    warpgroups: u32,
    consumers: usize,
    programs: u32,
) -> Result<Option<u32>, &'static str> {
    let Some(need) = registers else {
        return Ok(None);
    };
    if warpgroups == 0 || consumers == 0 || programs == 0 {
        return Err("warpgroups, consumers, and programs must be >= 1");
    }
    let raises = mp.raises()?;
    if raises.step <= 0 {
        return Err("multiprocessor register raise step must be positive");
    }
    let step = raises.step;
    let lowest = raises.lowest.max(0);
    let mut prod = raises.below(entry_registers(mp, warpgroups, programs) as i64);
    while prod > lowest {
        if let Ok(r) = raised_registers(mp, consumers, programs, Some(prod as u32), &[])
            && r >= need
        {
            return Ok(Some(prod as u32));
        }
        prod = match prod.checked_sub(step) {
            Some(v) => v,
            None => break,
        };
    }
    Ok(None)
}

/// Whether a warp-specialized CTA should issue `setmaxnreg` moves (`resources.moves_registers`).
#[inline]
pub fn moves_registers(
    mp: &Multiprocessor,
    registers: Option<u32>,
    warpgroups: u32,
    consumers: u32,
    programs: u32,
    needs: &[u32],
) -> bool {
    if warpgroups <= consumers {
        return false;
    }
    let entry = entry_registers(mp, warpgroups, programs);
    match registers {
        None => true,
        Some(need) => need > entry || needs.iter().any(|&n| n > entry),
    }
}

/// Halved column block sizes divisible by `unit` (`resources.halved_blocks`).
pub fn halved_blocks(width: u32, unit: u32) -> Vec<u32> {
    if width <= 1 || unit == 0 {
        return Vec::new();
    }
    let bits = 32 - width.leading_zeros();
    let mut out = Vec::new();
    for halved in 1..bits {
        let div = 1u32 << halved;
        let block = width >> halved;
        if width.is_multiple_of(div) && block.is_multiple_of(unit) {
            out.push(block);
        }
    }
    out
}

/// Shared memory bytes taken by allocations of `sizes` bytes, each aligned up to `SMEM_ALIGNMENT`.
#[inline]
pub fn allocated_smem(sizes: &[u64]) -> u64 {
    let mut total = 0u64;
    for &size in sizes {
        total = total.saturating_add(size.div_ceil(SMEM_ALIGNMENT).saturating_mul(SMEM_ALIGNMENT));
    }
    total
}

/// Total exact bits across `(rows, cols, elem_bits)` tiles (pure integer, zero floats).
#[inline]
pub fn register_bits(tiles: &[(u32, u32, u32)]) -> u128 {
    let mut sum = 0u128;
    let mut i = 0usize;
    while i < tiles.len() {
        let (rows, cols, elem_bits) = tiles[i];
        let tile_bits = (rows as u128)
            .saturating_mul(cols as u128)
            .saturating_mul(elem_bits as u128);
        sum = sum.saturating_add(tile_bits);
        i += 1;
    }
    sum
}

/// Total 32-bit register words across `(rows, cols, elem_bits)` tiles (`resources._register_words`).
#[inline]
pub fn register_words(tiles: &[(u32, u32, u32)]) -> f64 {
    (register_bits(tiles) as f64) / 32.0
}

/// Peak registers per thread across `carried_words` and the largest disjoint phase (`resources.peak_registers`).
#[inline]
pub fn peak_registers(carried_words: f64, phase_words: &[f64], overhead: u32) -> u32 {
    if !carried_words.is_finite() {
        return u32::MAX;
    }
    let mut max_phase = 0.0f64;
    for &w in phase_words {
        if !w.is_finite() {
            return u32::MAX;
        }
        if w > max_phase {
            max_phase = w;
        }
    }
    let live = ((carried_words + max_phase) / (WARPGROUP_THREADS as f64)).ceil();
    if !live.is_finite() {
        return u32::MAX;
    }
    overhead.saturating_add(live.max(0.0) as u32)
}

/// Peak registers per thread directly from `(rows, cols, elem_bits)` carried & phase tile lists
/// (`resources.live_registers`). Pure exact integer `u128` arithmetic (zero floats, Aeneas-clean).
#[inline]
pub fn live_registers_tiles(
    carried: &[(u32, u32, u32)],
    phases: &[Vec<(u32, u32, u32)>],
    overhead: u32,
) -> u32 {
    let carried_bits = register_bits(carried);
    let mut max_phase_bits = 0u128;
    let mut i = 0usize;
    while i < phases.len() {
        let bits = register_bits(&phases[i]);
        if bits > max_phase_bits {
            max_phase_bits = bits;
        }
        i += 1;
    }
    let total_bits = carried_bits.saturating_add(max_phase_bits);
    let bits_per_reg = 32u128 * (WARPGROUP_THREADS as u128);
    let live = total_bits.div_ceil(bits_per_reg).min(u32::MAX as u128) as u32;
    overhead.saturating_add(live)
}

/// Column strip width for dQ on element-wise register families (`attention_mosaic_registers.dq_strip_width`).
#[inline]
pub const fn dq_strip_width(
    adds_through_shared: bool,
    operands_in_registers: bool,
    width: u32,
    elem_bits: u32,
) -> u32 {
    if adds_through_shared || !operands_in_registers || elem_bits == 0 {
        return width;
    }
    let swizzle_bytes = widest_swizzle_bytes(width, elem_bits);
    let tile = (swizzle_bytes * 8) / elem_bits;
    if tile > 0 && tile < width && width.is_multiple_of(tile) {
        tile
    } else {
        width
    }
}

/// Max resident programs bounded by warpgroup slots, rounded register allocation, unmoved/split
/// validity, and per-residency hardware register caps (`resources.register_programs`).
#[allow(clippy::too_many_arguments)]
pub fn register_programs(
    mp: &Multiprocessor,
    budgets_registers: bool,
    groups: u32,
    consumers: u32,
    register_step: u32,
    need: u32,
    producer_regs: u32,
    producer_arg: Option<u32>,
    joined: &[(f64, u32)],
    joined_needs: &[u32],
    moves: Option<bool>,
    caps_by_residency: &[u32],
) -> u32 {
    if !budgets_registers {
        return 1;
    }
    if groups == 0 {
        return 0;
    }
    let held = register_allocation(need, consumers, producer_regs, register_step, joined);
    let resident_wgs = thread_programs(mp, WARPGROUP_THREADS, 0);
    let mut most = resident_wgs / groups;
    if held > 0 && mp.registers > 0 {
        let by_rf = ((mp.registers as u64) / held).min(u32::MAX as u64) as u32;
        if by_rf < most {
            most = by_rf;
        }
    }
    let mut raised_weights: Option<Vec<f64>> = None;
    if producer_regs > 0 {
        let mut total_wgs = (consumers as usize).saturating_add(1);
        for &(_, count) in joined {
            total_wgs = total_wgs.saturating_add(count as usize);
        }
        if total_wgs <= 64 {
            let mut ws = Vec::with_capacity(total_wgs);
            ws.resize(consumers as usize, 1.0);
            for &(w, count) in joined {
                for _ in 0..count {
                    ws.push(w);
                }
            }
            ws.push(0.0);
            raised_weights = Some(ws);
        }
    }
    let max_idx = (most as usize).min(caps_by_residency.len());
    for n in (1..=max_idx).rev() {
        let n_u32 = n as u32;
        let entry = entry_registers(mp, groups, n_u32);
        let unmoved = need <= entry
            && producer_regs <= entry
            && joined_needs.iter().all(|&j| j <= entry);
        let fits = if moves == Some(false) || (moves.is_none() && producer_regs > 0 && unmoved) {
            unmoved
        } else {
            let split_ok = producer_regs == 0
                || raised_weights
                    .as_deref()
                    .is_some_and(|ws| role_split_holds(mp, ws, n_u32, producer_arg));
            split_ok && need <= caps_by_residency[n - 1]
        };
        if fits {
            return n_u32;
        }
    }
    0
}

/// Total multiprocessor register allocation for consumers + joined roles + producer (`resources._register_allocation`).
#[inline]
pub fn register_allocation(
    registers: u32,
    consumers: u32,
    producer: u32,
    step: u32,
    joined: &[(f64, u32)],
) -> u64 {
    let step_f = step.max(1) as f64;
    let stepped = |held: f64| -> u64 {
        if held.is_nan() || held == f64::INFINITY {
            u64::MAX
        } else if held <= 0.0 {
            0
        } else {
            ((held / step_f).ceil() * step_f).min(u64::MAX as f64) as u64
        }
    };
    let mut held = (consumers as u64)
        .saturating_mul(stepped(registers as f64))
        .saturating_add(stepped(producer as f64));
    for &(weight, count) in joined {
        held = held.saturating_add((count as u64).saturating_mul(stepped(weight * (registers as f64))));
    }
    held.saturating_mul(WARPGROUP_THREADS as u64)
}

/// Address registers per thread for swizzled SMEM tiles (`resources.addresses`).
/// Each tile entry is `(rank, last_dim_elems, elem_bits)`.
#[inline]
pub fn address_registers(tiles: &[(usize, u32, u32)]) -> u32 {
    let mut total = 0u32;
    for &(rank, last_dim, elem_bits) in tiles {
        let row_bits = (last_dim as u64).saturating_mul(elem_bits as u64);
        if rank < 2 || row_bits == 0 || !row_bits.is_multiple_of(128) {
            total = total.saturating_add(1);
        } else {
            let swizzle = widest_swizzle_bytes(last_dim, elem_bits);
            let pattern_bytes = if elem_bits == 16 { 64 } else { 32 };
            total = total.saturating_add((swizzle / pattern_bytes).max(1));
        }
    }
    total
}

/// Estimated per-thread register pressure and occupancy for one schedule on a target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceBudget {
    pub estimated_regs_per_thread: u32,
    pub smem_bytes: u64,
    pub peak_tmem_columns: u32,
    pub threads_per_block: u32,
    pub resident_blocks_per_sm: u32,
    pub wave_size: u32,
}

/// Estimates peak live register pressure across `schedule` from live `Reg`-space `TensorView`s.
///
/// Uses a simple reverse liveness interval scan over `schedule.ops` (explicit, deterministic,
/// zero MLIR scraping). Compiled CUBIN `.nv.info` remains final authority.
pub fn estimate_register_pressure(schedule: &KernelSchedule) -> u32 {
    let threads = schedule.block[0]
        .saturating_mul(schedule.block[1])
        .saturating_mul(schedule.block[2])
        .max(1);

    let mut reg_buf_words: Vec<(u32, u32)> = Vec::new();
    for view in &schedule.views {
        if view.space == MemorySpace::Reg {
            let total_words = view.bytes().div_ceil(4);
            let per_thread = total_words.div_ceil(threads as u64).min(u32::MAX as u64) as u32;
            reg_buf_words.push((view.id, per_thread));
        }
    }

    if reg_buf_words.is_empty() {
        // Baseline address/predicate/loop-counter register floor when only SMEM/TMEM views are listed.
        return 32;
    }

    let mut id_to_slot: BTreeMap<u32, usize> = BTreeMap::new();
    for (bi, &(id, _)) in reg_buf_words.iter().enumerate() {
        id_to_slot.insert(id, bi);
    }

    let n_ops = schedule.ops.len();
    let mut first_use = vec![usize::MAX; reg_buf_words.len()];
    let mut last_use = vec![0usize; reg_buf_words.len()];
    for (op_idx, op) in schedule.ops.iter().enumerate() {
        let mut touch = |buf_id: u32| {
            if let Some(&bi) = id_to_slot.get(&buf_id) {
                if op_idx < first_use[bi] {
                    first_use[bi] = op_idx;
                }
                if op_idx > last_use[bi] {
                    last_use[bi] = op_idx;
                }
            }
        };
        match op {
            ScheduleOp::Product { lhs, rhs, acc, .. } => {
                touch(*lhs);
                touch(*rhs);
                touch(*acc);
            }
            ScheduleOp::Reduce { src, dst, .. } => {
                touch(*src);
                touch(*dst);
            }
            ScheduleOp::ScanStep {
                state,
                input,
                output,
                ..
            } => {
                touch(*state);
                touch(*input);
                touch(*output);
            }
            ScheduleOp::Elementwise { inputs, output, .. } => {
                for &inp in inputs {
                    touch(inp);
                }
                touch(*output);
            }
            ScheduleOp::AsyncCopy { src, dst, .. } => {
                touch(*src);
                touch(*dst);
            }
            ScheduleOp::GenericStore { dst, .. } => touch(*dst),
            ScheduleOp::RematBarrier { buffer, .. } => touch(*buffer),
            _ => {}
        }
    }

    // O(n_ops + n_bufs) sweep-line peak live register scan (pure Aeneas-extractable core).
    let words: Vec<u32> = reg_buf_words.iter().map(|&(_, w)| w).collect();
    peak_live_register_words(n_ops, &first_use, &last_use, &words, 16)
}

/// Pure Aeneas-extractable `O(n_ops + n_bufs)` sweep-line peak live register estimator.
///
/// Computes `baseline + max_{0 <= t <= n_ops} sum_{b : first_use[b] <= t <= last_use[b]} words[b]`
/// (saturating at `u32::MAX`) using flat difference-array updates with zero `BTreeMap` or closures.
pub fn peak_live_register_words(
    n_ops: usize,
    first_use: &[usize],
    last_use: &[usize],
    words: &[u32],
    baseline: u32,
) -> u32 {
    let n_bufs = first_use.len().min(last_use.len()).min(words.len());
    let Some(delta_len) = n_ops.checked_add(2) else {
        return u32::MAX;
    };
    let mut delta_add = vec![0u64; delta_len];
    let mut delta_sub = vec![0u64; delta_len];
    let mut bi = 0usize;
    while bi < n_bufs {
        let f = first_use[bi];
        let l = last_use[bi];
        if f <= l && l <= n_ops {
            let w = words[bi] as u64;
            delta_add[f] = delta_add[f].saturating_add(w);
            delta_sub[l + 1] = delta_sub[l + 1].saturating_add(w);
        }
        bi += 1;
    }
    let mut cur = baseline as u64;
    let mut peak = cur;
    let mut t = 0usize;
    while t <= n_ops {
        cur = cur.saturating_add(delta_add[t]).saturating_sub(delta_sub[t]);
        if cur > peak {
            peak = cur;
        }
        t += 1;
    }
    if peak > u32::MAX as u64 {
        u32::MAX
    } else {
        peak as u32
    }
}

/// Computes achievable occupancy and resource budget for `schedule` on `target`.
pub fn plan_resources(
    schedule: &KernelSchedule,
    target: &TargetSpec,
    peak_tmem_columns: u32,
) -> ResourceBudget {
    let threads = schedule.block[0]
        .saturating_mul(schedule.block[1])
        .saturating_mul(schedule.block[2])
        .max(1);
    let est_regs = estimate_register_pressure(schedule);
    let smem_bytes = schedule.total_smem_bytes();

    let arch = target.architecture();
    let resident_blocks = if let Some(mp) = arch.multiprocessor {
        let max_res_blocks = mp.resident_blocks.clamp(0, u32::MAX as i64) as u32;
        let by_threads = (mp.resident_threads.clamp(0, u32::MAX as i64) as u32) / threads;
        let budget_smem = target.shared_budget();
        let smem_cap = if budget_smem > 0 {
            budget_smem as u64
        } else {
            mp.block_shared.max(0) as u64
        };
        let by_smem = shared_programs(
            max_res_blocks,
            smem_bytes,
            smem_cap,
            mp.reserved_shared.max(0) as u64,
        );
        let by_regs = if est_regs == 0 {
            max_res_blocks
        } else {
            let step = mp.register_step.max(1) as u64;
            let aligned_regs = (est_regs as u64).div_ceil(step).saturating_mul(step);
            let regs_per_block = aligned_regs.saturating_mul(threads as u64);
            (mp.registers.max(0) as u64)
                .checked_div(regs_per_block)
                .map_or(max_res_blocks, |v| v.min(max_res_blocks as u64) as u32)
        };
        let alloc_tmem = tmem_alloc_ncols(peak_tmem_columns);
        let by_tmem = if alloc_tmem == 0 {
            max_res_blocks
        } else if let Some(tmem_max) = arch.legality.tmem_columns {
            (tmem_max.clamp(0, u32::MAX as i64) as u32) / alloc_tmem
        } else {
            0
        };
        max_res_blocks
            .min(by_threads)
            .min(by_smem)
            .min(by_regs)
            .min(by_tmem)
    } else {
        1
    };

    let wave_size = wave(target.multiprocessors, resident_blocks.max(1) as i64)
        .get()
        .min(u32::MAX as u64) as u32;
    ResourceBudget {
        estimated_regs_per_thread: est_regs,
        smem_bytes,
        peak_tmem_columns,
        threads_per_block: threads,
        resident_blocks_per_sm: resident_blocks,
        wave_size,
    }
}

/// Derived-limit tile splitting: splits `(tile_m, tile_n, tile_k, stages)` from `TargetCapabilities`
/// and element byte sizes until SMEM & TMEM fit cleanly — owned once by `rime-cute`.
pub use rime_cute::DerivedTile;

#[inline]
const fn tile_stage_bytes(tm: u32, tn: u32, tk: u32, elem_bytes: u64) -> Option<u64> {
    let Some(a) = (tm as u64).checked_mul(tk as u64) else {
        return None;
    };
    let Some(b) = (tk as u64).checked_mul(tn as u64) else {
        return None;
    };
    let Some(ab) = a.checked_add(b) else {
        return None;
    };
    ab.checked_mul(elem_bytes)
}

pub fn derive_fitting_tile(
    mut tile_m: u32,
    mut tile_n: u32,
    mut tile_k: u32,
    mut stages: u32,
    elem_bytes: u64,
    min_tile: u32,
    caps: TargetCapabilities,
) -> Option<DerivedTile> {
    if tile_m == 0 || tile_n == 0 || tile_k == 0 || stages == 0 || elem_bytes == 0 || min_tile == 0
    {
        return None;
    }
    let mut done = false;
    let mut found: Option<DerivedTile> = None;
    while !done && stages >= 1 {
        let sb_opt = tile_stage_bytes(tile_m, tile_n, tile_k, elem_bytes);
        if let Some(sb) = sb_opt
            && let Some(need) = sb.checked_mul(stages as u64)
            && need <= caps.max_smem_bytes
        {
            found = Some(DerivedTile {
                tile_m,
                tile_n,
                tile_k,
                stages,
                smem_bytes: need,
            });
            done = true;
        } else if stages > 2 {
            // First jump pipeline stages directly to the highest fitting depth >= 2 (O(1), never O(stages)),
            // then halve the largest tile dimension, then fall back to stage 1.
            let max_fit = match sb_opt {
                Some(sb) if sb > 0 => {
                    let q = caps.max_smem_bytes / sb;
                    if q > u32::MAX as u64 {
                        u32::MAX
                    } else {
                        q as u32
                    }
                }
                _ => 2,
            };
            let hi = stages - 1;
            stages = if max_fit < 2 {
                2
            } else if max_fit > hi {
                hi
            } else {
                max_fit
            };
        } else if tile_k > min_tile && tile_k >= tile_m && tile_k >= tile_n {
            let half = tile_k / 2;
            tile_k = if half > min_tile { half } else { min_tile };
        } else if tile_m > min_tile && tile_m >= tile_n {
            let half = tile_m / 2;
            tile_m = if half > min_tile { half } else { min_tile };
        } else if tile_n > min_tile {
            let half = tile_n / 2;
            tile_n = if half > min_tile { half } else { min_tile };
        } else if stages > 1 {
            stages -= 1;
        } else {
            done = true;
        }
    }
    found
}

/// Next rung of the producer register ladder (`resources.Producers.stepped`):
/// moves from least -> `stated` -> `top` -> down by `raises.step` skipping `stated`,
/// returning `None` once at or below `raises.lowest`.
pub fn producers_stepped(
    mp: &Multiprocessor,
    current_cap: Option<u32>,
    top: u32,
    stated_cap: Option<u32>,
) -> Result<Option<u32>, &'static str> {
    let raises = mp.raises()?;
    if raises.step <= 0 {
        return Err("multiprocessor register raise step must be positive");
    }
    let start = raises.below(top as i64);
    let first = stated_cap.map(|v| v as i64);
    let lower = match current_cap {
        None => first.unwrap_or(start),
        Some(cap) => {
            let cap_i = cap as i64;
            let mut next = if first == Some(cap_i) && cap_i != start {
                start
            } else {
                cap_i - raises.step
            };
            if first == Some(next) && next != start {
                next -= raises.step;
            }
            next
        }
    };
    if lower <= raises.lowest || lower < 0 {
        Ok(None)
    } else {
        Ok(Some(
            u32::try_from(lower).map_err(|_| "producer register rung exceeds u32::MAX")?,
        ))
    }
}

/// Optimal `(stages, resident_programs, shared_bytes)` selection (`resources._plan`) given
/// monotonic stage sizes `stage_shared_bytes[i]` for `stages = floor + i`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectedLaunchPlan {
    pub stages: u32,
    pub programs: u32,
    pub shared_bytes: u64,
}

#[allow(clippy::too_many_arguments)]
pub fn select_launch_plan(
    mp: &Multiprocessor,
    block_shared: u64,
    reserved_shared: u64,
    warpgroups: u32,
    has_separate_producer: bool,
    budgets_registers: bool,
    entry_floor: u32,
    most_programs: u32,
    fixed_programs: Option<u32>,
    floor_stages: u32,
    stage_shared_bytes: &[u64],
) -> Option<SelectedLaunchPlan> {
    if most_programs == 0 || stage_shared_bytes.is_empty() {
        return None;
    }
    if let Some(p) = fixed_programs
        && (p == 0 || p > most_programs)
    {
        return None;
    }
    let len_u32 = u32::try_from(stage_shared_bytes.len()).ok()?;
    let max_stages = floor_stages.checked_add(len_u32 - 1)?;
    let rank = |progs: u32, stg: u32| -> (u32, u32) {
        if has_separate_producer {
            (progs.saturating_mul(stg), progs)
        } else {
            (progs, stg)
        }
    };
    let mut best: Option<SelectedLaunchPlan> = None;
    let mut stages = floor_stages;
    let mut size = 0u64;
    let mut next_idx = 0usize;

    let mut resident = fixed_programs.unwrap_or(most_programs);
    let min_resident = fixed_programs.unwrap_or(1);
    loop {
        if entry_floor > 0
            && budgets_registers
            && entry_registers(mp, warpgroups, resident) < entry_floor
        {
            if resident <= min_resident {
                break;
            }
            resident -= 1;
            continue;
        }
        let share = program_shared(block_shared, resident, reserved_shared);
        while next_idx < stage_shared_bytes.len() {
            let need = stage_shared_bytes[next_idx];
            if need > share {
                break;
            }
            stages = floor_stages + (next_idx as u32);
            size = need;
            next_idx += 1;
        }
        if next_idx > 0 {
            let take = match best {
                None => true,
                Some(prev) => rank(resident, stages) > rank(prev.programs, prev.stages),
            };
            if take {
                best = Some(SelectedLaunchPlan {
                    stages,
                    programs: resident,
                    shared_bytes: size,
                });
            }
            if stages == max_stages {
                break;
            }
        }
        if resident <= min_resident {
            break;
        }
        resident -= 1;
    }
    best
}

/// Rime's analytic price of a verified schedule's launch (`rime_facts::work::launch_seconds`).
pub fn price_schedule_launch(
    per_program_work: &Work,
    schedule: &KernelSchedule,
    budget: &ResourceBudget,
    priced: &PricedTarget,
    serial: Option<Serial>,
) -> f64 {
    let (programs, resident, warps) = schedule_launch_geometry(schedule, budget);
    PerProgramWork(per_program_work).across(programs).seconds(priced, resident, warps, serial)
}

/// What a verified schedule's launch of a kernel `family` reads at by `reading`: `rime_facts::quote::quote` for its
/// seconds, `rime_facts::quote::rank_key` to rank it among the candidates of one choice, each of its analytic price
/// ([`price_schedule_launch`]) and its launch as the calibration reads one (its work, grid, residency, warps and
/// shared memory a block). `None` where the target is no SKU the catalog names.
pub fn read_schedule_launch(
    per_program_work: &Work,
    schedule: &KernelSchedule,
    budget: &ResourceBudget,
    priced: &PricedTarget,
    serial: Option<Serial>,
    family: &str,
    reading: fn(&str, &str, &[LaunchFeatureInput], f64) -> Result<f64, BoundsError>,
) -> Option<Result<f64, BoundsError>> {
    let sku = sku_of_spec(priced.spec())?;
    let (programs, resident, warps) = schedule_launch_geometry(schedule, budget);
    let launch_work = PerProgramWork(per_program_work).across(programs);
    let analytic = launch_work.seconds(priced, resident, warps, serial);
    let launch = LaunchFeatureInput {
        work: launch_work.total,
        programs: programs.unsigned_abs(),
        resident: resident.unsigned_abs(),
        warps,
        live_regs: 0.0,
        shared_bytes_cta: budget.smem_bytes,
        wave_slots: None,
    };
    Some(reading(&sku, family, &[launch], analytic))
}

/// A schedule's launch as Rime prices one: its grid's programs, the blocks resident to a multiprocessor, its warps.
fn schedule_launch_geometry(schedule: &KernelSchedule, budget: &ResourceBudget) -> (i64, i64, f64) {
    let programs = (schedule.grid[0] as i64)
        .saturating_mul(schedule.grid[1] as i64)
        .saturating_mul(schedule.grid[2] as i64);
    (programs, budget.resident_blocks_per_sm.max(1) as i64, f64::from(budget.threads_per_block) / 32.0)
}

/// Node feature width produced by [`schedule_to_ranker_graph`] (20 one-hot `ScheduleOp` kinds
/// + 7 dimensionless structural/concurrency/size features).
pub const SCHEDULE_IR_NODE_DIM: usize = 27;

/// Global feature width produced by [`schedule_to_ranker_graph`] (4 one-hot `KernelFamily` +
/// precision flag + 7 hardware-normalized schedule resource ratios).
pub const SCHEDULE_IR_GLOBAL_DIM: usize = 12;

/// Encodes a typed [`KernelSchedule`] into a dependency-attributed [`ScheduleGraph`] ready for
/// [`rime_facts::neural_ranker::GraphScheduleRanker`].
///
/// Nodes correspond 1:1 to `schedule.ops` with dimensionless hardware-normalized features; edges
/// capture same-role program order, buffer def-use flow, barrier/ring/TMEM synchronization, and
/// proxy-fence ordering.
pub fn schedule_to_ranker_graph(
    schedule: &KernelSchedule,
    caps: TargetCapabilities,
) -> Result<ScheduleGraph, &'static str> {
    if schedule.ops.is_empty() {
        return Err("schedule has no operations to encode");
    }
    let max_threads = caps.max_threads_per_block.max(1) as f64;
    let max_regs = caps.max_regs_per_thread.max(1) as f64;
    let block_threads = (schedule.block[0] as u64)
        .saturating_mul(schedule.block[1] as u64)
        .saturating_mul(schedule.block[2] as u64)
        .max(1);

    let mut role_map: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    for r in &schedule.roles {
        let tf = (r.threads as f64) / max_threads;
        let rf = (r.reg_target.unwrap_or(0) as f64) / max_regs;
        role_map.insert(r.id, (tf, rf));
    }
    let ring_full_barrier: BTreeMap<u32, u32> = schedule
        .rings
        .iter()
        .map(|ring| (ring.id, ring.full_barrier))
        .collect();
    let default_role = ((block_threads as f64) / max_threads, 0.0);

    let mut node_features = Vec::with_capacity(schedule.ops.len());
    let mut edge_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut last_role_op: BTreeMap<u32, usize> = BTreeMap::new();
    let mut last_writer: BTreeMap<u32, usize> = BTreeMap::new();
    let mut barrier_init: BTreeMap<u32, usize> = BTreeMap::new();
    let mut barrier_arrivals: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    let mut last_ring_rel: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut last_tmem_alloc: BTreeMap<u32, usize> = BTreeMap::new();
    let mut last_tmem_peer_release: BTreeMap<u32, usize> = BTreeMap::new();
    let mut last_proxy_fence: BTreeMap<u32, usize> = BTreeMap::new();

    let mut loop_depth = 0u32;
    let mut masked_depth = 0u32;
    let mut live_tmem = 0u32;
    let mut peak_tmem = 0u32;

    for (idx, op) in schedule.ops.iter().enumerate() {
        if matches!(op, ScheduleOp::LoopEnd { .. }) {
            loop_depth = loop_depth.saturating_sub(1);
        }
        if matches!(op, ScheduleOp::MaskedEnd { .. }) {
            masked_depth = masked_depth.saturating_sub(1);
        }

        let role = op.role();
        if let Some(prev) = last_role_op.insert(role, idx) {
            edge_set.insert((prev, idx));
        }

        let (kind_idx, log_bytes, log_flops, cta_norm) = match op {
            ScheduleOp::BarrierInit { barrier, .. } => {
                barrier_init.insert(*barrier, idx);
                (0usize, 0.0, 0.0, 0.0)
            }
            ScheduleOp::BarrierArrive {
                barrier,
                slot,
                tx_bytes,
                ..
            } => {
                if let Some(&init_op) = barrier_init.get(barrier) {
                    edge_set.insert((init_op, idx));
                }
                barrier_arrivals
                    .entry((*barrier, *slot))
                    .or_default()
                    .push(idx);
                (1, ((*tx_bytes as f64) + 1.0).ln(), 0.0, 0.0)
            }
            ScheduleOp::BarrierWait { barrier, slot, .. } => {
                if let Some(arrs) = barrier_arrivals.remove(&(*barrier, *slot)) {
                    for prev in arrs {
                        edge_set.insert((prev, idx));
                    }
                } else if let Some(&init_op) = barrier_init.get(barrier) {
                    edge_set.insert((init_op, idx));
                }
                (2, 0.0, 0.0, 0.0)
            }
            ScheduleOp::AsyncCopy {
                src,
                dst,
                ring,
                slot,
                bytes,
                ..
            } => {
                if let Some(&prev) = last_writer.get(src) {
                    edge_set.insert((prev, idx));
                }
                if let Some(&prev) = last_proxy_fence.get(&role) {
                    edge_set.insert((prev, idx));
                }
                if let Some(ring_id) = ring
                    && let Some(&fb) = ring_full_barrier.get(ring_id)
                {
                    barrier_arrivals
                        .entry((fb, *slot))
                        .or_default()
                        .push(idx);
                }
                last_writer.insert(*dst, idx);
                (3, ((*bytes as f64) + 1.0).ln(), 0.0, 0.0)
            }
            ScheduleOp::GenericStore { dst, .. } => {
                last_writer.insert(*dst, idx);
                (4, 0.0, 0.0, 0.0)
            }
            ScheduleOp::ProxyFence { .. } => {
                last_proxy_fence.insert(role, idx);
                (5, 0.0, 0.0, 0.0)
            }
            ScheduleOp::RingAcquire { ring, slot, .. } => {
                if let Some(&prev) = last_ring_rel.get(&(*ring, *slot)) {
                    edge_set.insert((prev, idx));
                }
                (6, 0.0, 0.0, 0.0)
            }
            ScheduleOp::RingRelease { ring, slot, .. } => {
                last_ring_rel.insert((*ring, *slot), idx);
                (7, 0.0, 0.0, 0.0)
            }
            ScheduleOp::TmemAlloc {
                alloc_id,
                columns,
                cta_group,
                ..
            } => {
                last_tmem_alloc.insert(*alloc_id, idx);
                live_tmem = live_tmem.saturating_add(tmem_alloc_ncols(*columns));
                peak_tmem = peak_tmem.max(live_tmem);
                (8, 0.0, 0.0, (*cta_group as f64) * 0.5)
            }
            ScheduleOp::ClusterPeerRelease { alloc_id, .. } => {
                if let Some(&prev) = last_tmem_alloc.get(alloc_id) {
                    edge_set.insert((prev, idx));
                }
                last_tmem_peer_release.insert(*alloc_id, idx);
                (9, 0.0, 0.0, 0.0)
            }
            ScheduleOp::TmemDealloc {
                alloc_id,
                columns,
                cta_group,
                ..
            } => {
                if let Some(&prev) = last_tmem_alloc.get(alloc_id) {
                    edge_set.insert((prev, idx));
                }
                if let Some(prev) = last_tmem_peer_release.remove(alloc_id) {
                    edge_set.insert((prev, idx));
                }
                live_tmem = live_tmem.saturating_sub(tmem_alloc_ncols(*columns));
                (10, 0.0, 0.0, (*cta_group as f64) * 0.5)
            }
            ScheduleOp::Product { lhs, rhs, acc, m, n, k, cta_group, .. } => {
                for buf in [lhs, rhs] {
                    if let Some(&prev) = last_writer.get(buf) {
                        edge_set.insert((prev, idx));
                    }
                }
                if let Some(&prev) = last_proxy_fence.get(&role) {
                    edge_set.insert((prev, idx));
                }
                last_writer.insert(*acc, idx);
                let flops = 2.0 * (*m as f64) * (*n as f64) * (*k as f64);
                (11, 0.0, (flops + 1.0).ln(), (*cta_group as f64) * 0.5)
            }
            ScheduleOp::Reduce { src, dst, .. } => {
                if let Some(&prev) = last_writer.get(src) {
                    edge_set.insert((prev, idx));
                }
                last_writer.insert(*dst, idx);
                (12, 0.0, 0.0, 0.0)
            }
            ScheduleOp::ScanStep {
                state,
                input,
                output,
                ..
            } => {
                for buf in [state, input] {
                    if let Some(&prev) = last_writer.get(buf) {
                        edge_set.insert((prev, idx));
                    }
                }
                last_writer.insert(*state, idx);
                last_writer.insert(*output, idx);
                (13, 0.0, 0.0, 0.0)
            }
            ScheduleOp::Elementwise { inputs, output, .. } => {
                for buf in inputs {
                    if let Some(&prev) = last_writer.get(buf) {
                        edge_set.insert((prev, idx));
                    }
                }
                last_writer.insert(*output, idx);
                (14, 0.0, 0.0, 0.0)
            }
            ScheduleOp::RematBarrier { buffer, .. } => {
                if let Some(&prev) = last_writer.get(buffer) {
                    edge_set.insert((prev, idx));
                }
                (15, 0.0, 0.0, 0.0)
            }
            ScheduleOp::MaskedStart { .. } => (16, 0.0, 0.0, 0.0),
            ScheduleOp::MaskedEnd { .. } => (17, 0.0, 0.0, 0.0),
            ScheduleOp::LoopStart { .. } => (18, 0.0, 0.0, 0.0),
            ScheduleOp::LoopEnd { .. } => (19, 0.0, 0.0, 0.0),
        };

        let (role_threads_frac, role_reg_frac) = role_map.get(&role).copied().unwrap_or(default_role);
        let mut feat = vec![0.0f64; SCHEDULE_IR_NODE_DIM];
        feat[kind_idx] = 1.0;
        feat[20] = role_threads_frac;
        feat[21] = role_reg_frac;
        feat[22] = log_bytes;
        feat[23] = log_flops;
        feat[24] = cta_norm;
        feat[25] = ((loop_depth as f64) + 1.0).ln();
        feat[26] = if masked_depth > 0 { 1.0 } else { 0.0 };
        node_features.push(feat);

        if matches!(op, ScheduleOp::LoopStart { .. }) {
            loop_depth = loop_depth.saturating_add(1);
        }
        if matches!(op, ScheduleOp::MaskedStart { .. }) {
            masked_depth = masked_depth.saturating_add(1);
        }
    }

    let grid_ctas = (schedule.grid[0] as u128)
        * (schedule.grid[1] as u128)
        * (schedule.grid[2] as u128);
    let cluster_ctas = (schedule.cluster[0] as u64)
        .saturating_mul(schedule.cluster[1] as u64)
        .saturating_mul(schedule.cluster[2] as u64)
        .max(1);
    let smem_frac = (schedule.total_smem_bytes() as f64) / (caps.max_smem_bytes.max(1) as f64);
    let tmem_frac = if caps.max_tmem_columns > 0 {
        (peak_tmem as f64) / (caps.max_tmem_columns as f64)
    } else {
        0.0
    };
    let reg_frac = (estimate_register_pressure(schedule) as f64) / max_regs;
    let fam_idx = match schedule.family {
        KernelFamily::Gemm => 0,
        KernelFamily::Attention => 1,
        KernelFamily::Recurrence => 2,
        KernelFamily::Reduction => 3,
    };
    let mut global_features = vec![0.0f64; SCHEDULE_IR_GLOBAL_DIM];
    global_features[fam_idx] = 1.0;
    global_features[4] = if matches!(schedule.precision, PrecisionMode::Accurate) {
        1.0
    } else {
        0.0
    };
    global_features[5] = ((grid_ctas as f64) + 1.0).ln();
    global_features[6] = (block_threads as f64) / max_threads;
    global_features[7] = (cluster_ctas as f64) / (caps.max_cluster_ctas.max(1) as f64);
    global_features[8] = (schedule.cta_group as f64) * 0.5;
    global_features[9] = smem_frac;
    global_features[10] = tmem_frac;
    global_features[11] = reg_frac;

    Ok(ScheduleGraph {
        node_features,
        edges: edge_set.into_iter().collect(),
        global_features,
    })
}

/// Elements of an `elem_bits`-wide dtype spanned by one row of a `swizzle`-byte swizzle
/// (`swizzling.swizzle_columns`).
#[inline]
pub const fn swizzle_columns(elem_bits: u32, swizzle: u32) -> u32 {
    if elem_bits == 0 {
        return 0;
    }
    let cols = (swizzle as u64).saturating_mul(8) / (elem_bits as u64);
    if cols > u32::MAX as u64 {
        u32::MAX
    } else {
        cols as u32
    }
}

/// Widest swizzle in bytes (`128`, `64`, or `32`) whose element group divides every contraction
/// width in `contractions` (`swizzling.swizzle_for`).
pub fn swizzle_for(elem_bits: u32, contractions: &[u32]) -> u32 {
    if elem_bits == 0 {
        return 32;
    }
    for swizzle in [128u32, 64, 32] {
        let cols = swizzle_columns(elem_bits, swizzle);
        if cols > 0 && contractions.iter().all(|&c| c.is_multiple_of(cols)) {
            return swizzle;
        }
    }
    32
}

/// Byte offset of `(row, column_bytes)` in an 8-row tiled, `swizzle`-byte swizzled shared-memory
/// block (`swizzling.staged_address`), plain when `swizzle == 0`.
pub const fn staged_address(
    row: u64,
    column_bytes: u64,
    row_bytes: u64,
    swizzle: u64,
) -> Result<u64, &'static str> {
    if swizzle == 0 {
        let Some(base) = row.checked_mul(row_bytes) else {
            return Err("staged_address overflow");
        };
        return match base.checked_add(column_bytes) {
            Some(v) => Ok(v),
            None => Err("staged_address overflow"),
        };
    }
    if swizzle != 16 && swizzle != 32 && swizzle != 64 && swizzle != 128 {
        return Err("swizzle must be 0 or power-of-two in 16..=128");
    }
    if row_bytes < swizzle || !row_bytes.is_multiple_of(swizzle) {
        return Err("row_bytes must be a positive multiple of swizzle");
    }
    let tile_rows = 8u64;
    let tiles_per_row = row_bytes / swizzle;
    let Some(t_row) = (row / tile_rows).checked_mul(tiles_per_row) else {
        return Err("staged_address tile row overflow");
    };
    let Some(tile_idx) = t_row.checked_add(column_bytes / swizzle) else {
        return Err("staged_address tile index overflow");
    };
    let Some(tile_rows_idx) = tile_idx.checked_mul(tile_rows) else {
        return Err("staged_address tile base overflow");
    };
    let Some(tile_base) = tile_rows_idx.checked_mul(swizzle) else {
        return Err("staged_address tile base overflow");
    };
    let in_tile = (row % tile_rows) * swizzle + (column_bytes % swizzle);
    let Some(offset) = tile_base.checked_add(in_tile) else {
        return Err("staged_address offset overflow");
    };
    let mask = (swizzle / 16) - 1;
    Ok(offset ^ (((offset >> 7) & mask) << 4))
}

/// Passes over shared memory that one phase takes, whose lanes touch the first `count` of `words`: each of the 32 banks
/// gives one word a pass, to all lanes that touch it.
fn phase_passes(words: &[u64; 64], count: usize) -> u32 {
    let mut of_bank = [0u32; 32];
    let mut passes = 0u32;
    let mut i = 0usize;
    while i < count {
        let word = words[i];
        let mut again = false;
        let mut j = 0usize;
        while !again && j < i {
            if words[j] == word {
                again = true;
            }
            j += 1;
        }
        if !again {
            let bank = (word % 32) as usize;
            let more = of_bank[bank] + 1;
            of_bank[bank] = more;
            if more > passes {
                passes = more;
            }
        }
        i += 1;
    }
    passes
}

/// Shared-memory 32-bank conflict wavefront count for a warp access of `width` bytes per lane
/// across `addresses` (`swizzling.wavefronts`). Stack-only (zero heap allocations) so Aeneas can
/// extract it cleanly and `fragment_swizzle` runs without per-slab allocations.
///
/// Lanes take turns by phases of 128 bytes, and of 32 lanes at most.
pub fn wavefronts(addresses: &[u64], width: u64) -> Result<u32, &'static str> {
    const BANKS: u64 = 32;
    if width == 0 || width > BANKS * 4 {
        return Err("wavefronts width must be 1..=128 bytes");
    }
    let phase = ((BANKS * 4) / width).min(BANKS) as usize;
    let mut passes = 0u32;
    let mut start = 0usize;
    while start < addresses.len() {
        let end = (start + phase).min(addresses.len());
        // A lane touches (width + 2) / 4 + 1 words at most, where it starts at the last byte of one: a phase 64.
        let mut words = [0u64; 64];
        let mut count = 0usize;
        let mut i = start;
        while i < end {
            let mut word = addresses[i] / 4;
            let last_word = addresses[i].saturating_add(width - 1) / 4;
            while word <= last_word {
                words[count] = word;
                count += 1;
                word += 1;
            }
            i += 1;
        }
        passes = passes.saturating_add(phase_passes(&words, count));
        start = end;
    }
    Ok(passes)
}

/// Optimal SMEM swizzle (`128`, `64`, `32`, or `0` = unswizzled) for a `[rows, columns]` tile of
/// `itemsize`-byte elements read/written a GPU accumulator fragment at a time (8×8 slab, lane `l`
/// holding 2 adjacent elements at `(l / 4, 2 * (l % 4))`), minimizing bank wavefronts with widest
/// swizzle breaking ties (`swizzling.fragment_swizzle`).
pub fn fragment_swizzle(rows: u32, columns: u32, itemsize: u32) -> Result<u32, &'static str> {
    let width = (itemsize as u64).saturating_mul(2);
    if width == 0 || width > 128 {
        return Err("fragment_swizzle itemsize must be 1..=64 bytes");
    }
    if rows == 0 || columns == 0 {
        return Ok(0);
    }
    let row_bytes = (columns as u64)
        .checked_mul(itemsize as u64)
        .ok_or("fragment_swizzle row_bytes overflow")?;
    let phase = (128 / width).min(32);
    let candidates = [128u32, 64, 32, 0];
    let mut best_swizzle = 0u32;
    let mut best_passes = u64::MAX;
    for swizzle in candidates {
        if swizzle != 0
            && (!row_bytes.is_multiple_of(swizzle as u64) || !rows.is_multiple_of(8))
        {
            continue;
        }
        let mut total_passes = 0u64;
        let rows_u64 = rows as u64;
        let cols_u64 = columns as u64;
        let item_u64 = itemsize as u64;
        let mut slab = 0u64;
        while slab < rows_u64 {
            let mut block = 0u64;
            while block < cols_u64 {
                let mut first = 0u64;
                while first < 32 {
                    // Word by word, as two elements side by side may lie apart in a swizzled tile.
                    let mut words = [0u64; 64];
                    let mut count = 0usize;
                    for lane in first..(first + phase).min(32) {
                        let at = (block + 2 * (lane % 4)) * item_u64;
                        for byte in at..at + width {
                            let word = staged_address(slab + lane / 4, byte, row_bytes, swizzle as u64)? / 4;
                            if count == 0 || words[count - 1] != word {
                                words[count] = word;
                                count += 1;
                            }
                        }
                    }
                    total_passes = total_passes.saturating_add(phase_passes(&words, count) as u64);
                    first += phase;
                }
                block += 8;
            }
            slab += 8;
        }
        if total_passes < best_passes || (total_passes == best_passes && swizzle > best_swizzle) {
            best_passes = total_passes;
            best_swizzle = swizzle;
        }
    }
    Ok(best_swizzle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_prices_parallel_programs_once_for_both_readings() {
        let priced = PricedTarget::new(rime_facts::catalog::target_by_sku("b300", "sm_103a").unwrap()).unwrap();
        let budget = ResourceBudget {
            estimated_regs_per_thread: 32, smem_bytes: 0, peak_tmem_columns: 0,
            threads_per_block: 128, resident_blocks_per_sm: 2, wave_size: 296,
        };
        let single = Work { flops: 1e9, device_bytes: 2e6, l2_bytes: 4e6, ..Work::default() };
        for grid in [[1, 1, 1], [13, 7, 5], [148, 4, 2]] {
            let schedule = KernelSchedule::uniform_single_role(
                "price_programs", KernelFamily::Gemm, crate::ir::LaunchVariant::Main, grid, 128, vec![], vec![],
            );
            let n = grid.into_iter().map(i64::from).product::<i64>();
            let expected = rime_facts::work::launch_seconds(
                &single.repeated(n as f64), n, &priced, 2, 4.0, None,
            );
            let analytic = price_schedule_launch(&single, &schedule, &budget, &priced, None);
            assert_eq!(analytic, expected);
            let calibrated = read_schedule_launch(
                &single, &schedule, &budget, &priced, None, "gemm", |_, _, input, seconds| {
                    let n = input[0].programs as f64;
                    assert_eq!(input[0].work.flops, n * 1e9);
                    assert_eq!(input[0].work.device_bytes, n * 2e6);
                    Ok(seconds)
                },
            ).unwrap().unwrap();
            assert_eq!(calibrated, expected);
        }
    }

    #[test]
    fn role_registers_stay_within_the_launch_pool_and_the_raise_ceiling() {
        let mp = Multiprocessor::default();
        let ceiling = raise_ceiling(&mp).unwrap();
        for consumers in 1..=3u32 {
            for programs in 1..=2 {
                let mut weights = vec![1.0; consumers as usize];
                weights.push(0.0);
                let roles = role_registers(&mp, &weights, programs, None).unwrap();
                assert!(roles.iter().all(|&registers| registers <= ceiling));
                let held: u32 = roles.iter().map(|&registers| registers * WARPGROUP_THREADS).sum();
                let entry = entry_registers(&mp, consumers + 1, programs);
                assert!(held <= entry * (consumers + 1) * WARPGROUP_THREADS);
                assert!(u64::from(held * programs) <= mp.registers as u64);
            }
        }
    }

    /// What the definition says of lanes that each touch `width` bytes, lane `l` those at `at(l, 0..width)`.
    fn passes(width: u64, at: impl Fn(u64, u64) -> u64) -> usize {
        let lanes: Vec<u64> = (0..32).collect();
        let phases = lanes.chunks((128 / width).min(32) as usize).map(|phase| {
            let bytes = phase.iter().flat_map(|lane| (0..width).map(move |byte| (*lane, byte)));
            let words: std::collections::BTreeSet<u64> = bytes.map(|(lane, byte)| at(lane, byte) / 4).collect();
            (0..32).map(|bank| words.iter().filter(|word| *word % 32 == bank).count()).max().unwrap()
        });
        phases.sum()
    }

    #[test]
    fn a_pass_reads_one_word_of_each_bank() {
        for width in 1..=128 {
            for stride in [0, 1, 2, 3, 4, 8, 16, 60, 128, 132] {
                for first in 0..4 {
                    let addresses: Vec<u64> = (0..32).map(|lane| first + lane * stride).collect();
                    let want = passes(width, |lane, byte| first + lane * stride + byte);
                    let got = wavefronts(&addresses, width).unwrap() as usize;
                    assert_eq!(got, want, "width {width}, stride {stride} from {first}");
                }
            }
        }
        assert!(wavefronts(&[0], 0).is_err() && wavefronts(&[0], 129).is_err());
    }

    #[test]
    fn a_tile_takes_the_widest_swizzle_of_fewest_passes() {
        // 64 bytes a row: every other row starts in the same bank unless a swizzle moves it.
        assert_eq!(fragment_swizzle(64, 64, 1), Ok(64));
        for (rows, columns) in [(8, 32), (64, 64), (64, 128), (4, 64)] {
            for item in [1, 2, 3, 4, 8, 16] {
                let row_bytes = u64::from(columns * item);
                let fits = |swizzle: u64| swizzle == 0 || row_bytes.is_multiple_of(swizzle) && rows % 8 == 0;
                let cost = |swizzle: u64| -> usize {
                    let blocks = (0..rows).step_by(8).flat_map(|slab| (0..columns).step_by(8).map(move |at| (slab, at)));
                    let of_block = |(slab, block): (u32, u32)| {
                        passes(2 * u64::from(item), |lane, byte| {
                            let column = (u64::from(block) + 2 * (lane % 4)) * u64::from(item) + byte;
                            staged_address(u64::from(slab) + lane / 4, column, row_bytes, swizzle).unwrap()
                        })
                    };
                    blocks.map(of_block).sum()
                };
                let best = [128, 64, 32, 0].into_iter().filter(|swizzle| fits(*swizzle)).min_by_key(|swizzle| cost(*swizzle));
                assert_eq!(fragment_swizzle(rows, columns, item).ok().map(u64::from), best, "{rows}x{columns} of {item}");
            }
        }
        assert!(fragment_swizzle(64, 64, 0).is_err() && fragment_swizzle(64, 64, 65).is_err());
    }

    #[test]
    fn derive_fitting_tile_splits_from_hardware_smem_instead_of_refusing() {
        let sm90_caps = TargetCapabilities {
            max_smem_bytes: 227 * 1024,
            max_tmem_columns: 0,
            max_cluster_ctas: 8,
            max_threads_per_block: 1024,
            max_regs_per_thread: 255,
            max_sm_registers: 65_536,
            register_step: 8,
            supports_tma: true,
            supports_cta_group_2: false,
        };
        // Initial 256x256x128 @ 6 stages in bf16 = 6 * 128 KB = 768 KB > 227 KB;
        // derived splitter shrinks stages / tiles smoothly until it fits.
        let fitted = derive_fitting_tile(256, 256, 128, 6, 2, 16, sm90_caps).unwrap();
        assert!(fitted.smem_bytes <= sm90_caps.max_smem_bytes);
        assert!(fitted.stages >= 2);
    }

    #[test]
    fn resources_math_matches_hopper_and_blackwell_setmaxnreg_exact() {
        let mp = Multiprocessor::default();
        // 1 consumer + 1 producer at 1 CTA/SM -> consumer 248 (below 255), producer 24.
        assert_eq!(raise_ceiling(&mp).unwrap(), 248);
        assert_eq!(entry_registers(&mp, 3, 1), 168);
        assert_eq!(entry_registers(&mp, 2, 2), 128);
        assert_eq!(raised_registers(&mp, 1, 1, None, &[]).unwrap(), 248);
        assert_eq!(raised_registers(&mp, 1, 2, None, &[]).unwrap(), 232);
        assert_eq!(raised_registers(&mp, 2, 1, None, &[]).unwrap(), 240);
        // Exact continued-fraction ratio avoids 1-ULP floor loss (e.g. dQ reader 64/144 == 4/9)
        // and unnormalized weights stay scale-invariant (no premature integer truncation of share).
        assert_eq!(f64_limit_denominator(64.0 / 144.0, 1 << 16), Some((4, 9)));
        assert_eq!(f64_limit_denominator(1.0 / 3.0, 1 << 16), Some((1, 3)));
        assert_eq!(
            role_registers(&mp, &[100.0, 100.0, 0.0], 1, None).unwrap(),
            role_registers(&mp, &[1.0, 1.0, 0.0], 1, None).unwrap()
        );
        assert_eq!(
            role_registers(&mp, &[144.0, 64.0, 0.0], 1, None).unwrap(),
            role_registers(&mp, &[1.0, 64.0 / 144.0, 0.0], 1, None).unwrap()
        );
        // Floor off step (25) or consumers == 0 or NaN joined weight must be rejected.
        assert!(role_registers(&mp, &[1.0, 0.0], 1, Some(25)).is_err());
        assert!(raised_registers(&mp, 0, 1, None, &[]).is_err());
        assert!(raised_registers(&mp, 1, 1, None, &[(f64::NAN, 0)]).is_err());
        // 2 programs sharing 227 KiB block with 1 KiB reserved each -> (228 KiB / 2) - 1 KiB = 113 KiB.
        assert_eq!(program_shared(227 * 1024, 2, 1024), 113 * 1024);
        assert_eq!(shared_programs(4, 113 * 1024, 227 * 1024, 1024), 2);
        assert_eq!(copied_rows(128, 2), 64);
        assert_eq!(halved_blocks(128, 16), vec![64, 32, 16]);
        assert_eq!(tmem_alloc_ncols(0), 0);
        assert_eq!(tmem_alloc_ncols(16), 32);
        assert_eq!(tmem_alloc_ncols(96), 128);
        assert_eq!(snake_band(132, 128, 128, 64, 64, false, 1), 8);
        assert_eq!(swizzle_columns(16, 128), 64);
        assert_eq!(swizzle_for(16, &[64, 128]), 128);
        assert_eq!(swizzle_for(16, &[32, 128]), 64);
        // 32 lanes reading consecutive 4B words on 32 banks take exactly 1 wavefront.
        let linear: Vec<u64> = (0..32).map(|i| i * 4).collect();
        assert_eq!(wavefronts(&linear, 4).unwrap(), 1);
        // 32 lanes reading stride-128B (same bank 0, distinct words) take 32 wavefronts.
        let conflicted: Vec<u64> = (0..32).map(|i| i * 128).collect();
        assert_eq!(wavefronts(&conflicted, 4).unwrap(), 32);
        // 8x128B swizzled tile maps every 16B chunk injectively with zero collisions.
        let mut seen = std::collections::BTreeSet::new();
        for r in 0..8u64 {
            for c in (0..128u64).step_by(16) {
                assert!(seen.insert(staged_address(r, c, 128, 128).unwrap()));
            }
        }
        assert_eq!(seen.len(), 64);
        // 64x64 bf16/f32 accumulator fragments eliminate 8-way/4-way plain conflicts via swizzling.
        assert_ne!(fragment_swizzle(64, 64, 2).unwrap(), 0);
        assert_eq!(fragment_swizzle(64, 64, 4).unwrap(), 32);
    }

    #[test]
    fn schedule_to_ranker_graph_extracts_dependencies_and_feeds_neural_ranker() {
        use crate::ir::{
            BarrierSpec, LaunchVariant, RoleKind, RoleSpec, ScalarDType, Scope, SwizzleMode,
            TensorView,
        };
        use rime_facts::neural_ranker::{
            GraphScheduleRanker, NeuralRankerConfig, RankedGraphExample,
        };

        let spec = rime_facts::catalog::target_by_sku("b300", "sm_103a").unwrap();
        let caps = TargetCapabilities::from_target_spec(&spec);

        let mk_sched = |name: &str, tmem_cols: u32, extra_product: bool| {
            let prod_op = ScheduleOp::Product { lhs: 1, rhs: 1, acc: 2, m: 128, n: 128, k: 64, cta_group: 1, role: 1 };
            let mut ops = vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: tmem_cols, cta_group: 1, role: 1 },
                ScheduleOp::LoopStart { trip_count_hint: 8, role: 0 },
                ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: None, slot: 0, bytes: 16_384, role: 0, multicast_mask: 0 },
                ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 16_384, masked_drain: false },
                ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
                prod_op.clone(),
                ScheduleOp::LoopEnd { role: 0 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: tmem_cols, cta_group: 1, role: 1 },
            ];
            if extra_product {
                ops.insert(7, prod_op);
            }
            KernelSchedule {
                name: name.into(),
                family: KernelFamily::Gemm,
                variant: LaunchVariant::Main,
                precision: PrecisionMode::FastDefault,
                grid: [128, 1, 1],
                block: [256, 1, 1],
                cluster: [1, 1, 1],
                cta_group: 1,
                roles: vec![
                    RoleSpec {
                        id: 0,
                        kind: RoleKind::Producer,
                        threads: 128,
                        reg_target: Some(40),
                    },
                    RoleSpec {
                        id: 1,
                        kind: RoleKind::Consumer,
                        threads: 128,
                        reg_target: Some(168),
                    },
                ],
                views: vec![
                    TensorView {
                        id: 0,
                        dtype: ScalarDType::Bf16,
                        shape: vec![128, 64],
                        dim_names: vec!["m".into(), "k".into()],
                        major_to_minor: vec![0, 1],
                        space: MemorySpace::Gmem,
                        swizzle: SwizzleMode::None,
                        is_output: false,
                        aliased_input: None,
                    },
                    TensorView {
                        id: 1,
                        dtype: ScalarDType::Bf16,
                        shape: vec![128, 64],
                        dim_names: vec!["m".into(), "k".into()],
                        major_to_minor: vec![0, 1],
                        space: MemorySpace::Smem,
                        swizzle: SwizzleMode::B128,
                        is_output: false,
                        aliased_input: None,
                    },
                    TensorView {
                        id: 2,
                        dtype: ScalarDType::F32,
                        shape: vec![128, 128],
                        dim_names: vec!["m".into(), "n".into()],
                        major_to_minor: vec![0, 1],
                        space: MemorySpace::Tmem,
                        swizzle: SwizzleMode::None,
                        is_output: false,
                        aliased_input: None,
                    },
                    TensorView {
                        id: 3,
                        dtype: ScalarDType::F32,
                        shape: vec![128, 128],
                        dim_names: vec!["m".into(), "n".into()],
                        major_to_minor: vec![0, 1],
                        space: MemorySpace::Gmem,
                        swizzle: SwizzleMode::None,
                        is_output: true,
                        aliased_input: None,
                    },
                ],
                barriers: vec![BarrierSpec {
                    id: 0,
                    scope: Scope::Cta,
                    expected_arrivals: 1,
                    track_tx_bytes: true,
                }],
                rings: vec![],
                ops,
                requires_gradient_barrier: false,
            }
        };

        let mut empty = mk_sched("empty", 128, false);
        empty.ops.clear();
        assert!(schedule_to_ranker_graph(&empty, caps).is_err());

        let g_fast = schedule_to_ranker_graph(&mk_sched("fast", 128, false), caps).unwrap();
        let g_slow = schedule_to_ranker_graph(&mk_sched("slow", 256, true), caps).unwrap();
        assert_eq!(g_fast.node_features.len(), 9);
        assert_eq!(g_fast.node_features[0].len(), SCHEDULE_IR_NODE_DIM);
        assert_eq!(g_fast.global_features.len(), SCHEDULE_IR_GLOBAL_DIM);
        // Buffer def-use (AsyncCopy 3 -> Product 6), barrier sync (Arrive 4 -> Wait 5), and TMEM
        // lifecycle (TmemAlloc 1 -> TmemDealloc 8) must all appear as directed edges.
        assert!(g_fast.edges.contains(&(3, 6)));
        assert!(g_fast.edges.contains(&(4, 5)));
        assert!(g_fast.edges.contains(&(1, 8)));
        // Ops inside LoopStart..LoopEnd carry strictly positive loop-depth feature; outer ops carry 0.
        assert_eq!(g_fast.node_features[0][25], 0.0);
        assert!(g_fast.node_features[3][25] > 0.0);
        assert_eq!(g_fast.node_features[8][25], 0.0);
        // Global TMEM fraction reflects peak live allocation (128 vs 256 columns on 512-col B300).
        assert!(g_slow.global_features[10] > g_fast.global_features[10]);

        let rk = GraphScheduleRanker::fit_listwise(
            &[
                RankedGraphExample {
                    graph: g_fast.clone(),
                    base_log_seconds: -9.0,
                    target_log_residual: -0.25,
                    group_id: Some("ir0".into()),
                },
                RankedGraphExample {
                    graph: g_slow.clone(),
                    base_log_seconds: -9.02,
                    target_log_residual: 0.35,
                    group_id: Some("ir0".into()),
                },
            ],
            &NeuralRankerConfig {
                hidden_dim: 12,
                num_mp_layers: 1,
                epochs: 30,
                learning_rate: 1e-2,
                seed: 7,
                ..NeuralRankerConfig::default()
            },
        )
        .unwrap();
        let ranked = rk.rank_candidates(&[(g_slow, -9.02), (g_fast, -9.0)]).unwrap();
        assert_eq!(ranked[0].0, 1, "IR ranker must rank g_fast ahead of g_slow");

        // Legal verified 2-CTA witness with 3 distinct roles so cross-role barrier arrivals
        // (roles 0 & 1 -> role 2 wait) and cross-role ClusterPeerRelease (role 1) -> TmemDealloc
        // (role 0) cannot be satisfied by `last_role_op`.
        let mut multi_role_2cta = mk_sched("sync_2cta_3role", 128, false);
        multi_role_2cta.block = [384, 1, 1];
        multi_role_2cta.cluster = [2, 1, 1];
        multi_role_2cta.cta_group = 2;
        multi_role_2cta.roles = vec![
            RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
            RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 128, reg_target: Some(128) },
            RoleSpec { id: 2, kind: RoleKind::Epilogue, threads: 128, reg_target: Some(80) },
        ];
        multi_role_2cta.barriers = vec![BarrierSpec {
            id: 0,
            scope: Scope::Cta,
            expected_arrivals: 2,
            track_tx_bytes: false,
        }];
        multi_role_2cta.ops = vec![
            ScheduleOp::BarrierInit { barrier: 0, role: 0 },                                                // 0
            ScheduleOp::TmemAlloc { alloc_id: 7, columns: 128, cta_group: 2, role: 0 },                     // 1
            ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false }, // 2
            ScheduleOp::BarrierArrive { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false }, // 3
            ScheduleOp::BarrierWait { barrier: 0, role: 2, scope: Scope::Cta, slot: 0, phase: 0 },          // 4
            ScheduleOp::ClusterPeerRelease { alloc_id: 7, scope: Scope::Cluster, role: 1 },                 // 5
            ScheduleOp::TmemDealloc { alloc_id: 7, columns: 128, cta_group: 2, role: 0 },                   // 6
        ];
        crate::verify::verify_schedule(&multi_role_2cta, caps).expect("valid 2-CTA 3-role witness");
        let g_2cta = schedule_to_ranker_graph(&multi_role_2cta, caps).unwrap();
        assert!(g_2cta.edges.contains(&(2, 4)), "role-0 arrive must link to role-2 wait");
        assert!(g_2cta.edges.contains(&(3, 4)), "role-1 arrive must link to role-2 wait");
        assert!(g_2cta.edges.contains(&(1, 5)), "TmemAlloc(role 0) must link to ClusterPeerRelease(role 1)");
        assert!(g_2cta.edges.contains(&(5, 6)), "ClusterPeerRelease(role 1) must link to TmemDealloc(role 0)");

        // Legal verified 2-stage ring witness proving per-slot barrier isolation: Arrive(slot 0),
        // Arrive(slot 1), Wait(slot 0) links ONLY to slot 0 (not slot 1).
        let mut ring_sched = mk_sched("ring_2slot_iso", 128, false);
        ring_sched.barriers = vec![
            BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
            BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        ];
        ring_sched.rings = vec![crate::ir::RingSpec {
            id: 0,
            space: MemorySpace::Smem,
            stages: 2,
            bytes_per_stage: 16_384,
            full_barrier: 0,
            empty_barrier: 1,
            producer_role: 0,
            consumer_role: 1,
        }];
        ring_sched.ops = vec![
            ScheduleOp::BarrierInit { barrier: 0, role: 0 },                                                // 0
            ScheduleOp::BarrierInit { barrier: 1, role: 0 },                                                // 1
            ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },            // 2
            ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 16_384, masked_drain: false }, // 3
            ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: Some(0), slot: 0, bytes: 16_384, role: 0, multicast_mask: 0 }, // 4
            ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },                      // 5
            ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: true, role: 0 },            // 6
            ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 1, tx_bytes: 16_384, masked_drain: false }, // 7
            ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: Some(0), slot: 1, bytes: 16_384, role: 0, multicast_mask: 0 }, // 8
            ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: true, role: 0 },                      // 9
            ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },          // 10
            ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 },           // 11
            ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 },                     // 12
            ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 1, phase: 0 },          // 13
            ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: false, role: 1 },           // 14
            ScheduleOp::RingRelease { ring: 0, slot: 1, for_producer: false, role: 1 },                     // 15
        ];
        crate::verify::verify_schedule(&ring_sched, caps).expect("valid 2-slot ring witness");
        let g_ring = schedule_to_ranker_graph(&ring_sched, caps).unwrap();
        assert!(g_ring.edges.contains(&(3, 10)), "slot-0 arrive must link to slot-0 wait");
        assert!(g_ring.edges.contains(&(4, 10)), "slot-0 async copy must link to slot-0 wait");
        assert!(!g_ring.edges.contains(&(7, 10)), "slot-1 arrive must NOT link to slot-0 wait");
        assert!(!g_ring.edges.contains(&(8, 10)), "slot-1 async copy must NOT link to slot-0 wait");
        assert!(g_ring.edges.contains(&(7, 13)), "slot-1 arrive must link to slot-1 wait");
        assert!(g_ring.edges.contains(&(8, 13)), "slot-1 async copy must link to slot-1 wait");
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(20)]
    fn derive_fitting_tile_respects_smem_budget_and_terminates() {
        let caps = TargetCapabilities {
            max_smem_bytes: kani::any(),
            max_tmem_columns: 512,
            max_cluster_ctas: 8,
            max_threads_per_block: 1024,
            max_regs_per_thread: 255,
            max_sm_registers: 65_536,
            register_step: 8,
            supports_tma: true,
            supports_cta_group_2: true,
        };
        kani::assume(caps.max_smem_bytes <= 512 * 1024);
        let tm_shift: u32 = kani::any();
        let tn_shift: u32 = kani::any();
        let tk_shift: u32 = kani::any();
        let stages: u32 = kani::any();
        kani::assume(tm_shift <= 3 && tn_shift <= 3 && tk_shift <= 3);
        kani::assume(stages >= 1 && stages <= 6);
        let tile_m = 32u32 << tm_shift;
        let tile_n = 32u32 << tn_shift;
        let tile_k = 32u32 << tk_shift;
        let res = derive_fitting_tile(tile_m, tile_n, tile_k, stages, 2, 16, caps);
        if let Some(fitted) = res {
            assert!(fitted.smem_bytes <= caps.max_smem_bytes);
            assert!(fitted.stages >= 1 && fitted.stages <= stages);
            assert!(fitted.tile_m >= 16 && fitted.tile_m <= tile_m);
            assert!(fitted.tile_n >= 16 && fitted.tile_n <= tile_n);
            assert!(fitted.tile_k >= 16 && fitted.tile_k <= tile_k);
        } else if caps.max_smem_bytes >= 64 * 1024 && tile_m == 32 && tile_n == 32 && tile_k == 32 {
            panic!("valid 32x32x32 BF16 tile within 64 KiB must fit (non-vacuity witness)");
        }
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn select_launch_plan_never_exceeds_smem_or_entry_floor() {
        let mp = Multiprocessor::default();
        let block_shared: u64 = 227 * 1024;
        let reserved_shared: u64 = 1024;
        let warpgroups: u32 = kani::any();
        let most_programs: u32 = kani::any();
        let entry_floor: u32 = kani::any();
        let has_sep: bool = kani::any();
        let s0: u64 = kani::any();
        let s1: u64 = kani::any();
        let s2: u64 = kani::any();
        kani::assume(warpgroups >= 1 && warpgroups <= 4);
        kani::assume(most_programs >= 1 && most_programs <= 4);
        kani::assume(entry_floor <= 255);
        kani::assume(s0 <= s1 && s1 <= s2 && s2 <= 300 * 1024);
        let sizes = [s0, s1, s2];
        let res = select_launch_plan(
            &mp,
            block_shared,
            reserved_shared,
            warpgroups,
            has_sep,
            true,
            entry_floor,
            most_programs,
            None,
            2,
            &sizes,
        );
        if let Some(plan) = res {
            assert!(plan.programs >= 1 && plan.programs <= most_programs);
            assert!(plan.stages >= 2 && plan.stages <= 4);
            let share = program_shared(block_shared, plan.programs, reserved_shared);
            assert!(plan.shared_bytes <= share);
            assert_eq!(plan.shared_bytes, sizes[(plan.stages - 2) as usize]);
            if entry_floor > 0 {
                assert!(entry_registers(&mp, warpgroups, plan.programs) >= entry_floor);
            }
        } else if warpgroups == 2 && entry_floor == 0 && s0 <= 64 * 1024 {
            panic!("valid 2-warpgroup 64 KiB plan must select (non-vacuity witness)");
        }
    }

    #[kani::proof]
    fn staged_address_swizzle_bijection_on_tile() {
        let swz_sel: u8 = kani::any();
        let swizzle: u64 = match swz_sel % 3 {
            0 => 32,
            1 => 64,
            _ => 128,
        };
        let r1: u64 = kani::any();
        let c1: u64 = kani::any();
        let r2: u64 = kani::any();
        let c2: u64 = kani::any();
        kani::assume(r1 < 8 && r2 < 8 && c1 < swizzle && c2 < swizzle);
        let a1 = staged_address(r1, c1, swizzle, swizzle).unwrap();
        let a2 = staged_address(r2, c2, swizzle, swizzle).unwrap();
        assert!(a1 < 8 * swizzle && a2 < 8 * swizzle);
        if (r1, c1) != (r2, c2) {
            assert_ne!(a1, a2);
        }
    }

    #[kani::proof]
    fn a_band_is_the_widest_power_of_two_within_its_bounds() {
        let (best, column_tiles): (u64, u32) = (kani::any(), kani::any());
        let band = band_within(best, column_tiles);
        assert!(band.is_power_of_two());
        let bound = best.min(u64::from(column_tiles)).max(1);
        assert!(u64::from(band) <= bound && bound < 2 * u64::from(band));
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn live_registers_tiles_exact_and_panic_free() {
        let r0: u32 = kani::any();
        let c0: u32 = kani::any();
        let b0: u32 = kani::any();
        let r1: u32 = kani::any();
        let c1: u32 = kani::any();
        let b1: u32 = kani::any();
        let ov: u32 = kani::any();
        let carried = [(r0, c0, b0)];
        let phases = [vec![(r1, c1, b1)]];
        let got = live_registers_tiles(&carried, &phases, ov);
        assert!(got >= ov);
        let bits = (r0 as u128 * c0 as u128 * b0 as u128)
            .saturating_add(r1 as u128 * c1 as u128 * b1 as u128);
        let expected_live = bits.div_ceil(4096).min(u32::MAX as u128) as u32;
        assert_eq!(got, ov.saturating_add(expected_live));
    }

    #[kani::proof]
    fn tmem_alloc_ncols_power_of_two_and_checked_bounds() {
        let cols: u32 = kani::any();
        match checked_tmem_alloc_ncols(cols) {
            Ok(0) => assert_eq!(cols, 0),
            Ok(p) => {
                assert!(cols >= 1 && cols <= (1u32 << 31));
                assert!(p.is_power_of_two() && p >= 32 && p >= cols);
                if cols > 32 {
                    assert!((p >> 1) < cols);
                }
                assert_eq!(tmem_alloc_ncols(cols), p);
            }
            Err(_) => {
                assert!(cols > (1u32 << 31));
                assert_eq!(tmem_alloc_ncols(cols), 1u32 << 31);
            }
        }
    }
}
