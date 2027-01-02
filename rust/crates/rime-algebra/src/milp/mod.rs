//! Pure safe Rust MILP oracle seam, deterministic BLAKE3 verdict cache, and in-process solver
//! driver (`rime_algebra::milp`).
//!
//! Architecture & trust boundary:
//! - Keeps `rime-algebra` `#![forbid(unsafe_code)]`, Python-free, and C++-free.
//! - Concrete native solvers (such as `rime-highs::HighsOracle`) implement [`MilpOracle`] in a
//!   leaf crate depended on only by `rime-py` (or future native compiler frontends).
//! - Every returned [`MilpProposal`] — whether freshly solved OR loaded from the on-disk
//!   `RIMEDER1` verdict cache — is replayed through [`crate::engine::MilpSession::submit_solution`]
//!   (full primal bound/integrality/CSR/no-good/objective verification, rooted acyclic DAG decode,
//!   and exact canonical cost pricing) before acceptance.
//! - A cached verdict that fails replay never mutates session state: it increments
//!   [`VerdictTelemetry::refused`], solves fresh via the oracle, validates the fresh proposal, and
//!   overwrites the stale/corrupted cache entry.

mod session;

pub use session::{MilpSession, Optimality, ResolvedMilpChoices, validate_oracle_primal};
pub(crate) use session::{CertPricing, ChunkCertPricing, RegionCertPricing, certify_globally_optimal};

use std::path::{Path, PathBuf};

use rime_canon::framing::to_hex;
use thiserror::Error;

use crate::engine::AlgebraError;
use crate::store::{self, StoreError};

/// Magic prefix for compact binary verdict payloads stored inside `RIMEDER1` BLAKE3 frames.
const VERDICT_PAYLOAD_MAGIC: &[u8; 8] = b"RIMEMLP1";
const VERDICT_PAYLOAD_VERSION: u32 = 1;
/// Header bytes before the `width` `f64` primal values:
/// `8 (magic) + 4 (version) + 8 (objective) + 1 (has_dual_bound) + 8 (dual_bound) + 8 (width)`.
const VERDICT_PAYLOAD_HEADER_BYTES: usize = 8 + 4 + 8 + 1 + 8 + 8;

/// Typed solver option matching `Passes.oracle` entries.
#[derive(Debug, Clone, PartialEq)]
pub enum MilpOptionValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

/// Complete sparse CSR MILP instance emitted by [`MilpSession`] for one lexicographic step.
#[derive(Debug, Clone)]
pub struct MilpProblem {
    pub width: usize,
    pub cost_vec: Vec<f64>,
    pub row_data: Vec<f64>,
    pub row_indices: Vec<i32>,
    pub row_indptr: Vec<i32>,
    pub row_lower: Vec<f64>,
    pub row_upper: Vec<f64>,
    /// `0` = continuous, `1` = integer (binary when bounds are `[0, 1]`).
    pub integrality: Vec<u8>,
    pub var_lower: Vec<f64>,
    pub var_upper: Vec<f64>,
}

/// Untrusted primal + optional dual proposal returned by a [`MilpOracle`] or verdict cache.
#[derive(Debug, Clone, PartialEq)]
pub struct MilpProposal {
    pub objective: f64,
    pub col_values: Vec<f64>,
    pub dual_bound: Option<f64>,
}

/// Untrusted continuous LP relaxation primal + row duals returned by [`MilpOracle::solve_lp`] for
/// Lagrangian `BranchCert` emission (always verified in exact arithmetic by `validate::optimal`).
#[derive(Debug, Clone, PartialEq)]
pub struct LpDualProposal {
    pub objective: f64,
    pub col_values: Vec<f64>,
    /// Row dual multipliers using HiGHS minimization sign convention (`>= 0` on active `>=` rows,
    /// `<= 0` on active `<=` rows).
    pub row_duals: Vec<f64>,
}

/// Solver version, options, defaults, feasibility slack, and checker version used to key verdicts.
#[derive(Debug, Clone, PartialEq)]
pub struct MilpSolverIdentity {
    pub solver_name: &'static str,
    pub major: i32,
    pub minor: i32,
    pub patch: i32,
    pub options: Vec<(String, MilpOptionValue)>,
    pub defaults: Vec<(String, MilpOptionValue)>,
    pub feasible_slack: f64,
    pub checker_version: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MilpError {
    #[error("MILP oracle reported infeasibility without a certificate: {0}")]
    Infeasible(String),
    #[error("MILP did not prove optimality (status {status}): {message}")]
    NotOptimal { status: i32, message: String },
    #[error("invalid MILP solver option {name:?} (code {code})")]
    InvalidOption { name: String, code: i32 },
    #[error("MILP solver failure: {0}")]
    SolverFailure(String),
}

/// Pure trait implemented by `rime-highs::HighsOracle` and deterministic test oracles.
pub trait MilpOracle {
    fn identity(
        &self,
        options: &[(String, MilpOptionValue)],
    ) -> Result<MilpSolverIdentity, MilpError>;

    fn solve(
        &self,
        problem: &MilpProblem,
        options: &[(String, MilpOptionValue)],
    ) -> Result<MilpProposal, MilpError>;

    /// Solves the continuous LP relaxation (ignoring `integrality`) and returns primal column
    /// values and row dual multipliers for Lagrangian optimality certificate construction.
    fn solve_lp(
        &self,
        _problem: &MilpProblem,
        _options: &[(String, MilpOptionValue)],
    ) -> Result<Option<LpDualProposal>, MilpError> {
        Ok(None)
    }
}

/// Verdict cache outcome telemetry matching `dew.algebra.records.record_verdict`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VerdictTelemetry {
    pub held: usize,
    pub solved: usize,
    pub refused: usize,
    pub unkeyable: usize,
    pub write_failed: usize,
}

/// Result of reading one cached verdict entry.
#[derive(Debug, Clone, PartialEq)]
pub enum VerdictLookup {
    Held(MilpProposal),
    Missing,
    Refused,
}

/// Typed outcome of attempting to persist one freshly solved verdict entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerdictWriteOutcome {
    /// Persisted cleanly into the writable cache root.
    Written,
    /// No writable cache root configured (read-only cache).
    Skipped,
    /// Payload encoding or bounded framed write failed (valid solve result still stands).
    Failed,
}

/// Pluggable content-addressed verdict cache (backed by `RIMEDER1` files on disk in production).
pub trait VerdictCache {
    fn read(&self, key: &[u8; 32], width: usize) -> VerdictLookup;
    fn write(&self, key: &[u8; 32], proposal: &MilpProposal) -> VerdictWriteOutcome;
}

fn canonical_f64_bits(x: f64) -> u64 {
    if x == 0.0 { 0u64 } else { x.to_bits() }
}

fn feed_option_list(h: &mut blake3::Hasher, items: &[(String, MilpOptionValue)]) {
    h.update(&(items.len() as u64).to_le_bytes());
    for (name, val) in items {
        h.update(&(name.len() as u32).to_le_bytes());
        h.update(name.as_bytes());
        match val {
            MilpOptionValue::Bool(b) => {
                h.update(&[0u8, u8::from(*b)]);
            }
            MilpOptionValue::Int(i) => {
                h.update(&[1u8]);
                h.update(&i.to_le_bytes());
            }
            MilpOptionValue::Float(f) => {
                h.update(&[2u8]);
                h.update(&canonical_f64_bits(*f).to_le_bytes());
            }
            MilpOptionValue::Str(s) => {
                h.update(&[3u8]);
                h.update(&(s.len() as u32).to_le_bytes());
                h.update(s.as_bytes());
            }
        }
    }
}

/// Computes a deterministic 256-bit BLAKE3 cache key over the complete sparse CSR problem,
/// solver identity (version + effective options + defaults + slack), and checker version.
pub fn verdict_cache_key(problem: &MilpProblem, identity: &MilpSolverIdentity) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"RIME_MILP_VERDICT_V1");
    h.update(&(identity.solver_name.len() as u32).to_le_bytes());
    h.update(identity.solver_name.as_bytes());
    h.update(&identity.major.to_le_bytes());
    h.update(&identity.minor.to_le_bytes());
    h.update(&identity.patch.to_le_bytes());
    h.update(&canonical_f64_bits(identity.feasible_slack).to_le_bytes());
    h.update(&identity.checker_version.to_le_bytes());
    feed_option_list(&mut h, &identity.options);
    feed_option_list(&mut h, &identity.defaults);

    h.update(&(problem.width as u64).to_le_bytes());
    let feed_f64s = |h: &mut blake3::Hasher, xs: &[f64]| {
        h.update(&(xs.len() as u64).to_le_bytes());
        for &x in xs {
            h.update(&canonical_f64_bits(x).to_le_bytes());
        }
    };
    let feed_i32s = |h: &mut blake3::Hasher, xs: &[i32]| {
        h.update(&(xs.len() as u64).to_le_bytes());
        for &x in xs {
            h.update(&x.to_le_bytes());
        }
    };
    feed_f64s(&mut h, &problem.cost_vec);
    feed_f64s(&mut h, &problem.row_data);
    feed_i32s(&mut h, &problem.row_indices);
    feed_i32s(&mut h, &problem.row_indptr);
    feed_f64s(&mut h, &problem.row_lower);
    feed_f64s(&mut h, &problem.row_upper);
    h.update(&(problem.integrality.len() as u64).to_le_bytes());
    h.update(&problem.integrality);
    feed_f64s(&mut h, &problem.var_lower);
    feed_f64s(&mut h, &problem.var_upper);
    *h.finalize().as_bytes()
}

/// Encodes one finite [`MilpProposal`] into a compact binary `RIMEMLP1` payload.
pub fn encode_verdict_payload(proposal: &MilpProposal) -> Option<Vec<u8>> {
    if !proposal.objective.is_finite() {
        return None;
    }
    if let Some(db) = proposal.dual_bound
        && !db.is_finite()
    {
        return None;
    }
    if proposal.col_values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let body_bytes = proposal.col_values.len().checked_mul(8)?;
    let total = VERDICT_PAYLOAD_HEADER_BYTES.checked_add(body_bytes)?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(VERDICT_PAYLOAD_MAGIC);
    out.extend_from_slice(&VERDICT_PAYLOAD_VERSION.to_le_bytes());
    out.extend_from_slice(&proposal.objective.to_le_bytes());
    match proposal.dual_bound {
        Some(db) => {
            out.push(1u8);
            out.extend_from_slice(&db.to_le_bytes());
        }
        None => {
            out.push(0u8);
            out.extend_from_slice(&0.0_f64.to_le_bytes());
        }
    }
    out.extend_from_slice(&(proposal.col_values.len() as u64).to_le_bytes());
    for &v in &proposal.col_values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Some(out)
}

/// Decodes and strictly validates one `RIMEMLP1` payload regardless of column width.
pub fn decode_verdict_payload_any_width(raw: &[u8]) -> Option<MilpProposal> {
    if raw.len() < VERDICT_PAYLOAD_HEADER_BYTES {
        return None;
    }
    if &raw[0..8] != VERDICT_PAYLOAD_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    if version != VERDICT_PAYLOAD_VERSION {
        return None;
    }
    let objective = f64::from_le_bytes(raw[12..20].try_into().ok()?);
    if !objective.is_finite() {
        return None;
    }
    let has_db = raw[20];
    let raw_db = f64::from_le_bytes(raw[21..29].try_into().ok()?);
    let dual_bound = match has_db {
        0 => {
            if raw_db.to_bits() != 0 {
                return None;
            }
            None
        }
        1 => {
            if !raw_db.is_finite() {
                return None;
            }
            Some(raw_db)
        }
        _ => return None,
    };
    let width_u64 = u64::from_le_bytes(raw[29..37].try_into().ok()?);
    let width = usize::try_from(width_u64).ok()?;
    let body_bytes = width.checked_mul(8)?;
    let expected_len = VERDICT_PAYLOAD_HEADER_BYTES.checked_add(body_bytes)?;
    if raw.len() != expected_len {
        return None;
    }
    let mut col_values = Vec::with_capacity(width);
    let mut pos = VERDICT_PAYLOAD_HEADER_BYTES;
    for _ in 0..width {
        let v = f64::from_le_bytes(raw[pos..pos + 8].try_into().ok()?);
        if !v.is_finite() {
            return None;
        }
        col_values.push(v);
        pos += 8;
    }
    Some(MilpProposal {
        objective,
        col_values,
        dual_bound,
    })
}

/// Decodes and strictly validates one `RIMEMLP1` payload against `expected_width`.
pub fn decode_verdict_payload(raw: &[u8], expected_width: usize) -> Option<MilpProposal> {
    decode_verdict_payload_any_width(raw).filter(|p| p.col_values.len() == expected_width)
}

/// Canonical on-disk verdict entry filename for a 32-byte cache key (`<64-hex>.bin`).
pub fn verdict_entry_filename(key: &[u8; 32]) -> String {
    format!("{}.bin", to_hex(key))
}

/// Managed subdirectory beneath each configured derivation store root holding MILP verdicts.
pub const VERDICTS_SUBDIR: &str = "verdicts";

/// Root-anchored, handle-relative no-follow, 16 MiB bounded `RIMEMLP1` on-disk verdict cache
/// backed by [`crate::store`].
///
/// Stores configured derivation store roots (not pre-joined `verdicts/` paths) and opens/creates
/// `verdicts/<64-hex>.bin` handle-relative beneath each pinned root so links/reparse points at
/// either the store root, `verdicts/`, or the verdict file are refused consistently.
#[derive(Debug, Clone)]
pub struct DiskVerdictCache {
    writable_root: Option<PathBuf>,
    search_roots: Vec<PathBuf>,
}

impl DiskVerdictCache {
    pub fn new(writable_root: Option<PathBuf>, fallback_roots: Vec<PathBuf>) -> Self {
        let mut search_roots = Vec::with_capacity(fallback_roots.len() + 1);
        if let Some(ref w) = writable_root {
            search_roots.push(w.clone());
        }
        search_roots.extend(fallback_roots);
        Self {
            writable_root,
            search_roots,
        }
    }
}

impl VerdictCache for DiskVerdictCache {
    fn read(&self, key: &[u8; 32], width: usize) -> VerdictLookup {
        let rel = Path::new(VERDICTS_SUBDIR).join(verdict_entry_filename(key));
        for root in &self.search_roots {
            match store::read_bounded_framed_under(root, &rel, key, store::MAX_VERDICT_BYTES) {
                Ok(payload) => match decode_verdict_payload(&payload, width) {
                    Some(proposal) => return VerdictLookup::Held(proposal),
                    None => return VerdictLookup::Refused,
                },
                Err(StoreError::NotFound(_)) => continue,
                Err(_) => return VerdictLookup::Refused,
            }
        }
        VerdictLookup::Missing
    }

    fn write(&self, key: &[u8; 32], proposal: &MilpProposal) -> VerdictWriteOutcome {
        let Some(ref root) = self.writable_root else {
            return VerdictWriteOutcome::Skipped;
        };
        let Some(payload) = encode_verdict_payload(proposal) else {
            return VerdictWriteOutcome::Failed;
        };
        let rel = Path::new(VERDICTS_SUBDIR).join(verdict_entry_filename(key));
        match store::write_bounded_framed_under(root, &rel, key, &payload, store::MAX_VERDICT_BYTES)
        {
            Ok(true) => VerdictWriteOutcome::Written,
            Ok(false) | Err(_) => VerdictWriteOutcome::Failed,
        }
    }
}

fn map_milp_error(err: MilpError) -> AlgebraError {
    AlgebraError::ExtractionFailed(err.to_string())
}

impl MilpSession {
    fn run_steps_with_oracle(
        &mut self,
        oracle: &dyn MilpOracle,
        options: &[(String, MilpOptionValue)],
        cache: Option<&dyn VerdictCache>,
    ) -> Result<VerdictTelemetry, AlgebraError> {
        let identity = match cache {
            Some(_) => Some(oracle.identity(options).map_err(map_milp_error)?),
            None => None,
        };
        let mut telemetry = VerdictTelemetry::default();

        while let Some(step) = self.next_step()? {
            let mut writeback: Option<(&dyn VerdictCache, [u8; 32])> = None;
            let mut refused_cached = false;
            if let (Some(store), Some(id)) = (cache, identity.as_ref()) {
                let key = verdict_cache_key(step, id);
                match store.read(&key, step.width) {
                    VerdictLookup::Held(cached) => {
                        if self
                            .submit_solution(
                                cached.objective,
                                &cached.col_values,
                                cached.dual_bound,
                            )
                            .is_ok()
                        {
                            telemetry.held += 1;
                            continue;
                        }
                        // Cached verdict failed primal/DAG replay (`submit_solution` left
                        // `self.pending_step` untouched). Drop `cached` before solving fresh.
                        refused_cached = true;
                    }
                    VerdictLookup::Refused => {
                        refused_cached = true;
                    }
                    VerdictLookup::Missing => {}
                }
                writeback = Some((store, key));
            }

            if refused_cached {
                telemetry.refused += 1;
            } else {
                telemetry.solved += 1;
            }

            let fresh = {
                let Some(problem) = self.pending_step() else {
                    return Err(AlgebraError::ExtractionFailed(
                        "MILP session missing pending step after cache miss/refusal".to_owned(),
                    ));
                };
                oracle.solve(problem, options).map_err(map_milp_error)?
            };
            self.submit_solution(fresh.objective, &fresh.col_values, fresh.dual_bound)?;
            if let Some((store, key)) = writeback
                && matches!(store.write(&key, &fresh), VerdictWriteOutcome::Failed)
            {
                telemetry.write_failed += 1;
            }
        }
        Ok(telemetry)
    }

    /// Drives every lexicographic step of `self` using `oracle` + optional `cache`, returning
    /// verified `chosen_by_class`, exact cost/work, certification flags, and cache telemetry
    /// (for direct `CheckedDag` reconstruction).
    pub fn solve_choices_with_oracle(
        &mut self,
        oracle: &dyn MilpOracle,
        options: &[(String, MilpOptionValue)],
        cache: Option<&dyn VerdictCache>,
    ) -> Result<(ResolvedMilpChoices, VerdictTelemetry), AlgebraError> {
        let telemetry = self.run_steps_with_oracle(oracle, options, cache)?;
        let resolved = self.finish_choices_with_oracle(false, true, Some(oracle))?;
        Ok((resolved, telemetry))
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, HashMap};

    use super::*;
    use crate::extract::{ExtractGraph, MultiLevelCost, build_milp_base, extract_greedy_dag_with};
    use crate::pricing::{LeafPriceInfo, PriceSchedule, RegionPriceSpec};
    use rime_facts::catalog::target_by_generation;
    use rime_facts::op_work::FormsTable;
    use rime_facts::work::Work;

    struct MemoryVerdictCache {
        entries: RefCell<HashMap<[u8; 32], Vec<u8>>>,
    }

    impl MemoryVerdictCache {
        fn new() -> Self {
            Self {
                entries: RefCell::new(HashMap::new()),
            }
        }

        fn insert_raw(&self, key: [u8; 32], proposal: &MilpProposal) {
            let bytes = encode_verdict_payload(proposal).expect("finite proposal");
            self.entries.borrow_mut().insert(key, bytes);
        }
    }

    impl VerdictCache for MemoryVerdictCache {
        fn read(&self, key: &[u8; 32], width: usize) -> VerdictLookup {
            let map = self.entries.borrow();
            match map.get(key) {
                None => VerdictLookup::Missing,
                Some(raw) => match decode_verdict_payload(raw, width) {
                    Some(p) => VerdictLookup::Held(p),
                    None => VerdictLookup::Refused,
                },
            }
        }

        fn write(&self, key: &[u8; 32], proposal: &MilpProposal) -> VerdictWriteOutcome {
            match encode_verdict_payload(proposal) {
                Some(raw) => {
                    self.entries.borrow_mut().insert(*key, raw);
                    VerdictWriteOutcome::Written
                }
                None => VerdictWriteOutcome::Failed,
            }
        }
    }

    /// Minimal exact brute-force oracle for small synthetic 2-node extraction MILPs in unit tests.
    struct SmallExactOracle {
        calls: RefCell<usize>,
        identity_calls: RefCell<usize>,
        poison_solve: bool,
    }

    impl SmallExactOracle {
        fn new(poison_solve: bool) -> Self {
            Self {
                calls: RefCell::new(0),
                identity_calls: RefCell::new(0),
                poison_solve,
            }
        }
    }

    impl MilpOracle for SmallExactOracle {
        fn identity(
            &self,
            options: &[(String, MilpOptionValue)],
        ) -> Result<MilpSolverIdentity, MilpError> {
            *self.identity_calls.borrow_mut() += 1;
            Ok(MilpSolverIdentity {
                solver_name: "small-exact-test",
                major: 1,
                minor: 0,
                patch: 0,
                options: options.to_vec(),
                defaults: vec![],
                feasible_slack: 1e-6,
                checker_version: 1,
            })
        }

        fn solve(
            &self,
            problem: &MilpProblem,
            _options: &[(String, MilpOptionValue)],
        ) -> Result<MilpProposal, MilpError> {
            *self.calls.borrow_mut() += 1;
            if self.poison_solve {
                // Deliberately infeasible all-zero primal reply (omits root class!).
                return Ok(MilpProposal {
                    objective: 0.0,
                    col_values: vec![0.0; problem.width],
                    dual_bound: Some(0.0),
                });
            }
            // Pick the feasible binary assignment selecting node 1 (cheaper) over node 0 (dearer),
            // setting every continuous bounding variable `bound_var` to the exact minimum needed
            // by every CSR row `sum(a_ij * x_j) >= row_lower[i]`.
            let n_int = problem.integrality.iter().filter(|&&b| b != 0).count();
            let mut best: Option<(f64, Vec<f64>)> = None;
            for mask in 1u32..(1u32 << n_int) {
                let mut x = vec![0.0; problem.width];
                let mut bounds_ok = true;
                for col in 0..n_int {
                    let bit = f64::from((mask >> col) & 1);
                    if bit < problem.var_lower[col] || bit > problem.var_upper[col] {
                        bounds_ok = false;
                        break;
                    }
                    x[col] = bit;
                }
                if !bounds_ok {
                    continue;
                }
                // Compute minimal continuous variable values satisfying `a_ij x_j >= row_lower[i]`.
                for cont in n_int..problem.width {
                    let mut req = problem.var_lower[cont];
                    for r in 0..problem.row_lower.len() {
                        let start = problem.row_indptr[r] as usize;
                        let end = problem.row_indptr[r + 1] as usize;
                        let mut coeff_cont = 0.0;
                        let mut other_sum = 0.0;
                        for k in start..end {
                            let c = problem.row_indices[k] as usize;
                            let v = problem.row_data[k];
                            if c == cont {
                                coeff_cont += v;
                            } else {
                                other_sum += v * x[c];
                            }
                        }
                        if coeff_cont > 0.0 && problem.row_lower[r].is_finite() {
                            let need = (problem.row_lower[r] - other_sum) / coeff_cont;
                            if need > req {
                                req = need;
                            }
                        }
                    }
                    x[cont] = req.min(problem.var_upper[cont]);
                }
                // Check every CSR row!
                let mut feasible = true;
                for r in 0..problem.row_lower.len() {
                    let start = problem.row_indptr[r] as usize;
                    let end = problem.row_indptr[r + 1] as usize;
                    let mut acc = 0.0;
                    for k in start..end {
                        acc += problem.row_data[k] * x[problem.row_indices[k] as usize];
                    }
                    if acc < problem.row_lower[r] - 1e-7 || acc > problem.row_upper[r] + 1e-7 {
                        feasible = false;
                        break;
                    }
                }
                if !feasible {
                    continue;
                }
                let obj: f64 = problem
                    .cost_vec
                    .iter()
                    .zip(x.iter())
                    .map(|(c, v)| c * v)
                    .sum();
                if best.as_ref().is_none_or(|(b, _)| obj < *b) {
                    best = Some((obj, x));
                }
            }
            let (obj, x) = best.ok_or_else(|| MilpError::Infeasible("no feasible mask".into()))?;
            Ok(MilpProposal {
                objective: obj,
                col_values: x,
                dual_bound: Some(obj),
            })
        }
    }

    fn build_two_leaf_session() -> MilpSession {
        let target = rime_facts::work::PricedTarget::new(
            target_by_generation("sm90").expect("sm90 target"),
        )
        .expect("valid sm90 target");
        let spec = RegionPriceSpec {
            target,
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: true,
            forms_table: FormsTable::None,
            leaves: BTreeMap::from([
                (
                    0,
                    LeafPriceInfo {
                        shape: vec![64],
                        dtype: "float32".into(),
                        itemsize_override: None,
                        outside_work: None,
                    },
                ),
                (
                    1,
                    LeafPriceInfo {
                        shape: vec![64],
                        dtype: "float32".into(),
                        itemsize_override: None,
                        outside_work: None,
                    },
                ),
            ]),
            params: Vec::new(),
            literals: Some(Vec::new()),
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        let w_dear = Work {
            flops: 1_000_000.0,
            ..Work::default()
        };
        let w_cheap = Work {
            flops: 100_000.0,
            ..Work::default()
        };
        let mut graph = ExtractGraph::new(3, 2);
        let _n_dear = graph.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&w_dear, 0.0, false)).unwrap();
        let _n_cheap = graph.add_node(0, "TermLeaf", vec![2], spec.work_to_cost(&w_cheap, 0.0, false)).unwrap();
        let _n_idx0 = graph.add_node(1, "0", vec![], MultiLevelCost::zero(2)).unwrap();
        let _n_idx1 = graph.add_node(2, "1", vec![], MultiLevelCost::zero(2)).unwrap();
        let works = vec![
            (w_dear, false, 0.0),
            (w_cheap.clone(), false, 0.0),
            (Work::default(), false, 0.0),
            (Work::default(), false, 0.0),
        ];
        let greedy = extract_greedy_dag_with(&graph, 0, |ns| {
            spec.sum_nodes_to_cost(&works, ns).expect("sum_nodes_to_cost")
        })
        .unwrap();
        let greedy_cost = greedy.total_cost.clone();
        let base = build_milp_base(&graph, 0);
        MilpSession::new_region(
            graph,
            works,
            spec,
            0,
            true,
            false,
            greedy,
            greedy_cost,
            w_cheap,
            Work::default(),
            0.0,
            base,
        )
        .expect("valid two-leaf MilpSession")
    }

    #[test]
    fn verdict_payload_codec_and_cache_key_roundtrip() {
        let p = MilpProposal {
            objective: 1.25,
            col_values: vec![0.0, 1.0, 1.25],
            dual_bound: Some(1.249999),
        };
        let raw = encode_verdict_payload(&p).expect("encode");
        assert_eq!(decode_verdict_payload(&raw, 3), Some(p.clone()));
        assert_eq!(decode_verdict_payload(&raw, 2), None);

        // Single-bit corruption in magic, version, or has_dual_bound rejected.
        let mut bad_magic = raw.clone();
        bad_magic[0] ^= 1;
        assert_eq!(decode_verdict_payload(&bad_magic, 3), None);
        let mut bad_flag = raw.clone();
        bad_flag[20] = 2;
        assert_eq!(decode_verdict_payload(&bad_flag, 3), None);

        let prob = MilpProblem {
            width: 2,
            cost_vec: vec![1.0, -0.0],
            row_data: vec![1.0, 1.0],
            row_indices: vec![0, 1],
            row_indptr: vec![0, 2],
            row_lower: vec![1.0],
            row_upper: vec![1.0],
            integrality: vec![1, 1],
            var_lower: vec![0.0, 0.0],
            var_upper: vec![1.0, 1.0],
        };
        let mut prob_pos_zero = prob.clone();
        prob_pos_zero.cost_vec[1] = 0.0;
        let id = MilpSolverIdentity {
            solver_name: "highs",
            major: 1,
            minor: 12,
            patch: 0,
            options: vec![("presolve".into(), MilpOptionValue::Bool(false))],
            defaults: vec![],
            feasible_slack: 1e-6,
            checker_version: 1,
        };
        assert_eq!(
            verdict_cache_key(&prob, &id),
            verdict_cache_key(&prob_pos_zero, &id)
        );
        let mut id2 = id.clone();
        id2.checker_version = 2;
        assert_ne!(verdict_cache_key(&prob, &id), verdict_cache_key(&prob, &id2));
    }

    #[test]
    fn solve_choices_with_oracle_caches_replays_refuses_poisoned_cache_and_rejects_bad_oracle() {
        let cache = MemoryVerdictCache::new();
        let oracle = SmallExactOracle::new(false);

        // 0. Uncached solve skips solver identity queries and verdict key hashing completely.
        let mut s0 = build_two_leaf_session();
        let (res0, tel0) = s0
            .solve_choices_with_oracle(&oracle, &[], None)
            .expect("uncached solve");
        assert!(tel0.solved >= 1 && tel0.held == 0 && tel0.refused == 0);
        assert_eq!(*oracle.identity_calls.borrow(), 0);
        assert_eq!(*oracle.calls.borrow(), tel0.solved);
        assert!(res0.certified_global);

        // 1. Fresh cached solve queries identity once and populates cache.
        let calls_after_uncached = *oracle.calls.borrow();
        let mut s1 = build_two_leaf_session();
        let (res1, tel1) = s1
            .solve_choices_with_oracle(&oracle, &[], Some(&cache))
            .expect("fresh solve");
        assert_eq!(tel1.solved, tel0.solved);
        assert!(tel1.held == 0 && tel1.refused == 0);
        assert_eq!(*oracle.identity_calls.borrow(), 1);
        assert_eq!(*oracle.calls.borrow(), calls_after_uncached + tel1.solved);
        assert!(res1.certified_global);
        assert_eq!(res1.chosen_by_class, res0.chosen_by_class);
        assert_eq!(res1.total_cost, res0.total_cost);

        // 2. Identical second solve hits cache with zero oracle invocations and identical checked DAG.
        let calls_before = *oracle.calls.borrow();
        let mut s2 = build_two_leaf_session();
        let (res2, tel2) = s2
            .solve_choices_with_oracle(&oracle, &[], Some(&cache))
            .expect("cached solve");
        assert_eq!(*oracle.calls.borrow(), calls_before);
        assert_eq!(tel2.held, tel1.solved);
        assert_eq!(tel2.solved, 0);
        assert_eq!(tel2.refused, 0);
        assert_eq!(res2.chosen_by_class, res1.chosen_by_class);
        assert_eq!(res2.total_cost, res1.total_cost);
        assert_eq!(res2.total_work.flops, res1.total_work.flops);

        // 3. Poison every cached entry with an infeasible all-zero primal vector:
        //    `submit_solution` replay MUST refuse every poisoned hit and recover via fresh solve!
        let keys: Vec<[u8; 32]> = cache.entries.borrow().keys().copied().collect();
        for key in keys {
            let width = (cache.entries.borrow()[&key].len() - VERDICT_PAYLOAD_HEADER_BYTES) / 8;
            cache.insert_raw(
                key,
                &MilpProposal {
                    objective: 0.0,
                    col_values: vec![0.0; width],
                    dual_bound: Some(0.0),
                },
            );
        }
        let mut s3 = build_two_leaf_session();
        let (res3, tel3) = s3
            .solve_choices_with_oracle(&oracle, &[], Some(&cache))
            .expect("refused poisoned cache must recover via fresh solve");
        assert_eq!(tel3.refused, tel1.solved);
        assert_eq!(tel3.held, 0);
        assert_eq!(res3.chosen_by_class, res1.chosen_by_class);
        assert_eq!(res3.total_cost, res1.total_cost);
        assert_eq!(res3.total_work.flops, res1.total_work.flops);

        // 4. Poisoned oracle itself MUST fail loudly and never silently accept infeasible output.
        let bad_oracle = SmallExactOracle::new(true);
        let mut s4 = build_two_leaf_session();
        assert!(
            s4.solve_choices_with_oracle(&bad_oracle, &[], None).is_err(),
            "infeasible oracle proposal must fail loudly"
        );
        assert_eq!(*bad_oracle.identity_calls.borrow(), 0);
    }

    #[test]
    fn disk_verdict_cache_reports_write_failures_and_skips_readonly_without_failing_solve() {
        let oracle = SmallExactOracle::new(false);

        // Read-only cache (writable_root = None) skips persistence cleanly with write_failed == 0.
        let ro_cache = DiskVerdictCache::new(None, Vec::new());
        let mut s_ro = build_two_leaf_session();
        let (res_ro, tel_ro) = s_ro
            .solve_choices_with_oracle(&oracle, &[], Some(&ro_cache))
            .expect("read-only disk cache solve must succeed");
        assert!(tel_ro.solved >= 1);
        assert_eq!(tel_ro.write_failed, 0);
        assert!(res_ro.certified_global);

        // Blocked writable root (`verdicts` is a regular file, so framed publish fails): the valid
        // solve still succeeds, and telemetry reports every failed write loudly.
        let dir = rime_fs::PrivateTempDir::new_in(&std::env::temp_dir(), "rime_verdict_write_fail")
            .expect("temp dir");
        std::fs::write(dir.path().join(VERDICTS_SUBDIR), b"blocking file").expect("blocker");
        let blocked_cache = DiskVerdictCache::new(Some(dir.path().to_path_buf()), Vec::new());
        let mut s_blocked = build_two_leaf_session();
        let (res_blocked, tel_blocked) = s_blocked
            .solve_choices_with_oracle(&oracle, &[], Some(&blocked_cache))
            .expect("blocked disk cache must not abort a valid solve");
        // Reading under a non-directory `verdicts` entry refuses the lookup (`refused`), then the
        // fresh solve succeeds and attempting to persist fails (`write_failed`).
        assert_eq!(tel_blocked.refused, tel_ro.solved);
        assert_eq!(tel_blocked.solved, 0);
        assert_eq!(tel_blocked.write_failed, tel_ro.solved);
        assert!(tel_blocked.write_failed >= 1);
        assert_eq!(res_blocked.chosen_by_class, res_ro.chosen_by_class);
        assert_eq!(res_blocked.total_cost, res_ro.total_cost);

        // Clean writable root succeeds with `write_failed == 0` and serves the second solve warm.
        let clean = rime_fs::PrivateTempDir::new_in(&std::env::temp_dir(), "rime_verdict_write_ok")
            .expect("clean temp dir");
        let ok_cache = DiskVerdictCache::new(Some(clean.path().to_path_buf()), Vec::new());
        let mut s_ok = build_two_leaf_session();
        let (_, tel_ok) = s_ok
            .solve_choices_with_oracle(&oracle, &[], Some(&ok_cache))
            .expect("clean writable disk cache must succeed");
        assert_eq!(tel_ok.solved, tel_ro.solved);
        assert_eq!(tel_ok.write_failed, 0);
        let mut s_warm = build_two_leaf_session();
        let (_, tel_warm) = s_warm
            .solve_choices_with_oracle(&oracle, &[], Some(&ok_cache))
            .expect("warm disk cache must hit");
        assert_eq!(tel_warm.held, tel_ro.solved);
        assert_eq!(tel_warm.solved, 0);
        assert_eq!(tel_warm.write_failed, 0);
    }
}
