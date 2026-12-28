//! Pure-Rust reader and provenance reconciler for `nvgpu-lean` `facts-*.json` files.
//!
//! Keeps simulator calibration strictly separate from launch legality and native target evidence:
//! borrowed rows (`measuredOn != target_sku`, such as B300 inheriting B200's 1965 MHz clock or
//! nonportable `maxClusterCtas = 16`) are surfaced explicitly in `ReconcileReport` and never
//! overwrite native driver captures or widen portable launch limits.

use std::collections::BTreeMap;
use std::num::NonZeroU32;

use crate::catalog::target_by_sku;
use crate::{FactsError, ProvenanceKind};

/// Minimal self-contained JSON DOM for `nvgpu-lean` facts files (zero extra crate dependencies).
#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            text: input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, FactsError> {
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            other => Err(FactsError::InvalidJson(format!(
                "unexpected byte {other:?} at offset {}",
                self.pos
            ))),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, FactsError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(FactsError::InvalidJson(format!(
                "invalid literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, FactsError> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(FactsError::InvalidJson(format!(
                "expected '\"' at offset {}",
                self.pos
            )));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            // What stands before a quote or a backslash, taken whole: either is a character of its own.
            let start = self.pos;
            while self.bytes.get(self.pos).is_some_and(|b| !matches!(b, b'"' | b'\\')) {
                self.pos += 1;
            }
            out.push_str(self.text.get(start..self.pos).ok_or_else(|| {
                FactsError::InvalidJson(format!("a character split by an escape at offset {start}"))
            })?);
            let Some(&b) = self.bytes.get(self.pos) else { break };
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if self.pos >= self.bytes.len() {
                return Err(FactsError::InvalidJson("unterminated string escape".into()));
            }
            let esc = self.bytes[self.pos];
            self.pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000c}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if self.pos + 4 > self.bytes.len() {
                        return Err(FactsError::InvalidJson("short \\u escape".into()));
                    }
                    let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                        .map_err(|e| FactsError::InvalidJson(e.to_string()))?;
                    let code = u32::from_str_radix(hex, 16)
                        .map_err(|e| FactsError::InvalidJson(e.to_string()))?;
                    self.pos += 4;
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                }
                other => out.push(other as char),
            }
        }
        Err(FactsError::InvalidJson("unterminated string".into()))
    }

    fn parse_number(&mut self) -> Result<JsonVal, FactsError> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'
            )
        {
            self.pos += 1;
        }
        let slice = &self.text[start..self.pos];
        let val: f64 = slice
            .parse()
            .map_err(|e| FactsError::InvalidJson(format!("bad number {slice:?}: {e}")))?;
        Ok(JsonVal::Num(val))
    }

    fn parse_array(&mut self) -> Result<JsonVal, FactsError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => {
                    return Err(FactsError::InvalidJson(format!(
                        "expected ',' or ']' in array, got {other:?} at {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, FactsError> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(FactsError::InvalidJson(format!(
                    "expected ':' after key {key:?} at {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                other => {
                    return Err(FactsError::InvalidJson(format!(
                        "expected ',' or '}}' in object, got {other:?} at {}",
                        self.pos
                    )));
                }
            }
        }
    }
}

/// Parsed execution-pipe timing specification (`"<pipe>, every <interval>, latency <latency>"`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PipeSpec {
    pub pipe: String,
    pub interval: u32,
    pub latency: u32,
}

/// Parses an `nvgpu-lean` opcode timing string (`"<pipe>, every <interval>, latency <latency>"`).
pub fn parse_pipe_spec(raw: &str) -> Option<PipeSpec> {
    let mut parts = raw.split(',').map(str::trim);
    let pipe = parts.next()?.trim();
    let every = parts.next()?.strip_prefix("every ")?.trim();
    let lat = parts.next()?.strip_prefix("latency ")?.trim();
    if pipe.is_empty() || parts.next().is_some() {
        return None;
    }
    let interval: u32 = every.parse().ok()?;
    let latency: u32 = lat.parse().ok()?;
    if interval == 0 {
        return None;
    }
    Some(PipeSpec {
        pipe: pipe.to_string(),
        interval,
        latency,
    })
}

/// One fact row decoded from `nvgpu-lean` `facts-*.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct NvgpuFactRow {
    pub name: String,
    pub value: Option<String>,
    pub number: Option<f64>,
    pub kind: ProvenanceKind,
    pub measured_on: Option<String>,
    pub role: String,
    pub source_ref: String,
    pub source_loc: String,
    pub note: String,
}

/// Parsed `nvgpu-lean` facts document keyed by SKU (`part`) and exact ISA (`target_isa`).
#[derive(Debug, Clone, PartialEq)]
pub struct NvgpuLeanFacts {
    pub part: String,
    pub target_isa: Option<String>,
    pub sms: Option<NonZeroU32>,
    pub smsps: Option<i64>,
    pub clock_mhz: Option<f64>,
    pub max_ctas_per_sm: Option<i64>,
    pub max_threads_per_sm: Option<i64>,
    pub max_warps_per_sm: Option<i64>,
    pub regs_per_sm: Option<i64>,
    pub smem_per_sm: Option<i64>,
    pub smem_per_cta_max: Option<i64>,
    pub smem_reserved_per_cta: Option<i64>,
    pub l1_bytes_per_cycle: Option<i64>,
    pub l2_bytes: Option<i64>,
    pub l2_partitions: Option<i64>,
    pub l2_slices: Option<i64>,
    pub l2_slice_bytes_per_cycle: Option<i64>,
    /// Exact `(instances, units, cycles)` for the `NV.Bounds` `"L2 slices"` resource when present.
    pub l2_resource: Option<(u64, u64, u64)>,
    pub dram_bytes_per_sec: Option<f64>,
    pub dram_stream_bytes_per_sec: Option<f64>,
    pub xbar_bytes_per_cycle: Option<i64>,
    pub gpc_link_bytes_per_cycle: Option<i64>,
    pub l2_near_hit_latency: Option<u32>,
    pub l2_far_hit_latency: Option<u32>,
    pub dram_latency: Option<u32>,
    pub smem_latency: Option<u32>,
    pub tensor_fma_per_cycle_16: Option<i64>,
    pub tensor_fma_per_cycle_tf32: Option<i64>,
    pub tensor_fma_per_cycle_8: Option<i64>,
    pub tensor_fma_per_cycle_4: Option<i64>,
    pub tensor_fma_per_cycle_4_k96: Option<i64>,
    pub tensor_fma_per_cycle_f64: Option<i64>,
    pub tensor_tcgen05_min_cycles: Option<u32>,
    pub tma_issue_bytes_per_sec: Option<f64>,
    pub max_cluster_ctas: Option<i64>,
    pub pipes: BTreeMap<String, PipeSpec>,
    pub sync_mbarrier_latency: Option<u32>,
    pub sync_cluster_mbarrier_latency: Option<u32>,
    pub sync_named_barrier_latency: Option<u32>,
    pub sync_fence_acq_rel_sys: Option<u32>,
    pub sync_atom_acq_rel_gpu: Option<u32>,
    pub sync_atom_relaxed_gpu: Option<u32>,
    pub sync_ld_acquire_gpu: Option<u32>,
    pub sync_red_release_gpu: Option<u32>,
    pub sync_flag_hop_ps: Option<u64>,
    pub launch_empty_graph_ps: Option<u64>,
    pub launch_kernel_gap_ps: Option<u64>,
    pub launch_kernel_gap_pdl_ps: Option<u64>,
    pub rows: Vec<NvgpuFactRow>,
}

impl NvgpuLeanFacts {
    /// Dense multiply-adds per SM per clock, by the instruction used.
    /// The exported FP4 fact is for `tcgen05` with K64. SM120 uses the
    /// consumer `mma.sync` path with twice the FP8 operations per issue.
    /// B300 K96 reads the published `tensor.fmaPerCycle4K96` fact directly.
    pub(crate) fn packed_rates(&self) -> (Option<i64>, Option<i64>) {
        let arch = self.target_isa.as_deref().and_then(crate::catalog::capability);
        let ordinary = match arch {
            Some((12, 0 | 1)) => self.tensor_fma_per_cycle_8.map(|v| v * 2),
            _ => self.tensor_fma_per_cycle_4,
        }
        .filter(|&v| v > 0);
        let deep = self.tensor_fma_per_cycle_4_k96.filter(|&v| v > 0);
        (ordinary, deep)
    }

    /// Derives per-clock SM tensor FLOP rates (`2 * fmaPerCycle`) directly from the SKU facts.
    pub fn tensor_flop_rates(&self) -> BTreeMap<String, i64> {
        let mut out = BTreeMap::new();
        if let Some(v) = self.tensor_fma_per_cycle_16.filter(|&v| v > 0) {
            out.insert("16bit".into(), 2 * v);
        }
        if let Some(v) = self.tensor_fma_per_cycle_tf32.filter(|&v| v > 0) {
            out.insert("tf32".into(), 2 * v);
        }
        if let Some(v) = self.tensor_fma_per_cycle_8.filter(|&v| v > 0) {
            out.insert("8bit".into(), 2 * v);
        }
        let (ordinary, deep) = self.packed_rates();
        if let Some(v) = ordinary {
            out.insert("nvfp4".into(), 2 * v);
        }
        if let Some(v) = deep {
            out.insert("nvfp4_k96".into(), 2 * v);
        }
        out
    }

    /// Derives per-clock SM FP32 vector FLOPs (`smsps * 32 * 2 / FFMA.interval`).
    pub fn vector_per_clock(&self) -> Option<f64> {
        let smsps = self.smsps.filter(|&v| v > 0)?;
        let interval = self.pipes.get("FFMA")?.interval;
        Some((smsps * 32 * 2) as f64 / f64::from(interval))
    }

    /// Derives per-clock SM exponential ops (`smsps * 32 / (MUFU.EX2 ?? MUFU).interval`).
    pub fn exponentials_per_clock(&self) -> Option<f64> {
        let smsps = self.smsps.filter(|&v| v > 0)?;
        let spec = self.pipes.get("MUFU.EX2").or_else(|| self.pipes.get("MUFU"))?;
        Some((smsps * 32) as f64 / f64::from(spec.interval))
    }

    /// Derives per-clock SM integer ALU ops (`smsps * 32 / IADD3.interval`).
    pub fn integer_per_clock(&self) -> Option<f64> {
        let smsps = self.smsps.filter(|&v| v > 0)?;
        let interval = self.pipes.get("IADD3")?.interval;
        Some((smsps * 32) as f64 / f64::from(interval))
    }

    /// Derives per-clock SM integer multiply-add ops (`smsps * 32 / IMAD.interval`).
    pub fn integer_multiply_adds_per_clock(&self) -> Option<f64> {
        let smsps = self.smsps.filter(|&v| v > 0)?;
        let interval = self.pipes.get("IMAD")?.interval;
        Some((smsps * 32) as f64 / f64::from(interval))
    }

    /// Derives SM resource limits directly from the SKU facts.
    pub fn multiprocessor_limits(&self) -> crate::catalog::Multiprocessor {
        let defaults = crate::catalog::Multiprocessor::default();
        let registers = self.regs_per_sm.unwrap_or(defaults.registers);
        let smsps = self.smsps.filter(|&v| v > 0);
        crate::catalog::Multiprocessor {
            resident_threads: self.max_threads_per_sm.unwrap_or(defaults.resident_threads),
            resident_blocks: self.max_ctas_per_sm.unwrap_or(defaults.resident_blocks),
            registers,
            block_registers: registers.min(defaults.block_registers),
            reserved_shared: self.smem_reserved_per_cta.unwrap_or(defaults.reserved_shared),
            shared_bytes_per_clock: self
                .l1_bytes_per_cycle
                .unwrap_or(defaults.shared_bytes_per_clock),
            issue_per_clock: smsps.map_or(defaults.issue_per_clock, |s| s * defaults.warp_threads),
            ..defaults
        }
    }

    /// Returns `(portable_max_cluster_ctas, nonportable_max_cluster_ctas)` keeping portable
    /// launch legality strictly bounded by CUDA's portable cluster cap (8).
    pub fn cluster_limits(&self) -> (i64, i64) {
        let nonportable = self.max_cluster_ctas.unwrap_or(1).max(1);
        (nonportable.min(8), nonportable)
    }

    /// Looks up a single fact row by its exact `name`.
    pub fn row(&self, name: &str) -> Option<&NvgpuFactRow> {
        self.rows.iter().find(|r| r.name == name)
    }
}

/// A discrepancy surfaced when reconciling simulator calibration against native target facts.
#[derive(Debug, Clone, PartialEq)]
pub struct FactConflict {
    pub field: String,
    pub json_value: f64,
    pub catalog_value: f64,
    pub measured_on: Option<String>,
    pub reason: String,
}

/// Structured reconciliation output separating native target evidence from borrowed simulator rows.
#[derive(Debug, Clone, PartialEq)]
pub struct ReconcileReport {
    pub sku_id: String,
    pub target_isa: String,
    pub target_generation: String,
    pub target_device_kind: String,
    pub json_part: String,
    pub native_rows: usize,
    pub kind_counts: BTreeMap<String, usize>,
    pub row_kinds: Vec<(String, String)>,
    pub borrowed_rows: Vec<(String, String)>,
    pub conflicts: Vec<FactConflict>,
}

fn parse_facts_object(obj: &BTreeMap<String, JsonVal>) -> Result<NvgpuLeanFacts, FactsError> {
    let part = obj
        .get("part")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string();
    let sms = obj
        .get("sms")
        .filter(|value| **value != JsonVal::Null)
        .map(|value| {
            value
                .as_f64()
                .filter(|v| v.fract() == 0.0 && (1.0..=f64::from(u32::MAX)).contains(v))
                .and_then(|v| NonZeroU32::new(v as u32))
                .ok_or_else(|| FactsError::InvalidJson(format!("sms {value:?} is not a positive count")))
        })
        .transpose()?;
    let smsps = obj.get("smsps").and_then(JsonVal::as_f64).map(|v| v as i64);
    let clock_mhz = obj.get("clockMHz").and_then(JsonVal::as_f64);

    let mut target_isa: Option<String> = None;
    let mut max_ctas_per_sm: Option<i64> = None;
    let mut max_threads_per_sm: Option<i64> = None;
    let mut max_warps_per_sm: Option<i64> = None;
    let mut regs_per_sm: Option<i64> = None;
    let mut smem_per_sm: Option<i64> = None;
    let mut smem_per_cta_max: Option<i64> = None;
    let mut smem_reserved_per_cta: Option<i64> = None;
    let mut l1_bytes_per_cycle: Option<i64> = None;
    let as_u32 = |n: Option<f64>| {
        n.filter(|v| v.is_finite() && *v >= 0.0 && *v <= f64::from(u32::MAX))
            .map(|v| v as u32)
    };
    let as_u64 = |n: Option<f64>| {
        n.filter(|v| v.is_finite() && *v >= 0.0).map(|v| v as u64)
    };

    let mut l2_bytes: Option<i64> = None;
    let mut l2_partitions: Option<i64> = None;
    let mut l2_slices: Option<i64> = None;
    let mut l2_slice_bytes_per_cycle: Option<i64> = None;
    let mut l2_resource: Option<(u64, u64, u64)> = None;
    if let Some(res_arr) = obj.get("resources").and_then(JsonVal::as_arr) {
        for item in res_arr {
            let Some(ro) = item.as_obj() else {
                continue;
            };
            if ro.get("name").and_then(JsonVal::as_str) == Some("L2 slices") {
                let instances = as_u64(ro.get("instances").and_then(JsonVal::as_f64));
                let units = as_u64(ro.get("units").and_then(JsonVal::as_f64));
                let cycles = as_u64(ro.get("cycles").and_then(JsonVal::as_f64));
                if let (Some(i), Some(u), Some(c)) = (instances, units, cycles)
                    && i > 0
                    && u > 0
                    && c > 0
                {
                    l2_resource = Some((i, u, c));
                }
            }
        }
    }
    let mut dram_bytes_per_sec: Option<f64> = None;
    let mut dram_stream_bytes_per_sec: Option<f64> = None;
    let mut xbar_bytes_per_cycle: Option<i64> = None;
    let mut gpc_link_bytes_per_cycle: Option<i64> = None;
    let mut l2_near_hit_latency: Option<u32> = None;
    let mut l2_far_hit_latency: Option<u32> = None;
    let mut dram_latency: Option<u32> = None;
    let mut smem_latency: Option<u32> = None;
    let mut tensor_fma_per_cycle_16: Option<i64> = None;
    let mut tensor_fma_per_cycle_tf32: Option<i64> = None;
    let mut tensor_fma_per_cycle_8: Option<i64> = None;
    let mut tensor_fma_per_cycle_4: Option<i64> = None;
    let mut tensor_fma_per_cycle_4_k96: Option<i64> = None;
    let mut tensor_fma_per_cycle_f64: Option<i64> = None;
    let mut tensor_tcgen05_min_cycles: Option<u32> = None;
    let mut tma_issue_bytes_per_sec: Option<f64> = None;
    let mut max_cluster_ctas: Option<i64> = None;
    let mut pipes: BTreeMap<String, PipeSpec> = BTreeMap::new();
    let mut sync_mbarrier_latency: Option<u32> = None;
    let mut sync_cluster_mbarrier_latency: Option<u32> = None;
    let mut sync_named_barrier_latency: Option<u32> = None;
    let mut sync_fence_acq_rel_sys: Option<u32> = None;
    let mut sync_atom_acq_rel_gpu: Option<u32> = None;
    let mut sync_atom_relaxed_gpu: Option<u32> = None;
    let mut sync_ld_acquire_gpu: Option<u32> = None;
    let mut sync_red_release_gpu: Option<u32> = None;
    let mut sync_flag_hop_ps: Option<u64> = None;
    let mut launch_empty_graph_ps: Option<u64> = None;
    let mut launch_kernel_gap_ps: Option<u64> = None;
    let mut launch_kernel_gap_pdl_ps: Option<u64> = None;

    let mut rows = Vec::new();
    if let Some(arr) = obj.get("facts").and_then(JsonVal::as_arr) {
        for item in arr {
            let Some(ro) = item.as_obj() else {
                continue;
            };
            let name = ro
                .get("name")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let value = ro.get("value").and_then(JsonVal::as_str).map(str::to_string);
            let number = ro.get("number").and_then(JsonVal::as_f64);
            let kind_str = ro
                .get("kind")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| {
                    FactsError::InvalidJson(format!("fact row {name:?} missing string field 'kind'"))
                })?;
            let kind = ProvenanceKind::parse_exact(kind_str)?;
            let measured_on = ro
                .get("measuredOn")
                .and_then(JsonVal::as_str)
                .map(str::to_string);
            let role = ro
                .get("role")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let note = ro
                .get("note")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let (source_ref, source_loc) = ro
                .get("source")
                .and_then(JsonVal::as_obj)
                .map(|s| {
                    (
                        s.get("ref").and_then(JsonVal::as_str).unwrap_or("").to_string(),
                        s.get("loc").and_then(JsonVal::as_str).unwrap_or("").to_string(),
                    )
                })
                .unwrap_or_default();

            match name.as_str() {
                "target" => {
                    if let Some(ref v) = value {
                        target_isa = Some(v.trim().to_string());
                    }
                }
                "maxCtasPerSM" => max_ctas_per_sm = number.map(|v| v as i64),
                "maxThreadsPerSM" => max_threads_per_sm = number.map(|v| v as i64),
                "maxWarpsPerSM" => max_warps_per_sm = number.map(|v| v as i64),
                "regsPerSM" => regs_per_sm = number.map(|v| v as i64),
                "smemPerSM" => smem_per_sm = number.map(|v| v as i64),
                "smemPerCtaMax" => smem_per_cta_max = number.map(|v| v as i64),
                "smemReservedPerCta" => smem_reserved_per_cta = number.map(|v| v as i64),
                "mem.l1BytesPerCycle" => l1_bytes_per_cycle = number.map(|v| v as i64),
                "mem.l2Bytes" => l2_bytes = number.map(|v| v as i64),
                "mem.l2Partitions" => l2_partitions = number.map(|v| v as i64),
                "mem.l2Slices" => l2_slices = number.map(|v| v as i64),
                "mem.l2SliceBytesPerCycle" => l2_slice_bytes_per_cycle = number.map(|v| v as i64),
                "mem.dramBytesPerSec" => dram_bytes_per_sec = number,
                "mem.dramStreamBytesPerSec" => dram_stream_bytes_per_sec = number,
                "mem.xbarBytesPerCycle" => xbar_bytes_per_cycle = number.map(|v| v as i64),
                "mem.gpcLinkBytesPerCycle" => gpc_link_bytes_per_cycle = number.map(|v| v as i64),
                "mem.l2NearHitLatency" => l2_near_hit_latency = as_u32(number),
                "mem.l2FarHitLatency" => l2_far_hit_latency = as_u32(number),
                "mem.dramLatency" => dram_latency = as_u32(number),
                "mem.smemLatency" => smem_latency = as_u32(number),
                "tensor.fmaPerCycle16" => tensor_fma_per_cycle_16 = number.map(|v| v as i64),
                "tensor.fmaPerCycleTF32" => tensor_fma_per_cycle_tf32 = number.map(|v| v as i64),
                "tensor.fmaPerCycle8" => tensor_fma_per_cycle_8 = number.map(|v| v as i64),
                "tensor.fmaPerCycle4" => tensor_fma_per_cycle_4 = number.map(|v| v as i64),
                "tensor.fmaPerCycle4K96" => tensor_fma_per_cycle_4_k96 = number.map(|v| v as i64),
                "tensor.fmaPerCycleF64" => tensor_fma_per_cycle_f64 = number.map(|v| v as i64),
                "tensor.tcgen05MinCycles" => tensor_tcgen05_min_cycles = as_u32(number),
                "tma.issueBytesPerSec" => tma_issue_bytes_per_sec = number,
                "maxClusterCtas" => max_cluster_ctas = number.map(|v| v as i64),
                "sync.mbarrierLatency" => sync_mbarrier_latency = as_u32(number),
                "sync.clusterMbarrierLatency" => sync_cluster_mbarrier_latency = as_u32(number),
                "sync.namedBarrierLatency" => sync_named_barrier_latency = as_u32(number),
                "sync.fenceAcqRelSys" => sync_fence_acq_rel_sys = as_u32(number),
                "sync.atomAcqRelGpu" => sync_atom_acq_rel_gpu = as_u32(number),
                "sync.atomRelaxedGpu" => sync_atom_relaxed_gpu = as_u32(number),
                "sync.ldAcquireGpu" => sync_ld_acquire_gpu = as_u32(number),
                "sync.redReleaseGpu" => sync_red_release_gpu = as_u32(number),
                "sync.flagHopPs" => sync_flag_hop_ps = as_u64(number),
                "launch.emptyGraphPs" => launch_empty_graph_ps = as_u64(number),
                "launch.kernelGapPs" => launch_kernel_gap_ps = as_u64(number),
                "launch.kernelGapPdlPs" => launch_kernel_gap_pdl_ps = as_u64(number),
                _ => {
                    if let Some(ref v) = value
                        && let Some(spec) = parse_pipe_spec(v)
                    {
                        pipes.insert(name.clone(), spec);
                    }
                }
            }

            rows.push(NvgpuFactRow {
                name,
                value,
                number,
                kind,
                measured_on,
                role,
                source_ref,
                source_loc,
                note,
            });
        }
    }
    Ok(NvgpuLeanFacts {
        part,
        target_isa,
        sms,
        smsps,
        clock_mhz,
        max_ctas_per_sm,
        max_threads_per_sm,
        max_warps_per_sm,
        regs_per_sm,
        smem_per_sm,
        smem_per_cta_max,
        smem_reserved_per_cta,
        l1_bytes_per_cycle,
        l2_bytes,
        l2_partitions,
        l2_slices,
        l2_slice_bytes_per_cycle,
        l2_resource,
        dram_bytes_per_sec,
        dram_stream_bytes_per_sec,
        xbar_bytes_per_cycle,
        gpc_link_bytes_per_cycle,
        l2_near_hit_latency,
        l2_far_hit_latency,
        dram_latency,
        smem_latency,
        tensor_fma_per_cycle_16,
        tensor_fma_per_cycle_tf32,
        tensor_fma_per_cycle_8,
        tensor_fma_per_cycle_4,
        tensor_fma_per_cycle_4_k96,
        tensor_fma_per_cycle_f64,
        tensor_tcgen05_min_cycles,
        tma_issue_bytes_per_sec,
        max_cluster_ctas,
        pipes,
        sync_mbarrier_latency,
        sync_cluster_mbarrier_latency,
        sync_named_barrier_latency,
        sync_fence_acq_rel_sys,
        sync_atom_acq_rel_gpu,
        sync_atom_relaxed_gpu,
        sync_ld_acquire_gpu,
        sync_red_release_gpu,
        sync_flag_hop_ps,
        launch_empty_graph_ps,
        launch_kernel_gap_ps,
        launch_kernel_gap_pdl_ps,
        rows,
    })
}

pub fn parse_facts_json(json_text: &str) -> Result<NvgpuLeanFacts, FactsError> {
    let mut parser = JsonParser::new(json_text);
    let root = parser.parse_value()?;
    let obj = root
        .as_obj()
        .ok_or_else(|| FactsError::InvalidJson("facts root must be a JSON object".into()))?;
    parse_facts_object(obj)
}

/// Parses a JSON array of pinned `nvgpu-lean` SKU fact documents using the exact same parser.
pub fn parse_pinned_sku_facts_bundle(json_text: &str) -> Result<Vec<NvgpuLeanFacts>, FactsError> {
    let mut parser = JsonParser::new(json_text);
    let root = parser.parse_value()?;
    let arr = root
        .as_arr()
        .ok_or_else(|| FactsError::InvalidJson("pinned SKU facts bundle must be a JSON array".into()))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item
            .as_obj()
            .ok_or_else(|| FactsError::InvalidJson("pinned SKU entry must be a JSON object".into()))?;
        out.push(parse_facts_object(obj)?);
    }
    Ok(out)
}

fn sku_matches(measured_on: &str, target_device_kind: &str, json_part: &str) -> bool {
    let m = measured_on.to_ascii_lowercase();
    let d = target_device_kind.to_ascii_lowercase();
    let p = json_part.to_ascii_lowercase();
    d.contains(&m) || m.contains(&d) || (!p.is_empty() && (p.contains(&m) || m.contains(&p)))
}

/// Reconciles an `nvgpu-lean` `facts-*.json` document strictly against one `(sku_id, isa)` entry
/// in Dew's unified `TargetCatalog` (never matching across different SKUs by generation alone).
///
/// Borrowed calibration rows (`measuredOn != target_sku`) and nonportable limits (`maxClusterCtas`)
/// are reported explicitly and never override native target evidence or portable launch legality.
pub fn reconcile_facts_json(
    json_text: &str,
    sku_id: &str,
    isa: &str,
) -> Result<ReconcileReport, FactsError> {
    let parsed = parse_facts_json(json_text)?;
    let expected_sku = sku_id.to_ascii_lowercase();
    let actual_sku = parsed.part.to_ascii_lowercase();
    let actual_isa = parsed.target_isa.as_deref().unwrap_or(isa);
    if (!actual_sku.is_empty() && actual_sku != expected_sku) || actual_isa != isa {
        return Err(FactsError::SkuMismatch {
            expected_sku,
            expected_isa: isa.to_string(),
            actual_sku,
            actual_isa: actual_isa.to_string(),
        });
    }
    let target = target_by_sku(&expected_sku, isa)?;
    let arch = target.architecture();

    let mut native_rows = 0usize;
    let mut kind_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut row_kinds: Vec<(String, String)> = Vec::with_capacity(parsed.rows.len());
    let mut borrowed_rows = Vec::new();
    let mut conflicts = Vec::new();

    for row in &parsed.rows {
        let kind_label = row.kind.as_str().to_string();
        *kind_counts.entry(kind_label.clone()).or_insert(0) += 1;
        row_kinds.push((row.name.clone(), kind_label));
        let is_borrowed = row
            .measured_on
            .as_deref()
            .is_some_and(|m| !sku_matches(m, &target.device_kind, &parsed.part));
        if is_borrowed {
            borrowed_rows.push((
                row.name.clone(),
                row.measured_on.clone().unwrap_or_default(),
            ));
        } else {
            native_rows += 1;
        }

        if row.name == "clockMHz"
            && let Some(json_mhz) = row.number
        {
            // Match operating-point semantics: an under-load clock measurement reconciles against
            // `loaded_clock_hz`; nominal/boost clocks reconcile against `clock_hz`.
            let is_under_load = row.note.to_ascii_lowercase().contains("under load")
                || row.source_loc.to_ascii_lowercase().contains("under load");
            let cat_hz_opt = if is_under_load {
                target.loaded_clock_hz().or(target.clock_hz)
            } else {
                target.clock_hz
            };
            if let Some(cat_hz) = cat_hz_opt {
                let cat_mhz = cat_hz / 1e6;
                if (json_mhz - cat_mhz).abs() > 1.0 {
                    conflicts.push(FactConflict {
                        field: "clockMHz".into(),
                        json_value: json_mhz,
                        catalog_value: cat_mhz,
                        measured_on: row.measured_on.clone(),
                        reason: if is_borrowed {
                            "simulator JSON clock is borrowed from another SKU; native catalog capture stands".into()
                        } else {
                            "simulator JSON clock differs from catalog target clock".into()
                        },
                    });
                }
            }
        }

        if row.name == "maxClusterCtas"
            && let Some(json_ctas) = row.number
            && (json_ctas as i64) > arch.legality.portable_max_cluster_ctas
        {
            conflicts.push(FactConflict {
                field: "maxClusterCtas".into(),
                json_value: json_ctas,
                catalog_value: arch.legality.portable_max_cluster_ctas as f64,
                measured_on: row.measured_on.clone(),
                reason: "simulator JSON records nonportable cluster limit; portable launch legality stays bounded".into(),
            });
        }
    }

    if let (Some(json_sms), Some(cat_sms)) = (parsed.sms, target.multiprocessors)
        && json_sms != cat_sms
    {
        conflicts.push(FactConflict {
            field: "sms".into(),
            json_value: f64::from(json_sms.get()),
            catalog_value: f64::from(cat_sms.get()),
            measured_on: None,
            reason: "SM count differs between simulator JSON and catalog".into(),
        });
    }

    Ok(ReconcileReport {
        sku_id: expected_sku,
        target_isa: isa.to_string(),
        target_generation: target.generation,
        target_device_kind: target.device_kind,
        json_part: parsed.part,
        native_rows,
        kind_counts,
        row_kinds,
        borrowed_rows,
        conflicts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_all_six_provenance_kinds_and_flags_b300_borrowed_rows() {
        let sample = r#"{
            "part": "b300",
            "sms": 148,
            "smsps": 4,
            "clockMHz": 1965,
            "facts": [
                {"name": "target", "value": "sm_103a", "kind": "documented", "measuredOn": null, "role": "engine", "source": {"ref": "ptx", "loc": "sm_103a"}},
                {"name": "clockMHz", "number": 1965, "kind": "published", "measuredOn": "B200", "role": "engine", "source": {"ref": "nvidia", "loc": "b200"}},
                {"name": "maxClusterCtas", "number": 16, "kind": "documented", "measuredOn": null, "role": "engine", "source": {"ref": "cuda", "loc": "nonportable"}},
                {"name": "tma.issueBytesPerSec", "number": 259600000000, "kind": "measured", "measuredOn": "H200", "role": "engine", "source": {"ref": "meas-h200", "loc": ""}},
                {"name": "tmem.columns", "number": 512, "kind": "encoded", "measuredOn": null, "role": "isa", "source": {"ref": "ptx", "loc": "tcgen05"}},
                {"name": "l2.bandwidth", "number": 8000000000000, "kind": "inferred", "measuredOn": null, "role": "engine", "source": {"ref": "est", "loc": ""}},
                {"name": "pipe.drainCycles", "number": 12, "kind": "simulator", "measuredOn": null, "role": "sim", "source": {"ref": "sim", "loc": ""}}
            ]
        }"#;
        let rep = reconcile_facts_json(sample, "b300", "sm_103a").unwrap();
        assert_eq!(rep.sku_id, "b300");
        assert_eq!(rep.target_isa, "sm_103a");
        assert_eq!(rep.borrowed_rows.len(), 2);
        assert_eq!(rep.conflicts.len(), 2);
        assert!(rep.conflicts.iter().any(|c| c.field == "clockMHz" && c.catalog_value == 2032.0));
        assert!(rep.conflicts.iter().any(|c| c.field == "maxClusterCtas" && c.catalog_value == 8.0));
        assert_eq!(rep.kind_counts.get("documented"), Some(&2));
        for kind in ["encoded", "inferred", "measured", "published", "simulator"] {
            assert_eq!(rep.kind_counts.get(kind), Some(&1), "missing kind {kind}");
        }
        assert!(rep.row_kinds.iter().any(|(n, k)| n == "clockMHz" && k == "published"));

        let bad = r#"{"part": "b300", "facts": [{"name": "x", "number": 1, "kind": "bogus"}]}"#;
        assert!(parse_facts_json(bad).is_err());
    }

    #[test]
    fn h100_pcie_reconciles_against_h100_pcie_sku_without_false_sxm_conflict() {
        let pcie = r#"{
            "part": "h100-pcie",
            "sms": 114,
            "smsps": 4,
            "clockMHz": 1755,
            "facts": [
                {"name": "target", "value": "sm_90a", "kind": "documented", "measuredOn": null, "role": "engine", "source": {"ref": "ptx", "loc": "sm_90a"}},
                {"name": "clockMHz", "number": 1755, "kind": "measured", "measuredOn": null, "role": "engine", "source": {"ref": "cuda", "loc": ""}},
                {"name": "sms", "number": 114, "kind": "measured", "measuredOn": null, "role": "engine", "source": {"ref": "cuda", "loc": ""}}
            ]
        }"#;
        let ok = reconcile_facts_json(pcie, "h100-pcie", "sm_90a").unwrap();
        assert!(ok.conflicts.is_empty(), "expected 0 conflicts on matching H100 PCIe SKU: {:?}", ok.conflicts);
        assert_eq!(ok.target_device_kind, "NVIDIA H100 PCIe");

        // Reconciling h100-pcie against H100 SXM or sm_90 (no 'a') MUST fail loudly!
        assert!(matches!(
            reconcile_facts_json(pcie, "h100", "sm_90a"),
            Err(FactsError::SkuMismatch { .. })
        ));
        assert!(matches!(
            reconcile_facts_json(pcie, "h100-pcie", "sm_90"),
            Err(FactsError::SkuMismatch { .. })
        ));
    }

    #[test]
    fn rtxpro6000_under_load_clock_reconciles_against_loaded_clock_operating_point() {
        let rtx = r#"{
            "part": "rtxpro6000",
            "sms": 188,
            "smsps": 4,
            "clockMHz": 2377,
            "facts": [
                {"name": "target", "value": "sm_120a", "kind": "documented", "measuredOn": null, "role": "engine", "source": {"ref": "ptx-isa-9.4", "loc": "sm_120a"}},
                {"name": "clockMHz", "number": 2377, "kind": "measured", "measuredOn": null, "role": "engine", "source": {"ref": "cuda-smi", "loc": "sm_clock_mhz=2377 under load"}, "note": "operating point: under load"},
                {"name": "maxClusterCtas", "number": 8, "kind": "documented", "measuredOn": null, "role": "engine", "source": {"ref": "blackwell-tuning", "loc": "portable cluster size 8"}}
            ]
        }"#;
        let rep = reconcile_facts_json(rtx, "rtxpro6000", "sm_120a").unwrap();
        assert!(rep.conflicts.is_empty(), "expected 0 conflicts for matched under-load operating point: {:?}", rep.conflicts);
        assert_eq!(rep.kind_counts.get("measured"), Some(&1));
        let sku = target_by_sku("rtxpro6000", "sm_120a").unwrap();
        assert_eq!(sku.clock_hz, Some(2617e6));
        assert_eq!(sku.loaded_clock_hz(), Some(2377e6));
    }

    #[test]
    fn a_stated_sm_count_is_a_positive_whole_u32_or_the_document_is_invalid() {
        for stated in [r#""148""#, "true", "0", "148.5", "-1", "4294967296"] {
            let doc = format!(r#"{{"part": "b300", "sms": {stated}}}"#);
            assert!(matches!(parse_facts_json(&doc), Err(FactsError::InvalidJson(_))), "sms {stated}");
        }
        let counted = parse_facts_json(r#"{"part": "b300", "sms": 148}"#).unwrap();
        assert_eq!(counted.sms, NonZeroU32::new(148));
        for unstated in [r#"{"part": "b300"}"#, r#"{"part": "b300", "sms": null}"#] {
            assert_eq!(parse_facts_json(unstated).unwrap().sms, None, "{unstated}");
        }
    }

    #[test]
    fn parses_pipe_specs_and_derives_b300_measured_rates_from_pinned_facts() {
        assert_eq!(
            parse_pipe_spec("xu, every 4, latency 14"),
            Some(PipeSpec {
                pipe: "xu".into(),
                interval: 4,
                latency: 14,
            })
        );
        assert_eq!(parse_pipe_spec("xu, every 0, latency 14"), None);
        assert_eq!(parse_pipe_spec("not a pipe spec"), None);

        let b300 = crate::catalog::pinned_facts_for("b300").expect("pinned b300 facts");
        assert_eq!(b300.clock_mhz, Some(2032.0));
        assert_eq!(b300.exponentials_per_clock(), Some(32.0));
        assert_eq!(b300.vector_per_clock(), Some(256.0));
        assert_eq!(b300.integer_per_clock(), Some(64.0));
        assert_eq!(b300.integer_multiply_adds_per_clock(), Some(64.0));
        assert_eq!(b300.pipes.get("MUFU.EX2").map(|p| (p.interval, p.latency)), Some((4, 14)));
        assert_eq!(b300.pipes.get("MUFU.EX2.F16x2").map(|p| (p.interval, p.latency)), Some((8, 18)));
        assert_eq!(b300.sync_mbarrier_latency, Some(63));
        assert_eq!(b300.sync_cluster_mbarrier_latency, Some(332));
        assert_eq!(b300.sync_fence_acq_rel_sys, Some(3940));
        assert_eq!(b300.sync_atom_acq_rel_gpu, Some(1021));
        assert_eq!(b300.cluster_limits(), (8, 16));

        let a100 = crate::catalog::pinned_facts_for("a100-40").expect("pinned a100-40 facts");
        assert_eq!(a100.vector_per_clock(), Some(128.0));
        assert_eq!(a100.exponentials_per_clock(), Some(16.0));
        assert!(!a100.tensor_flop_rates().contains_key("8bit"));
        assert_eq!(a100.tensor_flop_rates().get("16bit"), Some(&2048));
        assert_eq!(a100.tensor_flop_rates().get("tf32"), Some(&1024));
    }
}
