//! Deterministic, pure-safe multi-thread PTX behavioral evaluator for Stage 4 `rows` witnesses
//! (`#[cfg(test)]` only, `#![forbid(unsafe_code)]`).
//!
//! Executes emitted PTX across warps/threads with:
//! - exact global buffer bounds checking (catches out-of-bounds / negative-index dereferences),
//! - strict per-byte SMEM cross-lane memory-ordering checking (catches missing `bar.warp.sync` /
//!   `bar.sync` on RAW/WAR/WAW hazards across lanes, including single-warp CTAs),
//! - exact IEEE `f32`, `bf16`, `f16`, OCP `e4m3fn`, and Blackwell `e2m1` conversions,
//! - per-label hit counts (verifies real Sinkhorn checkpointing vs quadratic recomputation).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::codegen::tma::TmaSwizzle;

const SMEM_BASE: u32 = 0x1000_0000;
const GMEM_STRIDE: u64 = 0x0100_0000;
const GMEM_BASE: u64 = 0x2000_0000;
const TMA_BASE: u64 = 0x7000_0000;

pub fn f32_to_bf16(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7fc0;
    }
    let b = x.to_bits();
    let lsb = (b >> 16) & 1;
    (b.wrapping_add(0x7fff).wrapping_add(lsb) >> 16) as u16
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

pub fn e4m3fn_to_f32(code: u8) -> f32 {
    let sign = if (code & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let mag = code & 0x7f;
    if mag == 0x7f {
        return f32::NAN;
    }
    let exp = (mag >> 3) as i32;
    let man = (mag & 7) as f32;
    let val = if exp == 0 {
        man * 2.0f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * val
}

pub fn f32_to_e4m3fn_satfinite(x: f32) -> u8 {
    let sign = ((x.to_bits() >> 31) as u8) << 7;
    if x.is_nan() {
        return sign | 0x7f;
    }
    let ax = x.abs();
    if ax >= 448.0 {
        return sign | 0x7e;
    }
    let mut best_c = 0u8;
    let mut best_d = f32::INFINITY;
    for c in 0u8..=0x7e {
        let v = e4m3fn_to_f32(c);
        let d = (ax - v).abs();
        if d < best_d || (d == best_d && (c & 1) == 0 && (best_c & 1) == 1) {
            best_d = d;
            best_c = c;
        }
    }
    sign | best_c
}

pub fn f32_to_e2m1_satfinite(x: f32) -> u8 {
    const MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = ((x.to_bits() >> 31) as u8) << 3;
    if x.is_nan() {
        return 0;
    }
    let ax = x.abs();
    if ax >= 6.0 {
        return sign | 7;
    }
    let mut best_c = 0u8;
    let mut best_d = f32::INFINITY;
    for (i, &v) in MAGS.iter().enumerate() {
        let c = i as u8;
        let d = (ax - v).abs();
        if d < best_d || (d == best_d && (c & 1) == 0 && (best_c & 1) == 1) {
            best_d = d;
            best_c = c;
        }
    }
    sign | best_c
}

pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 255 {
        return if mant != 0 { sign | 0x7e00 } else { sign | 0x7c00 };
    }
    let h_exp = exp - 127 + 15;
    if h_exp >= 31 {
        return sign | 0x7c00;
    }
    if h_exp <= 0 {
        // In units of 2^-24, which a float has all digits for.
        return sign | (x.abs() * 2.0f32.powi(24)).round_ties_even() as u16;
    }
    let lsb = (mant >> 13) & 1;
    let rounded = mant + 0x0fff + lsb;
    if rounded >= 0x80_0000 {
        let ne = h_exp + 1;
        return if ne >= 31 {
            sign | 0x7c00
        } else {
            sign | ((ne as u16) << 10)
        };
    }
    sign | ((h_exp as u16) << 10) | ((rounded >> 13) as u16)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * 2.0f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return if mant != 0 {
            f32::NAN
        } else if sign != 0 {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    let f_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[derive(Debug, Clone)]
pub enum ParamVal {
    Buf(usize),
    /// A buffer without its first bytes, this many, which are not the kernel's to touch.
    BufFrom(usize, usize),
    U32(u32),
    F32(f32),
    Tma2d {
        buf: usize,
        rows: u32,
        cols: u32,
        box_rows: u32,
        box_cols: u32,
        elem_bytes: u32,
    },
    Tma3d {
        buf: usize,
        batches: u32,
        rows: u32,
        cols: u32,
        box_rows: u32,
        box_cols: u32,
        elem_bytes: u32,
    },
    /// A tensor map whose tiles arrive swizzled, for kernels that read them with `ldmatrix`. The tensor cores
    /// here read plain tiles whatever their descriptors say.
    Swizzled(Box<ParamVal>, TmaSwizzle),
}

pub fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn read_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

pub fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

pub fn read_bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
        .collect()
}

pub fn s32_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn read_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

pub struct EvalResult {
    pub buffers: Vec<Vec<u8>>,
    pub label_hits: HashMap<String, usize>,
    /// Per-mbarrier (offset relative to `SMEM_BASE`) sorted set of thread IDs that ever polled
    /// `mbarrier.try_wait.parity` on that barrier.
    pub mbar_wait_tids: HashMap<u32, Vec<usize>>,
}

#[derive(Debug, Clone, Copy)]
struct Tma2dDesc {
    buf: usize,
    batches: u32,
    rows: u32,
    cols: u32,
    box_rows: u32,
    box_cols: u32,
    elem_bytes: u32,
    swizzle: TmaSwizzle,
}

#[derive(Debug, Default)]
struct MbarState {
    init_count: u32,
    pending_arrivals: u32,
    pending_tx: u32,
    phase: u32,
    wait_tids: BTreeSet<usize>,
}

impl MbarState {
    fn maybe_complete(&mut self, smem: &mut Smem) {
        if self.pending_arrivals == 0 && self.pending_tx == 0 {
            self.phase ^= 1;
            self.pending_arrivals = self.init_count;
            smem.cta_barrier();
        }
    }
}

#[derive(Debug, Default)]
struct AsyncState {
    mbars: HashMap<u32, MbarState>,
    tmem_cols: usize,
    tmem: Vec<f32>,
}

#[derive(Debug, Clone)]
struct Inst {
    pred: Option<(String, bool)>, // (pred_reg, negated)
    op: String,
    args: Vec<String>,
}

struct ParsedKernel {
    insts: Vec<Inst>,
    labels: HashMap<String, usize>,
    pc_labels: HashMap<usize, Vec<String>>,
}

fn split_top_level_args(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '{' | '[' => depth += 1,
            '}' | ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                let tok = s[start..i].trim();
                if !tok.is_empty() {
                    out.push(tok.to_string());
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

fn parse_ptx(ptx: &str) -> ParsedKernel {
    let mut in_body = false;
    let mut insts = Vec::new();
    let mut labels = HashMap::new();
    let mut pc_labels: HashMap<usize, Vec<String>> = HashMap::new();

    for raw in ptx.lines() {
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if !in_body {
            if line == "{" {
                in_body = true;
            }
            continue;
        }
        if line == "}" {
            break;
        }
        if line.starts_with('.') {
            continue;
        }
        for raw_piece in line.split(';') {
            let mut piece = raw_piece.trim();
            while let Some(idx) = piece.find(':') {
                let prefix = piece[..idx].trim();
                let next_is_colon = piece.as_bytes().get(idx + 1) == Some(&b':');
                if !next_is_colon
                    && !prefix.is_empty()
                    && !prefix.contains(char::is_whitespace)
                    && !prefix.contains('.')
                    && !prefix.starts_with('@')
                {
                    let pc = insts.len();
                    labels.insert(prefix.to_string(), pc);
                    pc_labels.entry(pc).or_default().push(prefix.to_string());
                    piece = piece[idx + 1..].trim();
                } else {
                    break;
                }
            }
            if piece.is_empty() {
                continue;
            }
            let (pred, rest) = if let Some(after_at) = piece.strip_prefix('@') {
                let (neg, after_bang) = match after_at.strip_prefix('!') {
                    Some(r) => (true, r),
                    None => (false, after_at),
                };
                let mut parts = after_bang.splitn(2, char::is_whitespace);
                let preg = parts.next().unwrap().trim().to_string();
                let body = parts.next().unwrap_or("").trim();
                (Some((preg, neg)), body)
            } else {
                (None, piece)
            };
            let mut parts = rest.splitn(2, char::is_whitespace);
            let op = parts.next().unwrap().trim().to_string();
            let args = match parts.next() {
                Some(a) => split_top_level_args(a),
                None => Vec::new(),
            };
            insts.push(Inst { pred, op, args });
        }
    }
    ParsedKernel {
        insts,
        labels,
        pc_labels,
    }
}

fn eval_mem_addr(s: &str, st: &ThreadState, t: u32, cx: u32, cy: u32, nx: u32) -> u64 {
    let inner = strip_brackets(s);
    if let Some((base, off)) = inner.split_once('+') {
        st.get(base.trim(), t, cx, cy, nx)
            .wrapping_add(st.get(off.trim(), t, cx, cy, nx))
    } else {
        st.get(inner, t, cx, cy, nx)
    }
}

fn strip_brackets(s: &str) -> &str {
    s.trim()
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .unwrap_or(s.trim())
        .trim()
}

fn strip_braces(s: &str) -> Vec<String> {
    let inner = s
        .trim()
        .strip_prefix('{')
        .and_then(|r| r.strip_suffix('}'))
        .unwrap_or(s.trim());
    split_top_level_args(inner)
}

#[derive(Default)]
struct ThreadState {
    regs: HashMap<String, u64>,
    pc: usize,
    done: bool,
}

impl ThreadState {
    fn get(&self, tok: &str, tid: u32, ctaid_x: u32, ctaid_y: u32, nctaid_x: u32) -> u64 {
        let t = tok.trim();
        if let Some(hex) = t.strip_prefix("0f") {
            return u32::from_str_radix(hex, 16)
                .unwrap_or_else(|e| panic!("bad hex float {t}: {e}")) as u64;
        }
        if let Some(hex) = t.strip_prefix("0x") {
            return u64::from_str_radix(hex, 16)
                .unwrap_or_else(|e| panic!("bad hex int {t}: {e}"));
        }
        match t {
            "%tid.x" => tid as u64,
            "%ctaid.x" => ctaid_x as u64,
            "%ctaid.y" => ctaid_y as u64,
            "%nctaid.x" => nctaid_x as u64,
            _ if t.starts_with("smem_") => SMEM_BASE as u64,
            _ if t.starts_with('%') => *self
                .regs
                .get(t)
                .unwrap_or_else(|| panic!("uninitialized register {t}")),
            _ => t
                .parse::<u64>()
                .or_else(|_| t.parse::<i64>().map(|v| v as u64))
                .unwrap_or_else(|e| panic!("bad immediate {t}: {e}")),
        }
    }

    fn get_f32(&self, tok: &str, tid: u32, ctaid_x: u32, ctaid_y: u32, nctaid_x: u32) -> f32 {
        f32::from_bits(self.get(tok, tid, ctaid_x, ctaid_y, nctaid_x) as u32)
    }

    fn set(&mut self, reg: &str, val: u64) {
        self.regs.insert(reg.trim().to_string(), val);
    }

    fn set_f32(&mut self, reg: &str, val: f32) {
        self.set(reg, val.to_bits() as u64);
    }
}

struct Gmem {
    bufs: Vec<Vec<u8>>,
    /// Where in each buffer the kernel's part starts.
    first: Vec<usize>,
}

impl Gmem {
    fn addr_of(&self, idx: usize) -> u64 {
        GMEM_BASE + (idx as u64) * GMEM_STRIDE
    }

    fn locate(&self, addr: u64, len: usize) -> (usize, usize) {
        assert!(
            addr >= GMEM_BASE,
            "out-of-bounds global access below base: {addr:#x}"
        );
        let rel = addr - GMEM_BASE;
        let idx = (rel / GMEM_STRIDE) as usize;
        let off = (rel % GMEM_STRIDE) as usize;
        let buf = self
            .bufs
            .get(idx)
            .unwrap_or_else(|| panic!("out-of-bounds global buffer index {idx} at {addr:#x}"));
        assert!(
            off >= self.first[idx] && off.checked_add(len).is_some_and(|e| e <= buf.len()),
            "out-of-bounds global access in buffer {idx}: off={off} len={len} cap={}",
            buf.len()
        );
        (idx, off)
    }

    fn read(&self, addr: u64, len: usize) -> &[u8] {
        let (idx, off) = self.locate(addr, len);
        &self.bufs[idx][off..off + len]
    }

    fn write(&mut self, addr: u64, data: &[u8]) {
        let (idx, off) = self.locate(addr, data.len());
        self.bufs[idx][off..off + data.len()].copy_from_slice(data);
    }
}

struct Smem {
    bytes: Vec<u8>,
    /// Last writer thread since last ordering barrier covering that thread.
    writer: Vec<Option<usize>>,
    /// Reader threads since last ordering barrier covering each reader.
    readers: Vec<Vec<usize>>,
}

impl Smem {
    fn new(size: usize) -> Self {
        Self {
            bytes: vec![0u8; size],
            writer: vec![None; size],
            readers: vec![Vec::new(); size],
        }
    }

    fn check_off(&self, addr: u32, len: usize) -> usize {
        assert!(
            addr >= SMEM_BASE,
            "out-of-bounds shared access below base: {addr:#x}"
        );
        let off = (addr - SMEM_BASE) as usize;
        assert!(
            off.checked_add(len).is_some_and(|e| e <= self.bytes.len()),
            "out-of-bounds shared access: off={off} len={len} cap={}",
            self.bytes.len()
        );
        off
    }

    fn read(&mut self, tid: usize, addr: u32, len: usize) -> Vec<u8> {
        let off = self.check_off(addr, len);
        for b in off..off + len {
            if let Some(w) = self.writer[b] {
                assert_eq!(
                    w, tid,
                    "unordered cross-lane SMEM RAW hazard at byte {b}: writer tid={w}, reader tid={tid} (missing bar.warp.sync / bar.sync)"
                );
            }
            if !self.readers[b].contains(&tid) {
                self.readers[b].push(tid);
            }
        }
        self.bytes[off..off + len].to_vec()
    }

    fn write(&mut self, tid: usize, addr: u32, data: &[u8]) {
        let off = self.check_off(addr, data.len());
        for (i, &byte) in data.iter().enumerate() {
            let b = off + i;
            for &r in &self.readers[b] {
                assert_eq!(
                    r, tid,
                    "unordered cross-lane SMEM WAR hazard at byte {b}: reader tid={r}, writer tid={tid} (missing bar.warp.sync / bar.sync)"
                );
            }
            if let Some(w) = self.writer[b] {
                assert_eq!(
                    w, tid,
                    "unordered cross-lane SMEM WAW hazard at byte {b}: writer tid={w} vs tid={tid}"
                );
            }
            self.writer[b] = Some(tid);
            self.bytes[b] = byte;
        }
    }

    fn atomic_add_u32(&mut self, addr: u32, delta: u32) -> u32 {
        let off = self.check_off(addr, 4);
        let cur = u32::from_le_bytes([
            self.bytes[off],
            self.bytes[off + 1],
            self.bytes[off + 2],
            self.bytes[off + 3],
        ]);
        let next = cur.wrapping_add(delta);
        self.bytes[off..off + 4].copy_from_slice(&next.to_le_bytes());
        cur
    }

    /// What the threads `among` did so far comes before whatever is next.
    fn barrier(&mut self, among: impl Fn(usize) -> bool) {
        for (w, rs) in self.writer.iter_mut().zip(self.readers.iter_mut()) {
            *w = w.filter(|&writer| !among(writer));
            rs.retain(|&reader| !among(reader));
        }
    }

    fn cta_barrier(&mut self) {
        self.writer.fill(None);
        for r in &mut self.readers {
            r.clear();
        }
    }
}

/// Runs `ptx_text` across `grid = [gx, gy, 1]` CTAs of `threads` threads with `smem_bytes`
/// shared memory, returning updated global buffers, per-label entry counts, and mbarrier wait sets.
pub fn run_ptx_grid(
    ptx_text: &str,
    grid: [u32; 2],
    threads: u32,
    smem_bytes: u32,
    params: &[(&str, ParamVal)],
    buffers: Vec<Vec<u8>>,
) -> EvalResult {
    run_ptx_grid_3d_with_opts(ptx_text, [grid[0], grid[1], 1], threads, smem_bytes, params, buffers, false)
}

/// Runs `ptx_text` across a 3D `grid = [gx, gy, gz]` of CTAs (`threads` threads, `smem_bytes`).
pub fn run_ptx_grid_3d(
    ptx_text: &str,
    grid: [u32; 3],
    threads: u32,
    smem_bytes: u32,
    params: &[(&str, ParamVal)],
    buffers: Vec<Vec<u8>>,
) -> EvalResult {
    run_ptx_grid_3d_with_opts(ptx_text, grid, threads, smem_bytes, params, buffers, false)
}

/// Variant of `run_ptx_grid` supporting adversarial warp scheduling (`delay_non_issuing_prod_warps`:
/// after warpgroup 0 completes `setmaxnreg.dec`, delays `tid 1..127` until `tid 0` and all consumer
/// warpgroups finish, exposing recycled empty-barrier parity races).
pub fn run_ptx_grid_with_opts(
    ptx_text: &str,
    grid: [u32; 2],
    threads: u32,
    smem_bytes: u32,
    params: &[(&str, ParamVal)],
    buffers: Vec<Vec<u8>>,
    delay_non_issuing_prod_warps: bool,
) -> EvalResult {
    run_ptx_grid_3d_with_opts(
        ptx_text,
        [grid[0], grid[1], 1],
        threads,
        smem_bytes,
        params,
        buffers,
        delay_non_issuing_prod_warps,
    )
}

fn run_ptx_grid_3d_with_opts(
    ptx_text: &str,
    grid: [u32; 3],
    threads: u32,
    smem_bytes: u32,
    params: &[(&str, ParamVal)],
    buffers: Vec<Vec<u8>>,
    delay_non_issuing_prod_warps: bool,
) -> EvalResult {
    let parsed = parse_ptx(ptx_text);
    let mut gmem = Gmem { first: vec![0; buffers.len()], bufs: buffers };
    let mut param_map: HashMap<String, u64> = HashMap::new();
    let mut tma_maps: HashMap<u64, Tma2dDesc> = HashMap::new();
    for (idx, (name, val)) in params.iter().enumerate() {
        let (val, explicit_swizzle) = match val {
            ParamVal::Swizzled(map, swizzle) => (map.as_ref(), Some(*swizzle)),
            plain => (plain, None),
        };
        let default_swizzle = |box_cols: u32, elem_bytes: u32| match box_cols * elem_bytes {
            128 => TmaSwizzle::B128,
            64 => TmaSwizzle::B64,
            32 => TmaSwizzle::B32,
            _ => TmaSwizzle::None,
        };
        let bits = match *val {
            ParamVal::Swizzled(..) => panic!("`{name}` is swizzled twice"),
            ParamVal::Buf(b) => gmem.addr_of(b),
            ParamVal::BufFrom(b, first) => {
                gmem.first[b] = first;
                gmem.addr_of(b) + first as u64
            }
            ParamVal::U32(v) => v as u64,
            ParamVal::F32(v) => v.to_bits() as u64,
            ParamVal::Tma2d {
                buf,
                rows,
                cols,
                box_rows,
                box_cols,
                elem_bytes,
            } => {
                let handle = TMA_BASE + (idx as u64) * 64;
                let swizzle = explicit_swizzle.unwrap_or_else(|| default_swizzle(box_cols, elem_bytes));
                tma_maps.insert(
                    handle,
                    Tma2dDesc {
                        buf,
                        batches: 1,
                        rows,
                        cols,
                        box_rows,
                        box_cols,
                        elem_bytes,
                        swizzle,
                    },
                );
                handle
            }
            ParamVal::Tma3d {
                buf,
                batches,
                rows,
                cols,
                box_rows,
                box_cols,
                elem_bytes,
            } => {
                let handle = TMA_BASE + (idx as u64) * 64;
                let swizzle = explicit_swizzle.unwrap_or_else(|| default_swizzle(box_cols, elem_bytes));
                tma_maps.insert(
                    handle,
                    Tma2dDesc {
                        buf,
                        batches,
                        rows,
                        cols,
                        box_rows,
                        box_cols,
                        elem_bytes,
                        swizzle,
                    },
                );
                handle
            }
        };
        param_map.insert((*name).to_string(), bits);
    }

    let mut label_hits: HashMap<String, usize> = HashMap::new();
    let mut mbar_wait_tids: HashMap<u32, BTreeSet<usize>> = HashMap::new();
    let n_threads = threads as usize;
    let n_warps = n_threads / 32;
    let n_wgs = n_threads / 128;

    for cz in 0..grid[2] {
    for cy in 0..grid[1] {
        for cx in 0..grid[0] {
            let mut smem = Smem::new(smem_bytes as usize);
            let mut astate = AsyncState::default();
            let mut states: Vec<ThreadState> = (0..n_threads)
                .map(|_| {
                    let mut st = ThreadState::default();
                    st.set("%ctaid.z", cz as u64);
                    st.set("%nctaid.y", grid[1] as u64);
                    st.set("%nctaid.z", grid[2] as u64);
                    st
                })
                .collect();
            let mut steps = 0usize;
            let mut prod_dec_passed = false;
            let mut delayed_released = !delay_non_issuing_prod_warps;

            loop {
                if states.iter().all(|s| s.done) {
                    break;
                }
                steps += 1;
                assert!(
                    steps < 2_000_000,
                    "PTX evaluator exceeded step budget (possible barrier divergence or infinite loop)"
                );

                // Advance every eligible thread until it hits a collective sync, a blocked mbarrier
                // try_wait, or finishes.
                let mut progressed = false;
                for (tid, st) in states.iter_mut().enumerate() {
                    if !delayed_released && prod_dec_passed && (1..128).contains(&tid) {
                        continue;
                    }
                    while !st.done {
                        let pc = st.pc;
                        if tid == 0
                            && let Some(lbls) = parsed.pc_labels.get(&pc)
                        {
                            for lbl in lbls {
                                *label_hits.entry(lbl.clone()).or_insert(0) += 1;
                            }
                        }
                        let inst = &parsed.insts[pc];
                        if inst.op == "bar.sync"
                            || inst.op == "bar.warp.sync"
                            || inst.op.starts_with("shfl.sync.")
                            || inst.op == "vote.sync.ballot.b32"
                            || inst.op.starts_with("ldmatrix.sync.")
                            || inst.op.starts_with("mma.sync.")
                            || inst.op.starts_with("setmaxnreg.")
                            || inst.op.starts_with("wgmma.mma_async.")
                            || inst.op.starts_with("tcgen05.alloc.")
                            || inst.op.starts_with("tcgen05.dealloc.")
                            || inst.op.starts_with("tcgen05.ld.")
                            || inst.op.starts_with("tcgen05.st.")
                        {
                            break;
                        }
                        let active = match &inst.pred {
                            None => true,
                            Some((preg, neg)) => {
                                let v = st.get(preg, tid as u32, cx, cy, grid[0]) != 0;
                                if *neg { !v } else { v }
                            }
                        };
                        if !active {
                            progressed = true;
                            st.pc += 1;
                            continue;
                        }
                        if inst.op.starts_with("mbarrier.try_wait.parity.") {
                            let addr = eval_mem_addr(&inst.args[1], st, tid as u32, cx, cy, grid[0])
                                as u32;
                            let par = st.get(&inst.args[2], tid as u32, cx, cy, grid[0]) as u32;
                            let mb = astate
                                .mbars
                                .get_mut(&addr)
                                .unwrap_or_else(|| panic!("try_wait on uninitialized mbarrier {addr:#x}"));
                            mb.wait_tids.insert(tid);
                            let ready = mb.phase != (par & 1);
                            if !ready {
                                break;
                            }
                            st.set(&inst.args[0], 1);
                            st.pc += 1;
                            progressed = true;
                            continue;
                        }
                        progressed = true;
                        exec_scalar(
                            inst,
                            st,
                            tid,
                            cx,
                            cy,
                            grid[0],
                            &param_map,
                            &tma_maps,
                            &parsed.labels,
                            &mut gmem,
                            &mut smem,
                            &mut astate,
                        );
                    }
                }

                if states.iter().all(|s| s.done) {
                    break;
                }

                // Resolve warpgroup-level syncs (`setmaxnreg.*`, `wgmma.mma_async.*`).
                let mut wg_resolved = false;
                for wg in 0..n_wgs {
                    let lo = wg * 128;
                    let hi = lo + 128;
                    if states[lo..hi].iter().all(|s| !s.done) {
                        let pc0 = states[lo].pc;
                        if states[lo..hi].iter().all(|s| s.pc == pc0) {
                            let inst = &parsed.insts[pc0];
                            if inst.op.starts_with("setmaxnreg.") {
                                if wg == 0 && inst.op.starts_with("setmaxnreg.dec.") {
                                    prod_dec_passed = true;
                                }
                                for s in &mut states[lo..hi] {
                                    s.pc += 1;
                                }
                                wg_resolved = true;
                            } else if inst.op.starts_with("wgmma.mma_async.") {
                                let acc_regs = strip_braces(&inst.args[0]);
                                let n_cols = acc_regs.len() * 2;
                                let is_f16 = inst.op.contains(".f16.f16");
                                let is_rs = inst.args[1].trim_start().starts_with('{');
                                let mut a_mat = vec![0.0f32; 64 * 16];
                                if is_rs {
                                    let a_regs = strip_braces(&inst.args[1]);
                                    assert_eq!(a_regs.len(), 4, "wgmma RS mode requires 4 A regs");
                                    for t in 0..128 {
                                        let w4 = t / 32;
                                        let ln = t % 32;
                                        let grp = ln / 4;
                                        let cl = ln % 4;
                                        let r0 = w4 * 16 + grp;
                                        let r1 = r0 + 8;
                                        let st = &states[lo + t];
                                        let tid_u = (lo + t) as u32;
                                        for (idx, &(row, kbase)) in [
                                            (r0, cl * 2),
                                            (r1, cl * 2),
                                            (r0, 8 + cl * 2),
                                            (r1, 8 + cl * 2),
                                        ]
                                        .iter()
                                        .enumerate()
                                        {
                                            let w = st.get(&a_regs[idx], tid_u, cx, cy, grid[0]) as u32;
                                            let lo_h = (w & 0xffff) as u16;
                                            let hi_h = (w >> 16) as u16;
                                            a_mat[row * 16 + kbase] = if is_f16 { f16_to_f32(lo_h) } else { bf16_to_f32(lo_h) };
                                            a_mat[row * 16 + kbase + 1] = if is_f16 { f16_to_f32(hi_h) } else { bf16_to_f32(hi_h) };
                                        }
                                    }
                                } else {
                                    let da = states[lo].get(&inst.args[1], lo as u32, cx, cy, grid[0]);
                                    let a_mn = inst.args.get(6).is_some_and(|s| s.trim() == "1");
                                    read_smem_mma_tile(
                                        &smem, &tma_maps, da, 64, a_mn, is_f16, &mut a_mat,
                                    );
                                }
                                let db = states[lo].get(&inst.args[2], lo as u32, cx, cy, grid[0]);
                                let b_mn_idx = if is_rs { 6 } else { 7 };
                                let b_mn = inst.args.get(b_mn_idx).is_some_and(|s| s.trim() == "1");
                                let mut b_mat = vec![0.0f32; n_cols * 16];
                                read_smem_mma_tile(
                                    &smem, &tma_maps, db, n_cols, b_mn, is_f16, &mut b_mat,
                                );
                                let n_groups = n_cols / 8;
                                for t in 0..128 {
                                    let w4 = t / 32;
                                    let ln = t % 32;
                                    let grp = ln / 4;
                                    let pr = (ln % 4) * 2;
                                    let r0 = w4 * 16 + grp;
                                    let r1 = r0 + 8;
                                    let st = &mut states[lo + t];
                                    let tid_u = (lo + t) as u32;
                                    for g in 0..n_groups {
                                        let c0 = g * 8 + pr;
                                        let c1 = c0 + 1;
                                        for (sub, r, c) in [
                                            (0usize, r0, c0),
                                            (1, r0, c1),
                                            (2, r1, c0),
                                            (3, r1, c1),
                                        ] {
                                            let rname = &acc_regs[g * 4 + sub];
                                            let mut acc = st.get_f32(rname, tid_u, cx, cy, grid[0]);
                                            for k in 0..16 {
                                                acc += a_mat[r * 16 + k] * b_mat[c * 16 + k];
                                            }
                                            st.set_f32(rname, acc);
                                        }
                                    }
                                    st.pc += 1;
                                }
                                wg_resolved = true;
                            }
                        }
                    }
                }
                if wg_resolved {
                    continue;
                }

                // Resolve warp-level syncs (`shfl.sync.bfly.b32`, `bar.warp.sync`, `ldmatrix`, `mma.sync`, `tcgen05.*`).
                let mut warp_resolved = false;
                for w in 0..n_warps {
                    let lo = w * 32;
                    let hi = lo + 32;
                    if states[lo..hi].iter().all(|s| !s.done) {
                        let pc0 = states[lo].pc;
                        if states[lo..hi].iter().all(|s| s.pc == pc0) {
                            let inst = &parsed.insts[pc0];
                            if inst.op == "bar.warp.sync" {
                                smem.barrier(|tid| tid / 32 == w);
                                for s in &mut states[lo..hi] {
                                    s.pc += 1;
                                }
                                warp_resolved = true;
                            } else if inst.op.starts_with("tcgen05.alloc.") {
                                let addr = eval_mem_addr(&inst.args[0], &states[lo], lo as u32, cx, cy, grid[0]) as u32;
                                let cols = states[lo].get(&inst.args[1], lo as u32, cx, cy, grid[0]) as usize;
                                astate.tmem_cols = cols;
                                astate.tmem = vec![0.0f32; 128 * cols];
                                smem.write(lo, addr, &0u32.to_le_bytes());
                                for s in &mut states[lo..hi] {
                                    s.pc += 1;
                                }
                                warp_resolved = true;
                            } else if inst.op.starts_with("tcgen05.dealloc.") {
                                assert!(astate.tmem_cols > 0, "tcgen05.dealloc without alloc");
                                astate.tmem_cols = 0;
                                astate.tmem.clear();
                                for s in &mut states[lo..hi] {
                                    s.pc += 1;
                                }
                                warp_resolved = true;
                            } else if inst.op.starts_with("tcgen05.ld.") {
                                let dsts = strip_braces(&inst.args[0]);
                                let width = dsts.len();
                                assert!(astate.tmem_cols > 0, "tcgen05.ld on unallocated TMEM");
                                for lane in 0..32 {
                                    let tid_u = (lo + lane) as u32;
                                    let tcol = eval_mem_addr(&inst.args[1], &states[lo + lane], tid_u, cx, cy, grid[0]) as u32;
                                    let row = (((tcol >> 21) & 0x3) * 32 + (lane as u32)) as usize;
                                    let col0 = (tcol & 0xFFFF) as usize;
                                    assert!(
                                        row < 128 && col0 + width <= astate.tmem_cols,
                                        "tcgen05.ld OOB: row={row} col={col0} width={width} cols={}",
                                        astate.tmem_cols
                                    );
                                    for (i, dreg) in dsts.iter().enumerate() {
                                        let v = astate.tmem[row * astate.tmem_cols + col0 + i];
                                        states[lo + lane].set_f32(dreg, v);
                                    }
                                    states[lo + lane].pc += 1;
                                }
                                warp_resolved = true;
                            } else if inst.op.starts_with("tcgen05.st.") {
                                let srcs = strip_braces(&inst.args[1]);
                                let width = srcs.len();
                                assert!(astate.tmem_cols > 0, "tcgen05.st on unallocated TMEM");
                                for lane in 0..32 {
                                    let tid_u = (lo + lane) as u32;
                                    let tcol = eval_mem_addr(&inst.args[0], &states[lo + lane], tid_u, cx, cy, grid[0]) as u32;
                                    let row = (((tcol >> 21) & 0x3) * 32 + (lane as u32)) as usize;
                                    let col0 = (tcol & 0xFFFF) as usize;
                                    assert!(
                                        row < 128 && col0 + width <= astate.tmem_cols,
                                        "tcgen05.st OOB: row={row} col={col0} width={width} cols={}",
                                        astate.tmem_cols
                                    );
                                    for (i, sreg) in srcs.iter().enumerate() {
                                        let bits = states[lo + lane].get(sreg, tid_u, cx, cy, grid[0]) as u32;
                                        astate.tmem[row * astate.tmem_cols + col0 + i] = f32::from_bits(bits);
                                    }
                                    states[lo + lane].pc += 1;
                                }
                                warp_resolved = true;
                            } else if inst.op == "vote.sync.ballot.b32" {
                                let mut mask = 0u32;
                                for lane in 0..32 {
                                    let p = states[lo + lane].get(
                                        &inst.args[1],
                                        (lo + lane) as u32,
                                        cx,
                                        cy,
                                        grid[0],
                                    ) != 0;
                                    if p {
                                        mask |= 1u32 << lane;
                                    }
                                }
                                for lane in 0..32 {
                                    states[lo + lane].set(&inst.args[0], mask as u64);
                                    states[lo + lane].pc += 1;
                                }
                                warp_resolved = true;
                            } else if inst.op == "shfl.sync.bfly.b32"
                                || inst.op == "shfl.sync.up.b32"
                                || inst.op == "shfl.sync.down.b32"
                                || inst.op == "shfl.sync.idx.b32"
                            {
                                let delta = states[lo].get(&inst.args[2], lo as u32, cx, cy, grid[0])
                                    as usize;
                                let vals: Vec<u64> = (0..32)
                                    .map(|lane| {
                                        states[lo + lane].get(
                                            &inst.args[1],
                                            (lo + lane) as u32,
                                            cx,
                                            cy,
                                            grid[0],
                                        )
                                    })
                                    .collect();
                                let is_up = inst.op == "shfl.sync.up.b32";
                                let is_down = inst.op == "shfl.sync.down.b32";
                                let is_idx = inst.op == "shfl.sync.idx.b32";
                                for lane in 0..32 {
                                    let peer = if is_up {
                                        if lane >= delta { lane - delta } else { lane }
                                    } else if is_down {
                                        if lane + delta < 32 { lane + delta } else { lane }
                                    } else if is_idx {
                                        delta.min(31)
                                    } else {
                                        lane ^ delta
                                    };
                                    states[lo + lane].set(&inst.args[0], vals[peer]);
                                    states[lo + lane].pc += 1;
                                }
                                warp_resolved = true;
                            } else if inst.op == "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
                                || inst.op == "ldmatrix.sync.aligned.m8n8.x2.shared.b16"
                                || inst.op == "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
                                || inst.op == "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16"
                            {
                                let n_mat = if inst.op.contains(".x4.") { 4usize } else { 2usize };
                                let is_trans = inst.op.contains(".trans.");
                                let dsts = strip_braces(&inst.args[0]);
                                assert_eq!(dsts.len(), n_mat);
                                let addrs: Vec<u32> = (0..(n_mat * 8))
                                    .map(|lane| {
                                        let a = eval_mem_addr(
                                            &inst.args[1],
                                            &states[lo + lane],
                                            (lo + lane) as u32,
                                            cx,
                                            cy,
                                            grid[0],
                                        ) as u32;
                                        assert_eq!(a % 16, 0, "unaligned ldmatrix at {a:#x}");
                                        a
                                    })
                                    .collect();
                                let mut raw_h = vec![[0u16; 8]; n_mat * 8];
                                for (idx, &a) in addrs.iter().enumerate() {
                                    let b = smem.read(lo + idx, a, 16);
                                    for (j, slot) in raw_h[idx].iter_mut().enumerate() {
                                        *slot = u16::from_le_bytes([b[j * 2], b[j * 2 + 1]]);
                                    }
                                }
                                for lane in 0..32 {
                                    let r = lane / 4;
                                    let c = lane % 4;
                                    for m in 0..n_mat {
                                        let (lo_h, hi_h) = if is_trans {
                                            (raw_h[m * 8 + c * 2][r], raw_h[m * 8 + c * 2 + 1][r])
                                        } else {
                                            (raw_h[m * 8 + r][c * 2], raw_h[m * 8 + r][c * 2 + 1])
                                        };
                                        let word = (lo_h as u32) | ((hi_h as u32) << 16);
                                        states[lo + lane].set(&dsts[m], word as u64);
                                    }
                                    states[lo + lane].pc += 1;
                                }
                                warp_resolved = true;
                            } else if inst.op.starts_with("mma.sync.aligned.m16n8k") {
                                let d_regs = strip_braces(&inst.args[0]);
                                let a_regs = strip_braces(&inst.args[1]);
                                let b_regs = strip_braces(&inst.args[2]);
                                let c_regs = strip_braces(&inst.args[3]);
                                assert_eq!(d_regs.len(), 4);
                                assert_eq!(a_regs.len(), 4);
                                assert_eq!(b_regs.len(), 2);
                                assert_eq!(c_regs.len(), 4);
                                let is_e4m3 = inst.op.contains(".e4m3.");
                                let is_f16 = inst.op.contains(".f16.");
                                let k_len = if is_e4m3 { 32usize } else { 16usize };
                                let mut a_mat = vec![0.0f32; 16 * k_len];
                                let mut b_mat = vec![0.0f32; 8 * k_len];
                                let mut c_mat = [0.0f32; 16 * 8];
                                let decode_word = |w: u32, dst: &mut [f32]| {
                                    if is_e4m3 {
                                        for (j, slot) in dst.iter_mut().enumerate().take(4) {
                                            *slot = e4m3fn_to_f32(((w >> (j * 8)) & 0xff) as u8);
                                        }
                                    } else if is_f16 {
                                        dst[0] = f16_to_f32((w & 0xffff) as u16);
                                        dst[1] = f16_to_f32((w >> 16) as u16);
                                    } else {
                                        dst[0] = bf16_to_f32((w & 0xffff) as u16);
                                        dst[1] = bf16_to_f32((w >> 16) as u16);
                                    }
                                };
                                let epw = if is_e4m3 { 4usize } else { 2usize };
                                let half_k = k_len / 2;
                                for lane in 0..32 {
                                    let g = lane / 4;
                                    let p = lane % 4;
                                    let st = &states[lo + lane];
                                    let tid_u = (lo + lane) as u32;
                                    let a0 = st.get(&a_regs[0], tid_u, cx, cy, grid[0]) as u32;
                                    let a1 = st.get(&a_regs[1], tid_u, cx, cy, grid[0]) as u32;
                                    let a2 = st.get(&a_regs[2], tid_u, cx, cy, grid[0]) as u32;
                                    let a3 = st.get(&a_regs[3], tid_u, cx, cy, grid[0]) as u32;
                                    decode_word(a0, &mut a_mat[g * k_len + p * epw..][..epw]);
                                    decode_word(a1, &mut a_mat[(g + 8) * k_len + p * epw..][..epw]);
                                    decode_word(
                                        a2,
                                        &mut a_mat[g * k_len + half_k + p * epw..][..epw],
                                    );
                                    decode_word(
                                        a3,
                                        &mut a_mat[(g + 8) * k_len + half_k + p * epw..][..epw],
                                    );
                                    let b0 = st.get(&b_regs[0], tid_u, cx, cy, grid[0]) as u32;
                                    let b1 = st.get(&b_regs[1], tid_u, cx, cy, grid[0]) as u32;
                                    decode_word(b0, &mut b_mat[g * k_len + p * epw..][..epw]);
                                    decode_word(
                                        b1,
                                        &mut b_mat[g * k_len + half_k + p * epw..][..epw],
                                    );
                                    c_mat[g * 8 + p * 2] =
                                        st.get_f32(&c_regs[0], tid_u, cx, cy, grid[0]);
                                    c_mat[g * 8 + p * 2 + 1] =
                                        st.get_f32(&c_regs[1], tid_u, cx, cy, grid[0]);
                                    c_mat[(g + 8) * 8 + p * 2] =
                                        st.get_f32(&c_regs[2], tid_u, cx, cy, grid[0]);
                                    c_mat[(g + 8) * 8 + p * 2 + 1] =
                                        st.get_f32(&c_regs[3], tid_u, cx, cy, grid[0]);
                                }
                                let mut d_mat = c_mat;
                                for r in 0..16 {
                                    for c in 0..8 {
                                        let mut acc = d_mat[r * 8 + c];
                                        for k in 0..k_len {
                                            acc += a_mat[r * k_len + k] * b_mat[c * k_len + k];
                                        }
                                        d_mat[r * 8 + c] = acc;
                                    }
                                }
                                for lane in 0..32 {
                                    let g = lane / 4;
                                    let p = lane % 4;
                                    let st = &mut states[lo + lane];
                                    st.set_f32(&d_regs[0], d_mat[g * 8 + p * 2]);
                                    st.set_f32(&d_regs[1], d_mat[g * 8 + p * 2 + 1]);
                                    st.set_f32(&d_regs[2], d_mat[(g + 8) * 8 + p * 2]);
                                    st.set_f32(&d_regs[3], d_mat[(g + 8) * 8 + p * 2 + 1]);
                                    st.pc += 1;
                                }
                                warp_resolved = true;
                            }
                        }
                    }
                }
                if warp_resolved {
                    continue;
                }

                // Resolve `bar.sync b, n`, where n threads wait.
                let mut waiting: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
                for (tid, state) in states.iter().enumerate().filter(|(_, state)| !state.done) {
                    let inst = &parsed.insts[state.pc];
                    if inst.op == "bar.sync" && inst.args.len() == 2 {
                        waiting.entry(&inst.args[0]).or_default().push(tid);
                    }
                }
                let counted = |tids: &Vec<usize>| parsed.insts[states[tids[0]].pc].args[1].parse() == Ok(tids.len());
                if let Some(tids) = waiting.into_values().find(counted) {
                    let mut among = vec![false; states.len()];
                    tids.iter().for_each(|&tid| among[tid] = true);
                    smem.barrier(|tid| among[tid]);
                    tids.iter().for_each(|&tid| states[tid].pc += 1);
                    continue;
                }

                // Resolve CTA-level `bar.sync 0`.
                if states.iter().all(|s| !s.done) {
                    let pc0 = states[0].pc;
                    let every = parsed.insts[pc0].op == "bar.sync" && parsed.insts[pc0].args.len() == 1;
                    if every && states.iter().all(|s| s.pc == pc0) {
                        smem.cta_barrier();
                        for s in &mut states {
                            s.pc += 1;
                        }
                        continue;
                    }
                }

                // Release delayed non-issuing producer warps once all other threads are done (or blocked).
                if !progressed && !delayed_released && prod_dec_passed {
                    delayed_released = true;
                    continue;
                }

                if !progressed {
                    let mut stuck: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                    for (thread, state) in states.iter().enumerate().filter(|(_, state)| !state.done) {
                        stuck.entry(state.pc).or_default().push(thread);
                    }
                    let at = |(&pc, threads): (&usize, &Vec<usize>)| {
                        let Inst { pred, op, args } = &parsed.insts[pc];
                        format!("{} threads from {} on at `{pred:?} {op} {}`", threads.len(), threads[0], args.join(", "))
                    };
                    let stuck: Vec<String> = stuck.iter().map(at).collect();
                    panic!("CTA ({cx},{cy}) stands still, {}; the others are done", stuck.join("; "));
                }
            }
            for (addr, mb) in astate.mbars {
                let off = addr.saturating_sub(SMEM_BASE);
                mbar_wait_tids.entry(off).or_default().extend(mb.wait_tids);
            }
        }
    }
    }

    EvalResult {
        buffers: gmem.bufs,
        label_hits,
        mbar_wait_tids: mbar_wait_tids
            .into_iter()
            .map(|(k, s)| (k, s.into_iter().collect()))
            .collect(),
    }
}

/// Hardware CuTe `Swizzle<B,4,3>` byte-address transformation shared by Hopper/Blackwell TMA
/// descriptors and WGMMA/`tcgen05.mma` SMEM descriptors (`1 = B128`, `2 = B64`, `3 = B32`, `0 = None`).
#[inline]
fn tma_swizzle_addr(swz_mode: u64, addr: usize) -> usize {
    let mask = match swz_mode {
        1 => 7usize,
        2 => 3usize,
        3 => 1usize,
        _ => 0usize,
    };
    addr ^ (((addr >> 7) & mask) << 4)
}

/// `tile` as a tensor map with `swizzle` stores it at SMEM address `base`: CuTe `Swizzle<B,4,3>`
/// XORs bits `[9:7]` of the absolute SMEM address (`base + at`), matching hardware TMA and
/// `tma_swizzle_addr` even when a sub-tile (e.g. SwiGLU up-half at `box_rows=12`) is 128B-aligned
/// rather than 1024B-aligned.
fn swizzled(tile: Vec<u8>, base: u32, swizzle: TmaSwizzle) -> Vec<u8> {
    let Some(width) = swizzle.max_inner_box_bytes() else { return tile };
    let mut stored = vec![0; tile.len()];
    for (i, column) in tile.chunks(16).enumerate() {
        let at = i * 16;
        let abs = (base as usize) + at;
        let to = at ^ ((abs >> 3) & (width as usize - 16));
        stored[to..to + 16].copy_from_slice(column);
    }
    stored
}

/// Decodes a `rows × 16` FP16/BF16 MMA operand tile from SMEM using either PTX ISA
/// `SwizzleMode::None` core-matrix `(LBO, SBO)` addressing (for `cp.async.cg` non-TMA kernels)
/// or CuTe `Swizzle<B,4,3>` TMA-staged layout.
fn read_smem_mma_tile(
    smem: &Smem,
    tma_maps: &HashMap<u64, Tma2dDesc>,
    desc: u64,
    rows: usize,
    mn_major: bool,
    is_f16: bool,
    out: &mut [f32],
) {
    let base = ((desc & 0x3FFF) << 4) as usize;
    let lbo = (((desc >> 16) & 0x3FFF) << 4) as usize;
    let sbo = (((desc >> 32) & 0x3FFF) << 4) as usize;
    let swiz = (desc >> 62) & 0x3;
    let use_core_matrix = swiz == 0 && lbo > 0 && sbo > 0;
    let row_stride = if swiz != 0 && sbo >= 128 {
        sbo / 8
    } else {
        tma_maps
            .values()
            .next()
            .map_or(128usize, |d| (d.box_cols * d.elem_bytes) as usize)
    };
    for r in 0..rows {
        for k in 0..16 {
            let addr = if use_core_matrix {
                let (line, element) = if mn_major { (k % 8, r % 8) } else { (r % 8, k % 8) };
                base + (r / 8) * sbo + (k / 8) * lbo + line * 16 + element * 2
            } else if mn_major {
                let atom_bytes = (sbo / 8).max(16);
                let byte_c = r * 2;
                let atom_idx = byte_c / atom_bytes;
                let in_atom = byte_c % atom_bytes;
                tma_swizzle_addr(swiz, base + atom_idx * lbo + k * atom_bytes + in_atom)
            } else {
                tma_swizzle_addr(swiz, base + r * row_stride + k * 2)
            };
            let h = u16::from_le_bytes([smem.bytes[addr], smem.bytes[addr + 1]]);
            out[r * 16 + k] = if is_f16 { f16_to_f32(h) } else { bf16_to_f32(h) };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_scalar(
    inst: &Inst,
    st: &mut ThreadState,
    tid: usize,
    cx: u32,
    cy: u32,
    nx: u32,
    params: &HashMap<String, u64>,
    tma_maps: &HashMap<u64, Tma2dDesc>,
    labels: &HashMap<String, usize>,
    gmem: &mut Gmem,
    smem: &mut Smem,
    astate: &mut AsyncState,
) {
    let t = tid as u32;
    let a = &inst.args;
    let op = inst.op.as_str();
    match op {
        "ret" => {
            st.done = true;
            return;
        }
        "griddepcontrol.wait"
        | "griddepcontrol.launch_dependents"
        | "cp.async.commit_group"
        | "cp.async.wait_group"
        | "fence.proxy.async.shared::cta"
        | "tcgen05.fence::before_thread_sync"
        | "tcgen05.fence::after_thread_sync"
        | "tcgen05.wait::ld.sync.aligned"
        | "tcgen05.wait::st.sync.aligned"
        | "wgmma.fence.sync.aligned"
        | "wgmma.commit_group.sync.aligned"
        | "wgmma.wait_group.sync.aligned" => {}
        _ if op.starts_with("tcgen05.relinquish_alloc_permit.") => {}
        _ if op.starts_with("mbarrier.init.") => {
            let addr = eval_mem_addr(&a[0], st, t, cx, cy, nx) as u32;
            let count = st.get(&a[1], t, cx, cy, nx) as u32;
            astate.mbars.insert(
                addr,
                MbarState {
                    init_count: count,
                    pending_arrivals: count,
                    pending_tx: 0,
                    phase: 0,
                    wait_tids: BTreeSet::new(),
                },
            );
        }
        _ if op.starts_with("mbarrier.arrive.expect_tx.") => {
            let addr = eval_mem_addr(&a[1], st, t, cx, cy, nx) as u32;
            let tx = st.get(&a[2], t, cx, cy, nx) as u32;
            let mb = astate
                .mbars
                .get_mut(&addr)
                .unwrap_or_else(|| panic!("expect_tx on uninitialized mbarrier {addr:#x}"));
            mb.pending_tx = mb.pending_tx.checked_add(tx).expect("mbarrier tx overflow");
            assert!(mb.pending_arrivals > 0, "mbarrier arrival underflow at {addr:#x}");
            mb.pending_arrivals -= 1;
            mb.maybe_complete(smem);
        }
        _ if op.starts_with("mbarrier.arrive.") => {
            let addr = eval_mem_addr(&a[1], st, t, cx, cy, nx) as u32;
            let mb = astate
                .mbars
                .get_mut(&addr)
                .unwrap_or_else(|| panic!("arrive on uninitialized mbarrier {addr:#x}"));
            assert!(mb.pending_arrivals > 0, "mbarrier arrival underflow at {addr:#x}");
            mb.pending_arrivals -= 1;
            mb.maybe_complete(smem);
        }
        // The copies before it are done here. Without `.noinc` it adds the arrival it then makes.
        _ if op.starts_with("cp.async.mbarrier.arrive.") && !op.contains(".noinc.") => {}
        _ if op.starts_with("cp.async.mbarrier.arrive.") => {
            let addr = eval_mem_addr(&a[0], st, t, cx, cy, nx) as u32;
            let mb = astate
                .mbars
                .get_mut(&addr)
                .unwrap_or_else(|| panic!("cp.async arrive on uninitialized mbarrier {addr:#x}"));
            assert!(mb.pending_arrivals > 0, "mbarrier arrival underflow at {addr:#x}");
            mb.pending_arrivals -= 1;
            mb.maybe_complete(smem);
        }
        _ if op.starts_with("cp.async.bulk.tensor.2d.")
            || op.starts_with("cp.async.bulk.tensor.3d.") =>
        {
            let is_3d = op.starts_with("cp.async.bulk.tensor.3d.");
            let dst = eval_mem_addr(&a[0], st, t, cx, cy, nx) as u32;
            let inner = strip_brackets(&a[1]);
            let parts = split_top_level_args(inner);
            let tmap_handle = st.get(&parts[0], t, cx, cy, nx);
            let coords = strip_braces(&parts[1]);
            let k_coord = st.get(&coords[0], t, cx, cy, nx) as u32;
            let row_coord = st.get(&coords[1], t, cx, cy, nx) as u32;
            let batch_coord = if is_3d {
                st.get(&coords[2], t, cx, cy, nx) as u32
            } else {
                0
            };
            let bar = eval_mem_addr(&a[2], st, t, cx, cy, nx) as u32;
            let desc = *tma_maps
                .get(&tmap_handle)
                .unwrap_or_else(|| panic!("unknown TMA handle {tmap_handle:#x}"));
            let eb = desc.elem_bytes as usize;
            let box_row_bytes = (desc.box_cols as usize) * eb;
            let total_bytes = (desc.box_rows as usize) * box_row_bytes;
            let mut tile = vec![0u8; total_bytes];
            let g_base = gmem.addr_of(desc.buf);
            if batch_coord < desc.batches {
                let batch_off = (batch_coord as usize) * (desc.rows as usize) * (desc.cols as usize);
                for r in 0..(desc.box_rows as usize) {
                    let gr = (row_coord as usize) + r;
                    if gr < (desc.rows as usize) {
                        for c in 0..(desc.box_cols as usize) {
                            let gc = (k_coord as usize) + c;
                            if gc < (desc.cols as usize) {
                                let off = (batch_off + gr * (desc.cols as usize) + gc) * eb;
                                let bytes = gmem.read(g_base + off as u64, eb);
                                tile[r * box_row_bytes + c * eb..][..eb].copy_from_slice(bytes);
                            }
                        }
                    }
                }
            }
            smem.write(tid, dst, &swizzled(tile, dst, desc.swizzle));
            let mb = astate
                .mbars
                .get_mut(&bar)
                .unwrap_or_else(|| panic!("TMA on uninitialized mbarrier {bar:#x}"));
            assert!(
                mb.pending_tx >= total_bytes as u32,
                "TMA tx bytes {total_bytes} exceeds expected {}",
                mb.pending_tx
            );
            mb.pending_tx -= total_bytes as u32;
            mb.maybe_complete(smem);
        }
        _ if op.starts_with("tcgen05.mma.") => {
            let tmem_col = eval_mem_addr(&a[0], st, t, cx, cy, nx) as usize;
            let da = st.get(&a[1], t, cx, cy, nx);
            let db = st.get(&a[2], t, cx, cy, nx);
            let idesc = st.get(&a[3], t, cx, cy, nx) as u32;
            let a_off = ((da & 0x3FFF) << 4) as usize;
            let b_off = ((db & 0x3FFF) << 4) as usize;
            let is_fp4 = op.contains("kind::mxf4nvf4") || op.contains("kind::mxf4");
            let is_mxf8 = op.contains("kind::mxf8f6f4") && op.contains("block_scale");
            if is_fp4 || is_mxf8 {
                let sfa_col = (eval_mem_addr(&a[4], st, t, cx, cy, nx) as u32 & 0xFFFF) as usize;
                let sfb_col = (eval_mem_addr(&a[5], st, t, cx, cy, nx) as u32 & 0xFFFF) as usize;
                let acc_flag = st.get(&a[6], t, cx, cy, nx) != 0;
                let tile_m = (((idesc >> 27) & 0x3) * 128) as usize;
                let tile_n = (((idesc >> 17) & 0x3F) * 8) as usize;
                let is_ue8m0 = ((idesc >> 23) & 1) != 0;
                if is_mxf8 {
                    assert!(
                        is_ue8m0,
                        "tcgen05.mma kind::mxf8f6f4 requires UE8M0 scale bit 23 set in idesc {idesc:#x}"
                    );
                }
                let blk_sz = if is_ue8m0 { 32usize } else { 16usize };
                let a_lbo = (((da >> 16) & 0x3FFF) << 4) as usize;
                let a_sbo = (((da >> 32) & 0x3FFF) << 4) as usize;
                let a_swz = (da >> 62) & 0x3;
                let b_lbo = (((db >> 16) & 0x3FFF) << 4) as usize;
                let b_sbo = (((db >> 32) & 0x3FFF) << 4) as usize;
                let b_swz = (db >> 62) & 0x3;
                let fallback_stride = tma_maps
                    .values()
                    .next()
                    .map_or(32usize, |d| (d.box_cols * d.elem_bytes) as usize);
                let a_row_stride = if a_swz != 0 && a_sbo >= 128 { a_sbo / 8 } else { fallback_stride };
                let b_row_stride = if b_swz != 0 && b_sbo >= 128 { b_sbo / 8 } else { fallback_stride };
                assert!(
                    tile_m <= 128 && tmem_col + tile_n <= astate.tmem_cols,
                    "tcgen05.mma block-scaled OOB TMEM: m={tile_m} col={tmem_col} n={tile_n} cols={}",
                    astate.tmem_cols
                );
                let decode_e2m1 = |nib: u8| -> f32 {
                    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                    let v = MAG[(nib & 0x7) as usize];
                    if (nib & 0x8) != 0 { -v } else { v }
                };
                let decode_e4m3fn = |byte: u8| -> f32 {
                    let sign = (byte & 0x80) != 0;
                    let exp = (byte >> 3) & 0xF;
                    let man = byte & 0x7;
                    if exp == 0xF && man == 0x7 {
                        return f32::NAN;
                    }
                    let mag = if exp == 0 {
                        (man as f32) * 2.0f32.powi(-9)
                    } else {
                        (1.0 + (man as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
                    };
                    if sign { -mag } else { mag }
                };
                let decode_e5m2 = |byte: u8| -> f32 {
                    let sign = (byte & 0x80) != 0;
                    let exp = (byte >> 2) & 0x1F;
                    let man = byte & 0x3;
                    if exp == 0x1F {
                        return if man == 0 {
                            if sign { f32::NEG_INFINITY } else { f32::INFINITY }
                        } else {
                            f32::NAN
                        };
                    }
                    let mag = if exp == 0 {
                        (man as f32) * 2.0f32.powi(-16)
                    } else {
                        (1.0 + (man as f32) / 4.0) * 2.0f32.powi((exp as i32) - 15)
                    };
                    if sign { -mag } else { mag }
                };
                let decode_scale = |byte: u8| -> f32 {
                    if is_ue8m0 {
                        if byte == 0xFF {
                            f32::NAN
                        } else if byte == 0x00 {
                            f32::from_bits(0x0040_0000)
                        } else {
                            f32::from_bits((byte as u32) << 23)
                        }
                    } else if (byte & 0x7F) == 0x7F {
                        f32::NAN
                    } else {
                        let exp = (byte >> 3) & 0xF;
                        let man = byte & 0x7;
                        if exp == 0 {
                            (man as f32) * 2.0f32.powi(-9)
                        } else {
                            (1.0 + (man as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
                        }
                    }
                };
                let id_a = ((idesc >> 29) & 0x3) as usize;
                let id_b = ((idesc >> 4) & 0x3) as usize;
                let a_is_e5m2 = ((idesc >> 7) & 0x7) == 1;
                let b_is_e5m2 = ((idesc >> 10) & 0x7) == 1;
                let k_elems = if is_fp4 { 64usize } else { 32usize };
                for r in 0..tile_m {
                    let sfa_c = sfa_col + (r / 32);
                    assert!(sfa_c < astate.tmem_cols, "tcgen05.mma SFA TMEM OOB: {sfa_c} >= {}", astate.tmem_cols);
                    let sfa_w = astate.tmem[r * astate.tmem_cols + sfa_c].to_bits();
                    let row_quarter_base = (r / 32) * 32;
                    for c in 0..tile_n {
                        let sfb_c = sfb_col + (c / 32);
                        assert!(sfb_c < astate.tmem_cols, "tcgen05.mma SFB TMEM OOB: {sfb_c} >= {}", astate.tmem_cols);
                        let sfb_w = astate.tmem[(row_quarter_base + (c % 32)) * astate.tmem_cols + sfb_c].to_bits();
                        let idx = r * astate.tmem_cols + tmem_col + c;
                        let mut sum = if acc_flag { astate.tmem[idx] } else { 0.0f32 };
                        for k in 0..k_elems {
                            let bc = if is_fp4 { k >> 1 } else { k };
                            let a_addr = if a_swz == 0 {
                                a_off + (r / 8) * a_sbo + (bc / 16) * a_lbo + (r % 8) * 16 + (bc % 16)
                            } else {
                                tma_swizzle_addr(a_swz, a_off + r * a_row_stride + bc)
                            };
                            let b_addr = if b_swz == 0 {
                                b_off + (c / 8) * b_sbo + (bc / 16) * b_lbo + (c % 8) * 16 + (bc % 16)
                            } else {
                                tma_swizzle_addr(b_swz, b_off + c * b_row_stride + bc)
                            };
                            let (av, bv) = if is_fp4 {
                                let an = (smem.bytes[a_addr] >> ((k & 1) * 4)) & 0xF;
                                let bn = (smem.bytes[b_addr] >> ((k & 1) * 4)) & 0xF;
                                (decode_e2m1(an), decode_e2m1(bn))
                            } else {
                                let ab = smem.bytes[a_addr];
                                let bb = smem.bytes[b_addr];
                                (
                                    if a_is_e5m2 { decode_e5m2(ab) } else { decode_e4m3fn(ab) },
                                    if b_is_e5m2 { decode_e5m2(bb) } else { decode_e4m3fn(bb) },
                                )
                            };
                            let kb = k / blk_sz;
                            assert!(id_a + kb < 4 && id_b + kb < 4, "tcgen05.mma invalid scale id");
                            let sa = decode_scale(((sfa_w >> ((id_a + kb) * 8)) & 0xFF) as u8);
                            let sb = decode_scale(((sfb_w >> ((id_b + kb) * 8)) & 0xFF) as u8);
                            sum += (av * sa) * (bv * sb);
                        }
                        astate.tmem[idx] = sum;
                    }
                }
            } else {
                let acc_flag = st.get(&a[4], t, cx, cy, nx) != 0;
                let tile_m = (((idesc >> 24) & 0x1F) * 16) as usize;
                let tile_n = (((idesc >> 17) & 0x3F) * 8) as usize;
                let a_is_f16 = ((idesc >> 7) & 0x7) == 0;
                let b_is_f16 = ((idesc >> 10) & 0x7) == 0;
                let a_mn = ((idesc >> 15) & 1) != 0;
                let b_mn = ((idesc >> 16) & 1) != 0;
                assert!(
                    tile_m <= 128 && tmem_col + tile_n <= astate.tmem_cols,
                    "tcgen05.mma OOB TMEM: m={tile_m} col={tmem_col} n={tile_n} cols={}",
                    astate.tmem_cols
                );
                let mut a_mat = vec![0.0f32; tile_m * 16];
                read_smem_mma_tile(smem, tma_maps, da, tile_m, a_mn, a_is_f16, &mut a_mat);
                let mut b_mat = vec![0.0f32; tile_n * 16];
                read_smem_mma_tile(smem, tma_maps, db, tile_n, b_mn, b_is_f16, &mut b_mat);
                for r in 0..tile_m {
                    // PTX ISA §9.7.16.4.2 Layout F (`cta_group::1`, `M=64`): rows `0..63` map
                    // to the low 16 lanes of each 32-lane datapath group (`(r/16)*32 + (r%16)`).
                    let dp = if tile_m == 64 { (r / 16) * 32 + (r % 16) } else { r };
                    for c in 0..tile_n {
                        let idx = dp * astate.tmem_cols + tmem_col + c;
                        let mut sum = if acc_flag { astate.tmem[idx] } else { 0.0f32 };
                        for k in 0..16 {
                            sum += a_mat[r * 16 + k] * b_mat[c * 16 + k];
                        }
                        astate.tmem[idx] = sum;
                    }
                }
            }
        }
        _ if op.starts_with("tcgen05.cp.") => {
            assert!(
                op.contains(".32x128b.warpx4"),
                "ptx_eval tcgen05.cp currently models .32x128b.warpx4, got {op}"
            );
            let tcol = (eval_mem_addr(&a[0], st, t, cx, cy, nx) as u32 & 0xFFFF) as usize;
            let desc = st.get(&a[1], t, cx, cy, nx);
            let smem_off = ((desc & 0x3FFF) << 4) as usize;
            assert!(
                tcol + 4 <= astate.tmem_cols,
                "tcgen05.cp TMEM OOB: col={tcol}+4 > {}",
                astate.tmem_cols
            );
            assert!(
                smem_off + 512 <= smem.bytes.len(),
                "tcgen05.cp SMEM OOB: off={smem_off}+512 > {}",
                smem.bytes.len()
            );
            for r in 0..32usize {
                for j in 0..4usize {
                    let b = smem_off + r * 16 + j * 4;
                    let w = u32::from_le_bytes([
                        smem.bytes[b],
                        smem.bytes[b + 1],
                        smem.bytes[b + 2],
                        smem.bytes[b + 3],
                    ]);
                    let val = f32::from_bits(w);
                    for q in 0..4usize {
                        astate.tmem[(q * 32 + r) * astate.tmem_cols + tcol + j] = val;
                    }
                }
            }
        }
        _ if op.starts_with("tcgen05.commit.") => {
            let bar = eval_mem_addr(&a[0], st, t, cx, cy, nx) as u32;
            let mb = astate
                .mbars
                .get_mut(&bar)
                .unwrap_or_else(|| panic!("tcgen05.commit on uninitialized mbarrier {bar:#x}"));
            assert!(mb.pending_arrivals > 0, "tcgen05.commit arrival underflow");
            mb.pending_arrivals -= 1;
            mb.maybe_complete(smem);
        }
        "cp.async.cg.shared.global" => {
            let dst = eval_mem_addr(&a[0], st, t, cx, cy, nx) as u32;
            let src = eval_mem_addr(&a[1], st, t, cx, cy, nx);
            let cp_size = st.get(&a[2], t, cx, cy, nx) as usize;
            let src_size = if a.len() >= 4 {
                st.get(&a[3], t, cx, cy, nx) as usize
            } else {
                cp_size
            };
            assert_eq!(cp_size, 16, "cp.async.cg requires 16-byte copy size");
            assert_eq!(dst % 16, 0, "unaligned cp.async.cg shared dst {dst:#x}");
            assert!(src_size <= 16, "cp.async.cg src_size {src_size} > 16");
            let mut buf = [0u8; 16];
            if src_size > 0 {
                assert_eq!(
                    src % 16,
                    0,
                    "unaligned cp.async.cg global src {src:#x} (src_size={src_size})"
                );
                let bytes = gmem.read(src, src_size);
                buf[..src_size].copy_from_slice(bytes);
            }
            smem.write(tid, dst, &buf);
        }
        "bra" => {
            st.pc = *labels
                .get(a[0].as_str())
                .unwrap_or_else(|| panic!("unknown branch target {}", a[0]));
            return;
        }
        "ld.param.u64" | "ld.param.u32" | "ld.param.f32" => {
            let pname = strip_brackets(&a[1]);
            let v = *params
                .get(pname)
                .unwrap_or_else(|| panic!("missing param {pname}"));
            st.set(&a[0], v);
        }
        "cvta.to.global.u64" | "cvta.param.u64" => {
            let v = st.get(&a[1], t, cx, cy, nx);
            st.set(&a[0], v);
        }
        "mov.u16" | "mov.u32" | "mov.s32" | "mov.u64" | "mov.f32" | "mov.b32" | "mov.b16" => {
            if a[0].starts_with('{') {
                let dsts = strip_braces(&a[0]);
                let v = st.get(&a[1], t, cx, cy, nx) as u32;
                assert_eq!(dsts.len(), 2);
                st.set(&dsts[0], (v & 0xffff) as u64);
                st.set(&dsts[1], (v >> 16) as u64);
            } else if a[1].starts_with('{') {
                let srcs = strip_braces(&a[1]);
                if srcs.len() == 2 {
                    let lo = (st.get(&srcs[0], t, cx, cy, nx) as u32) & 0xffff;
                    let hi = (st.get(&srcs[1], t, cx, cy, nx) as u32) & 0xffff;
                    st.set(&a[0], (lo | (hi << 16)) as u64);
                } else {
                    assert_eq!(srcs.len(), 4);
                    let mut packed = 0u32;
                    for (i, sr) in srcs.iter().enumerate() {
                        packed |= ((st.get(sr, t, cx, cy, nx) as u32) & 0xff) << (i * 8);
                    }
                    st.set(&a[0], packed as u64);
                }
            } else if let Some(&pv) = params.get(a[1].trim()) {
                st.set(&a[0], pv);
            } else {
                let v = st.get(&a[1], t, cx, cy, nx);
                st.set(&a[0], v);
            }
        }
        "ld.global.u8" => {
            let addr = eval_mem_addr(&a[1], st, t, cx, cy, nx);
            st.set(&a[0], gmem.read(addr, 1)[0] as u64);
        }
        "ld.global.u16" | "ld.global.b16" => {
            let addr = eval_mem_addr(&a[1], st, t, cx, cy, nx);
            let b = gmem.read(addr, 2);
            st.set(&a[0], u16::from_le_bytes([b[0], b[1]]) as u64);
        }
        "ld.global.u32" | "ld.global.s32" | "ld.global.f32" | "ld.global.b32" => {
            let addr = eval_mem_addr(&a[1], st, t, cx, cy, nx);
            let b = gmem.read(addr, 4);
            st.set(&a[0], u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64);
        }
        "ld.global.v2.f32" | "ld.global.v2.b32" => {
            let dsts = strip_braces(&a[0]);
            let addr = eval_mem_addr(&a[1], st, t, cx, cy, nx);
            assert_eq!(addr % 8, 0, "unaligned ld.global.v2 at {addr:#x}");
            let b = gmem.read(addr, 8);
            for (i, d) in dsts.iter().enumerate() {
                let w = u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
                st.set(d, w as u64);
            }
        }
        "ld.global.v4.f32" | "ld.global.v4.b32" => {
            let dsts = strip_braces(&a[0]);
            let addr = eval_mem_addr(&a[1], st, t, cx, cy, nx);
            assert_eq!(addr % 16, 0, "unaligned ld.global.v4 at {addr:#x}");
            let b = gmem.read(addr, 16);
            for (i, d) in dsts.iter().enumerate() {
                let w = u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
                st.set(d, w as u64);
            }
        }
        "st.global.u8" => {
            let addr = eval_mem_addr(&a[0], st, t, cx, cy, nx);
            let v = st.get(&a[1], t, cx, cy, nx) as u8;
            gmem.write(addr, &[v]);
        }
        "st.global.u16" | "st.global.b16" => {
            let addr = eval_mem_addr(&a[0], st, t, cx, cy, nx);
            let v = st.get(&a[1], t, cx, cy, nx) as u16;
            gmem.write(addr, &v.to_le_bytes());
        }
        "st.global.u32" | "st.global.f32" | "st.global.b32" => {
            let addr = eval_mem_addr(&a[0], st, t, cx, cy, nx);
            let v = st.get(&a[1], t, cx, cy, nx) as u32;
            gmem.write(addr, &v.to_le_bytes());
        }
        "st.global.v2.b32" => {
            let addr = eval_mem_addr(&a[0], st, t, cx, cy, nx);
            assert_eq!(addr % 8, 0, "unaligned st.global.v2 at {addr:#x}");
            let srcs = strip_braces(&a[1]);
            let mut buf = [0u8; 8];
            for (i, s) in srcs.iter().enumerate() {
                let v = st.get(s, t, cx, cy, nx) as u32;
                buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            gmem.write(addr, &buf);
        }
        "st.global.v4.f32" | "st.global.v4.b32" => {
            let addr = eval_mem_addr(&a[0], st, t, cx, cy, nx);
            assert_eq!(addr % 16, 0, "unaligned st.global.v4 at {addr:#x}");
            let srcs = strip_braces(&a[1]);
            let mut buf = [0u8; 16];
            for (i, s) in srcs.iter().enumerate() {
                let v = st.get(s, t, cx, cy, nx) as u32;
                buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            gmem.write(addr, &buf);
        }
        "ld.shared.u8" => {
            let addr = eval_mem_addr(&a[1], st, t, cx, cy, nx) as u32;
            st.set(&a[0], smem.read(tid, addr, 1)[0] as u64);
        }
        "ld.shared.u16" | "ld.shared.b16" => {
            let addr = eval_mem_addr(&a[1], st, t, cx, cy, nx) as u32;
            let b = smem.read(tid, addr, 2);
            st.set(&a[0], u16::from_le_bytes([b[0], b[1]]) as u64);
        }
        "ld.shared.u32" | "ld.shared.s32" | "ld.shared.f32" | "ld.shared.b32" => {
            let addr = eval_mem_addr(&a[1], st, t, cx, cy, nx) as u32;
            let b = smem.read(tid, addr, 4);
            st.set(&a[0], u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64);
        }
        "ld.shared.v4.f32" | "ld.shared.v4.b32" => {
            let dsts = strip_braces(&a[0]);
            let addr = eval_mem_addr(&a[1], st, t, cx, cy, nx) as u32;
            assert_eq!(addr % 16, 0, "unaligned ld.shared.v4 at {addr:#x}");
            let b = smem.read(tid, addr, 16);
            for (i, d) in dsts.iter().enumerate() {
                let w = u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
                st.set(d, w as u64);
            }
        }
        "st.shared.u8" => {
            let addr = eval_mem_addr(&a[0], st, t, cx, cy, nx) as u32;
            let v = st.get(&a[1], t, cx, cy, nx) as u8;
            smem.write(tid, addr, &[v]);
        }
        "st.shared.u16" | "st.shared.b16" => {
            let addr = eval_mem_addr(&a[0], st, t, cx, cy, nx) as u32;
            let v = st.get(&a[1], t, cx, cy, nx) as u16;
            smem.write(tid, addr, &v.to_le_bytes());
        }
        "st.shared.u32" | "st.shared.s32" | "st.shared.f32" | "st.shared.b32" => {
            let addr = eval_mem_addr(&a[0], st, t, cx, cy, nx) as u32;
            let v = st.get(&a[1], t, cx, cy, nx) as u32;
            smem.write(tid, addr, &v.to_le_bytes());
        }
        "st.shared.v4.f32" | "st.shared.v4.b32" => {
            let addr = eval_mem_addr(&a[0], st, t, cx, cy, nx) as u32;
            assert_eq!(addr % 16, 0, "unaligned st.shared.v4 at {addr:#x}");
            let srcs = strip_braces(&a[1]);
            let mut buf = [0u8; 16];
            for (i, s) in srcs.iter().enumerate() {
                let v = st.get(s, t, cx, cy, nx) as u32;
                buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            smem.write(tid, addr, &buf);
        }
        "add.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], x.wrapping_add(y) as u64);
        }
        "sub.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], x.wrapping_sub(y) as u64);
        }
        "mul.lo.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], x.wrapping_mul(y) as u64);
        }
        "mad.lo.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            let z = st.get(&a[3], t, cx, cy, nx) as u32;
            st.set(&a[0], x.wrapping_mul(y).wrapping_add(z) as u64);
        }
        "mul.wide.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32 as u64;
            let y = st.get(&a[2], t, cx, cy, nx) as u32 as u64;
            st.set(&a[0], x.wrapping_mul(y));
        }
        "div.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], (x / y) as u64);
        }
        "rem.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], (x % y) as u64);
        }
        "min.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], x.min(y) as u64);
        }
        "max.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], x.max(y) as u64);
        }
        "min.s32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as i32;
            let y = st.get(&a[2], t, cx, cy, nx) as i32;
            st.set(&a[0], (x.min(y) as u32) as u64);
        }
        "max.s32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as i32;
            let y = st.get(&a[2], t, cx, cy, nx) as i32;
            st.set(&a[0], (x.max(y) as u32) as u64);
        }
        "and.b32" | "and.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], (x & y) as u64);
        }
        "or.b32" | "or.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], (x | y) as u64);
        }
        "xor.b32" | "xor.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], (x ^ y) as u64);
        }
        "shl.b32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], x.wrapping_shl(y) as u64);
        }
        "shf.r.clamp.b32" => {
            let low = st.get(&a[1], t, cx, cy, nx) as u32;
            let high = st.get(&a[2], t, cx, cy, nx) as u32;
            let by = (st.get(&a[3], t, cx, cy, nx) as u32).min(32);
            let pair = u64::from(high) << 32 | u64::from(low);
            st.set(&a[0], u64::from((pair >> by) as u32));
        }
        "shr.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], x.wrapping_shr(y) as u64);
        }
        "add.u64" | "sub.u64" => {
            let x = st.get(&a[1], t, cx, cy, nx);
            let y = st.get(&a[2], t, cx, cy, nx);
            st.set(&a[0], if op == "add.u64" { x.wrapping_add(y) } else { x.wrapping_sub(y) });
        }
        "mul.lo.u64" => {
            let x = st.get(&a[1], t, cx, cy, nx);
            let y = st.get(&a[2], t, cx, cy, nx);
            st.set(&a[0], x.wrapping_mul(y));
        }
        "mad.lo.u64" => {
            let x = st.get(&a[1], t, cx, cy, nx);
            let y = st.get(&a[2], t, cx, cy, nx);
            let z = st.get(&a[3], t, cx, cy, nx);
            st.set(&a[0], x.wrapping_mul(y).wrapping_add(z));
        }
        "shl.b64" => {
            let x = st.get(&a[1], t, cx, cy, nx);
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], x.wrapping_shl(y));
        }
        "or.b64" => {
            let x = st.get(&a[1], t, cx, cy, nx);
            let y = st.get(&a[2], t, cx, cy, nx);
            st.set(&a[0], x | y);
        }
        "add.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx) + st.get_f32(&a[2], t, cx, cy, nx)),
        "sub.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx) - st.get_f32(&a[2], t, cx, cy, nx)),
        "mul.f32" | "mul.rn.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx) * st.get_f32(&a[2], t, cx, cy, nx)),
        "div.rn.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx) / st.get_f32(&a[2], t, cx, cy, nx)),
        "fma.rn.f32" => st.set_f32(
            &a[0],
            st.get_f32(&a[1], t, cx, cy, nx)
                .mul_add(st.get_f32(&a[2], t, cx, cy, nx), st.get_f32(&a[3], t, cx, cy, nx)),
        ),
        "neg.f32" => st.set_f32(&a[0], -st.get_f32(&a[1], t, cx, cy, nx)),
        "abs.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).abs()),
        "tanh.approx.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).tanh()),
        "max.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).max(st.get_f32(&a[2], t, cx, cy, nx))),
        "min.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).min(st.get_f32(&a[2], t, cx, cy, nx))),
        "sqrt.rn.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).sqrt()),
        "rsqrt.approx.ftz.f32" => st.set_f32(&a[0], 1.0f32 / st.get_f32(&a[1], t, cx, cy, nx).sqrt()),
        "rcp.approx.ftz.f32" => st.set_f32(&a[0], 1.0f32 / st.get_f32(&a[1], t, cx, cy, nx)),
        "ex2.approx.f32" | "ex2.approx.ftz.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).exp2()),
        "lg2.approx.f32" | "lg2.approx.ftz.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).log2()),
        "atom.shared.add.u32" => {
            let addr = eval_mem_addr(&a[1], st, t, cx, cy, nx) as u32;
            let delta = st.get(&a[2], t, cx, cy, nx) as u32;
            let old = smem.atomic_add_u32(addr, delta);
            st.set(&a[0], old as u64);
        }
        "popc.b32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            st.set(&a[0], x.count_ones() as u64);
        }
        "shr.u64" => {
            let x = st.get(&a[1], t, cx, cy, nx);
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], x.wrapping_shr(y));
        }
        "red.global.add.f32" | "red.global.add.v4.f32" => {
            let ftz = |x: f32| if x.is_subnormal() { 0.0f32.copysign(x) } else { x };
            let addr = eval_mem_addr(&a[0], st, t, cx, cy, nx);
            let srcs = strip_braces(&a[1]);
            assert_eq!(addr % (4 * srcs.len() as u64), 0, "unaligned {op} at {addr:#x}");
            for (at, src) in (addr..).step_by(4).zip(&srcs) {
                let delta = ftz(st.get_f32(src, t, cx, cy, nx));
                let b = gmem.read(at, 4);
                let cur = ftz(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                gmem.write(at, &ftz(cur + delta).to_le_bytes());
            }
        }
        "cvt.u32.u64" | "cvt.u32.s32" | "cvt.s32.u32" => st.set(&a[0], (st.get(&a[1], t, cx, cy, nx) as u32) as u64),
        "cvt.u64.u32" => st.set(&a[0], (st.get(&a[1], t, cx, cy, nx) as u32) as u64),
        "cvt.u32.u16" => st.set(&a[0], (st.get(&a[1], t, cx, cy, nx) as u16) as u64),
        "cvt.u16.u32" => st.set(&a[0], (st.get(&a[1], t, cx, cy, nx) as u16) as u64),
        "cvt.rn.f32.u32" => st.set_f32(&a[0], (st.get(&a[1], t, cx, cy, nx) as u32) as f32),
        "cvt.rn.bf16.f32" => st.set(&a[0], f32_to_bf16(st.get_f32(&a[1], t, cx, cy, nx)) as u64),
        "cvt.rn.bf16x2.f32" => {
            let hi = f32_to_bf16(st.get_f32(&a[1], t, cx, cy, nx)) as u32;
            let lo = f32_to_bf16(st.get_f32(&a[2], t, cx, cy, nx)) as u32;
            st.set(&a[0], (lo | (hi << 16)) as u64);
        }
        "cvt.f32.bf16" => st.set_f32(&a[0], bf16_to_f32(st.get(&a[1], t, cx, cy, nx) as u16)),
        "cvt.rn.f16.f32" => st.set(&a[0], f32_to_f16(st.get_f32(&a[1], t, cx, cy, nx)) as u64),
        "cvt.rn.f16x2.f32" => {
            let hi = f32_to_f16(st.get_f32(&a[1], t, cx, cy, nx)) as u32;
            let lo = f32_to_f16(st.get_f32(&a[2], t, cx, cy, nx)) as u32;
            st.set(&a[0], (lo | (hi << 16)) as u64);
        }
        "cvt.f32.f16" => st.set_f32(&a[0], f16_to_f32(st.get(&a[1], t, cx, cy, nx) as u16)),
        "cvt.rn.satfinite.e4m3x2.f32" => {
            let hi = f32_to_e4m3fn_satfinite(st.get_f32(&a[1], t, cx, cy, nx));
            let lo = f32_to_e4m3fn_satfinite(st.get_f32(&a[2], t, cx, cy, nx));
            st.set(&a[0], (lo as u64) | ((hi as u64) << 8));
        }
        "cvt.rn.f16x2.e4m3x2" => {
            let src = st.get(&a[1], t, cx, cy, nx) as u16;
            let lo = f32_to_f16(e4m3fn_to_f32((src & 0xff) as u8)) as u32;
            let hi = f32_to_f16(e4m3fn_to_f32((src >> 8) as u8)) as u32;
            st.set(&a[0], (lo | (hi << 16)) as u64);
        }
        "cvt.rn.satfinite.e2m1x2.f32" => {
            let hi = f32_to_e2m1_satfinite(st.get_f32(&a[1], t, cx, cy, nx)) & 0x0f;
            let lo = f32_to_e2m1_satfinite(st.get_f32(&a[2], t, cx, cy, nx)) & 0x0f;
            st.set(&a[0], ((hi << 4) | lo) as u64);
        }
        "mov.pred" => {
            let v = st.get(&a[1], t, cx, cy, nx);
            st.set(&a[0], v);
        }
        "and.pred" => {
            let x = st.get(&a[1], t, cx, cy, nx) != 0;
            let y = st.get(&a[2], t, cx, cy, nx) != 0;
            st.set(&a[0], u64::from(x && y));
        }
        "or.pred" => {
            let x = st.get(&a[1], t, cx, cy, nx) != 0;
            let y = st.get(&a[2], t, cx, cy, nx) != 0;
            st.set(&a[0], u64::from(x || y));
        }
        "not.pred" => {
            let x = st.get(&a[1], t, cx, cy, nx) != 0;
            st.set(&a[0], u64::from(!x));
        }
        // NaN where either is, as `max.NaN`/`min.NaN` (hook programs' `Binary::Max`/`Min`).
        "max.NaN.f32" | "min.NaN.f32" => {
            let x = st.get_f32(&a[1], t, cx, cy, nx);
            let y = st.get_f32(&a[2], t, cx, cy, nx);
            let made = if x.is_nan() || y.is_nan() {
                f32::NAN
            } else if op.starts_with("max") {
                x.max(y)
            } else {
                x.min(y)
            };
            st.set_f32(&a[0], made);
        }
        "div.full.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx) / st.get_f32(&a[2], t, cx, cy, nx)),
        "rcp.approx.f32" => st.set_f32(&a[0], 1.0f32 / st.get_f32(&a[1], t, cx, cy, nx)),
        "rsqrt.approx.f32" => st.set_f32(&a[0], 1.0f32 / st.get_f32(&a[1], t, cx, cy, nx).sqrt()),
        "cvt.rmi.f32.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).floor()),
        "cvt.rpi.f32.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).ceil()),
        "cvt.rni.f32.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).round_ties_even()),
        "cvt.rzi.f32.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).trunc()),
        // Toward zero, saturating, NaN to zero: as Rust casts.
        "cvt.rzi.u32.f32" => st.set(&a[0], u64::from(st.get_f32(&a[1], t, cx, cy, nx) as u32)),
        "selp.u16" | "selp.u32" | "selp.b32" | "selp.f32" => {
            let x = st.get(&a[1], t, cx, cy, nx);
            let y = st.get(&a[2], t, cx, cy, nx);
            let p = st.get(&a[3], t, cx, cy, nx) != 0;
            st.set(&a[0], if p { x } else { y });
        }
        _ if op.starts_with("setp.") => {
            let parts: Vec<&str> = op.split('.').collect();
            let cmp = parts[1];
            let ty = parts[2];
            let res = match ty {
                "u32" => {
                    let x = st.get(&a[1], t, cx, cy, nx) as u32;
                    let y = st.get(&a[2], t, cx, cy, nx) as u32;
                    match cmp {
                        "eq" => x == y,
                        "ne" => x != y,
                        "lt" => x < y,
                        "le" => x <= y,
                        "gt" => x > y,
                        "ge" => x >= y,
                        _ => panic!("unsupported setp.u32 cmp {cmp}"),
                    }
                }
                "u64" => {
                    let x = st.get(&a[1], t, cx, cy, nx);
                    let y = st.get(&a[2], t, cx, cy, nx);
                    match cmp {
                        "eq" => x == y,
                        "ne" => x != y,
                        "lt" => x < y,
                        "le" => x <= y,
                        "gt" => x > y,
                        "ge" => x >= y,
                        _ => panic!("unsupported setp.u64 cmp {cmp}"),
                    }
                }
                "s32" => {
                    let x = st.get(&a[1], t, cx, cy, nx) as i32;
                    let y = st.get(&a[2], t, cx, cy, nx) as i32;
                    match cmp {
                        "eq" => x == y,
                        "ne" => x != y,
                        "lt" => x < y,
                        "le" => x <= y,
                        "gt" => x > y,
                        "ge" => x >= y,
                        _ => panic!("unsupported setp.s32 cmp {cmp}"),
                    }
                }
                "f32" => {
                    let x = st.get_f32(&a[1], t, cx, cy, nx);
                    let y = st.get_f32(&a[2], t, cx, cy, nx);
                    match cmp {
                        "eq" => x == y,
                        "ne" => x != y,
                        "lt" => x < y,
                        "le" => x <= y,
                        "gt" => x > y,
                        "ge" => x >= y,
                        "nan" => x.is_nan() || y.is_nan(),
                        "neu" => x != y,
                        _ => panic!("unsupported setp.f32 cmp {cmp}"),
                    }
                }
                _ => panic!("unsupported setp type {op}"),
            };
            st.set(&a[0], u64::from(res));
        }
        _ => panic!("unhandled PTX op `{op}` with args {a:?}"),
    }
    st.pc += 1;
}
