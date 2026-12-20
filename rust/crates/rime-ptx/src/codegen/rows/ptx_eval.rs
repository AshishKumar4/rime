//! Deterministic, pure-safe multi-thread PTX behavioral evaluator for Stage 4 `rows` witnesses
//! (`#[cfg(test)]` only, `#![forbid(unsafe_code)]`).
//!
//! Executes emitted PTX across warps/threads with:
//! - exact global buffer bounds checking (catches out-of-bounds / negative-index dereferences),
//! - strict per-byte SMEM cross-lane memory-ordering checking (catches missing `bar.warp.sync` /
//!   `bar.sync` on RAW/WAR/WAW hazards across lanes, including single-warp CTAs),
//! - exact IEEE `f32`, `bf16`, `f16`, OCP `e4m3fn`, and Blackwell `e2m1` conversions,
//! - per-label hit counts (verifies real Sinkhorn checkpointing vs quadratic recomputation).

use std::collections::HashMap;

const SMEM_BASE: u32 = 0x1000_0000;
const GMEM_STRIDE: u64 = 0x0100_0000;
const GMEM_BASE: u64 = 0x2000_0000;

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
        if h_exp < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (1 - h_exp);
        let round = (m + 0x1000 + ((m >> 13) & 1)) >> 13;
        return sign | (round as u16);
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
    U32(u32),
    F32(f32),
}

pub struct EvalResult {
    pub buffers: Vec<Vec<u8>>,
    pub label_hits: HashMap<String, usize>,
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
        if let Some(lbl) = line.strip_suffix(':') {
            let pc = insts.len();
            labels.insert(lbl.to_string(), pc);
            pc_labels.entry(pc).or_default().push(lbl.to_string());
            continue;
        }
        let stmt = line.strip_suffix(';').unwrap_or(line).trim();
        let (pred, rest) = if let Some(after_at) = stmt.strip_prefix('@') {
            let (neg, after_bang) = match after_at.strip_prefix('!') {
                Some(r) => (true, r),
                None => (false, after_at),
            };
            let mut parts = after_bang.splitn(2, char::is_whitespace);
            let preg = parts.next().unwrap().trim().to_string();
            let body = parts.next().unwrap_or("").trim();
            (Some((preg, neg)), body)
        } else {
            (None, stmt)
        };
        let mut parts = rest.splitn(2, char::is_whitespace);
        let op = parts.next().unwrap().trim().to_string();
        let args = match parts.next() {
            Some(a) => split_top_level_args(a),
            None => Vec::new(),
        };
        insts.push(Inst { pred, op, args });
    }
    ParsedKernel {
        insts,
        labels,
        pc_labels,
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
                .parse::<i64>()
                .unwrap_or_else(|e| panic!("bad immediate {t}: {e}")) as u64,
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
            off.checked_add(len).is_some_and(|e| e <= buf.len()),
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

    fn warp_barrier(&mut self, warp: usize) {
        for (w, rs) in self.writer.iter_mut().zip(self.readers.iter_mut()) {
            if let Some(writer_tid) = *w
                && writer_tid / 32 == warp
            {
                *w = None;
            }
            rs.retain(|&r| r / 32 != warp);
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
/// shared memory, returning updated global buffers and per-label entry counts.
pub fn run_ptx_grid(
    ptx_text: &str,
    grid: [u32; 2],
    threads: u32,
    smem_bytes: u32,
    params: &[(&str, ParamVal)],
    buffers: Vec<Vec<u8>>,
) -> EvalResult {
    let parsed = parse_ptx(ptx_text);
    let mut gmem = Gmem { bufs: buffers };
    let mut param_map: HashMap<String, u64> = HashMap::new();
    for (name, val) in params {
        let bits = match *val {
            ParamVal::Buf(idx) => gmem.addr_of(idx),
            ParamVal::U32(v) => v as u64,
            ParamVal::F32(v) => v.to_bits() as u64,
        };
        param_map.insert((*name).to_string(), bits);
    }

    let mut label_hits: HashMap<String, usize> = HashMap::new();
    let n_threads = threads as usize;
    let n_warps = n_threads / 32;

    for cy in 0..grid[1] {
        for cx in 0..grid[0] {
            let mut smem = Smem::new(smem_bytes as usize);
            let mut states: Vec<ThreadState> = (0..n_threads)
                .map(|_| ThreadState::default())
                .collect();
            let mut steps = 0usize;

            loop {
                if states.iter().all(|s| s.done) {
                    break;
                }
                steps += 1;
                assert!(
                    steps < 2_000_000,
                    "PTX evaluator exceeded step budget (possible barrier divergence or infinite loop)"
                );

                // Advance every thread until it hits a sync op (`bar.sync`, `bar.warp.sync`, `shfl.sync`) or finishes.
                let mut progressed = false;
                for (tid, st) in states.iter_mut().enumerate() {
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
                        {
                            break;
                        }
                        progressed = true;
                        let active = match &inst.pred {
                            None => true,
                            Some((preg, neg)) => {
                                let v = st.get(preg, tid as u32, cx, cy, grid[0]) != 0;
                                if *neg { !v } else { v }
                            }
                        };
                        if !active {
                            st.pc += 1;
                            continue;
                        }
                        exec_scalar(
                            inst,
                            st,
                            tid,
                            cx,
                            cy,
                            grid[0],
                            &param_map,
                            &parsed.labels,
                            &mut gmem,
                            &mut smem,
                        );
                    }
                }

                if states.iter().all(|s| s.done) {
                    break;
                }

                // Resolve warp-level syncs (`shfl.sync.bfly.b32`, `bar.warp.sync`).
                let mut warp_resolved = false;
                for w in 0..n_warps {
                    let lo = w * 32;
                    let hi = lo + 32;
                    if states[lo..hi].iter().all(|s| !s.done) {
                        let pc0 = states[lo].pc;
                        if states[lo..hi].iter().all(|s| s.pc == pc0) {
                            let inst = &parsed.insts[pc0];
                            if inst.op == "bar.warp.sync" {
                                smem.warp_barrier(w);
                                for s in &mut states[lo..hi] {
                                    s.pc += 1;
                                }
                                warp_resolved = true;
                            } else if inst.op == "shfl.sync.bfly.b32" {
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
                                for lane in 0..32 {
                                    let peer = lane ^ delta;
                                    states[lo + lane].set(&inst.args[0], vals[peer]);
                                    states[lo + lane].pc += 1;
                                }
                                warp_resolved = true;
                            }
                        }
                    }
                }
                if warp_resolved {
                    continue;
                }

                // Resolve CTA-level `bar.sync 0`.
                if states.iter().all(|s| !s.done) {
                    let pc0 = states[0].pc;
                    if states.iter().all(|s| s.pc == pc0) && parsed.insts[pc0].op == "bar.sync" {
                        smem.cta_barrier();
                        for s in &mut states {
                            s.pc += 1;
                        }
                        continue;
                    }
                }

                assert!(
                    progressed,
                    "deadlock / barrier divergence at CTA ({cx},{cy}): pcs={:?}",
                    states.iter().map(|s| (s.pc, s.done)).take(8).collect::<Vec<_>>()
                );
            }
        }
    }

    EvalResult {
        buffers: gmem.bufs,
        label_hits,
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
    labels: &HashMap<String, usize>,
    gmem: &mut Gmem,
    smem: &mut Smem,
) {
    let t = tid as u32;
    let a = &inst.args;
    let op = inst.op.as_str();
    match op {
        "ret" => {
            st.done = true;
            return;
        }
        "griddepcontrol.wait" | "griddepcontrol.launch_dependents" => {}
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
        "cvta.to.global.u64" => {
            let v = st.get(&a[1], t, cx, cy, nx);
            st.set(&a[0], v);
        }
        "mov.u32" | "mov.u64" | "mov.f32" | "mov.b32" | "mov.b16" => {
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
            } else {
                let v = st.get(&a[1], t, cx, cy, nx);
                st.set(&a[0], v);
            }
        }
        "ld.global.u8" => {
            let addr = st.get(strip_brackets(&a[1]), t, cx, cy, nx);
            st.set(&a[0], gmem.read(addr, 1)[0] as u64);
        }
        "ld.global.u16" | "ld.global.b16" => {
            let addr = st.get(strip_brackets(&a[1]), t, cx, cy, nx);
            let b = gmem.read(addr, 2);
            st.set(&a[0], u16::from_le_bytes([b[0], b[1]]) as u64);
        }
        "ld.global.u32" | "ld.global.f32" | "ld.global.b32" => {
            let addr = st.get(strip_brackets(&a[1]), t, cx, cy, nx);
            let b = gmem.read(addr, 4);
            st.set(&a[0], u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64);
        }
        "ld.global.v4.f32" | "ld.global.v4.b32" => {
            let dsts = strip_braces(&a[0]);
            let addr = st.get(strip_brackets(&a[1]), t, cx, cy, nx);
            assert_eq!(addr % 16, 0, "unaligned ld.global.v4 at {addr:#x}");
            let b = gmem.read(addr, 16);
            for (i, d) in dsts.iter().enumerate() {
                let w = u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
                st.set(d, w as u64);
            }
        }
        "st.global.u8" => {
            let addr = st.get(strip_brackets(&a[0]), t, cx, cy, nx);
            let v = st.get(&a[1], t, cx, cy, nx) as u8;
            gmem.write(addr, &[v]);
        }
        "st.global.u16" | "st.global.b16" => {
            let addr = st.get(strip_brackets(&a[0]), t, cx, cy, nx);
            let v = st.get(&a[1], t, cx, cy, nx) as u16;
            gmem.write(addr, &v.to_le_bytes());
        }
        "st.global.u32" | "st.global.f32" | "st.global.b32" => {
            let addr = st.get(strip_brackets(&a[0]), t, cx, cy, nx);
            let v = st.get(&a[1], t, cx, cy, nx) as u32;
            gmem.write(addr, &v.to_le_bytes());
        }
        "st.global.v4.f32" | "st.global.v4.b32" => {
            let addr = st.get(strip_brackets(&a[0]), t, cx, cy, nx);
            assert_eq!(addr % 16, 0, "unaligned st.global.v4 at {addr:#x}");
            let srcs = strip_braces(&a[1]);
            let mut buf = [0u8; 16];
            for (i, s) in srcs.iter().enumerate() {
                let v = st.get(s, t, cx, cy, nx) as u32;
                buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            gmem.write(addr, &buf);
        }
        "ld.shared.u16" | "ld.shared.b16" => {
            let addr = st.get(strip_brackets(&a[1]), t, cx, cy, nx) as u32;
            let b = smem.read(tid, addr, 2);
            st.set(&a[0], u16::from_le_bytes([b[0], b[1]]) as u64);
        }
        "ld.shared.u32" | "ld.shared.f32" | "ld.shared.b32" => {
            let addr = st.get(strip_brackets(&a[1]), t, cx, cy, nx) as u32;
            let b = smem.read(tid, addr, 4);
            st.set(&a[0], u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64);
        }
        "ld.shared.v4.f32" | "ld.shared.v4.b32" => {
            let dsts = strip_braces(&a[0]);
            let addr = st.get(strip_brackets(&a[1]), t, cx, cy, nx) as u32;
            assert_eq!(addr % 16, 0, "unaligned ld.shared.v4 at {addr:#x}");
            let b = smem.read(tid, addr, 16);
            for (i, d) in dsts.iter().enumerate() {
                let w = u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
                st.set(d, w as u64);
            }
        }
        "st.shared.u16" | "st.shared.b16" => {
            let addr = st.get(strip_brackets(&a[0]), t, cx, cy, nx) as u32;
            let v = st.get(&a[1], t, cx, cy, nx) as u16;
            smem.write(tid, addr, &v.to_le_bytes());
        }
        "st.shared.u32" | "st.shared.f32" | "st.shared.b32" => {
            let addr = st.get(strip_brackets(&a[0]), t, cx, cy, nx) as u32;
            let v = st.get(&a[1], t, cx, cy, nx) as u32;
            smem.write(tid, addr, &v.to_le_bytes());
        }
        "st.shared.v4.f32" | "st.shared.v4.b32" => {
            let addr = st.get(strip_brackets(&a[0]), t, cx, cy, nx) as u32;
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
        "and.b32" | "and.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], (x & y) as u64);
        }
        "shl.b32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], x.wrapping_shl(y) as u64);
        }
        "shr.u32" => {
            let x = st.get(&a[1], t, cx, cy, nx) as u32;
            let y = st.get(&a[2], t, cx, cy, nx) as u32;
            st.set(&a[0], x.wrapping_shr(y) as u64);
        }
        "add.u64" => {
            let x = st.get(&a[1], t, cx, cy, nx);
            let y = st.get(&a[2], t, cx, cy, nx);
            st.set(&a[0], x.wrapping_add(y));
        }
        "mul.lo.u64" => {
            let x = st.get(&a[1], t, cx, cy, nx);
            let y = st.get(&a[2], t, cx, cy, nx);
            st.set(&a[0], x.wrapping_mul(y));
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
        "max.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).max(st.get_f32(&a[2], t, cx, cy, nx))),
        "min.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).min(st.get_f32(&a[2], t, cx, cy, nx))),
        "sqrt.rn.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).sqrt()),
        "rsqrt.approx.ftz.f32" => st.set_f32(&a[0], 1.0f32 / st.get_f32(&a[1], t, cx, cy, nx).sqrt()),
        "rcp.approx.ftz.f32" => st.set_f32(&a[0], 1.0f32 / st.get_f32(&a[1], t, cx, cy, nx)),
        "ex2.approx.f32" | "ex2.approx.ftz.f32" => st.set_f32(&a[0], st.get_f32(&a[1], t, cx, cy, nx).exp2()),
        "cvt.u32.u64" => st.set(&a[0], (st.get(&a[1], t, cx, cy, nx) as u32) as u64),
        "cvt.u64.u32" => st.set(&a[0], (st.get(&a[1], t, cx, cy, nx) as u32) as u64),
        "cvt.u32.u16" => st.set(&a[0], (st.get(&a[1], t, cx, cy, nx) as u16) as u64),
        "cvt.u16.u32" => st.set(&a[0], (st.get(&a[1], t, cx, cy, nx) as u16) as u64),
        "cvt.rn.f32.u32" => st.set_f32(&a[0], (st.get(&a[1], t, cx, cy, nx) as u32) as f32),
        "cvt.rn.bf16.f32" => st.set(&a[0], f32_to_bf16(st.get_f32(&a[1], t, cx, cy, nx)) as u64),
        "cvt.rn.f16.f32" => st.set(&a[0], f32_to_f16(st.get_f32(&a[1], t, cx, cy, nx)) as u64),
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
        "selp.u32" | "selp.f32" => {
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
