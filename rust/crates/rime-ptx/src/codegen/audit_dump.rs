//! The audit's launches as data, for comparing another audit of the same kernels (nvgpu-lean's `NV.Audit`) verdict
//! for verdict: with `RIME_AUDIT_DUMP=DIR` set, each certified kernel writes `DIR/<kernel>.ptx` (its text) and appends
//! to `DIR/<kernel>.jsonl` one record per batch of launches the audit ran: each launch as the machine received it
//! (grid, block, cluster, shared bytes, parameters, buffers with their placement and integer contents), the
//! clusters run, and the batch's verdict. Unset, nothing is written and nothing else changes.

use std::fmt::Write as _;
use std::io::Write as _;

use crate::codegen::ir::PtxKernel;
use crate::codegen::machine::{Launch, ParamValue, buffer_address};
use crate::codegen::semantics::Swizzle;

/// The directory `RIME_AUDIT_DUMP` names, if set.
fn dir() -> Option<std::path::PathBuf> {
    std::env::var_os("RIME_AUDIT_DUMP").map(Into::into)
}

/// `s` as a JSON string.
fn string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn swizzle(s: Swizzle) -> u32 {
    match s {
        Swizzle::None => 0,
        Swizzle::B32 => 32,
        Swizzle::B64 => 64,
        Swizzle::B128 => 128,
    }
}

/// One launch as JSON.
fn launch(l: &Launch) -> String {
    let params: Vec<String> = l
        .params
        .iter()
        .map(|(name, value)| {
            let v = match value {
                ParamValue::Word(w) => format!("{{\"word\":{w}}}"),
                ParamValue::Buffer { buffer, offset } => format!("{{\"buffer\":{buffer},\"offset\":{offset}}}"),
                ParamValue::TensorMap(b) => format!(
                    "{{\"tensor_map\":{{\"rows\":{},\"row_bytes\":{},\"swizzle\":{}}}}}",
                    b.rows,
                    b.row_bytes,
                    swizzle(b.swizzle)
                ),
            };
            format!("[{},{v}]", string(name))
        })
        .collect();
    let buffers: Vec<String> = l
        .buffers
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let words = match &b.words {
                Some(ws) => format!("[{}]", ws.iter().map(u32::to_string).collect::<Vec<_>>().join(",")),
                None => "null".into(),
            };
            format!(
                "{{\"address\":{},\"bytes\":{},\"first\":{},\"words\":{words},\"word_bytes\":{},\"writable\":{},\"initialized\":{},\"scratch\":{}}}",
                buffer_address(i) + b.first,
                b.bytes,
                b.first,
                b.word_bytes,
                b.writable,
                b.initialized,
                b.is_scratch
            )
        })
        .collect();
    let tiles: Vec<String> = l.pending_tiles.iter().map(|t| format!("{t:?}")).collect();
    format!(
        "{{\"grid\":{:?},\"block\":{:?},\"cluster\":{:?},\"smem_bytes\":{},\"shared_symbol\":{},\"params\":[{}],\"buffers\":[{}],\"vector_reductions\":{},\"in_bounds\":{},\"track_scratch_races\":{},\"pending_tiles\":[{}]}}",
        l.grid,
        l.block,
        l.cluster,
        l.smem_bytes,
        l.shared_symbol.as_deref().map_or("null".into(), string),
        params.join(","),
        buffers.join(","),
        l.vector_reductions,
        l.in_bounds,
        l.track_scratch_races,
        tiles.join(",")
    )
}

/// Record a kernel's printed text, which its batches (`batch`) ran.
pub(crate) fn ptx(symbol: &str, text: &str) {
    let Some(dir) = dir() else { return };
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join(format!("{symbol}.ptx")), text);
}

/// Record a batch: its launches with the clusters each ran from (`origins`), and the verdict.
pub(crate) fn batch<'l>(
    kernel: &PtxKernel,
    launches: impl Iterator<Item = (&'l Launch, &'l [[u32; 3]])>,
    verdict: &Result<usize, String>,
) {
    let Some(dir) = dir() else { return };
    let _ = std::fs::create_dir_all(&dir);
    let launches: Vec<String> = launches
        .map(|(l, origins)| format!("{{\"launch\":{},\"origins\":{:?}}}", launch(l), origins))
        .collect();
    let verdict = match verdict {
        Ok(clusters) => format!("{{\"ok\":{clusters}}}"),
        Err(why) => format!("{{\"error\":{}}}", string(why)),
    };
    let line = format!("{{\"kernel\":{},\"launches\":[{}],\"verdict\":{verdict}}}\n", string(&kernel.name), launches.join(","));
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(format!("{}.jsonl", kernel.name))) {
        let _ = f.write_all(line.as_bytes());
    }
}
