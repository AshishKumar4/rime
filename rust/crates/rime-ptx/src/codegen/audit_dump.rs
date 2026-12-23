//! The audit's launches as data, for comparing another audit of the same kernels (nvgpu-lean's `NV.Audit`) verdict
//! for verdict: with `RIME_AUDIT_DUMP=DIR` set, each certification (`certify_kernel`) writes `DIR/<name>.ptx`, the text
//! it certifies, and `DIR/<name>.jsonl`: one record per batch of launches the audit runs (each launch as the machine
//! received it: grid, block, cluster, shared bytes, parameters, buffers with their placement and integer contents;
//! the clusters run; the batch's verdict), then the audit's result (its defects, or why it failed). `<name>` is the
//! kernel's symbol, its text's hash and a count, so certifications of one symbol never share files. A write that
//! fails fails the certification. Unset, nothing is written and nothing else changes.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::codegen::ir::PtxKernel;
use crate::codegen::machine::{Launch, ParamValue, buffer_address};
use crate::codegen::pipeline::Defect;
use crate::codegen::semantics::Swizzle;

thread_local! {
    /// The files (without extension) the certification this thread runs writes, while one does.
    static TARGET: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
}

/// Certifications so far, numbering their files.
static COUNT: AtomicU64 = AtomicU64::new(0);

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
    let tiles: Vec<String> = l.pending_tiles.iter().map(|[x, y, z]| format!("[{x},{y},{z}]")).collect();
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

/// A certification's dump, open while it lives: its records go to the files `begin` named.
pub(crate) struct Open(());

impl Drop for Open {
    fn drop(&mut self) {
        TARGET.with(|t| *t.borrow_mut() = None);
    }
}

/// Starts the dump of a certification of `symbol` whose text is `text`, hashed `hash`: writes the text, and has this
/// thread's audit records (`batch`, `result`) go beside it until the returned `Open` drops. `None` when unset.
pub(crate) fn begin(symbol: &str, hash: &[u8; 32], text: &str) -> Result<Option<Open>, String> {
    let Some(dir) = dir() else { return Ok(None) };
    std::fs::create_dir_all(&dir).map_err(|e| format!("RIME_AUDIT_DUMP {}: {e}", dir.display()))?;
    let short: String = hash[..6].iter().map(|b| format!("{b:02x}")).collect();
    let n = COUNT.fetch_add(1, Ordering::Relaxed);
    let base = dir.join(format!("{symbol}-{short}-{n}"));
    let ptx = base.with_extension("ptx");
    std::fs::write(&ptx, text).map_err(|e| format!("RIME_AUDIT_DUMP {}: {e}", ptx.display()))?;
    TARGET.with(|t| *t.borrow_mut() = Some(base));
    Ok(Some(Open(())))
}

/// Appends `line` to this thread's open dump, if any.
fn append(line: &str) -> Result<(), String> {
    let Some(base) = TARGET.with(|t| t.borrow().clone()) else { return Ok(()) };
    let path = base.with_extension("jsonl");
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("RIME_AUDIT_DUMP {}: {e}", path.display()))?;
    f.write_all(line.as_bytes()).map_err(|e| format!("RIME_AUDIT_DUMP {}: {e}", path.display()))
}

/// Records the audit's result: its defects, or why it failed.
pub(crate) fn result(audited: &Result<Vec<Defect>, String>) -> Result<(), String> {
    let line = match audited {
        Ok(defects) => {
            let ds: Vec<String> = defects
                .iter()
                .map(|d| format!("{{\"rule\":{},\"what\":{}}}", string(&format!("{:?}", d.rule)), string(&d.what)))
                .collect();
            format!("{{\"result\":{{\"defects\":[{}]}}}}\n", ds.join(","))
        }
        Err(why) => format!("{{\"result\":{{\"error\":{}}}}}\n", string(why)),
    };
    append(&line)
}

/// Records a batch: its launches with the clusters each ran from (`origins`), and the verdict.
pub(crate) fn batch<'l>(
    kernel: &PtxKernel,
    launches: impl Iterator<Item = (&'l Launch, &'l [[u32; 3]])>,
    verdict: &Result<usize, String>,
) -> Result<(), String> {
    if TARGET.with(|t| t.borrow().is_none()) {
        return Ok(());
    }
    let launches: Vec<String> = launches
        .map(|(l, origins)| format!("{{\"launch\":{},\"origins\":{:?}}}", launch(l), origins))
        .collect();
    let verdict = match verdict {
        Ok(clusters) => format!("{{\"ok\":{clusters}}}"),
        Err(why) => format!("{{\"error\":{}}}", string(why)),
    };
    append(&format!("{{\"kernel\":{},\"launches\":[{}],\"verdict\":{verdict}}}\n", string(&kernel.name), launches.join(",")))
}
