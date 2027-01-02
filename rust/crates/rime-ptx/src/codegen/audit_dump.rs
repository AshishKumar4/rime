//! The audit's launches as data, for comparing another audit of the same kernels (nvgpu-lean's `NV.Audit`) verdict
//! for verdict: with `RIME_AUDIT_DUMP=DIR` set, each certification (`certify_kernel`) writes `DIR/<name>.ptx`, the text
//! it certifies, and `DIR/<name>.jsonl`, its records in order:
//!
//! * `facts`: the device's shared-memory ceiling;
//! * per batch of launches the audit runs: `batch` (`sweep`, which the verdict rests on, or `alignment`, the
//!   moved-buffer reruns), `runs` (the runs as the queue takes them: each launch as the machine received it, its
//!   number in the batch, and the first CTA of the cluster run), and `verdict` (the clusters run, or why the batch
//!   failed, and its time, less the records' own);
//! * `result`: the audit's defects, or why it failed; whether it ran launches (`replayed`, false when an earlier
//!   certification's verdict was reused); and its time, less the records' own.
//!
//! `<name>` is the kernel's symbol, its text's hash and the first count whose files do not exist yet (reserved by
//! creating them), so no two certifications share files, in one process or across processes. A write that fails
//! fails the certification. Unset, nothing is written and nothing else changes.
//!
//! Investigation tooling: it goes once the comparison decides which audit Rime keeps.

use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::codegen::machine::{Launch, ParamValue, Pattern, Run, Words, buffer_address};
use crate::codegen::pipeline::Defect;
use crate::codegen::semantics::Swizzle;

thread_local! {
    /// The files (without extension) the certification this thread runs writes, while one does, and whether its
    /// audit ran any launch (none when `audit_once` found it already audited).
    static TARGET: RefCell<Option<(PathBuf, bool)>> = const { RefCell::new(None) };
    /// Time spent in this dump's records (formatting and writing them), which the audit's times leave out.
    static OVERHEAD: Cell<Duration> = const { Cell::new(Duration::ZERO) };
    /// When the batch in progress began, and `OVERHEAD` then.
    static BATCH: Cell<Option<(Instant, Duration)>> = const { Cell::new(None) };
}

/// `f`, its time counted as the dump's (`OVERHEAD`).
fn charged<T>(f: impl FnOnce() -> T) -> T {
    let began = Instant::now();
    let out = f();
    OVERHEAD.with(|o| o.set(o.get() + began.elapsed()));
    out
}

/// The directory `RIME_AUDIT_DUMP` names, if set, read once per process.
fn dir() -> Option<&'static std::path::Path> {
    static DIR: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("RIME_AUDIT_DUMP").map(Into::into)).as_deref()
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

/// Variable length buffers stay symbolic. Emit the fixed-size work
/// page in Device.Audit.wordsOf's literal form so replay uses the same
/// pointer words and capacities as the protocol machine.
fn words(input: Words) -> String {
    let Words { count, pattern } = input;
    let fields = match pattern {
        Pattern::WorkPage { .. } => {
            let values = (0..count).filter_map(|i| input.get(i)).collect::<Vec<_>>();
            return format!("{values:?}");
        }
        Pattern::Constant(value) => format!(r#""constant","value":{value}"#),
        Pattern::Index => r#""index""#.into(),
        Pattern::Reversed => r#""reversed""#.into(),
        Pattern::Alternating => r#""alternating""#.into(),
        Pattern::Split { end } => format!(r#""split","end":{end}"#),
    };
    format!(r#"{{"count":{count},"pattern":{fields}}}"#)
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
                ParamValue::TensorMap(b, _) => format!(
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
            let words = b.words.map_or_else(|| "null".into(), words);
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

/// A certification's dump, open while it lives: this thread's records (`runs`, `verdict`, `Open::result`) go to the
/// files `begin` reserved until it drops.
pub(crate) struct Open(());

impl Drop for Open {
    fn drop(&mut self) {
        TARGET.with(|t| *t.borrow_mut() = None);
        BATCH.with(|b| b.set(None));
    }
}

fn io(path: &std::path::Path, e: std::io::Error) -> String {
    format!("RIME_AUDIT_DUMP {}: {e}", path.display())
}

/// Starts the dump of a certification of `symbol` whose text is `text`, hashed `hash`: reserves its files, writes the
/// text, and has this thread's records go beside it until the returned `Open` drops. `None` when unset.
pub(crate) fn begin(symbol: &str, hash: &[u8; 32], text: &str, max_smem_bytes: u32) -> Result<Option<Open>, String> {
    let Some(dir) = dir() else { return Ok(None) };
    std::fs::create_dir_all(dir).map_err(|e| io(dir, e))?;
    let short: String = hash[..6].iter().map(|b| format!("{b:02x}")).collect();
    for n in 0.. {
        let base = dir.join(format!("{symbol}-{short}-{n}"));
        let ptx = base.with_extension("ptx");
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&ptx) {
            Ok(mut f) => {
                f.write_all(text.as_bytes()).map_err(|e| io(&ptx, e))?;
                TARGET.with(|t| *t.borrow_mut() = Some((base, false)));
                OVERHEAD.with(|o| o.set(Duration::ZERO));
                // The device's shared-memory ceiling, which the audit's pipeline rules read beside the ABI's bytes.
                append(&format!("{{\"facts\":{{\"max_smem_bytes\":{max_smem_bytes}}}}}\n"))?;
                return Ok(Some(Open(())));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io(&ptx, e)),
        }
    }
    unreachable!()
}

/// Appends `line` to this thread's open dump, if any.
fn append(line: &str) -> Result<(), String> {
    let Some((base, _)) = TARGET.with(|t| t.borrow().clone()) else { return Ok(()) };
    let path = base.with_extension("jsonl");
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path).map_err(|e| io(&path, e))?;
    f.write_all(line.as_bytes()).map_err(|e| io(&path, e))
}

fn open() -> bool {
    TARGET.with(|t| t.borrow().is_some())
}

impl Open {
    /// Records the audit's result: its defects and the loop turns it took at once (`alike_turns`), or why it failed; whether the records before it are a replayable
    /// audit (`replayed`: it ran launches) or `audit_once` found it audited already; and its time, `elapsed` less
    /// what this dump's records took.
    pub(crate) fn result(&self, audited: Result<(&[Defect], u64), &str>, elapsed: Duration) -> Result<(), String> {
        let replayed = TARGET.with(|t| t.borrow().as_ref().is_some_and(|(_, ran)| *ran));
        let us = elapsed.saturating_sub(OVERHEAD.with(Cell::get)).as_micros();
        let line = match audited {
            Ok((defects, alike_turns)) => {
                let ds: Vec<String> = defects
                    .iter()
                    .map(|d| format!("{{\"rule\":{},\"what\":{}}}", string(&format!("{:?}", d.rule)), string(&d.what)))
                    .collect();
                let defects = ds.join(",");
                format!("{{\"result\":{{\"defects\":[{defects}]}},\"alike_turns\":{alike_turns},\"replayed\":{replayed},\"micros\":{us}}}\n")
            }
            Err(why) => format!("{{\"result\":{{\"error\":{}}},\"replayed\":{replayed},\"micros\":{us}}}\n", string(why)),
        };
        append(&line)
    }
}

/// Records the runs of a batch of launches, as the queue takes them: each run's launch number in the batch (`launch`,
/// whose record is the first run's that names it), its launch, and the first CTA of its cluster. A launch is written
/// out at each run whose launch differs from the run before it's (a stealing run's carries its pending tiles).
pub(crate) fn runs(runs: &[Run<'_>]) -> Result<(), String> {
    if !open() {
        return Ok(());
    }
    charged(|| {
    TARGET.with(|t| {
        if let Some((_, ran)) = t.borrow_mut().as_mut() {
            *ran = true;
        }
    });
    let mut out: Vec<String> = Vec::with_capacity(runs.len());
    let mut last: Option<&Launch> = None;
    for run in runs {
        let same = last.is_some_and(|l| std::ptr::eq(l, run.launch));
        let launch_json = if same { "null".to_string() } else { launch(run.launch) };
        last = Some(run.launch);
        out.push(format!("{{\"launch_index\":{},\"origin\":{:?},\"launch\":{launch_json}}}", run.index, run.origin));
    }
    append(&format!("{{\"runs\":[{}]}}\n", out.join(",")))
    })
}

/// Records the start of a batch of launches: `sweep`, the launches the verdict rests on, or `alignment`, the reruns with
/// buffers moved that only find where buffers must start (their coverage is their own).
pub(crate) fn batch(kind: &str) -> Result<(), String> {
    if !open() {
        return Ok(());
    }
    charged(|| append(&format!("{{\"batch\":{}}}\n", string(kind))))?;
    BATCH.with(|b| b.set(Some((Instant::now(), OVERHEAD.with(Cell::get)))));
    Ok(())
}

/// Records a batch's verdict: the clusters it ran, or why it failed.
pub(crate) fn verdict(verdict: &Result<usize, String>) -> Result<(), String> {
    if !open() {
        return Ok(());
    }
    // The batch's time, less what the dump's records took within it.
    let us = BATCH.with(Cell::get).map_or(0, |(began, before)| {
        began.elapsed().saturating_sub(OVERHEAD.with(Cell::get) - before).as_micros()
    });
    charged(|| {
        let v = match verdict {
            Ok(clusters) => format!("{{\"ok\":{clusters}}}"),
            Err(why) => format!("{{\"error\":{}}}", string(why)),
        };
        append(&format!("{{\"verdict\":{v},\"micros\":{us}}}\n"))
    })
}
