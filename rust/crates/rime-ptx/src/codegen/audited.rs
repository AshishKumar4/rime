//! Audits one run passed, kept for the next.
//!
//! What [`audit_protocol`](crate::codegen::protocol::audit_protocol) finds of a kernel depends on that kernel, its ABI,
//! its device, the turns its emitter states and the auditor. `RIME_AUDITED` names a directory for one auditor
//! (`tools/rust_inputs.py auditor-digest`) with a file for each kernel it found no defect in. CI keeps that directory from
//! run to run, so a commit audits the kernels it changes.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::codegen::abi::BufferStarts;
use crate::codegen::protocol::Audited;

/// The directory `RIME_AUDITED` names, if set, read once per process.
pub(super) fn directory() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("RIME_AUDITED").map(Into::into)).as_deref()
}

/// What `audit` finds of the kernel `key` names, read from `dir` where an earlier run found no defect in it.
pub(super) fn kept(
    dir: &Path,
    key: &blake3::Hash,
    audit: impl FnOnce() -> Result<Audited, String>,
) -> Result<Audited, String> {
    let path = dir.join(key.to_hex().as_str());
    let failed = |why: String| format!("RIME_AUDITED {}: {why}", path.display());
    match std::fs::read(&path) {
        Ok(bytes) => return decode(&bytes).ok_or_else(|| failed("not an audit".into())),
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(failed(e.to_string())),
    }
    let audited = audit()?;
    if audited.defects.is_empty() {
        rime_fs::write_atomic_nofollow(&path, &encode(&audited)).map_err(|e| failed(e.to_string()))?;
    }
    Ok(audited)
}

fn encode(audited: &Audited) -> Vec<u8> {
    let BufferStarts { args, rets, scratches } = &audited.starts;
    let parts = [args, rets, scratches];
    let mut bytes = audited.alike_turns.to_le_bytes().to_vec();
    bytes.extend(parts.iter().flat_map(|part| (part.len() as u64).to_le_bytes()));
    bytes.extend(parts.into_iter().flatten());
    bytes
}

fn decode(mut bytes: &[u8]) -> Option<Audited> {
    let mut words = [0; 4];
    for word in &mut words {
        let (held, rest) = bytes.split_first_chunk()?;
        (*word, bytes) = (u64::from_le_bytes(*held), rest);
    }
    let [alike_turns, args, rets, scratches] = words;
    let mut part = |len: u64| {
        let (held, rest) = bytes.split_at_checked(usize::try_from(len).ok()?)?;
        bytes = rest;
        Some(held.to_vec())
    };
    let starts = BufferStarts { args: part(args)?, rets: part(rets)?, scratches: part(scratches)? };
    bytes.is_empty().then_some(Audited { defects: Vec::new(), starts, clusters: 0, alike_turns })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::pipeline::{Defect, OverlapRule};

    #[test]
    fn only_an_audit_with_no_defect_stands_for_the_next() {
        let dir = rime_fs::PrivateTempDir::new_in(&std::env::temp_dir(), "rime-audited").unwrap();
        let starts = BufferStarts { args: vec![16, 4], rets: vec![128], scratches: Vec::new() };
        let clean = Audited { defects: Vec::new(), starts: starts.clone(), clusters: 7, alike_turns: 3 };
        let defect = Defect { rule: OverlapRule::NeededWaits, what: "a wait".into() };
        let broken = Audited { defects: vec![defect], ..clean.clone() };
        let audits = [("clean", Ok(clean), 1), ("broken", Ok(broken), 2), ("refused", Err("a race".to_string()), 2)];
        for (name, found, audited) in audits {
            let mut ran = 0;
            for _ in 0..2 {
                let again = kept(dir.path(), &blake3::hash(name.as_bytes()), || {
                    ran += 1;
                    found.clone()
                });
                match (again, &found) {
                    (Ok(again), Ok(found)) => {
                        assert_eq!((&again.defects, &again.starts), (&found.defects, &starts), "{name}");
                        assert_eq!(again.alike_turns, found.alike_turns, "{name}");
                    }
                    (again, found) => assert_eq!(again.err(), found.clone().err(), "{name}"),
                }
            }
            assert_eq!(ran, audited, "{name}");
        }
    }
}
