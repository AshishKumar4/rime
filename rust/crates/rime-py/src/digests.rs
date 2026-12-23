//! The digests rime-py's modules read from Python, apart from the crate root.

use pyo3::prelude::*;
use rime_canon::framing::from_hex;

use crate::errors::val_err;

pub(crate) fn parse_hash32(hex: &str) -> PyResult<[u8; 32]> {
    from_hex(hex).ok_or_else(|| val_err(format!("expected 64-char hex digest, got {hex:?}")))
}
