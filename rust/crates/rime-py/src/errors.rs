//! The error rime-py's modules raise for a value Python gave that does not fit, in one place.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}
