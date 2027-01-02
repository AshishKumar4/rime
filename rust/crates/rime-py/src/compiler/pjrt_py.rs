//! JAX owns the plugin and handler capsules for the process lifetime.

use std::ffi::c_void;
use std::ptr::null_mut;

use pyo3::prelude::*;
use pyo3::types::PyCapsule;

use crate::errors::val_err;

fn pointer(capsule: &Bound<'_, PyCapsule>) -> PyResult<*mut c_void> {
    let ptr = capsule.pointer();
    if ptr.is_null() {
        return Err(val_err("invalid PJRT capsule"));
    }
    Ok(ptr)
}

#[pyfunction]
fn _pjrt_register_call(
    api: &Bound<'_, PyCapsule>,
    name: &[u8],
    version: i32,
    traits: u32,
    handlers: [Option<Bound<'_, PyCapsule>>; 5],
) -> PyResult<()> {
    let mut pointers = [null_mut(); 5];
    for (p, capsule) in pointers.iter_mut().zip(&handlers) {
        if let Some(capsule) = capsule {
            *p = pointer(capsule)?;
        }
    }
    // SAFETY: JAX passes the API capsule loaded from this wheel and the
    // registration capsules supplied by the provider for the requested ABI.
    let api = unsafe { &*pointer(api)?.cast::<rime_pjrt::Api>() };
    unsafe { api.register_call(name, version, traits, pointers) }.map_err(val_err)
}

#[pyfunction]
#[pyo3(signature = (api, name, id, info=None))]
fn _pjrt_register_type(
    api: &Bound<'_, PyCapsule>,
    name: &str,
    id: &Bound<'_, PyCapsule>,
    info: Option<&Bound<'_, PyCapsule>>,
) -> PyResult<()> {
    let info = info.map_or(Ok(null_mut()), pointer)?;
    // SAFETY: the provider supplies the writable type ID and optional XLA
    // descriptor. The capsules remain borrowed until registration returns.
    let api = unsafe { &*pointer(api)?.cast::<rime_pjrt::Api>() };
    unsafe { api.register_type(name, pointer(id)?, info) }.map_err(val_err)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_pyfunctions!(m, _pjrt_register_call, _pjrt_register_type);
    Ok(())
}
