use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::sync::Arc;

use cuda_core::{Context, DriverError};

/// Something of cuda-core's whose drop makes its context current, dropped without losing an error the
/// context has yet to report: see [`Unreported`].
#[derive(Debug)]
pub(crate) struct Owned<T> {
    value: ManuallyDrop<T>,
    context: Arc<Context>,
}

impl<T> Owned<T> {
    pub(crate) fn new(context: Arc<Context>, value: T) -> Self {
        Self {
            value: ManuallyDrop::new(value),
            context,
        }
    }
}

impl<T> Deref for Owned<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> Drop for Owned<T> {
    fn drop(&mut self) {
        let _unreported = Unreported::take(&self.context);
        // SAFETY: nothing uses the value after this.
        unsafe { ManuallyDrop::drop(&mut self.value) };
    }
}

/// The error a context has yet to report, if any, put back when this is dropped.
///
/// cuda-core keeps an error from where none can be returned, such as a drop, for the context's next call to
/// report. A drop that makes the context current is such a call and cannot report it, so it would do
/// nothing, and the error would be gone.
pub(crate) struct Unreported<'a> {
    context: &'a Context,
    error: Result<(), DriverError>,
}

impl<'a> Unreported<'a> {
    pub(crate) fn take(context: &'a Context) -> Self {
        Self {
            context,
            error: context.check_err(),
        }
    }
}

impl Drop for Unreported<'_> {
    fn drop(&mut self) {
        self.context.record_err(self.error);
    }
}
