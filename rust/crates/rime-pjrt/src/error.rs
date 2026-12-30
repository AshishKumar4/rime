//! What can go wrong, in the terms PJRT tells its callers.

use std::fmt;

/// A failure, with the code PJRT gives its kind and any structured status payloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub code: Code,
    pub message: String,
    pub payloads: Vec<(String, Vec<u8>)>,
}

/// The codes of the PJRT C API, by their numbers there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Code {
    Cancelled = 1,
    Unknown = 2,
    InvalidArgument = 3,
    DeadlineExceeded = 4,
    NotFound = 5,
    AlreadyExists = 6,
    PermissionDenied = 7,
    ResourceExhausted = 8,
    FailedPrecondition = 9,
    Aborted = 10,
    OutOfRange = 11,
    Unimplemented = 12,
    Internal = 13,
    Unavailable = 14,
    DataLoss = 15,
    Unauthenticated = 16,
}

impl Code {
    pub const ALL: [Self; 16] = [
        Self::Cancelled,
        Self::Unknown,
        Self::InvalidArgument,
        Self::DeadlineExceeded,
        Self::NotFound,
        Self::AlreadyExists,
        Self::PermissionDenied,
        Self::ResourceExhausted,
        Self::FailedPrecondition,
        Self::Aborted,
        Self::OutOfRange,
        Self::Unimplemented,
        Self::Internal,
        Self::Unavailable,
        Self::DataLoss,
        Self::Unauthenticated,
    ];

    pub fn from_i32(code: i32) -> Option<Self> {
        Self::ALL.into_iter().find(|c| *c as i32 == code)
    }
}

impl Error {
    pub fn with_code(code: Code, message: impl Into<String>) -> Self {
        Self { code, message: message.into(), payloads: Vec::new() }
    }

    fn new(code: Code, message: impl Into<String>) -> Self {
        Self::with_code(code, message)
    }

    /// Attaches a keyed binary status payload exposed through `PJRT_Error_ForEachPayload`.
    pub fn with_payload(mut self, key: impl Into<String>, value: Vec<u8>) -> Self {
        self.payloads.push((key.into(), value));
        self
    }

    /// Memory refusal carrying XLA's `stream_executor.MemoryAllocationFailure` payload
    /// (`tf-allocator-allocation-error`).
    pub fn exhausted_memory(
        message: impl Into<String>,
        device_ordinal: i64,
        requested_bytes: u64,
        host: bool,
        allocator: &str,
    ) -> Self {
        let payload = crate::options::write_memory_allocation_failure(
            device_ordinal,
            requested_bytes,
            host,
            allocator,
        );
        Self::exhausted(message).with_payload(crate::options::MEMORY_ALLOCATION_FAILURE_KEY, payload)
    }

    /// The caller asked for something that means nothing.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(Code::InvalidArgument, message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(Code::NotFound, message)
    }

    /// Memory is too little for what was asked: of the device's, for a device's program.
    pub fn exhausted(message: impl Into<String>) -> Self {
        Self::new(Code::ResourceExhausted, message)
    }

    /// Something the system has none of now, but for memory.
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::new(Code::Unavailable, message)
    }

    /// The caller asked for something that is gone, or not there yet.
    pub fn precondition(message: impl Into<String>) -> Self {
        Self::new(Code::FailedPrecondition, message)
    }

    /// The caller asked for something that means something, but nothing Rime does.
    pub fn unimplemented(what: impl fmt::Display) -> Self {
        Self::new(Code::Unimplemented, format!("Rime does not support {what}"))
    }

    /// Rime is wrong.
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(Code::Internal, message)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}
