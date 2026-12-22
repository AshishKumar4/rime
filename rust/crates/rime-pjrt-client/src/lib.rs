//! A PJRT client in C, compiled against the API's own header, for checking a plugin the way its callers see it.
//!
//! `c/client.c` goes through the life of a client, a program and its buffers. `c/xla` has the headers, from
//! openxla/xla at 2c6e89b2879476c2f085e044fa1b80e5aca4ac77.

use std::ffi::{CStr, c_char, c_int, c_void};

use rime_pjrt::Api;

#[repr(C)]
struct Entry {
    name: *const c_char,
    value: usize,
}

unsafe extern "C" {
    static rime_layout: [Entry; 0];

    fn rime_run_client(api: *const c_void, program: *const c_char, size: usize) -> c_int;
}

/// Runs the C client with `program`, a module that adds one to three floats, on the plugin behind `api`. The line of
/// `client.c` where something was not as the API says, if any was.
pub fn run(api: &'static Api, program: &[u8]) -> Result<(), i32> {
    // SAFETY: `api` is a table of the functions the header declares, and `program` is as long as it says.
    let line = unsafe { rime_run_client((&raw const *api).cast(), program.as_ptr().cast(), program.len()) };
    if line == 0 { Ok(()) } else { Err(line) }
}

/// The size of each struct of the API and the offset of each of its fields, as a C compiler has them.
pub fn layout() -> Vec<(String, usize)> {
    let mut found = Vec::new();
    let mut entry = &raw const rime_layout as *const Entry;
    loop {
        // SAFETY: the table ends with an entry without a name, and this goes no further.
        let Entry { name, value } = unsafe { entry.read() };
        if name.is_null() {
            return found;
        }
        // SAFETY: names are string literals.
        found.push((unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned(), value));
        // SAFETY: this was not the last entry.
        entry = unsafe { entry.add(1) };
    }
}
