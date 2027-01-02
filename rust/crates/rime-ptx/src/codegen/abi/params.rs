//! CUDA 12.1 and later, Volta and newer. Each argument starts at
//! its PTX alignment, including tensor maps. See the CUDA C++
//! Programming Guide, Function Parameters.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
pub const CUDA_PARAMETER_BYTES: u32 = 32_764;

/// End of the next argument, including any intervening padding.
/// The three alignments correspond to scalar words, pointers or
/// double words, and by-value tensor maps.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some(end) => (alignment == 4 || alignment == 8 || alignment == 64)
                && end as int == ((used as int + alignment as int - 1) / alignment as int)
                    * alignment as int + size as int
                && end as int <= CUDA_PARAMETER_BYTES as int,
            None => !(alignment == 4 || alignment == 8 || alignment == 64)
                || ((used as int + alignment as int - 1) / alignment as int)
                    * alignment as int + size as int > CUDA_PARAMETER_BYTES as int,
        }
))]
pub const fn parameter_end(used: u16, size: u16, alignment: u16) -> Option<u16> {
    let offset = used as u32;
    #[allow(clippy::manual_div_ceil)]
    let aligned = match alignment {
        4 => (offset + 3) / 4 * 4,
        8 => (offset + 7) / 8 * 8,
        64 => (offset + 63) / 64 * 64,
        _ => return None,
    };
    let end = aligned + size as u32;
    if end > CUDA_PARAMETER_BYTES { None } else { Some(end as u16) }
}
