//! The numbers and byte strings of MLIR bytecode.

use super::Malformed;

/// Reads bytes from the front of a slice.
#[derive(Clone, Copy, Debug)]
pub(super) struct Cursor<'a> {
    bytes: &'a [u8],
    /// Bytes of the whole input before these.
    at: usize,
}

impl<'a> Cursor<'a> {
    pub(super) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    pub(super) const fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub(super) const fn len(&self) -> usize {
        self.bytes.len()
    }

    pub(super) fn bytes(&mut self, count: u64) -> Result<&'a [u8], Malformed> {
        let (taken, rest) = usize::try_from(count)
            .ok()
            .and_then(|count| self.bytes.split_at_checked(count))
            .ok_or_else(|| Malformed::new(format!("the bytecode ends within {count} bytes")))?;
        self.bytes = rest;
        self.at += taken.len();
        Ok(taken)
    }

    /// A part of the input, that knows where it was.
    pub(super) fn part(&mut self, count: u64) -> Result<Self, Malformed> {
        let at = self.at;
        Ok(Self { bytes: self.bytes(count)?, at })
    }

    pub(super) fn byte(&mut self) -> Result<u8, Malformed> {
        Ok(self.bytes(1)?[0])
    }

    /// A number whose first byte says, by its trailing zeros, how many more follow.
    pub(super) fn varint(&mut self) -> Result<u64, Malformed> {
        let first = self.byte()?;
        let more = first.trailing_zeros();
        let mut word = [0; 8];
        if more == 8 {
            word.copy_from_slice(self.bytes(8)?);
            return Ok(u64::from_le_bytes(word));
        }
        word[0] = first;
        word[1..=more as usize].copy_from_slice(self.bytes(more.into())?);
        Ok(u64::from_le_bytes(word) >> (more + 1))
    }

    /// A number whose lowest bit is its sign.
    pub(super) fn signed(&mut self) -> Result<i64, Malformed> {
        let val = self.varint()?;
        Ok((val >> 1) as i64 ^ -((val & 1) as i64))
    }

    /// A number and a flag.
    pub(super) fn flagged(&mut self) -> Result<(u64, bool), Malformed> {
        let val = self.varint()?;
        Ok((val >> 1, val & 1 == 1))
    }

    /// As many of what `read` reads as the number at the front says.
    pub(super) fn list<T>(
        &mut self,
        mut read: impl FnMut(&mut Self) -> Result<T, Malformed>,
    ) -> Result<Vec<T>, Malformed> {
        let count = self.varint()?;
        let mut items = Vec::new();
        for _ in 0..count {
            // Everything in a list takes at least a byte, so a list too long for the input ends here.
            items.push(read(self)?);
        }
        Ok(items)
    }

    pub(super) fn blob(&mut self) -> Result<&'a [u8], Malformed> {
        let len = self.varint()?;
        self.bytes(len)
    }

    /// Text up to the next zero byte.
    pub(super) fn terminated(&mut self) -> Result<&'a str, Malformed> {
        let len = self.bytes.iter().position(|byte| *byte == 0);
        let len = len.ok_or_else(|| Malformed::new("a string in the bytecode never ends"))?;
        let text = self.bytes(len as u64)?;
        self.byte()?;
        std::str::from_utf8(text).map_err(|_| Malformed::new("a string in the bytecode is not UTF-8"))
    }

    /// Skips the filling up to the next multiple of `alignment` bytes of the input.
    pub(super) fn align(&mut self, alignment: u64) -> Result<(), Malformed> {
        if !alignment.is_power_of_two() {
            return Err(Malformed::new(format!("a section is aligned to {alignment} bytes")));
        }
        let over = self.at as u64 & (alignment - 1);
        if over != 0 && self.bytes(alignment - over)?.iter().any(|byte| *byte != 0xcb) {
            return Err(Malformed::new("something other than filling precedes an aligned section"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes `val` as MLIR does: in as few bytes as hold it.
    fn encode(val: u64) -> Vec<u8> {
        let bits = (64 - val.leading_zeros()).max(1);
        let len = bits.div_ceil(7);
        if len > 8 {
            return [&[0][..], &val.to_le_bytes()].concat();
        }
        let word = (val << 1 | 1) << (len - 1);
        word.to_le_bytes()[..len as usize].to_vec()
    }

    #[test]
    fn numbers_of_every_length_come_back() {
        for shift in 0..64 {
            for near in [-1i64, 0, 1] {
                let val = (1u64 << shift).wrapping_add_signed(near);
                let bytes = encode(val);
                let mut cursor = Cursor::new(&bytes);
                assert_eq!(cursor.varint(), Ok(val));
                assert!(cursor.is_empty());
                assert!(Cursor::new(&bytes[..bytes.len() - 1]).varint().is_err());
                let signed = val as i64;
                let bytes = encode((signed << 1 ^ signed >> 63) as u64);
                assert_eq!(Cursor::new(&bytes).signed(), Ok(signed));
            }
        }
    }

    #[test]
    fn a_list_longer_than_its_input_is_an_error() {
        let bytes = [encode(u64::MAX), encode(1)].concat();
        assert!(Cursor::new(&bytes).list(Cursor::varint).is_err());
    }
}
