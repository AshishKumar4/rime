//! XLA protocol buffers at the PJRT boundary, including the delimited
//! metadata preceding an IFRT executable.

use crate::Error;

/// How many copies of a program run at once, and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub replicas: u32,
    pub partitions: u32,
    /// The device of each partition of each replica; empty where the caller leaves it open.
    pub devices: Vec<i64>,
    /// The arguments and the results that may be split over partitions where the program does not say how. Of any others
    /// each partition has all.
    pub inputs: Which,
    pub outputs: Which,
    /// Whether runs are to agree to the bit, each sum taken in one order: what XLA's `xla_gpu_deterministic_ops` and
    /// `xla_gpu_exclude_nondeterministic_ops` ask (`DebugOptions` fields 148 and 297, xla/xla.proto).
    pub deterministic: bool,
}

/// Some of a list: all or none of it where one thing is said, and else as is said of each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Which(pub Vec<bool>);

impl Which {
    pub fn has(&self, nth: usize) -> bool {
        match self.0[..] {
            [all] => all,
            _ => self.0.get(nth).copied().unwrap_or(false),
        }
    }
}

impl Default for Options {
    fn default() -> Self {
        Self {
            replicas: 1,
            partitions: 1,
            devices: Vec::new(),
            inputs: Which::default(),
            outputs: Which::default(),
            deterministic: false,
        }
    }
}

/// One field of a protocol buffer message.
enum Field<'a> {
    Number(u64),
    Bytes(&'a [u8]),
    /// Of a fixed size, as floats are.
    Fixed,
}

fn malformed<T>() -> Result<T, Error> {
    Err(Error::invalid("malformed XLA protocol buffer"))
}

/// Writes `value` as an unsigned LEB128 base-128 varint (7 bits per byte).
pub(crate) fn write_varint(message: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        message.push(value as u8 | 0x80);
        value >>= 7;
    }
    message.push(value as u8);
}

/// Reads an unsigned LEB128 base-128 varint from `message`, advancing the slice.
pub(crate) fn read_varint(message: &mut &[u8]) -> Result<u64, Error> {
    let mut val = 0u64;
    for shift in (0..64).step_by(7) {
        let Some((byte, rest)) = message.split_first() else {
            return malformed();
        };
        *message = rest;
        if shift == 63 && *byte > 1 { return malformed(); }
        val |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(val);
        }
    }
    malformed()
}

fn varint(message: &mut &[u8]) -> Result<u64, Error> {
    read_varint(message)
}

fn take<'a>(message: &mut &'a [u8], count: u64) -> Result<&'a [u8], Error> {
    let split = usize::try_from(count).ok().and_then(|count| message.split_at_checked(count));
    let Some((taken, rest)) = split else {
        return malformed();
    };
    *message = rest;
    Ok(taken)
}

fn delimited<'a>(message: &mut &'a [u8]) -> Result<&'a [u8], Error> {
    let length = varint(message)?;
    take(message, length)
}

/// XLA's `PjRtExecutable::CommonMetadata::Serialize` writes one delimited
/// SerializedXlaExecutableMetadata followed by the PJRT bytes verbatim.
/// Reading a plan needs none of the IFRT-only fields or device bindings.
pub(crate) fn ifrt_payload(mut bytes: &[u8]) -> Result<&[u8], Error> {
    let metadata = delimited(&mut bytes)?;
    fields(metadata, |_, _| Ok(()))?;
    Ok(bytes)
}

/// Calls `each` with the number and content of every field of `message`.
fn fields<'a>(
    mut message: &'a [u8],
    mut each: impl FnMut(u64, Field<'a>) -> Result<(), Error>,
) -> Result<(), Error> {
    while !message.is_empty() {
        let tag = varint(&mut message)?;
        if tag >> 3 == 0 || tag > u64::from(u32::MAX) { return malformed(); }
        let field = match tag & 7 {
            0 => Field::Number(varint(&mut message)?),
            1 => take(&mut message, 8).map(|_| Field::Fixed)?,
            2 => Field::Bytes(delimited(&mut message)?),
            5 => take(&mut message, 4).map(|_| Field::Fixed)?,
            _ => return malformed(),
        };
        each(tag >> 3, field)?;
    }
    Ok(())
}

/// A list of numbers, which is one field where packed and many where not.
fn numbers(field: &Field<'_>, into: &mut Vec<i64>) -> Result<(), Error> {
    match field {
        Field::Number(val) => into.push(*val as i64),
        Field::Bytes(packed) => {
            let mut packed = *packed;
            while !packed.is_empty() {
                into.push(varint(&mut packed)? as i64);
            }
        }
        Field::Fixed => return malformed(),
    }
    Ok(())
}

fn truths(field: &Field<'_>, into: &mut Which) -> Result<(), Error> {
    let mut all = Vec::new();
    numbers(field, &mut all)?;
    into.0.extend(all.into_iter().map(|one| one != 0));
    Ok(())
}

impl Options {
    /// Reads a serialized `CompileOptionsProto`. What it asks of XLA alone is left aside; what would change what
    /// the program takes or returns is refused.
    pub fn read(message: &[u8]) -> Result<Self, Error> {
        let mut options = Self::default();
        fields(message, |number, field| {
            match (number, field) {
                (1, Field::Bytes(layout)) if !layout.is_empty() => {
                    return Err(Error::unimplemented("layouts chosen by the caller"));
                }
                (2, Field::Number(tupled)) if tupled != 0 => {
                    return Err(Error::unimplemented("arguments given as one tuple"));
                }
                (3, Field::Bytes(build)) => options.read_build(build)?,
                _ => {}
            }
            Ok(())
        })?;
        Ok(options)
    }

    /// An `ExecutableBuildOptionsProto`.
    fn read_build(&mut self, message: &[u8]) -> Result<(), Error> {
        let count = |val: u64| u32::try_from(val).ok().filter(|val| *val > 0).map_or_else(malformed, Ok);
        fields(message, |number, field| {
            match (number, field) {
                (2, Field::Bytes(layout)) if !layout.is_empty() => {
                    return Err(Error::unimplemented("layouts chosen by the caller"));
                }
                (3, Field::Bytes(debug)) => self.read_debug(debug)?,
                (4, Field::Number(replicas)) => self.replicas = count(replicas)?,
                (5, Field::Number(partitions)) => self.partitions = count(partitions)?,
                (9, Field::Bytes(assignment)) => self.read_assignment(assignment)?,
                (12, field) => truths(&field, &mut self.outputs)?,
                (18, field) => truths(&field, &mut self.inputs)?,
                _ => {}
            }
            Ok(())
        })
    }

    /// A `DebugOptions`: of XLA's own options, those that ask runs to agree to the bit.
    fn read_debug(&mut self, message: &[u8]) -> Result<(), Error> {
        fields(message, |number, field| {
            if let (148 | 297, Field::Number(asked)) = (number, field) {
                self.deterministic |= asked != 0;
            }
            Ok(())
        })
    }

    /// A `DeviceAssignmentProto`: for each partition, the device of each replica.
    fn read_assignment(&mut self, message: &[u8]) -> Result<(), Error> {
        let mut by_partition: Vec<Vec<i64>> = Vec::new();
        fields(message, |number, field| {
            if let (3, Field::Bytes(computation)) = (number, field) {
                let mut replicas = Vec::new();
                fields(computation, |number, field| if number == 1 { numbers(&field, &mut replicas) } else { Ok(()) })?;
                by_partition.push(replicas);
            }
            Ok(())
        })?;
        let replicas = by_partition.first().map_or(0, Vec::len);
        if by_partition.iter().any(|devices| devices.len() != replicas) {
            return malformed();
        }
        self.devices = (0..replicas).flat_map(|r| by_partition.iter().map(move |devices| devices[r])).collect();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_options_jax_sends_are_read() {
        let message = crate::fixtures::read("compile_options.pb");
        let no = || Which(vec![false]);
        assert_eq!(Options::read(&message), Ok(Options { inputs: no(), outputs: no(), ..Options::default() }));
        for end in 0..message.len() {
            let _ = Options::read(&message[..end]);
        }
    }

    #[test]
    fn a_device_assignment_is_by_replica_and_then_partition() {
        // Two replicas of three partitions; the second partition's devices are not packed.
        let assignment = [
            &[0x08, 2, 0x10, 3][..],
            &[0x1a, 4, 0x0a, 2, 10, 20],
            &[0x1a, 4, 0x08, 11, 0x08, 21],
            &[0x1a, 4, 0x0a, 2, 12, 22],
        ]
        .concat();
        let build = [&[0x20, 2, 0x28, 3, 0x4a, assignment.len() as u8][..], &assignment].concat();
        let message = [&[0x1a, build.len() as u8][..], &build].concat();
        let want = Options { replicas: 2, partitions: 3, devices: vec![10, 11, 12, 20, 21, 22], ..Options::default() };
        assert_eq!(Options::read(&message), Ok(want));
        // What is said of results and of arguments, as a list and one after the other.
        let build = [0x62, 2, 1, 0, 0x90, 1, 1];
        let options = Options::read(&[&[0x1a, build.len() as u8][..], &build].concat()).expect("options");
        assert_eq!([0, 1, 2].map(|nth| options.outputs.has(nth)), [true, false, false]);
        assert_eq!([0, 1, 2].map(|nth| options.inputs.has(nth)), [true, true, true]);
        assert!(Options::read(&[0x10, 1]).is_err());
        assert!(Options::read(&[0x1a, 2, 0x20, 0]).is_err());
    }

    #[test]
    fn deterministic_ops_are_read_from_xla_debug_options() {
        // `xla_gpu_deterministic_ops` (148) and `xla_gpu_exclude_nondeterministic_ops` (297), in the build options'
        // `debug_options` (3), among others of XLA's that say nothing of it.
        let deterministic = |debug: &[u8]| {
            let build = [&[0x1a, debug.len() as u8][..], debug].concat();
            Options::read(&[&[0x1a, build.len() as u8][..], &build].concat()).expect("options").deterministic
        };
        assert!(deterministic(&[0x08, 1, 0xa0, 0x09, 1]));
        assert!(deterministic(&[0xc8, 0x12, 1, 0x08, 0]));
        assert!(!deterministic(&[0xa0, 0x09, 0, 0x08, 1]));
        assert!(!deterministic(&[]));
    }
}
