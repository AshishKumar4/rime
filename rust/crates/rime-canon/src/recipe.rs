//! The byte stream each key of [`crate::keys`] hashes, field by field.
//!
//! This module is extracted to Lean (`rust/lean/Rime/Canon/Recipe.lean`): it is loops over slices,
//! the framing's writes and the canonicalizer's heapsort, and nothing Aeneas cannot translate. What
//! is proved there of every function below: a recipe has a stream exactly where its named fields
//! name nothing twice and its mesh axes have sizes; two recipes write one stream exactly where they
//! state the same fields, lists in their order, named fields and sets in any order.

use crate::cert::{SortKey, heapsort};
use crate::framing::DigestWriter;
use crate::keys::{
    AheadArtifactRecipe, ProgramBindingRecipe, RungProgramRecipe, RungRecordRecipe,
};

const DOMAIN_TARGET_ARTIFACT_V1: &[u8] = b"dew.keys.artifact.v1";
const DOMAIN_CONFIG_V1: &[u8] = b"rime.canon.config.v1";
const DOMAIN_PROGRAM_BINDING_V1: &[u8] = b"rime.canon.program_binding.v1";
const DOMAIN_PROGRAM_PLACED_V1: &[u8] = b"rime.canon.program_placed.v1";
const DOMAIN_RUNG_PROGRAM_V1: &[u8] = b"rime.canon.rung_program.v1";
const DOMAIN_RUNG_RECORD_V1: &[u8] = b"rime.canon.rung_record.v1";
const DOMAIN_AHEAD_ARTIFACT_V1: &[u8] = b"rime.canon.ahead_artifact.v1";

/// Why a recipe has no key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecipeFault<'a> {
    /// Two entries of `field` are named `name`.
    Repeated { field: &'static str, name: &'a str },
    /// The mesh axis of this name has no size.
    ZeroAxis(&'a str),
}

/// A target artifact's fields, each identity a digest or a code of its own.
pub(crate) struct ArtifactFields {
    pub semantic_key: [u8; 32],
    pub target_sm: u16,
    pub target_facts: [u8; 32],
    pub schedule_layout: [u8; 32],
    pub compiler_options: [u8; 32],
    pub abi_version: u32,
    pub schema_version: u32,
    pub rules_revision: u32,
    pub assembler: [u8; 32],
}

/// A text's bytes and its place in the list it is of.
struct TextKey {
    text: Vec<u8>,
    place: usize,
}

/// By bytes, then place: no two places tie.
impl SortKey for TextKey {
    fn less(&self, other: &Self, sort_comparisons: &mut usize) -> bool {
        *sort_comparisons += 1;
        let order = bytes_cmp(&self.text, &other.text);
        if order == 0 {
            self.place < other.place
        } else {
            order < 0
        }
    }
}

/// The three-way lexicographic order of two byte strings, a proper prefix first (`str`'s own).
fn bytes_cmp(a: &[u8], b: &[u8]) -> i8 {
    let mut i = 0usize;
    while i < a.len() && i < b.len() {
        if a[i] != b[i] {
            return if a[i] < b[i] { -1 } else { 1 };
        }
        i += 1;
    }
    if i < b.len() {
        -1
    } else if i < a.len() {
        1
    } else {
        0
    }
}

// Each loop below over borrowed texts makes its step in a call: Aeneas joins no loop state that
// holds a borrow read out of another.

/// The sort key of `texts[place]`.
fn text_key(texts: &[&str], place: usize) -> TextKey {
    TextKey {
        text: texts[place].as_bytes().to_vec(),
        place,
    }
}

/// The sort key of the name of `entries[place]`.
fn name_key<V>(entries: &[(&str, V)], place: usize) -> TextKey {
    TextKey {
        text: entries[place].0.as_bytes().to_vec(),
        place,
    }
}

/// `keys` ascending.
fn sorted(mut keys: Vec<TextKey>) -> Vec<TextKey> {
    let mut comparisons = 0usize;
    heapsort(&mut keys, &mut comparisons);
    keys
}

/// The texts, ascending.
fn sorted_texts(texts: &[&str]) -> Vec<TextKey> {
    let mut keys = Vec::with_capacity(texts.len());
    let mut i = 0usize;
    while i < texts.len() {
        keys.push(text_key(texts, i));
        i += 1;
    }
    sorted(keys)
}

/// The entries' names, ascending.
fn sorted_names<V>(entries: &[(&str, V)]) -> Vec<TextKey> {
    let mut keys = Vec::with_capacity(entries.len());
    let mut i = 0usize;
    while i < entries.len() {
        keys.push(name_key(entries, i));
        i += 1;
    }
    sorted(keys)
}

/// Whether `sorted[i]` is the text before it again.
fn repeats(sorted: &[TextKey], i: usize) -> bool {
    i > 0 && bytes_cmp(&sorted[i - 1].text, &sorted[i].text) == 0
}

/// The place of a text two of `sorted` are, if any.
fn repeated(sorted: &[TextKey]) -> Option<usize> {
    let mut i = 0usize;
    while i < sorted.len() {
        if repeats(sorted, i) {
            return Some(sorted[i].place);
        }
        i += 1;
    }
    None
}

/// How many different texts `sorted` holds.
fn distinct(sorted: &[TextKey]) -> u64 {
    let mut count = 0u64;
    let mut i = 0usize;
    while i < sorted.len() {
        if !repeats(sorted, i) {
            count += 1;
        }
        i += 1;
    }
    count
}

fn write_text(w: &mut DigestWriter, texts: &[&str], i: usize) {
    w.write_str(texts[i]);
}

/// Writes how many texts there are, then each in order.
fn write_texts(w: &mut DigestWriter, texts: &[&str]) {
    w.write_u64(texts.len() as u64);
    let mut i = 0usize;
    while i < texts.len() {
        write_text(w, texts, i);
        i += 1;
    }
}

/// Writes the set `texts` holds: how many different texts, then each, ascending.
fn write_text_set(w: &mut DigestWriter, texts: &[&str]) {
    let sorted = sorted_texts(texts);
    w.write_u64(distinct(&sorted));
    let mut i = 0usize;
    while i < sorted.len() {
        if !repeats(&sorted, i) {
            w.write_bytes(&sorted[i].text);
        }
        i += 1;
    }
}

fn write_value(w: &mut DigestWriter, entries: &[(&str, &str)], place: usize) {
    w.write_str(entries[place].1);
}

/// Writes how many entries there are, then each one's name and value, by name ascending. Where two
/// have one name, writes nothing and returns it.
fn write_entries<'a>(w: &mut DigestWriter, entries: &[(&'a str, &str)]) -> Option<&'a str> {
    let names = sorted_names(entries);
    if let Some(place) = repeated(&names) {
        return Some(entries[place].0);
    }
    w.write_u64(names.len() as u64);
    let mut i = 0usize;
    while i < names.len() {
        w.write_bytes(&names[i].text);
        write_value(w, entries, names[i].place);
        i += 1;
    }
    None
}

fn axis_size(mesh: &[(&str, u64)], i: usize) -> u64 {
    mesh[i].1
}

/// The place of the first mesh axis of size zero.
fn zero_axis(mesh: &[(&str, u64)]) -> Option<usize> {
    let mut i = 0usize;
    while i < mesh.len() {
        if axis_size(mesh, i) == 0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn write_axis(w: &mut DigestWriter, mesh: &[(&str, u64)], i: usize) {
    w.write_str(mesh[i].0);
    w.write_u64(mesh[i].1);
}

/// Writes how many axes the mesh has, then each one's name and size in order (the order lays devices
/// out over the mesh); nothing where two share a name or one has no size.
fn write_mesh<'a>(
    w: &mut DigestWriter,
    mesh: &[(&'a str, u64)],
) -> Result<(), RecipeFault<'a>> {
    if let Some(place) = repeated(&sorted_names(mesh)) {
        return Err(RecipeFault::Repeated {
            field: "mesh_shape",
            name: mesh[place].0,
        });
    }
    if let Some(place) = zero_axis(mesh) {
        return Err(RecipeFault::ZeroAxis(mesh[place].0));
    }
    w.write_u64(mesh.len() as u64);
    let mut i = 0usize;
    while i < mesh.len() {
        write_axis(w, mesh, i);
        i += 1;
    }
    Ok(())
}

/// Writes whether there is a digest, then it.
fn write_optional_hash(w: &mut DigestWriter, digest: &Option<[u8; 32]>) {
    match digest {
        Some(digest) => {
            w.write_u8(1);
            w.write_hash32(digest);
        }
        None => w.write_u8(0),
    }
}

/// Writes whether there is a text, then it.
fn write_optional_text(w: &mut DigestWriter, text: Option<&str>) {
    match text {
        Some(text) => {
            w.write_u8(1);
            w.write_str(text);
        }
        None => w.write_u8(0),
    }
}

/// Writes how many devices there are, then each one's id in order.
fn write_devices(w: &mut DigestWriter, devices: &[u32]) {
    w.write_u64(devices.len() as u64);
    let mut i = 0usize;
    while i < devices.len() {
        w.write_u32(devices[i]);
        i += 1;
    }
}

/// Writes how many splits there are, then each in order.
fn write_splits(w: &mut DigestWriter, splits: &[i64]) {
    w.write_u64(splits.len() as u64);
    let mut i = 0usize;
    while i < splits.len() {
        w.write_i64(splits[i]);
        i += 1;
    }
}

pub(crate) fn target_artifact(fields: &ArtifactFields) -> [u8; 32] {
    let mut w = DigestWriter::new(DOMAIN_TARGET_ARTIFACT_V1);
    w.write_hash32(&fields.semantic_key);
    w.write_u16(fields.target_sm);
    w.write_hash32(&fields.target_facts);
    w.write_hash32(&fields.schedule_layout);
    w.write_hash32(&fields.compiler_options);
    w.write_u32(fields.abi_version);
    w.write_u32(fields.schema_version);
    w.write_u32(fields.rules_revision);
    w.write_hash32(&fields.assembler);
    w.finalize().0
}

pub(crate) fn config(domain: &str, canon_version: u32, canon_digest: &[u8; 32]) -> [u8; 32] {
    let mut w = DigestWriter::new(DOMAIN_CONFIG_V1);
    w.write_str(domain);
    w.write_u32(canon_version);
    w.write_hash32(canon_digest);
    w.finalize().0
}

pub(crate) fn program_binding<'a>(
    recipe: &ProgramBindingRecipe<'a>,
) -> Result<[u8; 32], RecipeFault<'a>> {
    let mut w = DigestWriter::new(DOMAIN_PROGRAM_BINDING_V1);
    w.write_str(recipe.program_text_digest);
    w.write_str(recipe.in_tree_digest);
    w.write_str(recipe.out_tree_digest);
    write_texts(&mut w, recipe.arg_types);
    if let Some(name) = write_entries(&mut w, recipe.untold_attrs) {
        return Err(RecipeFault::Repeated {
            field: "untold_attrs",
            name,
        });
    }
    if let Some(name) = write_entries(&mut w, recipe.compiler_options) {
        return Err(RecipeFault::Repeated {
            field: "compiler_options",
            name,
        });
    }
    write_texts(&mut w, recipe.hoisted_constant_digests);
    Ok(w.finalize().0)
}

pub(crate) fn placed_program(program: &[u8; 32], devices: &[u32]) -> [u8; 32] {
    let mut w = DigestWriter::new(DOMAIN_PROGRAM_PLACED_V1);
    w.write_hash32(program);
    write_devices(&mut w, devices);
    w.finalize().0
}

pub(crate) fn rung_program<'a>(
    recipe: &RungProgramRecipe<'a>,
) -> Result<[u8; 32], RecipeFault<'a>> {
    let mut w = DigestWriter::new(DOMAIN_RUNG_PROGRAM_V1);
    w.write_u32(recipe.record_version);
    w.write_str(recipe.traced_digest);
    write_texts(&mut w, recipe.code_digests);
    write_splits(&mut w, recipe.splits);
    write_mesh(&mut w, recipe.mesh_shape)?;
    w.write_str(recipe.target_key);
    if let Some(name) = write_entries(&mut w, recipe.runtime_versions) {
        return Err(RecipeFault::Repeated {
            field: "runtime_versions",
            name,
        });
    }
    if let Some(name) = write_entries(&mut w, recipe.allocator_env) {
        return Err(RecipeFault::Repeated {
            field: "allocator_env",
            name,
        });
    }
    w.write_str(recipe.remat_policy);
    Ok(w.finalize().0)
}

pub(crate) fn rung_record(recipe: &RungRecordRecipe<'_>) -> [u8; 32] {
    let mut w = DigestWriter::new(DOMAIN_RUNG_RECORD_V1);
    w.write_hash32(&recipe.program.0);
    write_text_set(&mut w, recipe.device_limits);
    write_texts(&mut w, recipe.xla_flags);
    w.finalize().0
}

pub(crate) fn ahead_artifact<'a>(
    recipe: &AheadArtifactRecipe<'a>,
) -> Result<[u8; 32], RecipeFault<'a>> {
    let mut w = DigestWriter::new(DOMAIN_AHEAD_ARTIFACT_V1);
    w.write_str(recipe.generation);
    w.write_u32(recipe.device_count);
    write_mesh(&mut w, recipe.mesh_shape)?;
    w.write_str(recipe.build_target_digest);
    w.write_hash32(&recipe.program.0);
    write_optional_hash(&mut w, &recipe.kernel_bundle_digest);
    write_optional_text(&mut w, recipe.topology_digest);
    write_texts(&mut w, recipe.xla_flags);
    Ok(w.finalize().0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keys::{AheadArtifactKey, ProgramBindingKey, RungProgramKey, RungRecordKey};

    /// The v1 stream of `domain`, its fields written out by hand.
    fn stream(domain: &[u8], fields: impl FnOnce(&mut DigestWriter)) -> [u8; 32] {
        let mut w = DigestWriter::new(domain);
        fields(&mut w);
        w.finalize().0
    }

    fn texts(w: &mut DigestWriter, texts: &[&str]) {
        w.write_u64(texts.len() as u64);
        for text in texts {
            w.write_str(text);
        }
    }

    /// Persisted v1 keys: each recipe's stream is the one its domain was first released with, named
    /// fields by name (a proper prefix first), the device limits a set, everything else in order.
    #[test]
    fn v1_streams_are_the_released_ones() {
        let program = ProgramBindingKey::derive(&ProgramBindingRecipe {
            program_text_digest: "text",
            in_tree_digest: "in",
            out_tree_digest: "",
            arg_types: &["f32[2]", "f32[2]", "bf16[]"],
            untold_attrs: &[("ab", "1"), ("a", "2"), ("é", "3"), ("b", "")],
            compiler_options: &[],
            hoisted_constant_digests: &["c1", "c0"],
        })
        .unwrap();
        assert_eq!(
            program.0,
            stream(b"rime.canon.program_binding.v1", |w| {
                w.write_str("text");
                w.write_str("in");
                w.write_str("");
                texts(w, &["f32[2]", "f32[2]", "bf16[]"]);
                w.write_u64(4);
                for text in ["a", "2", "ab", "1", "b", "", "é", "3"] {
                    w.write_str(text);
                }
                w.write_u64(0);
                texts(w, &["c1", "c0"]);
            })
        );
        assert_eq!(
            program.placed(&[3, 1]).0,
            stream(b"rime.canon.program_placed.v1", |w| {
                w.write_hash32(&program.0);
                w.write_u64(2);
                w.write_u32(3);
                w.write_u32(1);
            })
        );

        let rung = RungProgramKey::derive(&RungProgramRecipe {
            record_version: 5,
            traced_digest: "traced",
            code_digests: &["m1", "m0"],
            splits: &[4, -1],
            mesh_shape: &[("tp", 2), ("fsdp", 4)],
            target_key: "sm103a",
            runtime_versions: &[("jaxlib", "2"), ("jax", "1")],
            allocator_env: &[("Z", "z")],
            remat_policy: "auto",
        })
        .unwrap();
        assert_eq!(
            rung.0,
            stream(b"rime.canon.rung_program.v1", |w| {
                w.write_u32(5);
                w.write_str("traced");
                texts(w, &["m1", "m0"]);
                w.write_u64(2);
                w.write_i64(4);
                w.write_i64(-1);
                w.write_u64(2);
                w.write_str("tp");
                w.write_u64(2);
                w.write_str("fsdp");
                w.write_u64(4);
                w.write_str("sm103a");
                w.write_u64(2);
                for text in ["jax", "1", "jaxlib", "2"] {
                    w.write_str(text);
                }
                w.write_u64(1);
                w.write_str("Z");
                w.write_str("z");
                w.write_str("auto");
            })
        );
        assert_eq!(
            RungRecordKey::derive(&RungRecordRecipe {
                program: rung,
                device_limits: &["b", "a", "b", "", "a"],
                xla_flags: &["--y", "--x", "--y"],
            })
            .0,
            stream(b"rime.canon.rung_record.v1", |w| {
                w.write_hash32(&rung.0);
                texts(w, &["", "a", "b"]);
                texts(w, &["--y", "--x", "--y"]);
            })
        );

        let ahead = AheadArtifactRecipe {
            generation: "sm103a",
            device_count: 8,
            mesh_shape: &[("tp", 8)],
            build_target_digest: "built",
            program,
            kernel_bundle_digest: Some([7; 32]),
            topology_digest: None,
            xla_flags: &["--x"],
        };
        assert_eq!(
            AheadArtifactKey::derive(&ahead).unwrap().0,
            stream(b"rime.canon.ahead_artifact.v1", |w| {
                w.write_str("sm103a");
                w.write_u32(8);
                w.write_u64(1);
                w.write_str("tp");
                w.write_u64(8);
                w.write_str("built");
                w.write_hash32(&program.0);
                w.write_bool(true);
                w.write_hash32(&[7; 32]);
                w.write_bool(false);
                texts(w, &["--x"]);
            })
        );
    }

    /// Texts sort as `str` does, places breaking ties, whatever order they come in.
    #[test]
    fn texts_sort_as_str_does() {
        let mut state = 1u64;
        for len in 0..40usize {
            let owned: Vec<String> = (0..len)
                .map(|_| {
                    state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    "abÿ\0".chars().cycle().skip((state >> 40) as usize % 4).take((state >> 50) as usize % 4).collect()
                })
                .collect();
            let texts: Vec<&str> = owned.iter().map(String::as_str).collect();
            let mut want: Vec<(&str, usize)> = texts.iter().copied().zip(0..).collect();
            want.sort_unstable();
            let sorted = sorted_texts(&texts);
            let found: Vec<(&[u8], usize)> =
                sorted.iter().map(|key| (key.text.as_slice(), key.place)).collect();
            let want: Vec<(&[u8], usize)> = want.iter().map(|(text, place)| (text.as_bytes(), *place)).collect();
            assert_eq!(found, want);
        }
    }
}
