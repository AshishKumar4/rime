//! Compiles the C client, and a table of what its compiler makes of the C API's structs.

use std::fmt::Write;
use std::path::Path;

/// Where the Rust declarations are that the table is compared with.
const TYPES: &str = "../rime-pjrt/src/abi/types.rs";

/// The name in C of field `field` of `ty`, which Rust cannot always have.
fn field(ty: &str, field: &str) -> String {
    match (ty, field) {
        (_, "type_") => "type".into(),
        // Both are in a union without a name.
        ("PJRT_NamedValue", "value") => "int64_value".into(),
        ("PJRT_Buffer_MemoryLayout", "value") => "tiled".into(),
        ("PJRT_Api", "struct_size" | "extension_start" | "pjrt_api_version") => field.into(),
        ("PJRT_Api", function) => format!("PJRT_{function}"),
        _ => field.into(),
    }
}

fn main() {
    println!("cargo:rerun-if-changed={TYPES}");
    println!("cargo:rerun-if-changed=c");
    let types = std::fs::read_to_string(TYPES).expect("the declarations of the C API");
    let mut table = String::from(
        "#include <stddef.h>\n#include \"xla/pjrt/c/pjrt_c_api_layouts_extension.h\"\n\
         #include \"xla/pjrt/c/pjrt_c_api_shardings_extension.h\"\n\
         #include \"xla/pjrt/c/pjrt_c_api_stream_extension.h\"\n\
         #include \"xla/pjrt/c/pjrt_c_api_ffi_extension.h\"\n\
         #include \"xla/pjrt/c/pjrt_c_api_gpu_extension.h\"\n\
         #include \"xla/ffi/api/c_api.h\"\n\
         struct entry { const char* name; size_t value; };\n\
         const struct entry rime_layout[] = {\n",
    );
    let mut current = None;
    let mut struct_sizes = Vec::new();
    for line in types.lines() {
        if let Some(name) = line.strip_prefix("pub(crate) struct ").and_then(|rest| rest.strip_suffix(" {")) {
            current = (name.starts_with("PJRT_") || name.starts_with("XLA_FFI_")).then_some((name, false));
        } else if line == "}" {
            current = None;
        } else if let (Some((ty, sized)), Some((name, _))) =
            (&mut current, line.strip_prefix("    pub(crate) ").and_then(|rest| rest.split_once(':')))
        {
            // What has no fields here is not known in C either.
            if !std::mem::replace(sized, true) {
                writeln!(table, "  {{\"{ty}\", sizeof({ty})}},").expect("a string takes any text");
            }
            let member = field(ty, name);
            writeln!(table, "  {{\"{ty}.{name}\", offsetof({ty}, {member})}},").expect("a string takes any text");
        } else if let Some(rest) = line.strip_prefix("pub(crate) const ")
            && let Some((name, _)) = rest.split_once(':')
            && name.ends_with("_STRUCT_SIZE")
        {
            struct_sizes.push(name);
        }
    }
    for name in struct_sizes {
        writeln!(table, "  {{\"{name}\", {name}}},").expect("a string takes any text");
    }
    table.push_str("  {0, 0}};\n");
    let out = std::env::var("OUT_DIR").expect("cargo sets it");
    let generated = Path::new(&out).join("layout.c");
    std::fs::write(&generated, table).expect("a place for generated code");
    cc::Build::new().include("c").file("c/client.c").file(&generated).warnings(true).compile("rime_pjrt_client");
}
