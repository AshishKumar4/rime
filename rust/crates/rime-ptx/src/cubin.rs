//! Native pure-Rust ELF64 CUBIN `.nv.info` parser and `nvdisasm` SASS auditor.

use std::path::Path;
use std::process::Command;

use rime_fs::PrivateTempDir;

use crate::PtxError;

const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EM_CUDA: u16 = 190;
/// Relocatable ELF object (`ptxas --compile-only`; must be device-linked before execution).
pub const ET_REL: u16 = 1;
/// Linked executable ELF CUBIN (`ptxas` whole-program or `nvlink` output; launch-ready).
pub const ET_EXEC: u16 = 2;

// `.nv.info` attribute formats (`EIFMT_*`).
const EIFMT_NVAL: u8 = 0x01;
const EIFMT_BVAL: u8 = 0x02;
const EIFMT_HVAL: u8 = 0x03;
const EIFMT_SVAL: u8 = 0x04;

// `.nv.info` attribute codes (`EIATTR_*`).
const EIATTR_MAX_THREADS: u8 = 0x05;
const EIATTR_FRAME_SIZE: u8 = 0x11;
const EIATTR_MIN_STACK_SIZE: u8 = 0x12;
const EIATTR_REGCOUNT: u8 = 0x2f;

/// Structured per-kernel resource metadata extracted directly from CUBIN ELF64 `.nv.info`
/// and `.symtab`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelCubinInfo {
    pub name: String,
    /// True iff the CUBIN contains a non-empty executable `SHT_PROGBITS | SHF_EXECINSTR`
    /// section containing this function's code (not merely `.nv.info` resource metadata).
    pub has_text: bool,
    /// True iff `.symtab` exports `name` as a defined global/weak `STT_FUNC` symbol carrying
    /// `STO_CUDA_ENTRY` (`0x10` in `st_other`) whose section is a non-empty executable
    /// `SHT_PROGBITS | SHF_EXECINSTR` section with `[st_value..st_value + st_size]` in bounds.
    /// Device-only callees (`.func`) have `is_kernel_entry == false`.
    pub is_kernel_entry: bool,
    pub registers: u32,
    pub has_regcount: bool,
    pub frame_bytes: u32,
    pub min_stack_bytes: u32,
    pub static_smem_bytes: u32,
    pub max_threads: Option<(u32, u32, u32)>,
}

/// Top-level inspection summary of an assembled CUBIN binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubinInfo {
    /// ELF header `e_type` (`ET_EXEC = 2` for launch-ready CUBINs; `ET_REL = 1` for unlinked objects).
    pub elf_type: u16,
    pub elf_flags: u32,
    /// CUDA machine number after decoding the ABI-specific processor field.
    pub elf_sm: u32,
    pub kernels: Vec<KernelCubinInfo>,
}

impl CubinInfo {
    /// Returns true iff this binary is a linked executable CUBIN (`e_type == ET_EXEC`) ready for
    /// `cuModuleLoadData` / XLA FFI execution without device linking.
    pub const fn is_executable(&self) -> bool {
        self.elf_type == ET_EXEC
    }
}

/// Decoded SASS audit findings from `nvdisasm`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SassAudit {
    pub local_loads: u32,
    pub local_stores: u32,
    pub uses_tmem: bool,
    pub setmaxnreg_ops: u32,
    pub wgmma_ops: u32,
    /// Hopper warpgroup MMA instructions (`HGMMA`, `QGMMA`, `IGMMA`, `BGMMA`, `GMMA`), excluding
    /// synchronization instructions (`WARPGROUP.ARRIVE`, `WARPGROUP.DEPBAR`).
    pub wgmma_mma_ops: u32,
    /// `WARPGROUP.DEPBAR` wait instructions draining asynchronous warpgroup MMA groups.
    pub warpgroup_depbars: u32,
    /// `WARPGROUP.DEPBAR` instructions draining pending warpgroup MMA groups to zero (`0x0`).
    pub warpgroup_depbar_zero: u32,
    /// Zero-drain `WARPGROUP.DEPBAR` waits that drained a single pending warpgroup MMA instruction.
    pub wgmma_single_drains: u32,
    /// Longest consecutive run of single-MMA-to-zero-drain steps within one basic block.
    pub max_serialized_wgmma_run: u32,
    /// Uniform-register spills into general-purpose registers (`MOV.SPILL`).
    pub uniform_spills: u32,
    /// Uniform-register fills from general-purpose registers (`R2UR.FILL`).
    pub uniform_fills: u32,
    /// Non-fill GPR-to-uniform register transfers (`R2UR`, `R2UR.BROADCAST`, etc.).
    pub r2ur_ops: u32,
    pub tcgen05_ops: u32,
}

impl SassAudit {
    pub const fn has_spills(&self) -> bool {
        self.local_loads > 0 || self.local_stores > 0
    }

    pub const fn has_uniform_spills(&self) -> bool {
        self.uniform_spills > 0 || self.uniform_fills > 0
    }

    /// Returns true when any basic block contains at least two consecutive single-MMA-to-zero-drain
    /// (`HGMMA/QGMMA -> WARPGROUP.DEPBAR 0x0`) steps instead of pipelined warpgroup MMA groups.
    pub const fn is_wgmma_serialized(&self) -> bool {
        self.max_serialized_wgmma_run >= 2
    }
}

/// Parses an ELF64 CUDA CUBIN directly in Rust to extract `.nv.info` register, frame, stack,
/// thread, and static shared-memory counts.
pub fn inspect_cubin(bytes: &[u8]) -> Result<CubinInfo, PtxError> {
    if bytes.len() < 64 {
        return Err(PtxError::InvalidCubin("file shorter than ELF64 header".into()));
    }
    if &bytes[0..4] != ELF_MAGIC {
        return Err(PtxError::InvalidCubin("missing ELF magic".into()));
    }
    if bytes[4] != ELFCLASS64 || bytes[5] != ELFDATA2LSB {
        return Err(PtxError::InvalidCubin(
            "expected 64-bit little-endian ELF".into(),
        ));
    }
    let e_type = read_u16(bytes, 16)?;
    let e_machine = read_u16(bytes, 18)?;
    if e_machine != EM_CUDA {
        return Err(PtxError::InvalidCubin(format!(
            "expected EM_CUDA (190), found e_machine={e_machine}"
        )));
    }
    let e_shoff = read_u64(bytes, 40)? as usize;
    let e_flags = read_u32(bytes, 48)?;
    // ELFObjectFileBase::getNVPTXCPUName in LLVM uses EI_ABIVERSION
    // (not the target generation) to distinguish these flag layouts.
    const EI_ABIVERSION: usize = 8;
    const CUDA_V1: u8 = 7;
    let elf_sm = if bytes[EI_ABIVERSION] == CUDA_V1 { e_flags & 0xff } else { (e_flags & 0xff00) >> 8 };
    let e_shentsize = read_u16(bytes, 58)? as usize;
    let e_shnum = read_u16(bytes, 60)? as usize;
    let e_shstrndx = read_u16(bytes, 62)? as usize;

    if e_shentsize < 64 || e_shnum == 0 {
        return Err(PtxError::InvalidCubin("invalid ELF64 section table".into()));
    }
    let sh_table_end = e_shoff
        .checked_add(e_shentsize.saturating_mul(e_shnum))
        .ok_or_else(|| PtxError::InvalidCubin("section table offset overflow".into()))?;
    if sh_table_end > bytes.len() || e_shstrndx >= e_shnum {
        return Err(PtxError::InvalidCubin("section table out of bounds".into()));
    }

    struct Section {
        name_off: usize,
        sh_type: u32,
        sh_flags: u64,
        offset: usize,
        size: usize,
        sh_link: u32,
        sh_info: u32,
        sh_entsize: usize,
    }

    let mut sections = Vec::with_capacity(e_shnum);
    for i in 0..e_shnum {
        let base = e_shoff + i * e_shentsize;
        sections.push(Section {
            name_off: read_u32(bytes, base)? as usize,
            sh_type: read_u32(bytes, base + 4)?,
            sh_flags: read_u64(bytes, base + 8)?,
            offset: read_u64(bytes, base + 24)? as usize,
            size: read_u64(bytes, base + 32)? as usize,
            sh_link: read_u32(bytes, base + 40)?,
            sh_info: read_u32(bytes, base + 44)?,
            sh_entsize: read_u64(bytes, base + 56)? as usize,
        });
    }

    let shstr_sec = &sections[e_shstrndx];
    let shstr = slice_checked(bytes, shstr_sec.offset, shstr_sec.size)?;

    fn read_cstr(table: &[u8], off: usize) -> &str {
        if off >= table.len() {
            return "";
        }
        let tail = &table[off..];
        let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
        std::str::from_utf8(&tail[..end]).unwrap_or("")
    }
    let section_name = |off: usize| -> &str { read_cstr(shstr, off) };

    // Parse `.symtab` (`SHT_SYMTAB = 2`) + its linked `.strtab` and optional `SHT_SYMTAB_SHNDX`
    // (`18`) so both global `.nv.info` symbol references AND launchable CUDA kernel entries
    // (`STT_FUNC` + `STB_GLOBAL`/`STB_WEAK` + `STO_CUDA_ENTRY` defined in executable text) are
    // resolved accurately.
    const SHT_PROGBITS: u32 = 1;
    const SHT_SYMTAB: u32 = 2;
    const SHT_SYMTAB_SHNDX: u32 = 18;
    const SHF_EXECINSTR: u64 = 0x4;
    const SHN_UNDEF: u16 = 0;
    const SHN_LORESERVE: u16 = 0xff00;
    const SHN_XINDEX: u16 = 0xffff;
    const STT_FUNC: u8 = 2;
    const STB_GLOBAL: u8 = 1;
    const STB_WEAK: u8 = 2;
    const STO_CUDA_ENTRY: u8 = 0x10;

    let mut static_smem: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut text_regs: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut kernels: std::collections::BTreeMap<String, KernelCubinInfo> =
        std::collections::BTreeMap::new();

    for sec in &sections {
        let name = section_name(sec.name_off);
        if let Some(kname) = name.strip_prefix(".nv.shared.") {
            static_smem.insert(kname.to_string(), sec.size as u32);
        } else if let Some(kname) = name.strip_prefix(".text.") {
            let is_exec_progbits = sec.sh_type == SHT_PROGBITS
                && (sec.sh_flags & SHF_EXECINSTR) != 0
                && sec.size > 0;
            if is_exec_progbits {
                // Verify the executable text payload lies within the CUBIN buffer.
                let _ = slice_checked(bytes, sec.offset, sec.size)?;
            }
            let regs = sec.sh_info >> 24;
            text_regs.insert(kname.to_string(), regs);
            let entry = kernels.entry(kname.to_string()).or_insert_with(|| KernelCubinInfo {
                name: kname.to_string(),
                has_text: false,
                is_kernel_entry: false,
                registers: regs,
                has_regcount: false,
                frame_bytes: 0,
                min_stack_bytes: 0,
                static_smem_bytes: 0,
                max_threads: None,
            });
            if is_exec_progbits {
                entry.has_text = true;
            }
        }
    }

    let mut sym_names: Vec<String> = Vec::new();
    if let Some((symtab_idx, symtab)) = sections
        .iter()
        .enumerate()
        .find(|(_, s)| s.sh_type == SHT_SYMTAB)
    {
        let entsize = if symtab.sh_entsize >= 24 { symtab.sh_entsize } else { 24 };
        let strtab_bytes = sections
            .get(symtab.sh_link as usize)
            .and_then(|s| slice_checked(bytes, s.offset, s.size).ok())
            .unwrap_or(&[]);
        let shndx_bytes = sections
            .iter()
            .find(|s| s.sh_type == SHT_SYMTAB_SHNDX && s.sh_link as usize == symtab_idx)
            .and_then(|s| slice_checked(bytes, s.offset, s.size).ok());
        let sym_bytes = slice_checked(bytes, symtab.offset, symtab.size)?;
        let count = sym_bytes.len() / entsize;
        sym_names.reserve(count);
        for idx in 0..count {
            let off = idx * entsize;
            let st_name = read_u32(sym_bytes, off)? as usize;
            let st_info = sym_bytes[off + 4];
            let st_other = sym_bytes[off + 5];
            let st_shndx = read_u16(sym_bytes, off + 6)?;
            let st_value = read_u64(sym_bytes, off + 8)? as usize;
            let st_size = read_u64(sym_bytes, off + 16)? as usize;
            let sym_name = read_cstr(strtab_bytes, st_name).to_string();
            sym_names.push(sym_name.clone());

            if sym_name.is_empty() || (st_info & 0x0f) != STT_FUNC {
                continue;
            }
            let resolved_shndx: Option<usize> = if st_shndx == SHN_XINDEX {
                shndx_bytes
                    .and_then(|tb| read_u32(tb, idx * 4).ok())
                    .map(|v| v as usize)
            } else if st_shndx != SHN_UNDEF && st_shndx < SHN_LORESERVE {
                Some(st_shndx as usize)
            } else {
                None
            };
            let Some(shndx) = resolved_shndx else {
                continue;
            };
            let Some(sec) = sections.get(shndx) else {
                continue;
            };
            if sec.sh_type != SHT_PROGBITS || (sec.sh_flags & SHF_EXECINSTR) == 0 || sec.size == 0 {
                continue;
            }
            let _ = slice_checked(bytes, sec.offset, sec.size)?;
            if st_value >= sec.size
                || st_value
                    .checked_add(st_size)
                    .is_none_or(|end| end > sec.size)
            {
                continue;
            }
            let bind = st_info >> 4;
            let exported_entry =
                (bind == STB_GLOBAL || bind == STB_WEAK) && (st_other & STO_CUDA_ENTRY) != 0;
            let regs = text_regs
                .get(&sym_name)
                .copied()
                .unwrap_or(sec.sh_info >> 24);
            let entry = kernels.entry(sym_name.clone()).or_insert_with(|| KernelCubinInfo {
                name: sym_name,
                has_text: false,
                is_kernel_entry: false,
                registers: regs,
                has_regcount: false,
                frame_bytes: 0,
                min_stack_bytes: 0,
                static_smem_bytes: 0,
                max_threads: None,
            });
            entry.has_text = true;
            if exported_entry {
                entry.is_kernel_entry = true;
            }
        }
    }

    // Parse BOTH global `.nv.info` (where CUDA 12/13 `ptxas` places symbol-indexed `EIATTR_REGCOUNT`
    // and `EIATTR_FRAME_SIZE`) AND per-kernel `.nv.info.<func>` sections.
    for sec in &sections {
        let name = section_name(sec.name_off);
        let section_kernel = if name == ".nv.info" {
            None
        } else if let Some(kname) = name.strip_prefix(".nv.info.") {
            Some(kname)
        } else {
            continue;
        };
        let data = slice_checked(bytes, sec.offset, sec.size)?;

        let mut pos = 0usize;
        while pos + 4 <= data.len() {
            let fmt = data[pos];
            let attr = data[pos + 1];
            let val_or_len = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);
            pos += 4;
            match fmt {
                EIFMT_NVAL | EIFMT_BVAL | EIFMT_HVAL => {}
                EIFMT_SVAL => {
                    let sz = val_or_len as usize;
                    if pos + sz > data.len() {
                        break;
                    }
                    let payload = &data[pos..pos + sz];
                    pos += sz;

                    // Resolve target kernel: per-section name first, else symbol table index in payload[0..4].
                    let resolved_name: Option<String> = if let Some(k) = section_kernel {
                        Some(k.to_string())
                    } else if payload.len() >= 8 {
                        let sym_idx = read_u32(payload, 0)? as usize;
                        sym_names
                            .get(sym_idx)
                            .filter(|s| !s.is_empty())
                            .cloned()
                            .or_else(|| {
                                if kernels.len() == 1 {
                                    kernels.keys().next().cloned()
                                } else if kernels.is_empty() {
                                    Some(String::new())
                                } else {
                                    None
                                }
                            })
                    } else {
                        None
                    };

                    let Some(kname) = resolved_name else {
                        continue;
                    };
                    let entry = kernels.entry(kname.clone()).or_insert_with(|| KernelCubinInfo {
                        name: kname.clone(),
                        has_text: false,
                        is_kernel_entry: false,
                        registers: text_regs.get(&kname).copied().unwrap_or(0),
                        has_regcount: false,
                        frame_bytes: 0,
                        min_stack_bytes: 0,
                        static_smem_bytes: 0,
                        max_threads: None,
                    });

                    match attr {
                        EIATTR_REGCOUNT if payload.len() >= 8 => {
                            entry.registers = entry.registers.max(read_u32(payload, 4)?);
                            entry.has_regcount = true;
                        }
                        EIATTR_FRAME_SIZE if payload.len() >= 8 => {
                            entry.frame_bytes = entry.frame_bytes.max(read_u32(payload, 4)?);
                        }
                        EIATTR_MIN_STACK_SIZE if payload.len() >= 8 => {
                            entry.min_stack_bytes = entry.min_stack_bytes.max(read_u32(payload, 4)?);
                        }
                        EIATTR_MAX_THREADS if payload.len() >= 12 => {
                            entry.max_threads = Some((
                                read_u32(payload, 0)?,
                                read_u32(payload, 4)?,
                                read_u32(payload, 8)?,
                            ));
                        }
                        _ => {}
                    }
                }
                _ => break,
            }
        }
    }

    for (kname, info) in &mut kernels {
        if let Some(&smem) = static_smem.get(kname) {
            info.static_smem_bytes = smem;
        }
    }

    Ok(CubinInfo {
        elf_type: e_type,
        elf_flags: e_flags,
        elf_sm,
        kernels: kernels.into_values().collect(),
    })
}

/// Runs `nvdisasm` on a CUBIN binary and extracts structured SASS findings.
pub fn audit_sass(
    cubin: &[u8],
    nvdisasm_path: &Path,
    scratch_dir: &Path,
) -> Result<SassAudit, PtxError> {
    let work_dir =
        PrivateTempDir::new_in(scratch_dir, "dew-disasm").map_err(|err| PtxError::Io {
            path: scratch_dir.display().to_string(),
            source: std::io::Error::other(err.to_string()),
        })?;
    let cubin_path = work_dir.path().join("kernel.cubin");
    std::fs::write(&cubin_path, cubin).map_err(|source| PtxError::Io {
        path: cubin_path.display().to_string(),
        source,
    })?;

    let output = Command::new(nvdisasm_path)
        .arg(&cubin_path)
        .output()
        .map_err(|source| PtxError::ToolSpawn {
            tool: "nvdisasm",
            path: nvdisasm_path.display().to_string(),
            source,
        })?;
    drop(work_dir);
    if !output.status.success() {
        return Err(PtxError::DisasmFailed {
            code: output.status.code().unwrap_or(-1),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }

    let listing = String::from_utf8_lossy(&output.stdout);
    let info = inspect_cubin(cubin)?;
    let entries = info.kernels.iter().filter(|k| k.is_kernel_entry).map(|k| k.name.as_str());
    audit_sass_listing(&listing, entries)
}

fn audit_sass_listing<'a>(
    listing: &str,
    entries: impl Iterator<Item = &'a str>,
) -> Result<SassAudit, PtxError> {
    let (audit, decoded) = scan_sass_listing(listing);
    for entry in entries {
        if !decoded.contains(entry) {
            return Err(PtxError::MissingDisassembly(entry.to_owned()));
        }
    }
    if decoded.is_empty() {
        return Err(PtxError::MissingDisassembly("any executable section".into()));
    }
    Ok(audit)
}

enum SassLine<'a> {
    Ignore,
    Boundary,
    Instruction(&'a str),
}

fn classify_sass_line(line: &str) -> SassLine<'_> {
    let mut s = line.trim();
    while let Some(rest) = s.strip_prefix("/*") {
        let Some(end) = rest.find("*/") else {
            return SassLine::Ignore;
        };
        s = rest[end + 2..].trim_start();
    }
    if let Some(idx) = s.find("//") {
        s = s[..idx].trim_end();
    }
    if let Some(idx) = s.find("/*") {
        s = s[..idx].trim_end();
    }
    let s = s
        .trim()
        .trim_start_matches('{')
        .trim_end_matches('}')
        .trim()
        .trim_end_matches(';')
        .trim();
    if s.is_empty() {
        SassLine::Ignore
    } else if s.starts_with('.') || s.ends_with(':') {
        SassLine::Boundary
    } else {
        SassLine::Instruction(s)
    }
}

fn parse_sass_imm(tok: &str) -> Option<u32> {
    let t = tok.trim().trim_matches(',');
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u32>().ok()
    }
}

/// Scans decoded SASS instruction text for local/uniform spills and Hopper/Blackwell tensor ops.
pub fn parse_sass_listing(listing: &str) -> SassAudit {
    scan_sass_listing(listing).0
}

fn scan_sass_listing(listing: &str) -> (SassAudit, std::collections::BTreeSet<&str>) {
    let mut decoded = std::collections::BTreeSet::new();
    let mut section = None;
    let mut audit = SassAudit {
        local_loads: 0,
        local_stores: 0,
        uses_tmem: false,
        setmaxnreg_ops: 0,
        wgmma_ops: 0,
        wgmma_mma_ops: 0,
        warpgroup_depbars: 0,
        warpgroup_depbar_zero: 0,
        wgmma_single_drains: 0,
        max_serialized_wgmma_run: 0,
        uniform_spills: 0,
        uniform_fills: 0,
        r2ur_ops: 0,
        tcgen05_ops: 0,
    };
    let mut pending_wgmma: u32 = 0;
    let mut serialized_run: u32 = 0;
    for line in listing.lines() {
        let body = match classify_sass_line(line) {
            SassLine::Ignore => continue,
            SassLine::Boundary => {
                let mut directive = line.split_whitespace();
                if directive.next() == Some(".section") {
                    section = directive.next()
                        .and_then(|name| name.split(',').next())
                        .and_then(|name| name.trim_matches('"').strip_prefix(".text."));
                }
                pending_wgmma = 0;
                serialized_run = 0;
                continue;
            }
            SassLine::Instruction(body) => body,
        };
        let mut parts = body.split_whitespace();
        let Some(mut op) = parts.next() else {
            continue;
        };
        while op.starts_with('@') {
            let Some(next) = parts.next() else {
                op = "";
                break;
            };
            op = next;
        }
        if op.is_empty() {
            continue;
        }
        let base = op.split('.').next().unwrap_or(op);
        // Real nvdisasm instructions carry a hexadecimal PC. Labels,
        // section headers and diagnostic text cannot certify a kernel.
        if let Some(name) = section
            && let Some((addr, _)) = line.trim_start().strip_prefix("/*").and_then(|s| s.split_once("*/"))
            && u64::from_str_radix(addr.trim(), 16).is_ok()
            && base.starts_with(|c: char| c.is_ascii_uppercase())
        {
            decoded.insert(name);
        }
        if matches!(
            base,
            "BRA"
                | "BRX"
                | "JMP"
                | "JMX"
                | "CALL"
                | "RET"
                | "EXIT"
                | "BREAK"
                | "BSSY"
                | "BSYNC"
                | "BAR"
                | "WARPSYNC"
                | "KILL"
                | "TRAP"
        ) {
            pending_wgmma = 0;
            serialized_run = 0;
            continue;
        }
        if base == "LDL" {
            audit.local_loads += 1;
        } else if base == "STL" {
            audit.local_stores += 1;
        } else if matches!(base, "USETMAXREG" | "SETMAXREG") {
            audit.setmaxnreg_ops += 1;
        } else if matches!(base, "GMMA" | "HGMMA" | "QGMMA" | "IGMMA" | "BGMMA") {
            audit.wgmma_mma_ops += 1;
            audit.wgmma_ops += 1;
            pending_wgmma = pending_wgmma.saturating_add(1);
        } else if base == "WARPGROUP" {
            audit.wgmma_ops += 1;
            if op == "WARPGROUP.DEPBAR" || op.starts_with("WARPGROUP.DEPBAR.") {
                audit.warpgroup_depbars += 1;
                let imm = parts
                    .flat_map(|tok| tok.split(','))
                    .rfind(|t| !t.is_empty())
                    .and_then(parse_sass_imm);
                if imm == Some(0) {
                    audit.warpgroup_depbar_zero += 1;
                    if pending_wgmma == 1 {
                        audit.wgmma_single_drains += 1;
                        serialized_run = serialized_run.saturating_add(1);
                        audit.max_serialized_wgmma_run =
                            audit.max_serialized_wgmma_run.max(serialized_run);
                    } else {
                        serialized_run = 0;
                    }
                    pending_wgmma = 0;
                } else {
                    // A partial wait (`DEPBAR > 0`) cannot establish how many MMA instructions
                    // sit in the remaining group(s): keep `pending_wgmma` as the issue count since
                    // the last zero drain, and break any active single-drain serialization streak.
                    serialized_run = 0;
                }
            }
        } else if op == "MOV.SPILL" || op.starts_with("MOV.SPILL.") {
            audit.uniform_spills += 1;
        } else if op == "R2UR.FILL" || op.starts_with("R2UR.FILL.") {
            audit.uniform_fills += 1;
        } else if base == "R2UR" {
            audit.r2ur_ops += 1;
        } else if base.starts_with("UTC") || matches!(base, "LDTM" | "STTM") {
            audit.tcgen05_ops += 1;
            audit.uses_tmem = true;
        }
    }
    (audit, decoded)
}

fn slice_checked(bytes: &[u8], off: usize, len: usize) -> Result<&[u8], PtxError> {
    let end = off
        .checked_add(len)
        .ok_or_else(|| PtxError::InvalidCubin("section slice overflow".into()))?;
    bytes
        .get(off..end)
        .ok_or_else(|| PtxError::InvalidCubin("section slice out of bounds".into()))
}

fn read_u16(bytes: &[u8], off: usize) -> Result<u16, PtxError> {
    let s = slice_checked(bytes, off, 2)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, PtxError> {
    let s = slice_checked(bytes, off, 4)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(bytes: &[u8], off: usize) -> Result<u64, PtxError> {
    let s = slice_checked(bytes, off, 8)?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_corrupt_elf_magic() {
        assert!(inspect_cubin(b"NOT_AN_ELF_FILE_AT_ALL").is_err());
    }

    #[test]
    fn inspects_symtab_free_nv_info_only_cubin_and_tracks_has_regcount() {
        let names = b"\0.shstrtab\0.nv.info\0";
        let mut info = Vec::new();
        // EIATTR_REGCOUNT (0x2f) = 168, EIATTR_FRAME_SIZE (0x11) = 344
        for (attr, val) in [(EIATTR_REGCOUNT, 168u32), (EIATTR_FRAME_SIZE, 344u32)] {
            info.extend_from_slice(&[EIFMT_SVAL, attr]);
            info.extend_from_slice(&8u16.to_le_bytes());
            info.extend_from_slice(&0u32.to_le_bytes());
            info.extend_from_slice(&val.to_le_bytes());
        }
        let sections_at = (64 + names.len() + info.len()) as u64;
        let mut elf = Vec::new();
        elf.extend_from_slice(b"\x7fELF\x02\x01\x01");
        elf.extend_from_slice(&[0u8; 9]);
        elf.extend_from_slice(&2u16.to_le_bytes()); // e_type
        elf.extend_from_slice(&EM_CUDA.to_le_bytes()); // e_machine
        elf.extend_from_slice(&1u32.to_le_bytes()); // e_version
        elf.extend_from_slice(&0u64.to_le_bytes()); // e_entry
        elf.extend_from_slice(&0u64.to_le_bytes()); // e_phoff
        elf.extend_from_slice(&sections_at.to_le_bytes()); // e_shoff
        elf.extend_from_slice(&0u32.to_le_bytes()); // e_flags
        elf.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize
        elf.extend_from_slice(&0u16.to_le_bytes()); // e_phentsize
        elf.extend_from_slice(&0u16.to_le_bytes()); // e_phnum
        elf.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
        elf.extend_from_slice(&3u16.to_le_bytes()); // e_shnum
        elf.extend_from_slice(&1u16.to_le_bytes()); // e_shstrndx
        elf.extend_from_slice(names);
        elf.extend_from_slice(&info);
        let push_shdr = |buf: &mut Vec<u8>, name: u32, ty: u32, off: u64, sz: u64, align: u64| {
            buf.extend_from_slice(&name.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
            buf.extend_from_slice(&sz.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&align.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
        };
        push_shdr(&mut elf, 0, 0, 0, 0, 0);
        push_shdr(&mut elf, 1, 3, 64, names.len() as u64, 1);
        push_shdr(&mut elf, 11, 0x7000_0000, (64 + names.len()) as u64, info.len() as u64, 4);

        let parsed = inspect_cubin(&elf).unwrap();
        assert_eq!(parsed.kernels.len(), 1);
        assert!(parsed.kernels[0].has_regcount);
        assert_eq!(parsed.kernels[0].registers, 168);
        assert_eq!(parsed.kernels[0].frame_bytes, 344);

        // Mutate the EIATTR_REGCOUNT tag to EIATTR_MIN_STACK_SIZE (0x12) so no regcount exists.
        let mut no_reg = elf;
        let info_start = 64 + names.len();
        no_reg[info_start + 1] = EIATTR_MIN_STACK_SIZE;
        let parsed_no_reg = inspect_cubin(&no_reg).unwrap();
        assert_eq!(parsed_no_reg.kernels.len(), 1);
        assert!(!parsed_no_reg.kernels[0].has_regcount);
        assert_eq!(parsed_no_reg.kernels[0].min_stack_bytes, 168);
        assert_eq!(parsed_no_reg.kernels[0].frame_bytes, 344);
    }

    #[test]
    fn multi_function_cubin_marks_only_sto_cuda_entry_defined_in_exec_text() {
        let mut shstr = vec![0u8];
        let shstr_off_name = shstr.len() as u32;
        shstr.extend_from_slice(b".shstrtab\0");
        let strtab_off_name = shstr.len() as u32;
        shstr.extend_from_slice(b".strtab\0");
        let symtab_off_name = shstr.len() as u32;
        shstr.extend_from_slice(b".symtab\0");
        let text_k_name = shstr.len() as u32;
        shstr.extend_from_slice(b".text.my_kernel\0");
        let text_d_name = shstr.len() as u32;
        shstr.extend_from_slice(b".text.my_callee\0");
        let rodata_name = shstr.len() as u32;
        shstr.extend_from_slice(b".rodata\0");

        let mut strtab = vec![0u8];
        let add_str = |buf: &mut Vec<u8>, s: &str| -> u32 {
            let off = buf.len() as u32;
            buf.extend_from_slice(s.as_bytes());
            buf.push(0);
            off
        };
        let s_kernel = add_str(&mut strtab, "my_kernel");
        let s_callee = add_str(&mut strtab, "my_callee");
        let s_local = add_str(&mut strtab, "local_entry");
        let s_undef = add_str(&mut strtab, "undef_entry");
        let s_rodata = add_str(&mut strtab, "rodata_entry");

        let mut symtab = Vec::new();
        let push_sym =
            |buf: &mut Vec<u8>, name: u32, info: u8, other: u8, shndx: u16, val: u64, sz: u64| {
                buf.extend_from_slice(&name.to_le_bytes());
                buf.push(info);
                buf.push(other);
                buf.extend_from_slice(&shndx.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
                buf.extend_from_slice(&sz.to_le_bytes());
            };
        // Section indices: 0=NULL, 1=.shstrtab, 2=.strtab, 3=.symtab, 4=.text.my_kernel,
        // 5=.text.my_callee, 6=.rodata.
        push_sym(&mut symtab, 0, 0, 0, 0, 0, 0); // STN_UNDEF
        push_sym(&mut symtab, s_kernel, (1 << 4) | 2, 0x10, 4, 0, 16); // global STT_FUNC + STO_CUDA_ENTRY
        push_sym(&mut symtab, s_callee, (1 << 4) | 2, 0x00, 5, 0, 16); // global STT_FUNC device callee (no STO_CUDA_ENTRY)
        push_sym(&mut symtab, s_local, 2, 0x10, 4, 0, 16); // STB_LOCAL (not exported)
        push_sym(&mut symtab, s_undef, (1 << 4) | 2, 0x10, 0, 0, 0); // SHN_UNDEF
        push_sym(&mut symtab, s_rodata, (1 << 4) | 2, 0x10, 6, 0, 16); // non-exec .rodata

        let text_k = [0u8; 16];
        let text_d = [0u8; 16];
        let rodata = [0u8; 16];

        let mut payload = Vec::new();
        let off_shstr = 64u64 + payload.len() as u64;
        payload.extend_from_slice(&shstr);
        let off_strtab = 64u64 + payload.len() as u64;
        payload.extend_from_slice(&strtab);
        while payload.len() % 8 != 0 {
            payload.push(0);
        }
        let off_symtab = 64u64 + payload.len() as u64;
        payload.extend_from_slice(&symtab);
        let off_tk = 64u64 + payload.len() as u64;
        payload.extend_from_slice(&text_k);
        let off_td = 64u64 + payload.len() as u64;
        payload.extend_from_slice(&text_d);
        let off_ro = 64u64 + payload.len() as u64;
        payload.extend_from_slice(&rodata);
        let shoff = 64u64 + payload.len() as u64;

        let mut elf = Vec::new();
        elf.extend_from_slice(b"\x7fELF\x02\x01\x01");
        elf.extend_from_slice(&[0u8; 9]);
        elf.extend_from_slice(&2u16.to_le_bytes());
        elf.extend_from_slice(&EM_CUDA.to_le_bytes());
        elf.extend_from_slice(&1u32.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&shoff.to_le_bytes());
        elf.extend_from_slice(&0u32.to_le_bytes());
        elf.extend_from_slice(&64u16.to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());
        elf.extend_from_slice(&64u16.to_le_bytes());
        elf.extend_from_slice(&7u16.to_le_bytes());
        elf.extend_from_slice(&1u16.to_le_bytes());
        elf.extend_from_slice(&payload);

        let push_shdr = |buf: &mut Vec<u8>,
                         name: u32,
                         ty: u32,
                         flags: u64,
                         off: u64,
                         sz: u64,
                         link: u32,
                         entsize: u64| {
            buf.extend_from_slice(&name.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&flags.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
            buf.extend_from_slice(&sz.to_le_bytes());
            buf.extend_from_slice(&link.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&entsize.to_le_bytes());
        };
        push_shdr(&mut elf, 0, 0, 0, 0, 0, 0, 0);
        push_shdr(&mut elf, shstr_off_name, 3, 0, off_shstr, shstr.len() as u64, 0, 0);
        push_shdr(&mut elf, strtab_off_name, 3, 0, off_strtab, strtab.len() as u64, 0, 0);
        push_shdr(&mut elf, symtab_off_name, 2, 0, off_symtab, symtab.len() as u64, 2, 24);
        push_shdr(&mut elf, text_k_name, 1, 0x6, off_tk, text_k.len() as u64, 0, 0);
        push_shdr(&mut elf, text_d_name, 1, 0x6, off_td, text_d.len() as u64, 0, 0);
        push_shdr(&mut elf, rodata_name, 1, 0x2, off_ro, rodata.len() as u64, 0, 0);

        let info = inspect_cubin(&elf).unwrap();
        assert_eq!(info.elf_type, ET_EXEC);
        assert!(info.is_executable());
        let find = |n: &str| info.kernels.iter().find(|k| k.name == n);
        assert!(find("my_kernel").is_some_and(|k| k.has_text && k.is_kernel_entry));
        assert!(find("my_callee").is_some_and(|k| k.has_text && !k.is_kernel_entry));
        assert!(find("local_entry").is_some_and(|k| k.has_text && !k.is_kernel_entry));
        assert!(find("undef_entry").is_none());
        assert!(find("rodata_entry").is_none());

        // Relocatable `ET_REL` object inspects symbols identically but is NOT executable.
        let mut reloc = elf;
        reloc[16..18].copy_from_slice(&ET_REL.to_le_bytes());
        let rel_info = inspect_cubin(&reloc).unwrap();
        assert_eq!(rel_info.elf_type, ET_REL);
        assert!(!rel_info.is_executable());
        assert!(
            rel_info
                .kernels
                .iter()
                .any(|k| k.name == "my_kernel" && k.is_kernel_entry)
        );
    }

    #[test]
    fn disassembly_must_cover_each_executable_entry() {
        let entries = ["a", "b"];
        let first = ".section .text.a,\"ax\",@progbits\n/*0000*/ EXIT ;\n.section .text.b,\"ax\",@progbits\nb:\n";
        for listing in ["", "no disassembly", first] {
            assert!(audit_sass_listing(listing, entries.into_iter()).is_err());
        }
        let both = format!("{first}/*0000*/ @P0 MOV.SPILL R3, UR4 ;\n/*0010*/ EXIT ;");
        assert!(audit_sass_listing(&both, entries.into_iter()).unwrap().has_uniform_spills());
    }

    #[test]
    fn sass_parser_detects_spills_and_tensor_ops() {
        let sample = "/*0010*/ LDL.E R4, [R1+0x8] ;\n/*0020*/ STL.E [R1+0x10], R4 ;\n/*0030*/ UTCMMA.16816 R0 ;\n";
        let audit = parse_sass_listing(sample);
        assert_eq!(audit.local_loads, 1);
        assert_eq!(audit.local_stores, 1);
        assert!(audit.has_spills());
        assert!(!audit.has_uniform_spills());
        assert!(!audit.is_wgmma_serialized());
        assert!(audit.uses_tmem);
        assert_eq!(audit.tcgen05_ops, 1);
    }

    #[test]
    fn sass_parser_detects_uniform_spills_and_ignores_comments_and_labels() {
        let sample = "\
            .section .text.MOV.SPILL,\"ax\",@progbits\n\
            MOV.SPILL_entry:\n\
            // MOV.SPILL R0, UR0 ;\n\
            /* R2UR.FILL UR0, R0 ; */\n\
            /*0d40*/ { MOV.SPILL R10, UR63 ; /* 0x0000003f000a7c02 */\n\
            /*0d50*/   @P0 MOV.SPILL R11, UR62 ; }\n\
            /*0ed0*/   @!UP0 R2UR.FILL UR63, R10 ; /* 0x000000000a3f72ca */\n\
            /*0ee0*/   R2UR UR8, R4 ;\n\
            /*0ef0*/   R2UR.BROADCAST UR9, R5 ;\n\
            /*0f00*/   MOV R12, UR10 ;\n";
        let audit = parse_sass_listing(sample);
        assert_eq!(audit.uniform_spills, 2);
        assert_eq!(audit.uniform_fills, 1);
        assert_eq!(audit.r2ur_ops, 2);
        assert!(audit.has_uniform_spills());
        assert!(!audit.has_spills());
    }

    #[test]
    fn sass_parser_distinguishes_pipelined_and_serialized_wgmma() {
        let pipelined = "\
            /*18e0*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], RZ, !UPT ;\n\
            /*1930*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], R24 ;\n\
            /*1980*/ WARPGROUP.ARRIVE ;\n\
            /*19a0*/ WARPGROUP.DEPBAR.LE gsb0, 0x1 ; /* 0x00008000000079c5 */\n\
            /*19c0*/ QGMMA.64x64x32.F32.E4M3.E4M3 R56, gdesc[UR8], RZ ;\n\
            /*1a00*/ WARPGROUP.DEPBAR.LE gsb0, 0x0 ;\n";
        let p = parse_sass_listing(pipelined);
        assert_eq!(p.wgmma_mma_ops, 3);
        assert_eq!(p.warpgroup_depbars, 2);
        assert_eq!(p.warpgroup_depbar_zero, 1);
        assert_eq!(p.wgmma_single_drains, 0);
        assert_eq!(p.max_serialized_wgmma_run, 0);
        assert_eq!(p.wgmma_ops, 6);
        assert!(!p.is_wgmma_serialized());

        // Pipelined pair followed by a redundant zero-drain must NOT false-positive.
        let redundant_drain = "\
            /*0010*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], RZ ;\n\
            /*0020*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], R24 ;\n\
            /*0030*/ WARPGROUP.DEPBAR.LE gsb0, 0x0 ;\n\
            /*0040*/ WARPGROUP.DEPBAR.LE gsb0, 0x0 ;\n";
        let r = parse_sass_listing(redundant_drain);
        assert_eq!(r.wgmma_mma_ops, 2);
        assert_eq!(r.warpgroup_depbar_zero, 2);
        assert_eq!(r.wgmma_single_drains, 0);
        assert_eq!(r.max_serialized_wgmma_run, 0);
        assert!(!r.is_wgmma_serialized());

        // Partial wait (`DEPBAR 0x1`) after two pipelined MMAs must NOT clamp `pending_wgmma`
        // down to 1 and falsely count the subsequent `DEPBAR 0x0` as a solitary drain, and must
        // break any active single-drain streak.
        let partial_wait = "\
            /*0010*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], RZ ;\n\
            /*0020*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], R24 ;\n\
            /*0030*/ WARPGROUP.DEPBAR.LE gsb0, 0x1 ;\n\
            /*0040*/ WARPGROUP.DEPBAR.LE gsb0, 0x0 ;\n\
            /*0050*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], R24 ;\n\
            /*0060*/ WARPGROUP.DEPBAR.LE gsb0, 0x0 ;\n";
        let pw = parse_sass_listing(partial_wait);
        assert_eq!(pw.wgmma_mma_ops, 3);
        assert_eq!(pw.warpgroup_depbars, 3);
        assert_eq!(pw.warpgroup_depbar_zero, 2);
        assert_eq!(pw.wgmma_single_drains, 1);
        assert_eq!(pw.max_serialized_wgmma_run, 1);
        assert!(!pw.is_wgmma_serialized());

        let partial_breaks_streak = "\
            /*0010*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], RZ ;\n\
            /*0020*/ WARPGROUP.DEPBAR.LE gsb0, 0x0 ;\n\
            /*0030*/ WARPGROUP.DEPBAR.LE gsb0, 0x1 ;\n\
            /*0040*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], R24 ;\n\
            /*0050*/ WARPGROUP.DEPBAR.LE gsb0, 0x0 ;\n";
        let pbs = parse_sass_listing(partial_breaks_streak);
        assert_eq!(pbs.wgmma_single_drains, 2);
        assert_eq!(pbs.max_serialized_wgmma_run, 1);
        assert!(!pbs.is_wgmma_serialized());

        // Serialized run followed by a pipelined pair MUST still flag serialization,
        // even when control-word comment lines sit between instructions.
        let mixed = "\
            /*18e0*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], RZ, gsb0 ;\n\
                     /* 0x000fe20008000000 */\n\
            /*1930*/ WARPGROUP.DEPBAR.LE gsb0,0x0 ;\n\
            /*1950*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], R24, gsb0 ;\n\
            /*19a0*/ @P0 WARPGROUP.DEPBAR.LE gsb0, 0 ;\n\
            /*19c0*/ HGMMA.64x64x16.F32.BF16 R56, gdesc[UR8], RZ ;\n\
            /*1a00*/ HGMMA.64x64x16.F32.BF16 R56, gdesc[UR8], R56 ;\n\
            /*1a40*/ WARPGROUP.DEPBAR.LE gsb0, 0x0 ;\n";
        let m = parse_sass_listing(mixed);
        assert_eq!(m.wgmma_mma_ops, 4);
        assert_eq!(m.warpgroup_depbar_zero, 3);
        assert_eq!(m.wgmma_single_drains, 2);
        assert_eq!(m.max_serialized_wgmma_run, 2);
        assert!(m.is_wgmma_serialized());

        // Separate single-MMA blocks across control-flow / function boundaries reset the run.
        let split_blocks = "\
            func_a:\n\
            /*0010*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], RZ, gsb0 ;\n\
            /*0020*/ WARPGROUP.DEPBAR.LE gsb0, 0x0 ;\n\
            /*0030*/ BRA .L_next ;\n\
            .L_next:\n\
            /*0040*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], R24, gsb0 ;\n\
            /*0050*/ WARPGROUP.DEPBAR.LE gsb0, 0x0 ;\n\
            .section .text.func_b,\"ax\",@progbits\n\
            func_b:\n\
            /*0010*/ HGMMA.64x64x16.F32.BF16 R24, gdesc[UR8], RZ, gsb0 ;\n\
            /*0020*/ WARPGROUP.DEPBAR.LE gsb0, 0x0 ;\n";
        let sb = parse_sass_listing(split_blocks);
        assert_eq!(sb.wgmma_mma_ops, 3);
        assert_eq!(sb.warpgroup_depbar_zero, 3);
        assert_eq!(sb.wgmma_single_drains, 3);
        assert_eq!(sb.max_serialized_wgmma_run, 1);
        assert!(!sb.is_wgmma_serialized());
    }
}
