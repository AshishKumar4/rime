"""Standalone Stage 3-4 tests exercising `rime` schedule verification, direct PTX codegen,
formal kernel ABI validation, packed FP4 TMA derivation, and KernelBundle v4 roundtrips."""

from __future__ import annotations

import struct

import pytest
import rime


def _minimal_cuda_cubin(symbol: str, *, elf_sm: int = 100) -> bytes:
    """Minimal ELF64 `EM_CUDA` `ET_EXEC` CUBIN exporting `symbol` as a `STO_CUDA_ENTRY` kernel."""
    shstr = bytearray(b"\x00")
    shstr_name_off = len(shstr)
    shstr.extend(b".shstrtab\0")
    strtab_name_off = len(shstr)
    shstr.extend(b".strtab\0")
    symtab_name_off = len(shstr)
    shstr.extend(b".symtab\0")
    text_name_off = len(shstr)
    shstr.extend(f".text.{symbol}\0".encode("ascii"))

    strtab = bytearray(b"\x00")
    sym_name_off = len(strtab)
    strtab.extend(symbol.encode("ascii") + b"\0")

    # STN_UNDEF + STB_GLOBAL|STT_FUNC (0x12), STO_CUDA_ENTRY (0x10), shndx=4, size=16.
    symtab = bytes(24) + struct.pack("<IBBHQQ", sym_name_off, 0x12, 0x10, 4, 0, 16)

    payload = bytearray()
    shstr_off = 64 + len(payload)
    payload.extend(shstr)
    strtab_off = 64 + len(payload)
    payload.extend(strtab)
    while len(payload) % 8:
        payload.append(0)
    symtab_off = 64 + len(payload)
    payload.extend(symtab)
    text_off = 64 + len(payload)
    payload.extend(bytes(16))
    shoff = 64 + len(payload)

    ehdr = (
        b"\x7fELF\x02\x01\x01"
        + bytes(9)
        + struct.pack("<HHIQQQIHHHHHH", 2, 190, 1, 0, 0, shoff, elf_sm, 64, 0, 0, 64, 5, 1)
    )
    shdrs = (
        struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        + struct.pack("<IIQQQQIIQQ", shstr_name_off, 3, 0, 0, shstr_off, len(shstr), 0, 0, 8, 0)
        + struct.pack("<IIQQQQIIQQ", strtab_name_off, 3, 0, 0, strtab_off, len(strtab), 0, 0, 8, 0)
        + struct.pack("<IIQQQQIIQQ", symtab_name_off, 2, 0, 0, symtab_off, len(symtab), 2, 0, 8, 24)
        + struct.pack("<IIQQQQIIQQ", text_name_off, 1, 0x6, 0, text_off, 16, 0, 0, 8, 0)
    )
    return ehdr + bytes(payload) + shdrs


def _minimal_gemm_schedule(
    *, arrive_tx_bytes: int = 16384, copy_bytes: int = 16384, include_wait: bool = True
) -> dict[str, object]:
    ops: list[dict[str, object]] = [
        {"op": "barrier_init", "barrier": 0, "role": 0},
        {"op": "barrier_init", "barrier": 1, "role": 0},
        {"op": "tmem_alloc", "alloc_id": 0, "columns": 256, "cta_group": 2, "role": 1},
        {"op": "ring_acquire", "ring": 0, "slot": 0, "phase": 0, "for_producer": True, "role": 0},
        {
            "op": "barrier_arrive",
            "barrier": 0,
            "role": 0,
            "scope": "cluster",
            "slot": 0,
            "tx_bytes": arrive_tx_bytes,
            "masked_drain": False,
        },
        {
            "op": "async_copy",
            "src": 0,
            "dst": 1,
            "ring": 0,
            "slot": 0,
            "bytes": copy_bytes,
            "role": 0,
            "multicast_mask": 0x3,
        },
        {"op": "ring_release", "ring": 0, "slot": 0, "for_producer": True, "role": 0},
    ]
    if include_wait:
        ops.append(
            {
                "op": "barrier_wait",
                "barrier": 0,
                "role": 1,
                "scope": "cluster",
                "slot": 0,
                "phase": 0,
            }
        )
    ops.extend(
        [
            {"op": "ring_acquire", "ring": 0, "slot": 0, "phase": 0, "for_producer": False, "role": 1},
            {"op": "product", "lhs": 0, "rhs": 1, "acc": 2, "m": 128, "n": 128, "k": 64, "cta_group": 2, "role": 1},
            {"op": "ring_release", "ring": 0, "slot": 0, "for_producer": False, "role": 1},
            {"op": "cluster_peer_release", "alloc_id": 0, "scope": "cluster", "role": 1},
            {"op": "tmem_dealloc", "alloc_id": 0, "columns": 256, "cta_group": 2, "role": 1},
        ]
    )
    return {
        "name": "s34_smoke_gemm",
        "family": "gemm",
        "variant": "main",
        "precision": "fast_default",
        "grid": [8, 8, 1],
        "block": [256, 1, 1],
        "cluster": [2, 1, 1],
        "cta_group": 2,
        "roles": [
            {"id": 0, "kind": "producer", "threads": 128, "reg_target": 40},
            {"id": 1, "kind": "consumer", "threads": 128, "reg_target": 232},
        ],
        "views": [
            {
                "id": 0,
                "dtype": "bf16",
                "shape": [128, 64],
                "dim_names": ["M", "K"],
                "major_to_minor": [0, 1],
                "space": "gmem",
                "swizzle": "b128",
                "is_output": False,
            },
            {
                "id": 1,
                "dtype": "bf16",
                "shape": [64, 128],
                "dim_names": ["K", "N"],
                "major_to_minor": [0, 1],
                "space": "gmem",
                "swizzle": "b128",
                "is_output": False,
            },
            {
                "id": 2,
                "dtype": "bf16",
                "shape": [128, 128],
                "dim_names": ["M", "N"],
                "major_to_minor": [0, 1],
                "space": "gmem",
                "swizzle": "none",
                "is_output": True,
            },
        ],
        "barriers": [
            {"id": 0, "scope": "cluster", "expected_arrivals": 1, "track_tx_bytes": True},
            {"id": 1, "scope": "cluster", "expected_arrivals": 2, "track_tx_bytes": False},
        ],
        "rings": [
            {
                "id": 0,
                "space": "smem",
                "stages": 2,
                "bytes_per_stage": 32768,
                "full_barrier": 0,
                "empty_barrier": 1,
                "producer_role": 0,
                "consumer_role": 1,
            }
        ],
        "ops": ops,
        "requires_gradient_barrier": False,
    }


def test_stage3_schedule_verify_plan_and_barrier_mutations() -> None:
    target = rime.facts_catalog_targets()["sm100"]
    ok_plan = rime.schedule_verify_and_plan(_minimal_gemm_schedule(), target)
    assert ok_plan["smem_bytes"] > 0
    assert ok_plan["num_outputs"] == 1
    assert ok_plan["num_operands"] == 2

    # F6 mutations: under-arrived tx_bytes (8192 vs 16384), missing full-barrier wait, wrong
    # barrier_wait role (producer 0 instead of consumer 1), and slot-0 reuse without empty handoff.
    with pytest.raises(ValueError):
        rime.schedule_verify_and_plan(
            _minimal_gemm_schedule(arrive_tx_bytes=8192, copy_bytes=16384), target
        )
    with pytest.raises(ValueError):
        rime.schedule_verify_and_plan(_minimal_gemm_schedule(include_wait=False), target)

    wrong_role_sched = _minimal_gemm_schedule()
    for op in wrong_role_sched["ops"]:  # type: ignore[union-attr]
        if op["op"] == "barrier_wait" and op["barrier"] == 0:
            op["role"] = 0
    with pytest.raises(ValueError):
        rime.schedule_verify_and_plan(wrong_role_sched, target)

    reuse_no_empty = _minimal_gemm_schedule()
    ops_list = reuse_no_empty["ops"]  # type: ignore[assignment]
    gen1 = [
        {"op": "ring_acquire", "ring": 0, "slot": 0, "phase": 1, "for_producer": True, "role": 0},
        {"op": "barrier_arrive", "barrier": 0, "role": 0, "scope": "cluster", "slot": 0, "tx_bytes": 16384, "masked_drain": False},
        {"op": "async_copy", "src": 0, "dst": 1, "ring": 0, "slot": 0, "bytes": 16384, "role": 0, "multicast_mask": 0x3},
        {"op": "ring_release", "ring": 0, "slot": 0, "for_producer": True, "role": 0},
        {"op": "barrier_wait", "barrier": 0, "role": 1, "scope": "cluster", "slot": 0, "phase": 1},
        {"op": "ring_acquire", "ring": 0, "slot": 0, "phase": 1, "for_producer": False, "role": 1},
        {"op": "product", "lhs": 0, "rhs": 1, "acc": 2, "m": 128, "n": 128, "k": 64, "cta_group": 2, "role": 1},
        {"op": "ring_release", "ring": 0, "slot": 0, "for_producer": False, "role": 1},
    ]
    ops_list[-2:-2] = gen1
    with pytest.raises(ValueError):
        rime.schedule_verify_and_plan(reuse_no_empty, target)

    # F6 premature empty handoff right after first producer RingAcquire (while producer still owns
    # slot 0 and no consumer has retired generation 0) MUST fail!
    premature_handoff = _minimal_gemm_schedule()
    p_ops = premature_handoff["ops"]  # type: ignore[assignment]
    first_prod_acq = next(
        i for i, op in enumerate(p_ops) if op["op"] == "ring_acquire" and op["for_producer"]
    )
    handoff = [
        {"op": "barrier_arrive", "barrier": 1, "role": 1, "scope": "cluster", "slot": 0, "tx_bytes": 0, "masked_drain": False},
        {"op": "barrier_arrive", "barrier": 1, "role": 1, "scope": "cluster", "slot": 0, "tx_bytes": 0, "masked_drain": False},
        {"op": "barrier_wait", "barrier": 1, "role": 0, "scope": "cluster", "slot": 0, "phase": 0},
    ]
    p_ops[-2:-2] = gen1
    p_ops[first_prod_acq + 1 : first_prod_acq + 1] = handoff
    with pytest.raises(ValueError):
        rime.schedule_verify_and_plan(premature_handoff, target)

    tile = rime.schedule_derive_fitting_tile(128, 128, 64, 3, 2, 32, target)
    assert tile is not None and tile["smem_bytes"] > 0
    proto = rime.schedule_model_check_protocols(stages=3, total_tiles=6, consumers=2)
    assert proto["ring_states"] > 0 and proto["tmem_2cta_states"] > 0


def test_stage4_ptx_emit_abi_validation_and_bundle_v4_roundtrip() -> None:
    red = rime.codegen_emit_reduction_ptx("sm_100a", kind="rmsnorm", io_dtype="bf16", has_weight=True)
    assert ".visible .entry" in red["ptx_text"]
    assert len(red["abi_spec"]) > 0
    validated = rime.codegen_validate_generated_ptx(red["ptx_text"], red["symbol"], red["abi_spec"])
    assert validated[0] == red["ptx_blake3"]
    assert validated[1] == red["param_signature"]

    # F3: tampered PTX body AND cross-paired same-symbol/same-signature variants (128 vs 256 threads)
    # MUST both be rejected by PTX digest + `.reqntid` directive binding in FormalKernelAbi.
    with pytest.raises(ValueError):
        rime.codegen_validate_generated_ptx(
            red["ptx_text"].replace(red["symbol"], "wrong_symbol"),
            red["symbol"],
            red["abi_spec"],
        )
    red_128 = rime.codegen_emit_reduction_ptx(
        "sm_100a", kind="rmsnorm", io_dtype="bf16", has_weight=True, threads_per_block=128
    )
    assert red_128["symbol"] == red["symbol"]
    assert red_128["param_signature"] == red["param_signature"]
    with pytest.raises(ValueError):
        rime.codegen_validate_generated_ptx(red_128["ptx_text"], red["symbol"], red["abi_spec"])

    # F1/F2: binding p_out to device_arg(0) instead of device_ret(0) MUST be rejected.
    bad_bindings = [
        {"kind": "device_arg", "index": 0},
        {"kind": "device_arg", "index": 0},
        {"kind": "device_arg", "index": 1},
        {"kind": "u32", "value": 32},
        {"kind": "u32", "value": 256},
        {"kind": "f32", "value": 1e-6},
    ]
    with pytest.raises(ValueError):
        rime.codegen_validate_stage4_launch(
            red["abi_spec"],
            bad_bindings,
            "sm_100a",
            [{"dtype": "bf16", "dims": [32, 256]}, {"dtype": "bf16", "dims": [256]}],
            [{"dtype": "bf16", "dims": [32, 256]}],
            (32, 1, 1),
            red["required_block"],
            red["required_cluster"],
            red["smem_bytes"],
            [],
        )

    # KernelBundle v5 roundtrip MUST preserve abi_spec, verified PDL roles, param_signature,
    # required_block/cluster, and reject bare uses_pdl=True without explicit roles or contradictions.
    rime.clear_image_registry()
    recipe_key = rime.blake3_domain_bytes("rime.test.stage4.recipe", b"rmsnorm_v5")
    cubin = _minimal_cuda_cubin(red["symbol"], elf_sm=100)
    digest = rime.install_verified_image(
        cubin,
        recipe_key,
        "sm_100a",
        red["symbol"],
        red["smem_bytes"],
        32,
        0,
        False,
        0,
        red["abi_spec"],
    )
    bundle = rime.export_kernel_bundle([digest])
    rime.clear_image_registry()
    schema_version, entries = rime.install_kernel_bundle_entries(bundle)
    assert schema_version == rime.BUNDLE_SCHEMA_VERSION == 5 and len(entries) == 1
    entry = entries[0]
    assert entry["image_digest"] == digest
    assert entry["uses_pdl"] is False
    assert entry["pdl_producer"] is False
    assert entry["pdl_consumer"] is False
    assert entry["abi_spec"] == red["abi_spec"]
    assert entry["param_signature"] == red["param_signature"]
    assert entry["required_block"] == red["required_block"]
    assert entry["required_cluster"] == red["required_cluster"]

    # Explicit producer-only PDL role round-trips cleanly without upgrading consumer to True.
    pdl_digest = rime.install_verified_image(
        cubin,
        recipe_key,
        "sm_100a",
        red["symbol"],
        red["smem_bytes"],
        32,
        0,
        abi_spec=red["abi_spec"],
        pdl_producer=True,
        pdl_consumer=False,
    )
    pdl_bundle = rime.export_kernel_bundle([pdl_digest])
    rime.clear_image_registry()
    pdl_ver, pdl_entries = rime.install_kernel_bundle_entries(pdl_bundle)
    assert pdl_ver == 5 and len(pdl_entries) == 1
    assert pdl_entries[0]["uses_pdl"] is True
    assert pdl_entries[0]["pdl_producer"] is True
    assert pdl_entries[0]["pdl_consumer"] is False

    # Bare uses_pdl=True without explicit roles or contradictory uses_pdl=False + role=True must fail.
    for kwargs in (
        {"uses_pdl": True},
        {"uses_pdl": False, "pdl_producer": True},
        {"uses_pdl": True, "pdl_producer": False, "pdl_consumer": False},
    ):
        with pytest.raises(ValueError):
            rime.install_verified_image(
                cubin, recipe_key, "sm_100a", red["symbol"], red["smem_bytes"], 32, 0,
                abi_spec=red["abi_spec"], **kwargs,
            )


def test_stage4_packed_fp4_tma_and_all_families_ptx_generation() -> None:
    # F1 Packed FP4: uint8 [128, 64] holds 128 logical K values (64B row stride, 2 K tiles).
    fp4_gemm = rime.codegen_emit_gemm_ptx(
        "rime_gemm_nvfp4_sm100",
        "sm_100a",
        dtype="nvfp4",
        tile_m=128,
        tile_n=64,
        tile_k=64,
        stages=2,
        swizzle="b32",
    )
    # Sub-byte U4x16Align8B TMA derivation still computes exact 64B row stride, while Stage 4 FP4
    # GEMMs use byte-addressed `u8` TMA descriptors with halved inner extents for XLA compatibility.
    tma_u4_a = rime.codegen_derive_tma_2d(128, 128, True, 128, 64, "nvfp4", "sm_100a", "b32")
    assert tma_u4_a["global_stride_bytes"][0] == 64
    tma_ok_a = rime.codegen_derive_tma_2d(128, 64, True, 128, 32, "u8", "sm_100a", "b32")
    tma_ok_b = rime.codegen_derive_tma_2d(64, 64, True, 64, 32, "u8", "sm_100a", "b32")
    assert tma_ok_a["global_stride_bytes"][0] == 64
    assert tma_ok_b["global_stride_bytes"][0] == 64
    rime.codegen_validate_stage4_launch(
        fp4_gemm["abi_spec"],
        [
            {"kind": "tma_input", "index": 0, "spec": tma_ok_a},
            {"kind": "tma_input", "index": 1, "spec": tma_ok_b},
            {"kind": "device_ret", "index": 0},
            {"kind": "u32", "value": 2},
            {"kind": "u32", "value": 64},
        ],
        "sm_100a",
        [{"dtype": "u8", "dims": [128, 64]}, {"dtype": "u8", "dims": [64, 64]}],
        [{"dtype": "f32", "dims": [128, 64]}],
        (1, 1, 1),
        fp4_gemm["required_block"],
        fp4_gemm["required_cluster"],
        fp4_gemm["smem_bytes"],
        [],
    )
    # F1/F2 TMA box mismatch: changing ONLY A's tile_rows from 128 to 64 while keeping global
    # shape (128, 64), stride 64 B, B, buffers, and scalars identical MUST fail!
    tma_bad_box_a = rime.codegen_derive_tma_2d(128, 64, True, 64, 32, "u8", "sm_100a", "b32")
    assert tma_bad_box_a["global_stride_bytes"][0] == 64
    with pytest.raises(ValueError):
        rime.codegen_validate_stage4_launch(
            fp4_gemm["abi_spec"],
            [
                {"kind": "tma_input", "index": 0, "spec": tma_bad_box_a},
                {"kind": "tma_input", "index": 1, "spec": tma_ok_b},
                {"kind": "device_ret", "index": 0},
                {"kind": "u32", "value": 2},
                {"kind": "u32", "value": 64},
            ],
            "sm_100a",
            [{"dtype": "u8", "dims": [128, 64]}, {"dtype": "u8", "dims": [64, 64]}],
            [{"dtype": "f32", "dims": [128, 64]}],
            (1, 1, 1),
            fp4_gemm["required_block"],
            fp4_gemm["required_cluster"],
            fp4_gemm["smem_bytes"],
            [],
        )

    tma_bad = rime.codegen_derive_tma_2d(128, 32, True, 128, 32, "u8", "sm_100a", "b32")
    assert tma_bad["global_stride_bytes"][0] == 32
    with pytest.raises(ValueError):
        rime.codegen_validate_stage4_launch(
            fp4_gemm["abi_spec"],
            [
                {"kind": "tma_input", "index": 0, "spec": tma_bad},
                {"kind": "tma_input", "index": 1, "spec": tma_bad},
                {"kind": "device_ret", "index": 0},
                {"kind": "u32", "value": 1},
                {"kind": "u32", "value": 64},
            ],
            "sm_100a",
            [{"dtype": "u8", "dims": [128, 64]}, {"dtype": "u8", "dims": [64, 64]}],
            [{"dtype": "f32", "dims": [128, 64]}],
            (1, 1, 1),
            fp4_gemm["required_block"],
            fp4_gemm["required_cluster"],
            fp4_gemm["smem_bytes"],
            [],
        )

    # F1/F2 TF32 composition: GEMM and TMA derived with dtype="tf32" align on TFloat32 and pass;
    # passing an f32 (Float32) tensor map against a tf32 GEMM still fails strict encoding validation.
    tf32_gemm = rime.codegen_emit_gemm_ptx(
        "rime_gemm_tf32_sm100",
        "sm_100a",
        dtype="tf32",
        tile_m=128,
        tile_n=128,
        tile_k=32,
        stages=2,
        swizzle="b128",
    )
    tma_tf32_a = rime.codegen_derive_tma_2d(128, 32, True, 128, 32, "tf32", "sm_100a", "b128")
    tma_tf32_b = rime.codegen_derive_tma_2d(128, 32, True, 128, 32, "tf32", "sm_100a", "b128")
    rime.codegen_validate_stage4_launch(
        tf32_gemm["abi_spec"],
        [
            {"kind": "tma_input", "index": 0, "spec": tma_tf32_a},
            {"kind": "tma_input", "index": 1, "spec": tma_tf32_b},
            {"kind": "device_ret", "index": 0},
            {"kind": "u32", "value": 1},
            {"kind": "u32", "value": 128},
        ],
        "sm_100a",
        [{"dtype": "f32", "dims": [128, 32]}, {"dtype": "f32", "dims": [128, 32]}],
        [{"dtype": "f32", "dims": [128, 128]}],
        (1, 1, 1),
        tf32_gemm["required_block"],
        tf32_gemm["required_cluster"],
        tf32_gemm["smem_bytes"],
        [],
    )
    tma_f32_a = rime.codegen_derive_tma_2d(128, 32, True, 128, 32, "f32", "sm_100a", "b128")
    with pytest.raises(ValueError):
        rime.codegen_validate_stage4_launch(
            tf32_gemm["abi_spec"],
            [
                {"kind": "tma_input", "index": 0, "spec": tma_f32_a},
                {"kind": "tma_input", "index": 1, "spec": tma_tf32_b},
                {"kind": "device_ret", "index": 0},
                {"kind": "u32", "value": 1},
                {"kind": "u32", "value": 128},
            ],
            "sm_100a",
            [{"dtype": "f32", "dims": [128, 32]}, {"dtype": "f32", "dims": [128, 32]}],
            [{"dtype": "f32", "dims": [128, 128]}],
            (1, 1, 1),
            tf32_gemm["required_block"],
            tf32_gemm["required_cluster"],
            tf32_gemm["smem_bytes"],
            [],
        )

    # Attention forward + backward emit cleanly.
    attn_fwd = rime.codegen_emit_attention_ptx(
        "rime_attn_fwd_sm100", "sm_100a", direction="forward", dtype="bf16"
    )
    attn_bwd = rime.codegen_emit_attention_ptx(
        "rime_attn_bwd_sm100", "sm_100a", direction="backward", dtype="bf16"
    )
    for gen in (attn_fwd, attn_bwd):
        assert ".visible .entry" in gen["ptx_text"]
        assert len(gen["abi_spec"]) > 0
        assert (
            rime.codegen_validate_generated_ptx(gen["ptx_text"], gen["symbol"], gen["abi_spec"])[0]
            == gen["ptx_blake3"]
        )


def test_stage4_rows_family_direct_ptx_codegen_and_abi() -> None:
    # Hardware-derived warp sizing (`ROW_SHARE = 40`): 2 warps at 2560, 8 warps at 4096.
    p2560 = rime.codegen_plan_row_launch("sm_100a", "bf16", width_hint=2560, rows=12288)
    assert p2560["admitted"] is True and p2560["reason"] is None
    assert p2560["warps_per_block"] == 2 and p2560["vec_elems"] == 8
    assert p2560["cache_tier"] == "smem_staged" and p2560["persistent_ctas"] is not None
    p4096 = rime.codegen_plan_row_launch("sm_100a", "bf16", width_hint=4096)
    assert p4096["admitted"] is True and p4096["warps_per_block"] == 8
    # Active target facts override canonical SM facts without changing target_sm.
    # 2 warps/block targets 32/2 = 16 CTAs/SM -> 132*16 = 2112 (H100 SXM) vs 114*16 = 1824 (PCIe).
    p_h100_sxm = rime.codegen_plan_row_launch("sm_90a", "bf16", width_hint=512, rows=4096)
    p_h100_pcie = rime.codegen_plan_row_launch("sm_90a", "bf16", width_hint=512, rows=4096, sm_count=114)
    assert p_h100_sxm["persistent_ctas"] == 2112 and p_h100_pcie["persistent_ctas"] == 1824
    p_tight_smem = rime.codegen_plan_row_launch("sm_100a", "bf16", width_hint=2560, smem_per_block_optin=4096)
    assert p_tight_smem["admitted"] is True and p_tight_smem["cache_tier"] == "streaming"
    # Unsupported CUDA targets (e.g. sm_110a) return a typed decline instead of raising ValueError.
    p_sm110 = rime.codegen_plan_row_launch("sm_110a", "bf16", width_hint=1024, rows=512)
    assert p_sm110["admitted"] is False and p_sm110["persistent_ctas"] is None
    assert isinstance(p_sm110["reason"], str) and p_sm110["reason"]

    # Router ABI rejects E < K and accepts E >= K; Gather routes=64 composes with K=64 router
    # and binds source_rows (`p_src_rows`) directly to `rows.shape[0]`.
    rt = rime.codegen_emit_router_ptx("sm_100a", top_k=2, renormalize=True, emit_counts=True)
    with pytest.raises(ValueError):
        rime.codegen_validate_stage4_launch(
            rt["abi_spec"],
            [
                {"kind": "device_arg", "index": 0},
                {"kind": "device_ret", "index": 0},
                {"kind": "device_ret", "index": 1},
                {"kind": "device_ret", "index": 2},
                {"kind": "device_ret", "index": 3},
                {"kind": "u32", "value": 1},
                {"kind": "u32", "value": 1},
            ],
            "sm_100a",
            [{"dtype": "f32", "dims": [1, 1]}],
            [
                {"dtype": "f32", "dims": [1, 2]},
                {"dtype": "s32", "dims": [1, 2]},
                {"dtype": "f32", "dims": [1, 1]},
                {"dtype": "s32", "dims": [1]},
            ],
            (1, 1, 1),
            rt["required_block"],
            rt["required_cluster"],
            rt["smem_bytes"],
            [],
        )
    rime.codegen_validate_stage4_launch(
        rt["abi_spec"],
        [
            {"kind": "device_arg", "index": 0},
            {"kind": "device_ret", "index": 0},
            {"kind": "device_ret", "index": 1},
            {"kind": "device_ret", "index": 2},
            {"kind": "device_ret", "index": 3},
            {"kind": "u32", "value": 1},
            {"kind": "u32", "value": 2},
        ],
        "sm_100a",
        [{"dtype": "f32", "dims": [1, 2]}],
        [
            {"dtype": "f32", "dims": [1, 2]},
            {"dtype": "s32", "dims": [1, 2]},
            {"dtype": "f32", "dims": [1, 2]},
            {"dtype": "s32", "dims": [2]},
        ],
        (1, 1, 1),
        rt["required_block"],
        rt["required_cluster"],
        rt["smem_bytes"],
        [],
    )

    g64 = rime.codegen_emit_gather_row_ptx(
        "sm_100a", kind="gather_sum", routes=64, has_weights=True, has_initial=False, threads_per_block=32
    )
    rime.codegen_validate_stage4_launch(
        g64["abi_spec"],
        [
            {"kind": "device_arg", "index": 0},
            {"kind": "device_arg", "index": 1},
            {"kind": "device_arg", "index": 2},
            {"kind": "device_ret", "index": 0},
            {"kind": "u32", "value": 128},
            {"kind": "u32", "value": 4},
            {"kind": "u32", "value": 256},
        ],
        "sm_100a",
        [
            {"dtype": "bf16", "dims": [128, 256]},
            {"dtype": "s32", "dims": [4, 64]},
            {"dtype": "f32", "dims": [4, 64]},
        ],
        [{"dtype": "bf16", "dims": [4, 256]}],
        (4, 1, 1),
        g64["required_block"],
        g64["required_cluster"],
        g64["smem_bytes"],
        [],
    )
    with pytest.raises(ValueError):
        rime.codegen_validate_stage4_launch(
            g64["abi_spec"],
            [
                {"kind": "device_arg", "index": 0},
                {"kind": "device_arg", "index": 1},
                {"kind": "device_arg", "index": 2},
                {"kind": "device_ret", "index": 0},
                {"kind": "u32", "value": 999},  # mismatched source_rows != arg[0].dim[0]
                {"kind": "u32", "value": 4},
                {"kind": "u32", "value": 256},
            ],
            "sm_100a",
            [
                {"dtype": "bf16", "dims": [128, 256]},
                {"dtype": "s32", "dims": [4, 64]},
                {"dtype": "f32", "dims": [4, 64]},
            ],
            [{"dtype": "bf16", "dims": [4, 256]}],
            (4, 1, 1),
            g64["required_block"],
            g64["required_cluster"],
            g64["smem_bytes"],
            [],
        )

    # Sinkhorn H=8 I=20 B200 128 threads fits in SMEM cleanly with checkpointing,
    # and default `threads_per_block=0` auto-selects 64 threads on sm_120a (101,376 B SMEM)
    # while explicit pin `threads_per_block=128` on sm_120a still rejects cleanly.
    sk8 = rime.codegen_emit_sinkhorn_ptx("sm_100a", dim=8, iters=20, backward=True, threads_per_block=128)
    assert sk8["smem_bytes"] <= 232_448 and sk8["required_block"] == (128, 1, 1)
    sk8_sm120 = rime.codegen_emit_sinkhorn_ptx("sm_120a", dim=8, backward=True)
    assert sk8_sm120["required_block"] == (64, 1, 1) and sk8_sm120["smem_bytes"] == 86_016
    assert (
        rime.codegen_validate_generated_ptx(
            sk8_sm120["ptx_text"], sk8_sm120["symbol"], sk8_sm120["abi_spec"]
        )[0]
        == sk8_sm120["ptx_blake3"]
    )
    with pytest.raises(ValueError):
        rime.codegen_emit_sinkhorn_ptx("sm_120a", dim=8, backward=True, threads_per_block=128)

    # Gate-first BF16 stages FP32 (`2x` IO bytes) for wide block-per-row widths (> threads*vlen),
    # keeps scratch-only SMEM on single-reg multi-warp (D=512, 64 threads), and uses 0 SMEM on WPR (<=512B).
    gf_single = rime.codegen_emit_row_norm_ptx(
        "sm_100a", kind="rmsnorm", gate_form="gate_first", gate_activation="sigmoid", accurate=True, threads_per_block=64, row_width_hint=512
    )
    gf_staged = rime.codegen_emit_row_norm_ptx(
        "sm_100a", kind="rmsnorm", gate_form="gate_first", gate_activation="sigmoid", accurate=True, threads_per_block=64, row_width_hint=576
    )
    gf_stream = rime.codegen_emit_row_norm_ptx(
        "sm_100a", kind="rmsnorm", gate_form="gate_first", gate_activation="sigmoid", accurate=True, threads_per_block=64, row_width_hint=0
    )
    assert gf_single["smem_bytes"] == gf_stream["smem_bytes"]
    assert gf_staged["smem_bytes"] - gf_stream["smem_bytes"] >= 576 * 4
    gf_narrow = rime.codegen_emit_row_norm_ptx(
        "sm_100a", kind="rmsnorm", gate_form="gate_first", gate_activation="sigmoid", accurate=True, threads_per_block=64, row_width_hint=128
    )
    assert gf_narrow["smem_bytes"] == 0

    # All remaining Stage 4 rows emitters emit valid ABI-certified PTX.
    bwd_msq = rime.codegen_emit_row_norm_ptx("sm_100a", kind="rmsnorm", backward=True, residual="add", has_stream_cotangent=True, row_width_hint=2560)
    bwd_inv = rime.codegen_emit_row_norm_ptx("sm_100a", kind="rmsnorm", backward=True, residual="add", has_stream_cotangent=True, stat_is_inv=True, row_width_hint=2560)
    assert bwd_inv["symbol"].startswith("rime_rows_rmsnorm_bwd_bf16_") and bwd_inv["symbol"] != bwd_msq["symbol"]
    for bad_kw in (
        {"kind": "rmsnorm", "backward": False, "stat_is_inv": True},
        {"kind": "layernorm", "backward": True, "stat_is_inv": True},
        {"kind": "rmsnorm", "backward": True, "epilogue": "stats_only", "has_weight": False, "stat_is_inv": True},
        {"kind": "rmsnorm", "backward": False, "omit_dx": True},
        {"kind": "rmsnorm", "backward": True, "omit_dx": True},
    ):
        with pytest.raises(ValueError):
            rime.codegen_emit_row_norm_ptx("sm_100a", **bad_kw)

    for gen in (
        rime.codegen_emit_row_norm_ptx("sm_100a", kind="rmsnorm", residual="add", weight_offset=True, row_width_hint=2560, uses_pdl=True),
        bwd_msq,
        bwd_inv,
        rime.codegen_emit_swiglu_ptx("sm_100a", packed=True, backward=False, row_width_hint=5120),
        rime.codegen_emit_swiglu_ptx("sm_100a", packed=True, backward=True, accurate=True, row_width_hint=5120),
        rime.codegen_emit_swiglu_ptx("sm_100a", io_dtype="f32", up_dtype="bf16", packed=False, backward=False, row_width_hint=5120),
        rime.codegen_emit_swiglu_ptx("sm_100a", io_dtype="f32", up_dtype="bf16", packed=False, backward=True, row_width_hint=5120),
        rime.codegen_emit_mhc_collapsed_norm_ptx("sm_103a", streams=4, backward=False),
        rime.codegen_emit_mhc_collapsed_norm_ptx("sm_103a", streams=4, backward=True, has_read_cotangent=True),
        rime.codegen_emit_mhc_stream_mix_ptx("sm_100a", kind="memory_blend", streams=4, backward=False),
        rime.codegen_emit_mhc_stream_mix_ptx("sm_100a", kind="memory_blend", streams=4, backward=False, branch_dtype="f32"),
        rime.codegen_emit_mhc_stream_mix_ptx("sm_100a", kind="memory_blend", streams=4, backward=True, branch_dtype="f32"),
        rime.codegen_emit_mhc_stream_mix_ptx("sm_100a", kind="mhc_residual_mix", streams=4, backward=True),
        rime.codegen_emit_sinkhorn_ptx("sm_100a", dim=4, iters=20, backward=False),
        rime.codegen_emit_sinkhorn_ptx("sm_100a", dim=12, iters=20, backward=True),
        rime.codegen_emit_mixed_sources_ptx("sm_103a", kind="anchored", sources=4, has_known=True, has_valid=True, shifted=True),
        rime.codegen_emit_block_quantize_ptx("sm_100a", format="mxfp8", tiled_scales=True, fused_gated_swiglu=True, keep_activation=True),
        rime.codegen_emit_block_quantize_ptx("sm_100a", format="nvfp4", transpose=True, tiled_scales=True),
        rime.codegen_emit_router_ptx("sm_100a", top_k=64, renormalize=True, emit_counts=False),
        rime.codegen_emit_gather_row_ptx("sm_100a", kind="gather_dot", routes=64, has_weights=False, has_initial=False),
    ):
        assert (
            rime.codegen_validate_generated_ptx(gen["ptx_text"], gen["symbol"], gen["abi_spec"])[0]
            == gen["ptx_blake3"]
        )

    # NVFP4 block quantize MUST reject Hopper sm_90a cleanly; packed SwiGLU rejects mixed dtypes.
    with pytest.raises(ValueError):
        rime.codegen_emit_block_quantize_ptx("sm_90a", format="nvfp4")
    with pytest.raises(ValueError):
        rime.codegen_emit_swiglu_ptx("sm_100a", io_dtype="f32", up_dtype="bf16", packed=True)


def test_stage4_gemm_and_moe_grouped_direct_ptx_codegen_and_abi() -> None:
    # Blackwell B300 dense persistent plan: double-buffered TMEM turns=2, wide tile_n, planar snake band >= 4.
    plan_b300 = rime.codegen_plan_gemm_launch(
        "sm_103a", 4096, 2560, 5120, epilogue="bias_residual", persistent=True, uses_pdl=True
    )
    assert plan_b300["tmem_turns"] == 2 and plan_b300["tile_n"] >= 128
    assert plan_b300["cluster_ctas"] in ((2, 4) if plan_b300["uses_cta_group_2"] else (1,))
    assert plan_b300["grid_block_n"] >= (2 if plan_b300["cluster_ctas"] == 4 else 4)
    plan_b300_2cta = rime.codegen_plan_gemm_launch(
        "sm_103a", 4096, 2560, 5120, epilogue="bias_residual", persistent=True, uses_pdl=True, requested_tile_m=256
    )
    assert plan_b300_2cta["uses_cta_group_2"] is True and plan_b300_2cta["cluster_ctas"] in (2, 4) and plan_b300_2cta["tmem_turns"] == 2

    # GatheredRows disables 2-CTA cluster multicast; GatheredSteps forces band=1 and derives split-K.
    plan_gmm = rime.codegen_plan_gemm_launch(
        "sm_103a", 4096, 2560, 5120, kind="gmm", gather_mode="rows", groups=256
    )
    assert plan_gmm["uses_cta_group_2"] is False and plan_gmm["cluster_ctas"] == 1
    # Dense and grouped plans both come with predicted time.
    assert plan_b300["seconds"] > 0 and plan_gmm["seconds"] > 0
    plan_tgmm = rime.codegen_plan_gemm_launch(
        "sm_103a", 4096, 128, 128, kind="tgmm", gather_mode="steps", output_dtype="f32", groups=4,
        allow_split_k=True,
    )
    assert plan_tgmm["admitted"] is True and plan_tgmm["grid_block_n"] == 1 and plan_tgmm["splits"] >= 2
    plan_tgmm_det = rime.codegen_plan_gemm_launch(
        "sm_103a", 4096, 128, 128, kind="tgmm", gather_mode="steps", output_dtype="f32", groups=4,
    )
    assert plan_tgmm_det["splits"] == 1

    # Hopper: persistent m > 128 admits 2×1 cluster multicast (non-persistent stays 1-CTA); TMA loads both operands and stores outputs via TMA; CLC rejected on sm_90a.
    for m, n, k, persistent in ((1024, 1024, 1024, True), (256, 128, 64, False)):
        plan_h100 = rime.codegen_plan_gemm_launch("sm_90a", m, n, k, persistent=persistent)
        emit_h100 = rime.codegen_emit_stage4_gemm_ptx("sm_90a", m, n, k, persistent=persistent)
        expected_clusters = (1, 2) if persistent and m > 128 else (1,)
        assert plan_h100["cluster_ctas"] in expected_clusters and plan_h100["uses_tma"] and plan_h100["b_uses_tma"], plan_h100
        assert "tma_output:0" in emit_h100["param_signature"], emit_h100["param_signature"]
        for key in ("threads_per_block", "smem_bytes", "uses_tma"):
            assert plan_h100[key] == emit_h100[key], (m, n, k, key)
    with pytest.raises(ValueError):
        rime.codegen_plan_gemm_launch("sm_90a", 512, 256, 256, uses_clc=True)

    # Planner/emitter single-source-of-truth parity:
    # - SM120 step128 plans within the 64x64 register-budget area directly (matching emitter/TMA),
    # - SM100 MXFP8 M=64 plans masked 128-row tile and emits cleanly,
    # - H100 grouped (8 groups sharing 512 rows = 64 rows/group) plans what its emitter launches.
    plan_sm120_ss = rime.codegen_plan_gemm_launch(
        "sm_120a", 512, 256, 256, dtype="f8e4m3", scale_mode="step128", output_dtype="bf16"
    )
    emit_sm120_ss = rime.codegen_emit_stage4_gemm_ptx(
        "sm_120a", 512, 256, 256, dtype="f8e4m3", scale_mode="step128", output_dtype="bf16"
    )
    assert plan_sm120_ss["tile_m"] * plan_sm120_ss["tile_n"] <= 64 * 64
    assert plan_sm120_ss["threads_per_block"] == emit_sm120_ss["threads_per_block"]
    assert plan_sm120_ss["smem_bytes"] == emit_sm120_ss["smem_bytes"]
    assert plan_sm120_ss["uses_tma"] == emit_sm120_ss["uses_tma"]
    plan_mxfp8_m64 = rime.codegen_plan_gemm_launch(
        "sm_100a", 64, 256, 256, dtype="f8e4m3", scale_mode="mxfp8", output_dtype="bf16"
    )
    assert plan_mxfp8_m64["tile_m"] == 128 and plan_mxfp8_m64["tmem_turns"] == 1
    # H100 grouped GEMM shares 512 rows across 8 groups (64 rows/group): Hopper warp-specialized WGMMA + 3D TMA,
    # as its emitter launches it, and Blackwell B300 `M=64, N=192` applies `Tcgen05Rings64` `halves_swizzle`
    # (`b64`, not `b128`).
    plan_h100_gmm = rime.codegen_plan_gemm_launch("sm_90a", 512, 256, 256, kind="gmm", groups=8)
    emit_h100_gmm = rime.codegen_emit_grouped_gmm_ptx("sm_90a", 512, 256, 256, 8)
    assert plan_h100_gmm["uses_tma"] is True
    for key in ("threads_per_block", "smem_bytes", "uses_tma"):
        assert plan_h100_gmm[key] == emit_h100_gmm[key], key
    plan_b300_gmm = rime.codegen_plan_gemm_launch(
        "sm_103a", 512, 256, 256, kind="gmm", gather_mode="rows", groups=8
    )
    assert plan_b300_gmm["tmem_columns"] > 0 and plan_b300_gmm["tmem_turns"] == 2 and plan_b300_gmm["uses_tma"] is True
    plan_b300_tgmm = rime.codegen_plan_gemm_launch(
        "sm_103a", 4096, 256, 256, kind="tgmm", gather_mode="steps", output_dtype="f32", groups=4
    )
    assert plan_b300_tgmm["tmem_columns"] > 0 and plan_b300_tgmm["tmem_turns"] == 2
    plan_halves = rime.codegen_plan_gemm_launch(
        "sm_103a", 64, 192, 128, requested_tile_m=64, requested_tile_n=192, requested_tile_k=128
    )
    assert plan_halves["swizzle"] == "b64"
    # A dense bf16 vector product's rows on the tensor cores: 16 a block, 64 columns (32 of a gated pair's).
    plan_gemv_unp = rime.codegen_plan_gemm_launch("sm_103a", 4, 2560, 5120, kind="gemv", persistent=False)
    assert (plan_gemv_unp["tile_m"], plan_gemv_unp["tile_k"], plan_gemv_unp["tile_n"],
            plan_gemv_unp["threads_per_block"]) == (16, 64, 64, 64)
    plan_gemv_pair = rime.codegen_plan_gemm_launch(
        "sm_103a", 4, 5120, 2560, kind="gemv", epilogue="geglu", persistent=False
    )
    assert (plan_gemv_pair["tile_m"], plan_gemv_pair["tile_k"], plan_gemv_pair["tile_n"],
            plan_gemv_pair["threads_per_block"]) == (16, 64, 32, 64)

    # Emit & validate Stage 4 dense, CLC, MXFP8/NVFP4, Hopper ping-pong, and MoE gmm/tgmm kernels.
    clc_k = rime.codegen_emit_stage4_gemm_ptx("sm_103a", 512, 256, 256, epilogue="swiglu", uses_clc=True, uses_pdl=True)
    nvfp4_k = rime.codegen_emit_stage4_gemm_ptx(
        "sm_100a", 512, 256, 256, dtype="nvfp4", scale_mode="nvfp4", output_dtype="nvfp4", tiled_scales=True
    )
    gmm_k = rime.codegen_emit_grouped_gmm_ptx("sm_100a", 512, 256, 256, 8, epilogue="swiglu", gathered_rows=True, uses_pdl=True)
    tgmm_k = rime.codegen_emit_grouped_tgmm_ptx("sm_100a", 1024, 128, 128, 4, gathered_steps=True, accumulate=True, uses_pdl=True)
    kernels = [
        rime.codegen_emit_stage4_gemm_ptx("sm_100a", 512, 256, 256, epilogue="bias_residual", uses_pdl=True),
        clc_k,
        nvfp4_k,
        rime.codegen_emit_stage4_gemm_ptx(
            "sm_100a", 64, 256, 256, dtype="f8e4m3", scale_mode="mxfp8", output_dtype="bf16"
        ),
        rime.codegen_emit_stage4_gemm_ptx(
            "sm_103a", 512, 256, 256, dtype="f8e4m3", scale_mode="step128", output_dtype="bf16"
        ),
        rime.codegen_emit_stage4_gemm_ptx(
            "sm_89", 128, 128, 64, dtype="bf16", output_dtype="f8e4m3", epilogue="residual", accumulate=True
        ),
        rime.codegen_emit_stage4_gemm_ptx("sm_100a", 128, 128, 65, persistent=False),
        rime.codegen_emit_stage4_gemm_ptx("sm_90a", 512, 256, 256, output_dtype="mxfp8"),
        rime.codegen_emit_stage4_gemm_ptx("sm_120a", 512, 256, 256, output_dtype="nvfp4", tiled_scales=True),
        rime.codegen_emit_stage4_gemm_ptx(
            "sm_120a", 512, 256, 256, dtype="f8e4m3", scale_mode="step128", epilogue="swiglu", output_dtype="mxfp8"
        ),
        rime.codegen_emit_stage4_gemm_ptx(
            "sm_100a", 256, 64, 64, epilogue="swiglu", output_dtype="mxfp8"
        ),
        rime.codegen_emit_stage4_gemm_ptx("sm_100a", 128, 64, 80, dtype="nvfp4", persistent=False),
        rime.codegen_emit_stage4_gemm_ptx(
            "sm_100a", 128, 192, 80, dtype="nvfp4", requested_tile_n=192, persistent=False
        ),
        rime.codegen_emit_stage4_gemm_ptx(
            "sm_100a", 128, 256, 80, dtype="mxfp4", requested_tile_n=256, persistent=False
        ),
        rime.codegen_emit_stage4_gemm_ptx(
            "sm_100a", 128, 192, 128, dtype="nvfp4", scale_mode="nvfp4", requested_tile_n=192
        ),
        rime.codegen_emit_gemm_ptx(
            "wide", "sm_100a", dtype="nvfp4", tile_m=128, tile_n=192, tile_k=64, stages=2, swizzle="b32"
        ),
        rime.codegen_emit_stage4_gemm_ptx(
            "sm_103a", 512, 48, 64, epilogue="swiglu", requested_tile_n=24
        ),
        rime.codegen_emit_stage4_gemm_ptx(
            "sm_103a", 512, 384, 64, epilogue="swiglu", output_dtype="mxfp8", requested_tile_n=192
        ),
        rime.codegen_emit_stage4_gemm_ptx(
            "sm_120a", 512, 256, 256, dtype="f8e4m3", scale_mode="step128", requested_tile_m=128
        ),
        rime.codegen_emit_stage4_gemm_ptx("sm_80", 137, 260, 65, epilogue="swiglu"),
        rime.codegen_emit_stage4_gemm_ptx("sm_103a", 256, 256, 128, epilogue="geglu", uses_pdl=True),
        rime.codegen_emit_grouped_gmm_ptx("sm_103a", 512, 256, 256, 8, epilogue="geglu", gathered_rows=False, uses_pdl=True),
        rime.codegen_emit_grouped_gmm_ptx("sm_90a", 512, 256, 256, 8, epilogue="swiglu", gathered_rows=True),
        rime.codegen_emit_grouped_tgmm_ptx("sm_90a", 1024, 128, 128, 4, gathered_steps=True),
        rime.codegen_emit_splitk_gemv_ptx("sm_103a", 4, 2560, 5120, output_dtype="bf16", uses_pdl=True),
        rime.codegen_emit_splitk_gemv_ptx(
            "sm_103a", 4, 5120, 2560, epilogue="swiglu", groups=8, routed=True, round_pre_act=True, output_dtype="f8e4m3"
        ),
        rime.codegen_emit_splitk_gemv_ptx(
            "sm_103a", 4, 5120, 2560, epilogue="geglu", merge=True, round_pre_act=True, output_dtype="bf16"
        ),
        rime.codegen_emit_linear_ce_ptx("sm_103a", 128, 151936, 2560, has_bias=True, round_logits=True, emit_best=True),
        rime.codegen_emit_linear_ce_ptx("sm_90a", 128, 50257, 1024, has_bias=True, emit_best=True),
        rime.codegen_emit_linear_ce_ptx("sm_103a", 128, 151936, 2560, merge=True, emit_best=True),
        rime.codegen_emit_linear_ce_ptx("sm_103a", 128, 151936, 2560, merge=True, accurate=True, emit_best=True),
        gmm_k,
        tgmm_k,
    ]
    assert "ex2.approx.ftz.f32" in kernels[-4]["ptx_text"]
    assert "ex2.approx.f32" in kernels[-3]["ptx_text"]
    assert "lg2.approx.f32" in kernels[-3]["ptx_text"]
    with pytest.raises(ValueError):
        rime.codegen_emit_linear_ce_ptx("sm_103a", 128, 151936, 2560, merge=True, has_bias=True)
    with pytest.raises(ValueError):
        rime.codegen_emit_linear_ce_ptx("sm_103a", 128, 151936, 2560, merge=True, round_logits=True)
    assert gmm_k["tmem_columns"] > 0 and gmm_k["uses_tma"] is True
    assert tgmm_k["tmem_columns"] > 0
    assert kernels[5]["ptx_version"] == (8, 4)
    assert not kernels[6]["uses_tma"]
    assert not kernels[11]["uses_tma"]
    assert kernels[11]["tmem_columns"] >= 32 and kernels[12]["tmem_columns"] >= 128
    for odd_k in (63, 65):
        with pytest.raises(ValueError):
            rime.codegen_emit_stage4_gemm_ptx("sm_120a", 128, 128, odd_k, dtype="nvfp4")
        with pytest.raises(ValueError):
            rime.codegen_emit_stage4_gemm_ptx("sm_100a", 128, 128, odd_k, dtype="nvfp4")
    for gen in kernels:
        assert (
            rime.codegen_validate_generated_ptx(gen["ptx_text"], gen["symbol"], gen["abi_spec"])[0]
            == gen["ptx_blake3"]
        )

    # NVFP4 packed A[512, 128] (logical K=256) and native F4E2M1Fn A[512, 256] BOTH require sfa[512, 16];
    # runtime K=96 (not a multiple of 64) and wrong scale widths [512, 8] / [512, 32] MUST fail!
    plan_nv = rime.codegen_plan_gemm_launch(
        "sm_100a", 512, 256, 256, dtype="nvfp4", scale_mode="nvfp4", output_dtype="nvfp4", tiled_scales=True
    )
    nv_grid = (plan_nv["active_ctas"], 1, 1)
    tma_a = rime.codegen_derive_tma_2d(
        512, 128, True, plan_nv["tma_box_m"], plan_nv["tile_k"] // 2, "u8", "sm_100a", plan_nv["swizzle"]
    )
    tma_b = rime.codegen_derive_tma_2d(
        256, 128, True, plan_nv["tma_box_n"], plan_nv["tile_k"] // 2, "u8", "sm_100a", plan_nv["swizzle"]
    )
    nv_bindings = [
        {"kind": "tma_input", "index": 0, "spec": tma_a},
        {"kind": "tma_input", "index": 1, "spec": tma_b},
        {"kind": "device_arg", "index": 2},
        {"kind": "device_arg", "index": 3},
        {"kind": "device_ret", "index": 0},
        {"kind": "device_ret", "index": 1},
        {"kind": "u32", "value": 512},
        {"kind": "u32", "value": 256},
        {"kind": "u32", "value": 256},
        {"kind": "f32", "value": 0.2},
    ]
    nv_rets = [
        {"dtype": "u8", "dims": [512, 128]},
        {"dtype": "u8", "dims": [4, 4, 32, 16]},
    ]
    for in_dt, in_k in (("u8", 128), ("f4e2m1fn", 256)):
        rime.codegen_validate_stage4_launch(
            nvfp4_k["abi_spec"],
            nv_bindings,
            "sm_100a",
            [
                {"dtype": in_dt, "dims": [512, in_k]},
                {"dtype": in_dt, "dims": [256, in_k]},
                {"dtype": "u8", "dims": [512, 16]},
                {"dtype": "u8", "dims": [256, 16]},
            ],
            nv_rets,
            nv_grid,
            nvfp4_k["required_block"],
            nvfp4_k["required_cluster"],
            nvfp4_k["smem_bytes"],
            [],
        )
    for bad_s in (8, 32):
        with pytest.raises(ValueError):
            rime.codegen_validate_stage4_launch(
                nvfp4_k["abi_spec"],
                nv_bindings,
                "sm_100a",
                [
                    {"dtype": "f4e2m1fn", "dims": [512, 256]},
                    {"dtype": "f4e2m1fn", "dims": [256, 256]},
                    {"dtype": "u8", "dims": [512, bad_s]},
                    {"dtype": "u8", "dims": [256, bad_s]},
                ],
                nv_rets,
                nv_grid,
                nvfp4_k["required_block"],
                nvfp4_k["required_cluster"],
                nvfp4_k["smem_bytes"],
                [],
            )
    # Runtime K=96 (U8 [512, 48], 6 scale bytes) MUST be rejected by LogicalMultipleOf(64).
    tma_a96 = rime.codegen_derive_tma_2d(
        512, 96, True, plan_nv["tma_box_m"], plan_nv["tile_k"], "nvfp4", "sm_100a", plan_nv["swizzle"]
    )
    tma_b96 = rime.codegen_derive_tma_2d(
        256, 96, True, plan_nv["tma_box_n"], plan_nv["tile_k"], "nvfp4", "sm_100a", plan_nv["swizzle"]
    )
    nv_bindings96 = list(nv_bindings)
    nv_bindings96[0] = {"kind": "tma_input", "index": 0, "spec": tma_a96}
    nv_bindings96[1] = {"kind": "tma_input", "index": 1, "spec": tma_b96}
    nv_bindings96[8] = {"kind": "u32", "value": 96}
    with pytest.raises(ValueError):
        rime.codegen_validate_stage4_launch(
            nvfp4_k["abi_spec"],
            nv_bindings96,
            "sm_100a",
            [
                {"dtype": "u8", "dims": [512, 48]},
                {"dtype": "u8", "dims": [256, 48]},
                {"dtype": "u8", "dims": [512, 6]},
                {"dtype": "u8", "dims": [256, 6]},
            ],
            nv_rets,
            nv_grid,
            nvfp4_k["required_block"],
            nvfp4_k["required_cluster"],
            nvfp4_k["smem_bytes"],
            [],
        )

    # CLC dynamic work-stealing requires the full 2D tile grid and SwiGLU `tma_box_n`.
    plan_clc = rime.codegen_plan_gemm_launch(
        "sm_103a", 512, 256, 256, epilogue="swiglu", uses_clc=True, uses_pdl=True
    )
    clc_cta_div = 2 if plan_clc["uses_cta_group_2"] else 1
    assert plan_clc["tma_box_n"] == (plan_clc["tile_n"] // clc_cta_div) // 2
    clc_tma_a = rime.codegen_derive_tma_2d(
        512, 256, True, plan_clc["tma_box_m"], plan_clc["tile_k"], "bf16", "sm_103a", plan_clc["swizzle"]
    )
    clc_tma_b = rime.codegen_derive_tma_2d(
        256, 256, True, plan_clc["tma_box_n"], plan_clc["tile_k"], "bf16", "sm_103a", plan_clc["swizzle"]
    )
    if "tma_output:0" in clc_k["param_signature"]:
        clc_out_cols = 16 if (plan_clc["tma_box_n"] % 16 == 0) else 8
        clc_tma_out = rime.codegen_derive_tma_2d(
            512, 128, True, plan_clc["tile_m"] // clc_cta_div, clc_out_cols, "bf16", "sm_103a",
            f"b{clc_out_cols * 2}",
        )
        clc_ret_bind = {"kind": "tma_output", "index": 0, "spec": clc_tma_out}
    else:
        clc_ret_bind = {"kind": "device_ret", "index": 0}
    clc_bindings = [
        {"kind": "tma_input", "index": 0, "spec": clc_tma_a},
        {"kind": "tma_input", "index": 1, "spec": clc_tma_b},
        clc_ret_bind,
        {"kind": "u32", "value": 512},
        {"kind": "u32", "value": 256},
        {"kind": "u32", "value": 256},
    ]
    clc_args = [{"dtype": "bf16", "dims": [512, 256]}, {"dtype": "bf16", "dims": [256, 256]}]
    clc_rets = [{"dtype": "bf16", "dims": [512, 128]}]
    clc_grid = (
        ((256 + plan_clc["tile_n"] - 1) // plan_clc["tile_n"]) * clc_cta_div,
        (512 + plan_clc["tile_m"] - 1) // plan_clc["tile_m"],
        1,
    )
    rime.codegen_validate_stage4_launch(
        clc_k["abi_spec"],
        clc_bindings,
        "sm_103a",
        clc_args,
        clc_rets,
        clc_grid,
        clc_k["required_block"],
        clc_k["required_cluster"],
        clc_k["smem_bytes"],
        [],
    )
    with pytest.raises(ValueError):
        rime.codegen_validate_stage4_launch(
            clc_k["abi_spec"],
            clc_bindings,
            "sm_103a",
            clc_args,
            clc_rets,
            (plan_clc["active_ctas"], 1, 1),
            clc_k["required_block"],
            clc_k["required_cluster"],
            clc_k["smem_bytes"],
            [],
        )

    # v0.1.6: Block-scaled MXFP8/NVFP4 grouped gmm & tgmm with rank-4/5 tiled input scales.
    gmm_mx = rime.codegen_emit_grouped_gmm_ptx(
        "sm_100a", 256, 256, 256, 4, dtype="f8e4m3", scale_mode="mxfp8",
        output_dtype="bf16", input_tiled_scales=True,
    )
    assert "tcgen05.mma" in gmm_mx["ptx_text"]
    tgmm_nv = rime.codegen_emit_grouped_tgmm_ptx(
        "sm_100a", 2048, 256, 256, 4, dtype="nvfp4", scale_mode="nvfp4",
        output_dtype="f32", input_tiled_scales=True, allow_split_k=True, requested_splits=2,
    )
    assert "tcgen05.mma" in tgmm_nv["ptx_text"]
    assert tgmm_nv["zeroed_ret_indices"] == [0]
    tgmm_nv_ow = rime.codegen_emit_grouped_tgmm_ptx(
        "sm_100a", 2048, 256, 256, 4, dtype="nvfp4", scale_mode="nvfp4",
        output_dtype="f32", input_tiled_scales=True,
    )
    assert tgmm_nv_ow["zeroed_ret_indices"] == []
    # Grouped gmm and tgmm both emit blockwise-FP8 step_scales_1x128 on Blackwell tcgen05.
    gmm_step = rime.codegen_emit_grouped_gmm_ptx(
        "sm_100a", 128, 128, 256, 4, dtype="f8e4m3", scale_mode="step_scales_1x128"
    )
    assert "tcgen05.mma" in gmm_step["ptx_text"]
    tgmm_step = rime.codegen_emit_grouped_tgmm_ptx(
        "sm_100a", 128, 128, 256, 4, dtype="f8e4m3", scale_mode="step_scales_1x128"
    )
    assert "tcgen05.mma" in tgmm_step["ptx_text"]

    # Raw FFI default (`allow_split_k=False`) selects overwrite schedule (`splits == 1`,
    # `zeroed_ret_indices == []`); opt-in `allow_split_k=True` emits Split-K with `[0]` once K is
    # deep enough to amortize the zeroing memset.
    ow_plan = rime.codegen_plan_gemm_launch("sm_103a", 128, 128, 16384, output_dtype="f32")
    ow_k = rime.codegen_emit_stage4_gemm_ptx("sm_103a", 128, 128, 16384, output_dtype="f32")
    assert ow_plan["splits"] == 1 and ow_k["zeroed_ret_indices"] == []
    sk_plan = rime.codegen_plan_gemm_launch(
        "sm_103a", 128, 128, 16384, output_dtype="f32", allow_split_k=True
    )
    sk_k = rime.codegen_emit_stage4_gemm_ptx(
        "sm_103a", 128, 128, 16384, output_dtype="f32", allow_split_k=True
    )
    assert sk_plan["splits"] > 1 and sk_k["zeroed_ret_indices"] == [0]

    # The planner and the emitter agree on an N-minor B that TMA cannot load (N=17): it is staged beside an A that TMA
    # loads, on the tensor cores, with CLC and without.
    for uses_clc in (False, True):
        kn17_plan = rime.codegen_plan_gemm_launch(
            "sm_103a", 128, 17, 1024, output_dtype="f32", b_layout="kn", uses_clc=uses_clc
        )
        kn17_k = rime.codegen_emit_stage4_gemm_ptx(
            "sm_103a", 128, 17, 1024, output_dtype="f32", b_layout="kn", uses_clc=uses_clc
        )
        assert kn17_plan["uses_tma"] is True and kn17_plan["b_uses_tma"] is False
        assert kn17_plan["uses_clc"] is uses_clc and kn17_plan["splits"] == 1
        assert kn17_k["tmem_columns"] == kn17_plan["tmem_columns"] > 0
        assert kn17_k["smem_bytes"] == kn17_plan["smem_bytes"]
    with pytest.raises(ValueError):
        rime.codegen_emit_stage4_gemm_ptx(
            "sm_103a", 128, 64, 80, dtype="nvfp4", output_dtype="f32", b_layout="kn"
        )

    # Python binding parity: `gather_dot` defaults `out_dtype="f32"` and rejects non-f32 `out_dtype`,
    # `gather_sum` accepts `out_dtype="f32"`, and `splitk_gemv` exposes `scale_mode="mxfp8"` / `"nvfp4"`.
    gdot_k = rime.codegen_emit_gather_row_ptx(
        "sm_103a", io_dtype="bf16", kind="gather_dot", has_weights=False
    )
    with pytest.raises(ValueError):
        rime.codegen_emit_gather_row_ptx(
            "sm_103a", io_dtype="bf16", kind="gather_dot", has_weights=False, out_dtype="bf16"
        )
    gsum_k = rime.codegen_emit_gather_row_ptx(
        "sm_103a", io_dtype="bf16", kind="gather_sum", out_dtype="f32"
    )
    gemv_mx = rime.codegen_emit_splitk_gemv_ptx("sm_103a", 1, 256, 256, scale_mode="mxfp8")
    gemv_nv = rime.codegen_emit_splitk_gemv_ptx("sm_103a", 1, 256, 256, scale_mode="nvfp4")
    for gen in (ow_k, sk_k, kn17_k, gdot_k, gsum_k, gemv_mx, gemv_nv):
        assert (
            rime.codegen_validate_generated_ptx(gen["ptx_text"], gen["symbol"], gen["abi_spec"])[0]
            == gen["ptx_blake3"]
        )


def test_stage4_attention_decode_direct_ptx_codegen_and_abi() -> None:
    # FlashDecoding GQA-packed paged split-KV plan on Blackwell B300 (asymmetric MLA 192/128);
    # split decode refuses sinks (sinks fold at merge) via `{admitted: False, reason: ...}`.
    declined_sinks = rime.codegen_plan_attention_launch(
        "sm_103a", 2, 1, 8192, 32, 4, 192, value_dim=128, page_size=16,
        mask="sliding_window", window_size=4096, softcap=True, has_sinks=True, uses_pdl=True,
    )
    assert declined_sinks["admitted"] is False and declined_sinks["reason"]
    assert declined_sinks["kv_splits"] == 0 and declined_sinks["family"] is None
    plan_dec = rime.codegen_plan_attention_launch(
        "sm_103a", 2, 1, 8192, 32, 4, 192, value_dim=128, page_size=16,
        mask="sliding_window", window_size=4096, softcap=True, uses_pdl=True,
    )
    assert plan_dec["admitted"] is True and plan_dec["reason"] is None
    assert plan_dec["gqa_ratio"] == 8 and plan_dec["gqa_packed_q"] is True
    assert plan_dec["kv_splits"] >= 8 and plan_dec["page_size"] == 16
    plan_dec_small_sm = rime.codegen_plan_attention_launch(
        "sm_103a", 2, 1, 8192, 32, 4, 192, value_dim=128, page_size=16,
        mask="sliding_window", window_size=4096, softcap=True, uses_pdl=True, sm_count=8,
    )
    assert plan_dec_small_sm["admitted"] is True
    assert plan_dec_small_sm["kv_splits"] < plan_dec["kv_splits"]
    plan_dec_tight_smem = rime.codegen_plan_attention_launch(
        "sm_103a", 2, 1, 8192, 32, 4, 192, value_dim=128, page_size=16,
        mask="sliding_window", window_size=4096, softcap=True, uses_pdl=True,
        smem_per_block_optin=1024,
    )
    assert plan_dec_tight_smem["admitted"] is False and plan_dec_tight_smem["reason"]

    for bad_plan in (
        rime.codegen_plan_attention_launch("sm_103a", 2, 1, 8192, 30, 8, 128),
        rime.codegen_plan_attention_launch("sm_103a", 2, 1, 8192, 32, 4, 128, has_doc_ids=True),
        rime.codegen_plan_attention_launch("sm_103a", 2, 1, 8192, 32, 4, 128, dtype="float64"),
    ):
        assert bad_plan["admitted"] is False and bad_plan["reason"]
    with pytest.raises(ValueError):
        rime.codegen_plan_attention_launch("sm_103a", 2, 1, 8192, 32, 4, 128, kind="bogus_kind")
    with pytest.raises(ValueError):
        rime.codegen_plan_attention_launch("sm_103a", 2, 1, 8192, 32, 4, 128, dtype="bogus_dtype")

    plan_mrg = rime.codegen_plan_attention_launch(
        "sm_103a", 2, 1, 8192, 32, 4, 192, value_dim=128, kind="decode_merge", page_size=16,
        mask="sliding_window", window_size=4096, softcap=True, has_sinks=True, uses_pdl=True,
    )
    assert plan_mrg["kv_splits"] == plan_dec["kv_splits"]
    # A weight a part and the carried values', in 16-byte units.
    assert plan_mrg["smem_bytes"] == (4 * (plan_mrg["kv_splits"] + 1) + 15) // 16 * 16

    # The split decodes on the forward and leaves its sinks to the merge.
    with pytest.raises(ValueError):
        rime.codegen_emit_flash_decode_ptx(
            "sm_103a", 2, 1, 8192, 32, 4, 192, value_dim=128, page_size=16, has_sinks=True,
        )
    split_gen = rime.codegen_emit_flash_decode_ptx(
        "sm_103a", 2, 1, 8192, 32, 4, 192, value_dim=128, page_size=16,
        mask="sliding_window", window_size=4096, softcap=True, uses_pdl=True,
    )
    merge_gen = rime.codegen_emit_flash_decode_ptx(
        "sm_103a", 2, 1, 8192, 32, 4, 192, value_dim=128, merge=True, page_size=16,
        mask="sliding_window", window_size=4096, softcap=True, has_sinks=True, uses_pdl=True,
    )
    assert split_gen["smem_bytes"] == plan_dec["smem_bytes"]
    assert merge_gen["smem_bytes"] == plan_mrg["smem_bytes"]
    for gen in (split_gen, merge_gen):
        assert (
            rime.codegen_validate_generated_ptx(gen["ptx_text"], gen["symbol"], gen["abi_spec"])[0]
            == gen["ptx_blake3"]
        )

    # Canonical lowercase swizzle + tight-SMEM auto prefill plan -> emit round-trip (sm_89 D=192, sm_100a D=128).
    for sm, d_head, exp_swz in (("sm_89", 192, "none"), ("sm_100a", 128, "b128")):
        pre_plan = rime.codegen_plan_attention_launch(
            sm, 2, 256, 256, 8, 4, d_head, kind="prefill_fwd", dtype="bf16", mask="causal"
        )
        assert pre_plan["swizzle"] == exp_swz
        if sm == "sm_89":
            assert pre_plan["block_q"] in (64, 128) and pre_plan["block_kv"] in (16, 32, 64, 96) and pre_plan["stages"] >= 1
        pre_gen = rime.codegen_emit_attention_ptx(
            f"rime_attn_rt_{sm}_{d_head}",
            sm,
            direction="forward",
            dtype="bf16",
            block_q=pre_plan["block_q"],
            block_kv=pre_plan["block_kv"],
            head_dim=pre_plan["head_dim"],
            stages=pre_plan["stages"],
            swizzle=pre_plan["swizzle"],
            gqa_ratio=pre_plan["gqa_ratio"],
        )
        assert pre_gen["smem_bytes"] == pre_plan["smem_bytes"]
        assert pre_gen["tmem_columns"] == pre_plan["tmem_columns"]

    # Fused direct decode (`kind="decode_direct"`, `direct=True`) with tensor-core GQA-packed decode (`gqa >= 8`).
    dir_plan = rime.codegen_plan_attention_launch(
        "sm_103a", 1, 1, 65536, 32, 4, 128, kind="decode_direct", has_sinks=True, softcap=True, uses_pdl=True
    )
    assert dir_plan["kv_splits"] == 1
    assert dir_plan["uses_tensor_core"] is True
    assert dir_plan["gqa_group_tile"] == 8
    assert dir_plan["tmem_columns"] >= 192
    dir_gen = rime.codegen_emit_flash_decode_ptx(
        "sm_103a", 1, 1, 65536, 32, 4, 128, direct=True, has_sinks=True, softcap=True, uses_pdl=True
    )
    assert dir_gen["smem_bytes"] == dir_plan["smem_bytes"]
    assert dir_gen["tmem_columns"] == dir_plan["tmem_columns"]
    assert (
        rime.codegen_validate_generated_ptx(dir_gen["ptx_text"], dir_gen["symbol"], dir_gen["abi_spec"])[0]
        == dir_gen["ptx_blake3"]
    )
    with pytest.raises(ValueError):
        rime.codegen_emit_flash_decode_ptx("sm_103a", 1, 1, 128, 8, 1, 64, merge=True, direct=True)


def unemitted(walk: dict) -> dict:
    """An emitted channel walk as Rime plans it (`codegen_plan_channel_walk`): its launches without their kernels."""
    launches = [{key: value for key, value in launch.items() if key != "kernel"} for launch in walk["launches"]]
    return {**walk, "launches": launches}


def test_stage4_recurrence_step_bwd_and_conv1d_direct_ptx_codegen_and_abi() -> None:
    # A chunked forward launch's plan is the kernel its emitter makes, across SMs, a tail chunk (T=193) and a value
    # block of a head's whole 256 columns, which the output launch lays in 64-column slices.
    for sm, stage, kind, seq_len, dk, dv, block in (
        ("sm_103a", "wu", "chunk_intra", 2048, 128, 128, 0),
        ("sm_103a", "wu", "chunk_intra", 193, 128, 128, 0),
        ("sm_103a", "h", "chunk_state", 2048, 128, 16, 0),
        ("sm_103a", "o", "chunk_out", 256, 64, 256, 256),
        ("sm_90a", "h", "chunk_state", 2048, 64, 96, 0),
        ("sm_89", "o", "chunk_out", 2048, 64, 64, 0),
    ):
        plan_rec = rime.codegen_plan_recurrence_launch(
            sm, 2, seq_len, 8, dk, dv, kind=kind, decay="per_key_dim", requested_value_block=block
        )
        emitted = rime.codegen_emit_recurrence_chunk_fwd_ptx(
            sm, 2, seq_len, 8, dk, dv, stage=stage, decay="per_key_dim", requested_value_block=block
        )
        assert plan_rec["admitted"] is True and plan_rec["chunk_size"] == 64
        assert plan_rec["smem_bytes"] == emitted["smem_bytes"]
        assert plan_rec["tmem_columns"] == emitted["tmem_columns"] == 0
        assert plan_rec["threads_per_block"] == emitted["threads_per_block"]
        assert dv % plan_rec["value_block"] == 0 and plan_rec["value_block"] == (block or plan_rec["value_block"])

    # Explicit scope enforcement (verdict `{admitted: False, reason: ...}`) & arbitrary long-tap conv1d (W=31).
    for bad_rec in (
        rime.codegen_plan_recurrence_launch("sm_103a", 2, 256, 1, 1, 2560, kind="conv1d_fwd", conv_width=1, has_state_in=True),
        rime.codegen_plan_recurrence_launch("sm_103a", 2, 2048, 16, 128, 128, kind="chunk_state", accurate=True),
        rime.codegen_plan_recurrence_launch("sm_103a", 2, 2048, 16, 128, 128, kind="chunk_out", has_skip=True),
        rime.codegen_plan_recurrence_launch("sm_103a", 2, 2048, 16, 128, 128, kind="chunk_intra", conv_width=4),
        rime.codegen_plan_recurrence_launch("sm_103a", 2, 64, 16, 128, 128, kind="bwd", has_state_in=False),
        rime.codegen_plan_recurrence_launch(
            "sm_103a", 2, 100, 16, 128, 128, kind="chunk_intra", requested_chunk_size=100
        ),
    ):
        assert bad_rec["admitted"] is False and bad_rec["reason"]
        assert bad_rec["chunk_size"] == 0 and bad_rec["family"] is None
    with pytest.raises(ValueError):
        rime.codegen_plan_recurrence_launch("sm_103a", 2, 64, 16, 128, 128, kind="bogus_kind")
    tail_plan = rime.codegen_plan_recurrence_launch("sm_103a", 2, 100, 16, 128, 128, kind="chunk_intra")
    assert tail_plan["admitted"] is True and tail_plan["reason"] is None and tail_plan["chunk_size"] == 64

    conv31_plan = rime.codegen_plan_recurrence_launch(
        "sm_103a", 2, 256, 1, 1, 2560, kind="conv1d_bwd", conv_width=31, has_state_in=True, has_state_out=True
    )
    assert conv31_plan["conv_width"] == 31
    rec_tight_smem = rime.codegen_plan_recurrence_launch(
        "sm_103a", 2, 1, 16, 128, 128, kind="step", decay="per_key_dim",
        delta_rule=True, has_state_in=True, has_state_out=True, smem_per_block_optin=1024,
    )
    assert rec_tight_smem["admitted"] is False and rec_tight_smem["reason"]
    staged_ok = rime.codegen_plan_recurrence_step_staged(
        "sm_103a", 2, 1, 16, 128, 128, decay="per_head", delta_rule=True,
    )
    staged_tight = rime.codegen_plan_recurrence_step_staged(
        "sm_103a", 2, 1, 16, 128, 128, decay="per_head", delta_rule=True, smem_per_block_optin=1024,
    )
    assert staged_ok["admitted"] is True
    assert staged_tight["admitted"] is False and staged_tight["reason"]
    walk_tight = rime.codegen_plan_channel_walk(
        "sm_103a", 1, 4096, 5120, states=16, backward=True, sm_count=8, smem_per_block_optin=256,
    )
    assert walk_tight["admitted"] is False and walk_tight["reason"]

    kernels = [
        rime.codegen_emit_recurrence_step_ptx(
            "sm_103a", 2, 1, 16, 128, 128, decay="per_key_dim", delta_rule=True, has_skip=True, uses_pdl=True
        ),
        rime.codegen_emit_recurrence_step_ptx(
            "sm_103a", 2, 1, 16, 128, 128, decay="per_key_dim", delta_rule=True, has_state_in=False, has_state_out=False
        ),
        rime.codegen_emit_recurrence_step_ptx(
            "sm_100a", 2, 64, 16, 128, 128, backward=True, decay="per_key_dim", has_skip=True, has_state_out=True, uses_pdl=True
        ),
        rime.codegen_emit_depthwise_conv1d_ptx(
            "sm_103a", 2, 256, 2560, 4, has_bias=True, has_silu=True, has_state_in=True, has_state_out=True, uses_pdl=True
        ),
        rime.codegen_emit_depthwise_conv1d_ptx(
            "sm_103a", 2, 256, 2560, 31, has_bias=True, has_silu=True, has_state_in=True, has_state_out=True, uses_pdl=True
        ),
    ]
    # A conv backward's two launches through one scratch: the walk writes each program's sums, the second adds
    # them, neither by atomics.
    for sm, taps in (("sm_100a", 4), ("sm_103a", 31)):
        backward = rime.codegen_emit_depthwise_conv1d_bwd_ptx(
            sm, 2, 256, 2560, taps, has_bias=True, has_silu=True, has_state_in=True, has_state_out=True, uses_pdl=True
        )
        for launch in (backward["walk"], backward["sums"]):
            assert "red.global" not in launch["ptx_text"]
            kernels.append(launch)
    # A diagonal recurrence's forward and backward over rows of spans: a summary, a join and a walk through
    # their scratch, each launch bound to the composite's operands, results and scratch buffers; planned without
    # emitting, the same launches without their kernels, and a call the emitter refuses refused.
    for backward in (False, True):
        walked = rime.codegen_emit_diagonal_scan_ptx("sm_103a", 8, 4096, 2560, has_starts=True, backward=backward)
        assert [launch["stage"] for launch in walked["launches"]] == ["summary", "join", "walk"]
        assert len(walked["scratch"]) == (3 if backward else 2) and walked["layout"]["spans"] > 1
        planned = rime.codegen_plan_channel_walk("sm_103a", 8, 4096, 2560, has_starts=True, backward=backward)
        assert (planned.pop("admitted"), planned.pop("reason")) == (True, None) and planned == unemitted(walked)
        kernels.extend(launch["kernel"] for launch in walked["launches"])
    declined = rime.codegen_plan_channel_walk("sm_103a", 1, 64, 96, gate_group=5)
    assert not declined["admitted"] and declined["reason"] and not declined["launches"]
    # Mamba's selective scan over one 4096-token row of 5120 channels and 16 states, its step biased: spans, and the
    # backward's B and C gradients summed over the blocks by a reduction of its own.
    for backward in (False, True):
        scanned = rime.codegen_emit_selective_scan_ptx(
            "sm_103a", 1, 4096, 5120, 16, biased=True, has_starts=True, backward=backward
        )
        stages = ["summary", "join", "walk"] + (["reduce"] if backward else [])
        assert [launch["stage"] for launch in scanned["launches"]] == stages
        assert len(scanned["scratch"]) == (4 if backward else 2) and scanned["layout"]["spans"] > 1
        planned = rime.codegen_plan_channel_walk(
            "sm_103a", 1, 4096, 5120, states=16, biased=True, has_starts=True, backward=backward
        )
        assert (planned.pop("admitted"), planned.pop("reason")) == (True, None) and planned == unemitted(scanned)
        kernels.extend(launch["kernel"] for launch in scanned["launches"])
    # The Rust walk tests certify every launch at this training shape.
    # Exercise the wheel's planner there, then round-trip the same bindings
    # through PTX on a row with complete turns and a partial last turn.
    for backward in (False, True):
        options = dict(states=16, biased=True, backward=backward, slots_given=1, slots_held=64)
        full = rime.codegen_plan_channel_walk("sm_103a", 1, 4096, 5120, **options)
        assert full["admitted"] and full["layout"]["spans"] == 1
        stages = ["walk"] + (["reduce"] if backward else [])
        assert [launch["stage"] for launch in full["launches"]] == stages
        assert len(full["scratch"]) == (2 if backward else 0)
        tokens = 2 * full["layout"]["turn"] + 1
        planned = rime.codegen_plan_channel_walk("sm_103a", 1, tokens, 5120, **options)
        forked = rime.codegen_emit_selective_scan_ptx("sm_103a", 1, tokens, 5120, **options)
        assert planned == {**unemitted(forked), "admitted": True, "reason": None}
        assert [launch["stage"] for launch in forked["launches"]] == stages
        kernels.extend(launch["kernel"] for launch in forked["launches"])
    for gen in kernels:
        assert (
            rime.codegen_validate_generated_ptx(gen["ptx_text"], gen["symbol"], gen["abi_spec"])[0]
            == gen["ptx_blake3"]
        )

    # Theme #8: Forked/checkpointed state-pool decode, chunked GDN/KDA/SSD backward (`vq=128`
    # held-sum on Blackwell/Hopper), composable `rows` chains, `top_k_mask`, and chunked prefix scan.
    pool_plan = rime.codegen_plan_recurrence_launch(
        "sm_103a", 4, 1, 16, 128, 128, kind="step_pool", decay="per_key_dim", delta_rule=True, uses_pdl=True
    )
    assert pool_plan["chunk_size"] == 1 and pool_plan["value_block"] == 128

    # Two chunks of a per-head decay fit in shared memory at vb=128, and one of the exponents per key;
    # automatic planning picks a value-block divisor balancing grid utilization across SMs.
    for decay, stages in (("per_head", 2), ("per_key_dim", 1)):
        pinned = rime.codegen_plan_recurrence_launch(
            "sm_103a", 2, 256, 8, 128, 128, kind="chunk_bwd_dq_dh", decay=decay, delta_rule=True,
            uses_pdl=True, requested_value_block=128,
        )
        # A tcgen05 part's chunked launches run on warp tensor cores (`chunk_facts`): no tensor memory.
        assert pinned["chunk_size"] == 64 and pinned["value_block"] == 128
        assert pinned["tmem_columns"] == 0
        assert pinned["stages"] == stages
        auto = rime.codegen_plan_recurrence_launch(
            "sm_103a", 2, 256, 8, 128, 128, kind="chunk_bwd_dq_dh", decay=decay, delta_rule=True,
            uses_pdl=True,
        )
        assert auto["chunk_size"] == 64 and 128 % auto["value_block"] == 0
        assert auto["tmem_columns"] == 0

    bwd_wy_plan = rime.codegen_plan_recurrence_launch(
        "sm_103a", 2, 256, 8, 128, 128, kind="chunk_bwd_wy_key", decay="per_head", delta_rule=True, uses_pdl=True
    )
    assert bwd_wy_plan["chunk_size"] == 64 and bwd_wy_plan["value_block"] == 128
    assert bwd_wy_plan["tmem_columns"] == 0

    striped = rime.codegen_plan_recurrence_launch(
        "sm_86", 2, 256, 8, 128, 128, kind="chunk_bwd_wy_key", decay="per_head", delta_rule=True
    )
    assert striped["key_dim"] == 128 and 0 < striped["key_block"] < striped["key_dim"]
    assert striped["key_dim"] % striped["key_block"] == 0
    tile = rime.codegen_plan_recurrence_launch(
        "sm_86", 2, 256, 8, striped["key_block"], 128, kind="chunk_bwd_wy_key",
        decay="per_head", delta_rule=True, requested_value_block=striped["value_block"],
    )
    launch = rime.codegen_emit_recurrence_chunk_bwd_ptx(
        "sm_86", 2, 256, 8, 128, 128, stage="wy_key", decay="per_head", delta_rule=True
    )
    assert launch["smem_bytes"] == striped["smem_bytes"] == tile["smem_bytes"] <= launch["max_smem_bytes"]

    # Sequence/Mapping RowChain + Clamp validation + large K=100 / 9-side / 5-aux.
    from types import MappingProxyType

    with pytest.raises(ValueError):
        rime.codegen_emit_row_chain_ptx("sm_103a", pre_ops="silu")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        rime.codegen_emit_row_chain_ptx("sm_103a", pre_ops=({"op": "clamp", "lo": 2.0, "hi": 1.0},))

    t8_kernels = [
        rime.codegen_emit_recurrence_step_pool_ptx(
            "sm_103a", 4, 16, 128, 128, decay="per_key_dim", delta_rule=True, has_skip=True, uses_pdl=True
        ),
        rime.codegen_emit_recurrence_chunk_bwd_ptx(
            "sm_103a", 2, 256, 8, 128, 128, stage="dq_dh", decay="per_head", delta_rule=True, has_state_out=True, uses_pdl=True
        ),
        rime.codegen_emit_recurrence_chunk_bwd_ptx(
            "sm_103a", 2, 256, 8, 128, 128, stage="wy_key", decay="per_head", delta_rule=True, uses_pdl=True
        ),
        rime.codegen_emit_row_chain_ptx(
            "sm_103a",
            io_dtype="bf16",
            reduce="rmsnorm",
            has_weight=True,
            weight_offset=True,
            num_sides=2,
            num_aux_outs=1,
            pre_ops=(
                MappingProxyType({"op": "add_side", "index": 0}),
                MappingProxyType({"op": "tee_aux_out", "index": 0}),
            ),
            post_ops=("silu", MappingProxyType({"op": "mul_side", "index": 1})),
            uses_pdl=True,
            row_width_hint=2560,
        ),
        rime.codegen_emit_row_chain_ptx(
            "sm_103a",
            io_dtype="f32",
            reduce="mean",
            num_sides=9,
            num_aux_outs=5,
            pre_ops=tuple(
                [{"op": "add_side", "index": i} for i in range(9)]
                + [{"op": "tee_aux_out", "index": i} for i in range(5)]
            ),
            post_ops=("pre_sub_red",),
            row_width_hint=512,
        ),
        rime.codegen_emit_top_k_mask_ptx(
            "sm_103a", 100, io_dtype="bf16", emit_indices=True, emit_values=True, uses_pdl=True
        ),
        rime.codegen_emit_chunked_prefix_scan_ptx(
            "sm_103a", op="affine", exclusive=False, reverse=False, emit_chunk_totals=True, has_carry_in=True, uses_pdl=True
        ),
    ]
    assert "ld.global.v4.f32" in t8_kernels[0]["ptx_text"]
    # Every chunked launch's products run on warp tensor cores on a tcgen05 part (`chunk_facts`): the walk's,
    # which keeps the state it sums in registers, and the WY-key backward's alike.
    for walk in t8_kernels[1:3]:
        assert "mma.sync" in walk["ptx_text"] and "tcgen05.mma" not in walk["ptx_text"]
    for gen in t8_kernels:
        assert (
            rime.codegen_validate_generated_ptx(gen["ptx_text"], gen["symbol"], gen["abi_spec"])[0]
            == gen["ptx_blake3"]
        )

    # Rust-owned composite schema is bound once into Python and agrees with plan_region admission,
    # accepting both (dtype, shape) tuples and shape-descriptor objects (.dtype, .shape).
    schema = rime.xla_composite_schema()
    assert schema["version"] == 1
    assert schema["custom_call_target"] == "__rime$kernel"
    assert set(schema["io_dtype_tags"]) == {"f32", "bf16", "f16"}
    assert "rime.row_norm_fwd" in schema["composites"]
    assert "rime.swiglu" in schema["composites"]
    assert "rime.gemm" in schema["composites"]
    assert "rime.attention" in schema["composites"]
    assert "rime.recurrence_step_staged" in schema["composites"]

    class _ShapeDesc:
        def __init__(self, dtype: str, shape: tuple[int, ...]) -> None:
            self.dtype = dtype
            self.shape = shape

    plan_ok = rime.codegen_plan_xla_composite(
        "sm_103a",
        "rime.row_norm_fwd",
        [_ShapeDesc("bfloat16", (64, 128)), _ShapeDesc("bfloat16", (128,))],
        [_ShapeDesc("bfloat16", (64, 128)), _ShapeDesc("float32", (64,))],
        {"kind": "rmsnorm", "eps": 1e-6},
    )
    assert plan_ok["admitted"] is True and plan_ok["plan_digest"] is not None
    assert plan_ok["output_dims"] == [[[[0, 0]], [[0, 1]]], [[[0, 0]]]]
    # A direct output implies one part even when the device could run more.
    product = rime.codegen_plan_xla_composite(
        "sm_103a", "rime.splitk_gemv",
        [("bf16", [4, 1024]), ("bf16", [2080, 1024])], [("bf16", [4, 2080])],
    )
    pinned = rime.codegen_plan_gemm_launch(
        "sm_103a", 4, 2080, 1024, kind="gemv", persistent=False, requested_splits=1,
    )
    assert product["splits"] == 1 and product["seconds"] == pinned["seconds"] > 0
    small = rime.codegen_plan_gemm_launch("sm_103a", 4, 2080, 1024, kind="gemv", sm_count=1)
    full = rime.codegen_plan_gemm_launch("sm_103a", 4, 2080, 1024, kind="gemv")
    assert small["splits"] == 1 < full["splits"]

    # Trace-time emission-free output_dims derived directly from FormalKernelAbi::ret_specs:
    # SwiGLU scales with rows, while RMSNorm backward weight partials keep an opaque group axis
    # (never falsely reading as row-scaled).
    swiglu_dims = rime.xla_composite_output_dims(
        "sm_103a",
        "rime.swiglu",
        [_ShapeDesc("bfloat16", (64, 256)), _ShapeDesc("bfloat16", (64, 256))],
        {"layout": "apart", "backward": False},
    )
    assert swiglu_dims == [[[[0, 0]], [[0, 1]]]]
    norm_bwd_dims = rime.xla_composite_output_dims(
        "sm_103a",
        "rime.row_norm_bwd",
        [
            _ShapeDesc("bfloat16", (256, 512)),
            _ShapeDesc("bfloat16", (256, 512)),
            _ShapeDesc("float32", (256,)),
            _ShapeDesc("bfloat16", (512,)),
        ],
        {"kind": "rmsnorm", "has_weight": True, "eps": 1e-6},
    )
    assert norm_bwd_dims == [[[[0, 0]], [[0, 1]]], [None, [[0, 1]]]]
    assert rime.xla_composite_output_dims("sm_103a", "rime.unknown_composite", []) is None
    plan_no = rime.codegen_plan_xla_composite(
        "sm_103a",
        "rime.sinkhorn",
        [("f32", [8, 12, 12])],
        [("f32", [8, 12, 12])],
        {"dim": 12, "iters": 4, "backward": False},
    )
    assert plan_no["admitted"] is False and plan_no["reason"]
    with pytest.raises(ValueError):
        rime.codegen_plan_xla_composite(
            "sm_103a",
            "rime.sinkhorn",
            [("f32", [8, 12, 12])],
            [("f32", [8, 12, 12])],
            {"iters": 4},
        )
    # A program built through Rime's one hook Builder rides a GEMM composite's `hook` attribute: silu(acc +
    # bias[col]) and the biased sum kept as a further output, its side and that output the composite's own.
    builder = rime.HookBuilder(1)
    acc = builder.lane(0)
    biased = builder.binary("add", acc, builder.side("f32", False, "-", "*"))
    builder.output(builder.unary("silu", biased), "bf16")
    builder.output(biased, "f32")
    program = builder.finish()
    hooked = rime.codegen_plan_xla_composite(
        "sm_103a",
        "rime.gemm",
        [("bf16", [256, 128]), ("bf16", [512, 128]), ("f32", [512])],
        [("bf16", [256, 512]), ("f32", [256, 512])],
        {"hook": program},
    )
    assert hooked["admitted"] is True and hooked["plan_digest"] is not None, hooked
    unread = rime.HookBuilder(1)
    unread.side("f32", False, "-", "*")
    unread.output(unread.lane(0), "bf16")
    with pytest.raises(ValueError):
        unread.finish()
    # Planner and emitter both refuse unscaled FP4 grouped_tgmm (`scale_mode="none"`).
    with pytest.raises(ValueError):
        rime.codegen_plan_gemm_launch(
            "sm_100a", 64, 128, 128, kind="grouped_tgmm", dtype="nvfp4", output_dtype="f32"
        )

    # Typed hook program metadata, authoritative row_chain_ops parser, and block-scale tile layout.
    hb = rime.HookBuilder(2, [1])
    l0 = hb.lane(0)
    l1 = hb.lane(1)
    s0 = hb.side("f32", True, "@16.1.4", "%8")
    p0 = hb.declare("bf16", False, "+*/2", "*")
    e0 = hb.entry(p0, 1)
    c_row = hb.coordinate("row", False)
    i_col = hb.coordinate("col", True)
    cst = hb.constant(2.5)
    iv = hb.integer(7)
    u = hb.binary("band", l1, i_col)
    u2 = hb.binary("iadd", u, iv)
    uf = hb.convert("to_f32", u2)
    a0 = hb.binary("add", l0, s0)
    a1 = hb.binary("mul", a0, e0)
    a2 = hb.binary("add", a1, c_row)
    a3 = hb.binary("add", a2, cst)
    a4 = hb.binary("add", a3, uf)
    rnd = hb.round("bf16", a4)
    hb.output(rnd, "bf16")
    hb.output_summed(a4, 32)
    hp = hb.finish()
    info = rime.hook_program_info(hp)
    assert info["lanes"] == 2
    assert info["unsigned"] == [1]
    assert info["sides"] == [
        ("f32", True, ("member", 16, 1, 4), ("periodic", 8, 0, 0)),
        ("bf16", False, ("parts", 0, 0, 2), ("block", 1, 0, 0)),
    ]
    assert info["outputs"][0][1:] == ("bf16", None)
    assert info["outputs"][1][1:] == ("f32", 32)
    node_ops = [op for op, _, _ in info["nodes"]]
    assert {"lane", "side", "entry", "coord", "at", "const", "int", "band", "iadd", "to_f32", "round"} <= set(node_ops)
    with pytest.raises(rime.HookRefused):
        rime.hook_program_info("not a valid hook program")

    parsed_chain = rime.row_chain_ops("add_side:0;scale_const:0.5;bias_const:-1.0;silu;exp2;cast_round_io;clamp:-2.0,3.5;tee_aux_out:1")
    assert [op for op, _ in parsed_chain] == [
        "add_side", "scale_const", "bias_const", "silu", "exp2", "cast_round_io", "clamp", "tee_aux_out"
    ]
    assert parsed_chain[0][1] == (0,)
    assert parsed_chain[1][1] == (0.5,)
    assert parsed_chain[2][1] == (-1.0,)
    assert parsed_chain[6][1] == (-2.0, 3.5)
    assert parsed_chain[7][1] == (1,)
    with pytest.raises(ValueError):
        rime.row_chain_ops("add_const:1.0")

    assert rime.block_scale_layout() == (128, 4, 32, (0, 3, 2, 1, 4))

    # Single Packing codec round-trips NVFP4, ternary, and window descriptors and rejects overlap.
    for group, words, planes, text in [
        (16, 2, [(4, 1, 0)], "g16 w2 p4.1.0"),
        (256, 16, [(2, 16, 0)], "g256 w16 p2.16.0"),
        (128, 52, [(8, 8, 0), (4, 8, 32)], "g128 w52 p8.8.0 p4.8.32"),
    ]:
        assert rime.packing_format(group, words, planes) == text
        assert rime.packing_parse(text) == (group, words, planes)
    with pytest.raises(ValueError):
        rime.packing_format(16, 2, [(4, 1, 0), (4, 1, 1)])
    with pytest.raises(ValueError):
        rime.packing_parse("g16 w2 p3.1.0")


def test_schedule_lower_tpu_mlir_verifies_under_mosaic_dialect() -> None:
    """Lowers verified 2-slot VMEM ring GEMM + sync/reduce/scan/ew schedules through
    `rime-mosaic-tpu` and parses + verifies every emitted module with the registered OpenXLA
    Mosaic `tpu` MLIR dialect (`ir.Module.parse` + `operation.verify()`)."""
    from jax._src.interpreters import mlir as jax_mlir
    from jax._src.lib.mlir import ir
    from jax.experimental.mosaic.dialects import tpu
    import jax
    from jax.experimental import mosaic

    def as_kernel(artifact, ctx):
        module = ir.Module.parse(artifact["mlir_text"], context=ctx)
        assert module.operation.verify()
        function = next(iter(module.body.operations))
        grid_rank = len(ir.DenseI64ArrayAttr(function.attributes["iteration_bounds"]))
        scratch = ir.IntegerAttr(function.attributes["scratch_operands"]).value
        buffers = [*artifact["inputs"], *artifact["outputs"]]
        args = list(function.type.inputs)
        assert len(args) == grid_rank + len(buffers) + scratch
        assert all(ir.IntegerType(t).width == 32 for t in args[:grid_rank])
        hbm = ir.Attribute.parse("#tpu.memory_space<hbm>")
        types = {
            "int8": ir.IntegerType.get_signless(8),
            "int32": ir.IntegerType.get_signless(32),
            "uint32": ir.IntegerType.get_signless(32),
            "float32": ir.F32Type.get(),
            "bfloat16": ir.BF16Type.get(),
        }
        for typ, buffer in zip(args[grid_rank:grid_rank + len(buffers)], buffers, strict=True):
            ref = ir.MemRefType(typ)
            assert list(ref.shape) == buffer["shape"]
            assert ref.memory_space == hbm
            assert ref.element_type == types[buffer["dtype"]]

        def signature(buffers):
            return tuple(jax.ShapeDtypeStruct(tuple(b["shape"]), b["dtype"]) for b in buffers)

        kernel = mosaic.as_tpu_kernel(
            module,
            signature(artifact["outputs"]),
            kernel_name=artifact["kernel_name"],
            input_output_aliases=tuple(artifact["input_output_aliases"]),
        )
        return jax.eval_shape(kernel, *signature(artifact["inputs"]))

    def _view(
        vid: int, dtype: str, shape: list[int], dims: list[str], space: str, is_output: bool = False
    ) -> dict[str, object]:
        return {
            "id": vid,
            "dtype": dtype,
            "shape": shape,
            "dim_names": dims,
            "major_to_minor": list(range(len(shape))),
            "space": space,
            "is_output": is_output,
        }

    ring_gemm: dict[str, object] = {
        "name": "tpu_vmem_2slot_gemm",
        "family": "gemm",
        "variant": "main",
        "precision": "fast_default",
        "grid": [1, 1, 1],
        "block": [1, 1, 1],
        "cluster": [1, 1, 1],
        "cta_group": 1,
        "roles": [{"id": 0, "kind": "uniform", "threads": 1}],
        "views": [
            _view(0, "bf16", [128, 128], ["m", "k"], "gmem"),
            _view(1, "bf16", [128, 128], ["m", "k"], "gmem"),
            _view(2, "bf16", [128, 128], ["k", "n"], "gmem"),
            _view(3, "f32", [128, 128], ["m", "n"], "gmem", True),
            _view(4, "f32", [128, 128], ["m", "n"], "gmem", True),
            _view(5, "bf16", [128, 128], ["m", "k"], "vmem"),
            _view(6, "bf16", [128, 128], ["k", "n"], "vmem"),
            _view(7, "f32", [128, 128], ["m", "n"], "vmem"),
        ],
        "barriers": [
            {"id": 0, "scope": "cta", "expected_arrivals": 1, "track_tx_bytes": True},
            {"id": 1, "scope": "cta", "expected_arrivals": 1, "track_tx_bytes": False},
        ],
        "rings": [
            {
                "id": 0,
                "space": "vmem",
                "stages": 2,
                "bytes_per_stage": 65536,
                "full_barrier": 0,
                "empty_barrier": 1,
                "producer_role": 0,
                "consumer_role": 0,
            }
        ],
        "ops": [
            {"op": "barrier_init", "barrier": 0, "role": 0},
            {"op": "barrier_init", "barrier": 1, "role": 0},
            {"op": "async_copy", "src": 2, "dst": 6, "bytes": 32768, "role": 0},
            {"op": "ring_acquire", "ring": 0, "slot": 0, "phase": 0, "for_producer": True, "role": 0},
            {"op": "barrier_arrive", "barrier": 0, "role": 0, "scope": "cta", "slot": 0, "tx_bytes": 32768},
            {"op": "async_copy", "src": 0, "dst": 5, "ring": 0, "slot": 0, "bytes": 32768, "role": 0},
            {"op": "ring_release", "ring": 0, "slot": 0, "for_producer": True, "role": 0},
            {"op": "ring_acquire", "ring": 0, "slot": 1, "phase": 0, "for_producer": True, "role": 0},
            {"op": "barrier_arrive", "barrier": 0, "role": 0, "scope": "cta", "slot": 1, "tx_bytes": 32768},
            {"op": "async_copy", "src": 1, "dst": 5, "ring": 0, "slot": 1, "bytes": 32768, "role": 0},
            {"op": "ring_release", "ring": 0, "slot": 1, "for_producer": True, "role": 0},
            {"op": "barrier_wait", "barrier": 0, "role": 0, "scope": "cta", "slot": 0, "phase": 0},
            {"op": "ring_acquire", "ring": 0, "slot": 0, "phase": 0, "for_producer": False, "role": 0},
            {"op": "product", "lhs": 5, "rhs": 6, "acc": 7, "m": 128, "n": 128, "k": 128, "role": 0},
            {"op": "ring_release", "ring": 0, "slot": 0, "for_producer": False, "role": 0},
            {"op": "async_copy", "src": 7, "dst": 3, "bytes": 65536, "role": 0},
            {"op": "barrier_wait", "barrier": 0, "role": 0, "scope": "cta", "slot": 1, "phase": 0},
            {"op": "ring_acquire", "ring": 0, "slot": 1, "phase": 0, "for_producer": False, "role": 0},
            {"op": "product", "lhs": 5, "rhs": 6, "acc": 7, "m": 128, "n": 128, "k": 128, "role": 0},
            {"op": "ring_release", "ring": 0, "slot": 1, "for_producer": False, "role": 0},
            {"op": "async_copy", "src": 7, "dst": 4, "bytes": 65536, "role": 0},
        ],
    }

    sync_reduce_ew: dict[str, object] = {
        "name": "tpu_vmem_sync_reduce_scan_ew",
        "family": "reduction",
        "variant": "main",
        "precision": "fast_default",
        "grid": [1, 1, 1],
        "block": [1, 1, 1],
        "cluster": [1, 1, 1],
        "cta_group": 1,
        "roles": [{"id": 0, "kind": "uniform", "threads": 1}],
        "views": [
            _view(0, "i32", [8, 128], ["r", "c"], "gmem"),
            _view(1, "i32", [8, 1], ["r", "u"], "gmem"),
            _view(2, "i32", [8], ["r"], "gmem", True),
            _view(3, "i32", [8, 128], ["r", "c"], "vmem"),
            _view(4, "i32", [8], ["r"], "vmem"),
            _view(5, "i32", [8], ["r"], "vmem"),
            _view(6, "i32", [8], ["r"], "vmem"),
            _view(7, "i32", [8, 1], ["r", "u"], "vmem"),
        ],
        "barriers": [
            {"id": 0, "scope": "cta", "expected_arrivals": 2, "track_tx_bytes": False},
        ],
        "rings": [],
        "ops": [
            {"op": "barrier_init", "barrier": 0, "role": 0},
            {"op": "async_copy", "src": 0, "dst": 3, "bytes": 4096, "role": 0},
            {"op": "barrier_arrive", "barrier": 0, "role": 0, "scope": "cta", "slot": 0},
            {"op": "async_copy", "src": 1, "dst": 7, "bytes": 32, "role": 0},
            {"op": "barrier_arrive", "barrier": 0, "role": 0, "scope": "cta", "slot": 0},
            {"op": "barrier_wait", "barrier": 0, "role": 0, "scope": "cta", "slot": 0, "phase": 0},
            {"op": "reduce", "src": 3, "dst": 4, "axis": 1, "role": 0},
            {"op": "generic_store", "dst": 5, "space": "vmem", "role": 0},
            {"op": "remat_barrier", "kind": "gradients_formed", "buffer": 4, "role": 0},
            {"op": "scan_step", "state": 5, "input": 4, "output": 6, "role": 0},
            {"op": "elementwise", "inputs": [6, 7], "output": 4, "role": 0},
            {"op": "async_copy", "src": 4, "dst": 2, "bytes": 32, "role": 0},
        ],
        "requires_gradient_barrier": True,
    }

    tiled_gemm_splitk: dict[str, object] = {
        "name": "tpu_tiled_swizzle_splitk_gemm",
        "family": "gemm",
        "variant": "main",
        "precision": "fast_default",
        "grid": [2, 2, 2],
        "block": [1, 1, 1],
        "cluster": [1, 1, 1],
        "cta_group": 1,
        "roles": [{"id": 0, "kind": "uniform", "threads": 1}],
        "views": [
            _view(0, "bf16", [128, 128], ["m", "k"], "gmem"),
            _view(1, "bf16", [128, 128], ["k", "n"], "gmem"),
            _view(2, "f32", [128, 128], ["m", "n"], "gmem", True),
            _view(3, "bf16", [128, 128], ["m", "k"], "vmem"),
            _view(4, "bf16", [128, 128], ["k", "n"], "vmem"),
            _view(5, "f32", [128, 128], ["m", "n"], "vmem"),
            _view(6, "f32", [128, 128], ["m", "n"], "vmem"),
            _view(7, "f32", [128, 128], ["m", "n"], "vmem"),
        ],
        "barriers": [],
        "rings": [],
        "ops": [
            {"op": "generic_store", "dst": 6, "space": "vmem", "role": 0},
            {"op": "loop_start", "trip_count_hint": 2, "role": 0},
            {"op": "async_copy", "src": 0, "dst": 3, "bytes": 32768, "role": 0},
            {"op": "async_copy", "src": 1, "dst": 4, "bytes": 32768, "role": 0},
            {"op": "product", "lhs": 3, "rhs": 4, "acc": 5, "m": 128, "n": 128, "k": 128, "role": 0},
            {"op": "scan_step", "state": 6, "input": 5, "output": 7, "role": 0},
            {"op": "loop_end", "role": 0},
            {"op": "async_copy", "src": 6, "dst": 2, "bytes": 65536, "role": 0},
        ],
        "grid_remap": {"kind": "swizzle_group", "group_x": 2},
        "tile_maps": [
            {
                "view_id": 0,
                "global_shape": [256, 512],
                "mappings": [
                    {"axis": 0, "source": "grid_x", "step": 128},
                    {"axis": 1, "source": "loop", "depth": 0, "step": 128},
                    {"axis": 1, "source": "grid_z", "step": 256},
                ],
            },
            {
                "view_id": 1,
                "global_shape": [512, 256],
                "mappings": [
                    {"axis": 0, "source": "loop", "depth": 0, "step": 128},
                    {"axis": 0, "source": "grid_z", "step": 256},
                    {"axis": 1, "source": "grid_y", "step": 128},
                ],
            },
            {
                "view_id": 2,
                "global_shape": [256, 256],
                "mappings": [
                    {"axis": 0, "source": "grid_x", "step": 128},
                    {"axis": 1, "source": "grid_y", "step": 128},
                ],
            },
        ],
        "op_attachments": {7: {"kind": "drain_reduce_add"}},
    }

    tiled_flash_attn: dict[str, object] = {
        "name": "tpu_tiled_causal_online_softmax",
        "family": "attention",
        "variant": "main",
        "precision": "fast_default",
        "grid": [2, 1, 1],
        "block": [1, 1, 1],
        "cluster": [1, 1, 1],
        "cta_group": 1,
        "roles": [{"id": 0, "kind": "uniform", "threads": 1}],
        "views": [
            _view(0, "bf16", [128, 128], ["q", "d"], "gmem"),
            _view(1, "bf16", [128, 128], ["d", "k"], "gmem"),
            _view(2, "bf16", [128, 128], ["k", "v"], "gmem"),
            _view(3, "f32", [128, 128], ["q", "v"], "gmem", True),
            _view(4, "f32", [128], ["q"], "gmem", True),
            _view(5, "f32", [128], ["q"], "gmem", True),
            _view(6, "bf16", [128, 128], ["q", "d"], "vmem"),
            _view(7, "bf16", [128, 128], ["d", "k"], "vmem"),
            _view(8, "bf16", [128, 128], ["k", "v"], "vmem"),
            _view(9, "f32", [128, 128], ["q", "k"], "vmem"),
            _view(10, "f32", [128], ["q"], "vmem"),
            _view(11, "bf16", [128, 128], ["q", "k"], "vmem"),
            _view(12, "f32", [128], ["q"], "vmem"),
            _view(13, "f32", [128, 128], ["q", "v"], "vmem"),
            _view(14, "f32", [128, 128], ["q", "v"], "vmem"),
            _view(15, "f32", [128, 128], ["q", "v"], "vmem"),
        ],
        "barriers": [],
        "rings": [],
        "ops": [
            {"op": "async_copy", "src": 0, "dst": 6, "bytes": 32768, "role": 0},
            {"op": "loop_start", "trip_count_hint": 2, "role": 0},
            {"op": "async_copy", "src": 1, "dst": 7, "bytes": 32768, "role": 0},
            {"op": "async_copy", "src": 2, "dst": 8, "bytes": 32768, "role": 0},
            {"op": "product", "lhs": 6, "rhs": 7, "acc": 9, "m": 128, "n": 128, "k": 128, "role": 0},
            {"op": "reduce", "src": 9, "dst": 10, "axis": 1, "role": 0},
            {"op": "product", "lhs": 11, "rhs": 8, "acc": 14, "m": 128, "n": 128, "k": 128, "role": 0},
            {"op": "scan_step", "state": 13, "input": 14, "output": 15, "role": 0},
            {"op": "loop_end", "role": 0},
            {"op": "async_copy", "src": 13, "dst": 3, "bytes": 65536, "role": 0},
            {"op": "async_copy", "src": 10, "dst": 4, "bytes": 512, "role": 0},
            {"op": "async_copy", "src": 12, "dst": 5, "bytes": 512, "role": 0},
        ],
        "grid_remap": {"kind": "causal_band_partition", "group_x": 2, "longest_first": True},
        "tile_maps": [
            {"view_id": 0, "global_shape": [256, 128], "mappings": [{"axis": 0, "source": "grid_x", "step": 128}]},
            {"view_id": 1, "global_shape": [128, 256], "mappings": [{"axis": 1, "source": "loop", "depth": 0, "step": 128}]},
            {"view_id": 2, "global_shape": [256, 128], "mappings": [{"axis": 0, "source": "loop", "depth": 0, "step": 128}]},
            {"view_id": 3, "global_shape": [256, 128], "mappings": [{"axis": 0, "source": "grid_x", "step": 128}]},
            {"view_id": 4, "global_shape": [256], "mappings": [{"axis": 0, "source": "grid_x", "step": 128}]},
            {"view_id": 5, "global_shape": [256], "mappings": [{"axis": 0, "source": "grid_x", "step": 128}]},
        ],
        "op_attachments": {
            5: {
                "kind": "online_softmax",
                "p_view": 11,
                "sum_view": 12,
                "acc_view": 13,
                "scale": 0.5,
            }
        },
    }

    # Also verify squeezed 3D->2D HBM DrainMode::ReduceAdd (2D VMEM [128,128] -> 3D HBM [4,256,256])
    # parses & verifies cleanly under OpenXLA Mosaic TPU MLIR!
    tiled_3d_radd = {
        **tiled_gemm_splitk,
        "name": "tpu_tiled_3d_squeezed_radd",
        "grid": [2, 2, 4],
        "views": [
            _view(0, "bf16", [1, 128, 128], ["e", "m", "k"], "gmem"),
            _view(1, "bf16", [1, 128, 128], ["e", "k", "n"], "gmem"),
            _view(2, "f32", [1, 128, 128], ["e", "m", "n"], "gmem", True),
            _view(3, "bf16", [128, 128], ["m", "k"], "vmem"),
            _view(4, "bf16", [128, 128], ["k", "n"], "vmem"),
            _view(5, "f32", [128, 128], ["m", "n"], "vmem"),
            _view(6, "f32", [128, 128], ["m", "n"], "vmem"),
            _view(7, "f32", [128, 128], ["m", "n"], "vmem"),
        ],
        "tile_maps": [
            {"view_id": 0, "global_shape": [4, 256, 256], "mappings": [{"axis": 0, "source": "grid_z", "step": 1}, {"axis": 1, "source": "grid_x", "step": 128}, {"axis": 2, "source": "loop", "depth": 0, "step": 128}]},
            {"view_id": 1, "global_shape": [4, 256, 256], "mappings": [{"axis": 0, "source": "grid_z", "step": 1}, {"axis": 1, "source": "loop", "depth": 0, "step": 128}, {"axis": 2, "source": "grid_y", "step": 128}]},
            {"view_id": 2, "global_shape": [4, 256, 256], "mappings": [{"axis": 0, "source": "grid_z", "step": 1}, {"axis": 1, "source": "grid_x", "step": 128}, {"axis": 2, "source": "grid_y", "step": 128}]},
        ],
    }

    with jax_mlir.make_ir_context() as ctx:
        tpu.register_dialect(ctx)
        ctx.load_all_available_dialects()
        # Interleave the output views with the inputs. Both integer types
        # cross the Mosaic boundary in signless 32-bit memory.
        integer = dict(
            ring_gemm,
            name="integer_copy",
            barriers=[],
            rings=[],
            views=[
                _view(0, "u32", [8, 128], ["m", "n"], "gmem"),
                _view(1, "u32", [8, 128], ["m", "n"], "gmem", True),
                _view(2, "bool", [8, 128], ["m", "n"], "gmem"),
                dict(_view(3, "bool", [8, 128], ["m", "n"], "gmem", True), aliased_input=2),
                _view(4, "u32", [8, 128], ["m", "n"], "vmem"),
                _view(5, "bool", [8, 128], ["m", "n"], "vmem"),
            ],
            ops=[
                {"op": "async_copy", "src": src, "dst": dst, "bytes": size, "role": 0}
                for src, dst, size in [(0, 4, 4096), (2, 5, 1024), (4, 1, 4096), (5, 3, 1024)]
            ],
        )
        abi = rime.schedule_lower_tpu_mlir(integer, "v6e")
        assert abi["input_output_aliases"] == [(1, 1)]
        assert [v["view_id"] for v in abi["inputs"]] == [0, 2]
        assert [v["view_id"] for v in abi["outputs"]] == [1, 3]
        assert abi["vmem_bytes"] == 2 * 8 * 128 * 4
        assert [v["logical_dtype"] for v in abi["outputs"]] == ["uint32", "bool"]
        assert [v.dtype for v in as_kernel(abi, ctx)] == [jax.numpy.uint32, jax.numpy.int32]
        for dtype in ("i32", "f32"):
            counted = dict(
                integer,
                views=integer["views"] + [
                    _view(6, dtype, [8], ["m"], "vmem"),
                    _view(7, dtype, [8], ["m"], "gmem", True),
                ],
                ops=integer["ops"] + [
                    {"op": "reduce", "src": 5, "dst": 6, "axis": 1, "role": 0},
                    {"op": "async_copy", "src": 6, "dst": 7, "bytes": 32, "role": 0},
                ],
            )
            result = rime.schedule_lower_tpu_mlir(counted, "v6e")
            assert as_kernel(result, ctx)[-1].shape == (8,)
        integer["views"][0]["major_to_minor"] = [1, 0]
        with pytest.raises(ValueError):
            rime.schedule_lower_tpu_mlir(integer, "v6e")

        for sku, want_mxu in [("v5e", (128, 128)), ("v5p", (128, 128)), ("v6e", (256, 256)), ("tpu7x", (256, 256))]:
            for sched in (ring_gemm, sync_reduce_ew, tiled_gemm_splitk, tiled_flash_attn, tiled_3d_radd):
                res = rime.schedule_lower_tpu_mlir(sched, sku)
                assert res["mxu_tile"] == want_mxu
                assert len(res["mlir_blake3_hex"]) == 64
                mod = ir.Module.parse(res["mlir_text"], context=ctx)
                assert mod.operation.verify() is True
            res_fwd = rime.schedule_lower_tpu_flash_attention_fwd(
                "tpu_fa_fwd_masked", 256, 256, 128, 128, 128, "bf16", sku, 0.08838835, True, True, 2,
            )
            assert res_fwd["mxu_tile"] == want_mxu
            fwd = as_kernel(res_fwd, ctx)
            assert [v.shape for v in fwd] == [(256, 128), (256,), (256,)]
            assert [b["shape"] for b in res_fwd["inputs"]] == [
                [256, 128], [128, 256], [256, 128], [256, 256], [256, 256],
            ]
            res_bwd = rime.schedule_lower_tpu_flash_attention_bwd(
                "tpu_fa_bwd", 256, 256, 128, 128, 128, "bf16", sku, 0.08838835, True, True, 2,
            )
            assert res_bwd["mxu_tile"] == want_mxu
            bwd = as_kernel(res_bwd, ctx)
            assert [v.shape for v in bwd] == [(256, 128)] * 3 + [(256,)]
            assert all(v.dtype == jax.numpy.float32 for v in (*fwd, *bwd))
            res_rn = rime.schedule_lower_tpu_row_norm(
                "tpu_rmsnorm", 256, 128, 128, "bf16", sku, 1e-6, True, True, True,
            )
            assert res_rn["mxu_tile"] == want_mxu
            assert ir.Module.parse(res_rn["mlir_text"], context=ctx).operation.verify() is True
            # P0 21550: BF16 RMSNorm 192 rows tiled in 128s lowers with bounded tail DMA.
            res_rn192 = rime.schedule_lower_tpu_row_norm(
                "tpu_rmsnorm_192", 192, 128, 128, "bf16", sku, 1e-6, True, False, True,
            )
            rn192_out = as_kernel(res_rn192, ctx)
            assert [v.shape for v in rn192_out] == [(192, 128), (192,)]
            # Full 12-point BHSD FlashAttention fwd + bwd verifies under OpenXLA Mosaic dialect
            # using both explicit tiles and hardware-derived `tile_q=0, tile_kv=0` auto-planning.
            for (tq, tk, suf) in ((128, 128, "fixed"), (0, 0, "auto")):
                res_bhsd_fwd = rime.schedule_lower_tpu_bhsd_flash_attention_fwd(
                    f"tpu_bhsd_fa_12pt_fwd_{suf}", 2, 4, 2, 192, 160, 128, tq, tk, "bf16", sku, 0.08838835,
                    out_dtype="bf16", softcap=30.0, causal=True, window_left=63, window_right=0,
                    bias=(1, 4, "bf16"), mask=(2, 1, "i8"), sinks="per_head",
                    has_segment_ids=True, has_q_start=True, causal_group_x=2, lse_log2=(tq == 0),
                )
                bhsd_fwd_out = as_kernel(res_bhsd_fwd, ctx)
                assert [v.shape for v in bhsd_fwd_out] == [(2, 4, 192, 128), (2, 4, 192)]
                assert [v.dtype for v in bhsd_fwd_out] == [jax.numpy.bfloat16, jax.numpy.float32]
                # Bias-only 384x384 auto-tiled (tile_q=256 ragged tail) causal/non-causal f32/bf16:
                # must emit 2D `tpu.iota` with zero `vector.step` (libtpu infer-vector-layout safe).
                if tq == 0:
                    for dt_name, jdt in (("f32", jax.numpy.float32), ("bf16", jax.numpy.bfloat16)):
                        for causal_flag in (False, True):
                            res_bo = rime.schedule_lower_tpu_bhsd_flash_attention_fwd(
                                f"tpu_bias_only_{dt_name}_{int(causal_flag)}", 2, 4, 4, 384, 384, 128,
                                0, 0, dt_name, sku, 1.0 / (128.0 ** 0.5),
                                out_dtype=dt_name, causal=causal_flag, bias=(2, 4, dt_name),
                            )
                            bo_out = as_kernel(res_bo, ctx)
                            assert [v.shape for v in bo_out] == [(2, 4, 384, 128), (2, 4, 384)]
                            assert [v.dtype for v in bo_out] == [jdt, jax.numpy.float32]
                res_bhsd_bwd = rime.schedule_lower_tpu_bhsd_flash_attention_bwd(
                    f"tpu_bhsd_fa_12pt_bwd_{suf}", 2, 4, 2, 192, 160, 128, tq, tk, "bf16", sku, 0.08838835,
                    out_dtype="bf16", softcap=30.0, causal=True, window_left=63, window_right=0,
                    bias=(1, 4, "bf16"), mask=(2, 1, "i8"), sinks="per_query",
                    has_segment_ids=True, has_q_start=True, lse_log2=(tq == 0),
                )
                bhsd_bwd_out = as_kernel(res_bhsd_bwd, ctx)
                assert [v.shape for v in bhsd_bwd_out] == [
                    (2, 4, 192, 128), (2, 2, 160, 128), (2, 2, 160, 128), (1, 4, 192, 160), (2, 4, 192),
                ]
                assert all(v.dtype == jax.numpy.float32 for v in bhsd_bwd_out)
            res_rnb = rime.schedule_lower_tpu_row_norm_bwd(
                "tpu_rmsnorm_bwd", 256, 128, 128, "bf16", sku, True,
            )
            assert res_rnb["mxu_tile"] == want_mxu
            assert ir.Module.parse(res_rnb["mlir_text"], context=ctx).operation.verify() is True
            for gated in (True, False):
                res_rec = rime.schedule_lower_tpu_chunk_recurrence_fwd(
                    f"tpu_chunk_rec_{int(gated)}", 256, 128, 128, 128, "bf16", sku, 0.08838835, gated, True, True,
                )
                assert res_rec["mxu_tile"] == want_mxu
                assert ir.Module.parse(res_rec["mlir_text"], context=ctx).operation.verify() is True
                res_rec_bwd = rime.schedule_lower_tpu_chunk_recurrence_bwd(
                    f"tpu_chunk_rec_bwd_{int(gated)}", 256, 128, 128, 128, "bf16", sku, 0.08838835, gated,
                )
                assert res_rec_bwd["mxu_tile"] == want_mxu
                assert ir.Module.parse(res_rec_bwd["mlir_text"], context=ctx).operation.verify() is True
            res_gmm = rime.schedule_lower_tpu_grouped_gemm(
                "tpu_grouped_gemm", 4, 256, 256, 256, 128, 128, 128, "bf16", sku, 2, True,
            )
            assert res_gmm["mxu_tile"] == want_mxu
            assert ir.Module.parse(res_gmm["mlir_text"], context=ctx).operation.verify() is True

            # Native TiledProgram -> rime-mosaic-tpu chunked GDN/KDA/SSD (fwd+bwd with
            # auto-planned chunk_size & 2-stage VMEM rings, fused QkNormRope + GatedRmsNorm) and
            # dynamic ragged MoE GMM/TGMM verify cleanly under OpenXLA Mosaic as_tpu_kernel.
            res_gdn_fwd = rime.schedule_lower_tpu_chunk_gdn_fwd(
                "tpu_gdn_fwd_auto", 2, 2, 4, 256, 128, 128, "bf16", sku,
                out_dtype="bf16", decay="per_head", delta_rule=True, scale=0.08838835,
                has_initial_state=True, emit_chunk_states=True, has_starts=True,
                epilogue_norm="silu", prologue_norm="l2", prologue_has_rope=True,
            )
            gdn_fwd_out = as_kernel(res_gdn_fwd, ctx)
            assert [v.shape for v in gdn_fwd_out[:2]] == [(2, 4, 256, 128), (2, 4, 128, 128)]
            res_gdn_bwd = rime.schedule_lower_tpu_chunk_gdn_bwd(
                "tpu_gdn_bwd_auto", 2, 2, 4, 256, 128, 128, "bf16", sku,
                chunk_size=64, decay="per_head", delta_rule=True, scale=0.08838835,
                has_starts=True,
            )
            gdn_bwd_out = as_kernel(res_gdn_bwd, ctx)
            assert [v.shape for v in gdn_bwd_out] == [
                (2, 2, 256, 128), (2, 2, 256, 128), (2, 4, 256, 128),
                (2, 4, 128, 128), (2, 4, 256), (2, 4, 256),
            ]
            res_kda_fwd = rime.schedule_lower_tpu_chunk_gdn_fwd(
                "tpu_kda_fwd", 2, 4, 4, 128, 128, 128, "bf16", sku,
                chunk_size=64, decay="per_key", delta_rule=True, scale=0.08838835,
            )
            assert as_kernel(res_kda_fwd, ctx)[0].shape == (2, 4, 128, 128)
            res_kda_bwd = rime.schedule_lower_tpu_chunk_gdn_bwd(
                "tpu_kda_bwd", 2, 4, 4, 128, 128, 128, "bf16", sku,
                chunk_size=64, decay="per_key", delta_rule=True, scale=0.08838835,
            )
            assert as_kernel(res_kda_bwd, ctx)[4].shape == (2, 4, 128, 128)
            res_ssd_fwd = rime.schedule_lower_tpu_chunk_gdn_fwd(
                "tpu_ssd_fwd", 2, 4, 4, 256, 128, 128, "bf16", sku,
                decay="per_head", delta_rule=False, has_beta=False, scale=1.0,
            )
            assert as_kernel(res_ssd_fwd, ctx)[0].shape == (2, 4, 256, 128)

            hb_moe = rime.HookBuilder(1)
            hb_moe.output(hb_moe.unary("silu", hb_moe.lane(0)), "bf16")
            res_rgmm = rime.schedule_lower_tpu_ragged_gmm(
                "tpu_ragged_gmm", 8, 512, 512, 512, "bf16", sku,
                transpose_b=True, epilogue_hook=hb_moe.finish(),
            )
            assert as_kernel(res_rgmm, ctx)[0].shape == (512, 512)
            res_rtgmm = rime.schedule_lower_tpu_ragged_tgmm(
                "tpu_ragged_tgmm", 8, 512, 512, 512, "bf16", sku,
                transpose_b=True,
            )
            assert as_kernel(res_rtgmm, ctx)[0].shape == (8, 512, 512)
            res_rm257 = rime.schedule_lower_tpu_ragged_gmm(
                "tpu_ragged_gmm_257", 4, 257, 256, 256, "bf16", sku,
            )
            assert as_kernel(res_rm257, ctx)[0].shape == (257, 256)
            res_bwd_f32o = rime.schedule_lower_tpu_chunk_gdn_bwd(
                "tpu_gdn_bwd_f32o", 1, 2, 2, 256, 64, 64, "bf16", sku,
                chunk_size=128, out_dtype="f32",
            )
            assert res_bwd_f32o["inputs"][3]["dtype"] == "float32"
            assert as_kernel(res_bwd_f32o, ctx)[0].shape == (1, 2, 256, 64)
            with pytest.raises(ValueError):
                rime.schedule_lower_tpu_chunk_gdn_fwd(
                    "bad_rope", 1, 2, 2, 256, 64, 64, "bf16", sku, prologue_has_rope=True,
                )
            with pytest.raises(ValueError):
                rime.schedule_lower_tpu_chunk_gdn_bwd(
                    "bad_cum_auto", 1, 2, 2, 256, 64, 64, "bf16", sku, input_is_cumsum=True,
                )

        # P0 21575 (XAM-7): Canonical Tile-Graph Hook op lowers & verifies under OpenXLA Mosaic dialect.
        hb = rime.HookBuilder(1)
        x = hb.lane(0)
        b = hb.side("f32", False, "-", "*")
        y = hb.binary("add", hb.unary("silu", x), b)
        hb.output(y, "f32")
        hook_sched = dict(
            tiled_gemm_splitk,
            name="tpu_hook_silu_bias_192x128",
            grid=[2, 1, 1],
            views=[
                _view(0, "bf16", [128, 128], ["m", "k"], "gmem"),
                _view(1, "bf16", [128, 128], ["k", "n"], "gmem"),
                _view(2, "f32", [128, 128], ["m", "n"], "gmem", True),
                _view(3, "bf16", [128, 128], ["m", "k"], "vmem"),
                _view(4, "bf16", [128, 128], ["k", "n"], "vmem"),
                _view(5, "f32", [128, 128], ["m", "n"], "vmem"),
                _view(6, "f32", [128, 128], ["m", "n"], "vmem"),
                _view(7, "f32", [128, 128], ["m", "n"], "vmem"),
                _view(8, "f32", [128], ["n"], "gmem"),
            ],
            ops=[
                {"op": "generic_store", "dst": 6, "space": "vmem", "role": 0},
                {"op": "loop_start", "trip_count_hint": 1, "role": 0},
                {"op": "async_copy", "src": 0, "dst": 3, "bytes": 32768, "role": 0},
                {"op": "async_copy", "src": 1, "dst": 4, "bytes": 32768, "role": 0},
                {"op": "product", "lhs": 3, "rhs": 4, "acc": 5, "m": 128, "n": 128, "k": 128, "role": 0},
                {"op": "scan_step", "state": 6, "input": 5, "output": 7, "role": 0},
                {"op": "loop_end", "role": 0},
                {"op": "elementwise", "inputs": [6, 8], "output": 2, "role": 0},
            ],
            grid_remap={"kind": "identity"},
            tile_maps=[
                {"view_id": 0, "global_shape": [192, 128], "mappings": [{"axis": 0, "source": "grid_x", "step": 128}]},
                {"view_id": 1, "global_shape": [128, 128], "mappings": []},
                {"view_id": 2, "global_shape": [192, 128], "mappings": [{"axis": 0, "source": "grid_x", "step": 128}]},
            ],
            op_attachments={7: {"kind": "hook", "program": hb.finish()}},
        )
        hook_res = rime.schedule_lower_tpu_mlir(hook_sched, "v6e")
        assert [v.shape for v in as_kernel(hook_res, ctx)] == [(192, 128)]

    with pytest.raises(ValueError):
        rime.schedule_lower_tpu_mlir(ring_gemm, "sm_103a")

    # Python schedule_verify_and_plan must honor tiled metadata (backing shapes + ownership checks).
    v6e_target = rime.facts_catalog_targets()["v6e"]
    verified_tiled = rime.schedule_verify_and_plan(tiled_gemm_splitk, v6e_target)
    assert verified_tiled["operand_shapes"] == [[256, 512], [512, 256]]
    assert verified_tiled["output_shapes"] == [[256, 256]]
    assert verified_tiled["operand_dims"] == [["m", "k"], ["k", "n"]]
    assert verified_tiled["output_dims"] == [["m", "n"]]
    bad_overlap = dict(tiled_gemm_splitk)
    bad_overlap["op_attachments"] = {}
    with pytest.raises(ValueError):
        rime.schedule_verify_and_plan(bad_overlap, v6e_target)
