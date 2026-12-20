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

    # KernelBundle v4 roundtrip MUST preserve abi_spec, param_signature, required_block/cluster.
    rime.clear_image_registry()
    recipe_key = rime.blake3_domain_bytes("rime.test.stage4.recipe", b"rmsnorm_v4")
    digest = rime.install_verified_image(
        _minimal_cuda_cubin(red["symbol"], elf_sm=100),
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
    assert schema_version == 4 and len(entries) == 1
    entry = entries[0]
    assert entry["image_digest"] == digest
    assert entry["abi_spec"] == red["abi_spec"]
    assert entry["param_signature"] == red["param_signature"]
    assert entry["required_block"] == red["required_block"]
    assert entry["required_cluster"] == red["required_cluster"]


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
    tma_ok_a = rime.codegen_derive_tma_2d(128, 128, True, 128, 64, "nvfp4", "sm_100a", "b32")
    tma_ok_b = rime.codegen_derive_tma_2d(64, 128, True, 64, 64, "nvfp4", "sm_100a", "b32")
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
    # shape (128, 128), stride 64 B, B, buffers, and scalars identical MUST fail!
    tma_bad_box_a = rime.codegen_derive_tma_2d(128, 128, True, 64, 64, "nvfp4", "sm_100a", "b32")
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

    tma_bad = rime.codegen_derive_tma_2d(128, 64, True, 128, 64, "nvfp4", "sm_100a", "b32")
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

    # Attention forward + backward + F4 FP16 per-key-dim intra_chunk_solve emit cleanly.
    attn_fwd = rime.codegen_emit_attention_ptx(
        "rime_attn_fwd_sm100", "sm_100a", direction="forward", dtype="bf16"
    )
    attn_bwd = rime.codegen_emit_attention_ptx(
        "rime_attn_bwd_sm100", "sm_100a", direction="backward", dtype="bf16"
    )
    rec_pkd_f16 = rime.codegen_emit_recurrence_ptx(
        "rime_rec_intra_pkd_f16_sm100",
        "sm_100a",
        stage="intra_chunk_solve",
        decay="per_key_dim",
        delta_rule=True,
        dtype="f16",
        chunk_size=64,
        key_dim=64,
        value_block=64,
    )
    for gen in (attn_fwd, attn_bwd, rec_pkd_f16):
        assert ".visible .entry" in gen["ptx_text"]
        assert len(gen["abi_spec"]) > 0
        assert (
            rime.codegen_validate_generated_ptx(gen["ptx_text"], gen["symbol"], gen["abi_spec"])[0]
            == gen["ptx_blake3"]
        )


def test_stage4_rows_family_direct_ptx_codegen_and_abi() -> None:
    # Hardware-derived warp sizing (`ROW_SHARE = 40`): 2 warps at 2560, 8 warps at 4096.
    p2560 = rime.codegen_plan_row_launch("sm_100a", "bf16", width_hint=2560, rows=12288)
    assert p2560["warps_per_block"] == 2 and p2560["vec_elems"] == 8
    assert p2560["cache_tier"] == "smem_staged" and p2560["persistent_ctas"] is not None
    p4096 = rime.codegen_plan_row_launch("sm_100a", "bf16", width_hint=4096)
    assert p4096["warps_per_block"] == 8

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

    # Gate-first BF16 stages FP32 (`2x` IO bytes) so staged and streaming agree bit-for-bit.
    gf_staged = rime.codegen_emit_row_norm_ptx(
        "sm_100a", kind="rmsnorm", gate_form="gate_first", gate_activation="sigmoid", accurate=True, threads_per_block=64, row_width_hint=128
    )
    gf_stream = rime.codegen_emit_row_norm_ptx(
        "sm_100a", kind="rmsnorm", gate_form="gate_first", gate_activation="sigmoid", accurate=True, threads_per_block=64, row_width_hint=0
    )
    assert gf_staged["smem_bytes"] - gf_stream["smem_bytes"] >= 128 * 4

    # All remaining Stage 4 rows emitters emit valid ABI-certified PTX.
    for gen in (
        rime.codegen_emit_row_norm_ptx("sm_100a", kind="rmsnorm", residual="add", weight_offset=True, row_width_hint=2560, uses_pdl=True),
        rime.codegen_emit_row_norm_ptx("sm_100a", kind="rmsnorm", backward=True, residual="add", has_stream_cotangent=True, row_width_hint=2560),
        rime.codegen_emit_swiglu_ptx("sm_100a", packed=True, backward=False, row_width_hint=5120),
        rime.codegen_emit_swiglu_ptx("sm_100a", packed=True, backward=True, accurate=True, row_width_hint=5120),
        rime.codegen_emit_mhc_collapsed_norm_ptx("sm_103a", streams=4, backward=False),
        rime.codegen_emit_mhc_collapsed_norm_ptx("sm_103a", streams=4, backward=True, has_read_cotangent=True),
        rime.codegen_emit_mhc_stream_mix_ptx("sm_100a", kind="memory_blend", streams=4, backward=False),
        rime.codegen_emit_mhc_stream_mix_ptx("sm_100a", kind="mhc_residual_mix", streams=4, backward=True),
        rime.codegen_emit_sinkhorn_ptx("sm_100a", dim=4, iters=20, backward=False),
        rime.codegen_emit_sinkhorn_ptx("sm_100a", dim=4, iters=20, backward=True),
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

    # NVFP4 block quantize MUST reject Hopper sm_90a cleanly.
    with pytest.raises(ValueError):
        rime.codegen_emit_block_quantize_ptx("sm_90a", format="nvfp4")

