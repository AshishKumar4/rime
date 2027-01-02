---
title: CuTe layout algebra and TiledProgram
description: "Mathematical foundation of rime-cute (IntTuple, Layout, compose, complement, logical_divide, B128 XOR swizzles, SmemStorage, 128x4 FP4/MXFP8 scales, 2-CTA tcgen05/TMEM) and multi-target TiledProgram lowering to NVIDIA PTX and Mosaic TPU MLIR."
---

Writing GPU and TPU kernels by hand usually degrades into fragile index arithmetic: nested `row * ld + col` formulas patched with ad-hoc XOR bit-twiddles, special-case TMEM offsets, and duplicated shared-memory offset tables per kernel family. `rime-cute` and `rime-schedule` replace ad-hoc index math with one total, overflow-checked layout algebra in `#![forbid(unsafe_code)]` Rust, extracted directly to Lean 4 and shared across NVIDIA PTX (`sm_80` through `sm_120a`) and Google Cloud TPU Mosaic MLIR (`v5e` through `tpu7x`).

## 1. `IntTuple`, `FlatLayout`, and hierarchical `Layout`

In CuTe (and `rime-cute/src/layout.rs`), a **layout** $L = (S : D)$ pairs two congruent integer trees (`IntTuple`): a **shape** $S$ (positive mode extents) and a **stride** $D$ (non-negative offsets). Flattening $S$ and $D$ in colexicographical order produces a sequence of modes $[(s_0 : d_0), (s_1 : d_1), \dots, (s_{r-1} : d_{r-1})]$ (`FlatLayout`).

For any flat logical index $x \in [0, |L|)$ where $|L| = \prod_{k=0}^{r-1} s_k$, `crd2idx` decomposes $x$ in mixed-radix colexicographical coordinates:

$$c_k = \left\lfloor \frac{x}{\prod_{j < k} s_j} \right\rfloor \bmod s_k, \qquad L(x) = \sum_{k=0}^{r-1} c_k \cdot d_k$$

The codomain extent is $\text{cosize}(L) = 1 + \sum_{k=0}^{r-1} (s_k - 1) d_k$.

### Worked example: flat vs hierarchical tile layouts

Consider a $4 \times 8$ row-major matrix (`Layout::row_major(&[4, 8])`), which has shape `(4, 8)` and stride `(8, 1)`. Under colexicographical flat indexing, mode 0 (`row`, extent 4, stride 8) varies fastest:

| Flat `idx` | Colex `(row, col)` | `crd2idx` (`row * 8 + col * 1`) |
|---:|---|---:|
| `0` | `(0, 0)` | `0` |
| `1` | `(1, 0)` | `8` |
| `3` | `(3, 0)` | `24` |
| `4` | `(0, 1)` | `1` |
| `5` | `(1, 1)` | `9` |

Now tile that matrix into $2 \times 2$ blocks by lifting the shape to a depth-2 `IntTuple`:

$$L_{\text{tiled}} = \bigl((2, 2),\; (2, 4)\bigr) : \bigl((1, 8),\; (2, 16)\bigr)$$

Its rank is 2 (the tile-row hierarchy and tile-column hierarchy), its flattened size is $2 \cdot 2 \cdot 2 \cdot 4 = 32$, and `eval_modes(&[r, c])` evaluates row $r$ inside the first subtree and column $c$ inside the second without changing a single line of caller code.

## 2. Algebraic layout operations (`coalesce`, `complement`, `compose`, `divide`, `product`)

Every tiling, partitioning, and register-fragment mapping in Rime is derived by composing five total operations (each proved in `Rime/Cute/Algebra.lean` and `Compose.lean` with exact `ZeroExtent`, `CongruenceMismatch`, and `Overflow` rejection):

- **`coalesce(L)`:** drops size-1 modes and merges adjacent contiguous modes $(s_a : d_a), (s_b : s_a d_a) \mapsto (s_a s_b : d_a)$, preserving size, cosize, and pointwise `crd2idx` across $[0, |L|)$.
- **`complement(L, M)`:** constructs a layout $L^*$ disjoint from $L$ whose modes fill the stride gaps of $L$ up to cotarget $M$. `Rime.Cute.layout_complement_spec` proves exact disjoint tiling: every offset in $[0, \text{span}(L, L^*) + 1)$ is reached bijectively with $|L^+| \cdot |L^*| = \text{span} + 1 \ge M$.
  - *Worked example:* for a 4-element vector stride-2 slice $L = (4 : 2)$ inside a 16-element buffer ($M = 16$), $\text{complement}((4 : 2), 16) = ((2, 2) : (1, 8))$. Mode `(2 : 1)` fills the odd slots `{1, 3, 5, 7}` missed by stride 2, and mode `(2 : 8)` tiles the second half `[8, 16)`.
- **`compose(A, B)`:** computes a layout $A \circ B$ such that for every $i \in [0, |B|)$,
  $$\text{crd2idx}(A \circ B, i) = \text{crd2idx}\bigl(A, \text{crd2idx}(B, i)\bigr)$$
  handling both clean mode-aligned splits (no carry) and strided crossings (carry path) while preserving `B`'s top-level tuple rank (`Rime.Cute.layout_compose_spec`).
- **`logical_divide(L, T)` and `zipped_divide(L, tilers)`:** splits a tensor layout $L$ into `(within_tile, rest_of_tiles)` via complement and composition:
  $$\text{logical\_divide}(L, T) = L \circ \bigl(T,\; \text{complement}(T, |L|)\bigr)$$
  `zipped_divide` groups all inner tile modes into mode 0 and all outer grid/iteration modes into mode 1, producing shape `((tile_0..r-1), (rest_0..r-1))` so a CTA selects tile `(bx, by)` simply by slicing mode 1.
- **`logical_product(L, T)`:** replicates a tile layout $L$ across a tiler $T$ via `(L, complement(L, |L| * |T|) ∘ T)` with proved disjoint tile offsets (`Rime.Cute.layout_logical_product_spec`).

<!-- ILLUSTRATION: CuTe Layout Algebra (complement, compose, logical_divide) - Worked visual starting from a flat 4x8 matrix, applying a (2:1, 2:4) tiler via complement and compose to produce zipped_divide ((tile_m, tile_n), (rest_m, rest_n)) with explicit coordinate-to-offset tables. -->

## 3. Conflict-free XOR swizzles (`Swizzle<B, M, S>`)

NVIDIA shared memory is organized into 32 four-byte banks (128 bytes per bank cycle). Hopper `wgmma` and Blackwell `tcgen05.mma` read $8 \times 16$-byte core-matrix tiles from shared memory. In an unswizzled 128-byte-wide row-major buffer, row $r$ at column atom $c$ starts at byte $128 r + 16 c$, so all 8 rows of column $c = 0$ land on banks $0..3$, causing an **8-way bank conflict** that serializes shared-memory loads.

`rime-cute/src/swizzle.rs` applies the hardware TMA/MMA XOR swizzle functor `Swizzle<bits, base, shift>`:

$$\text{Swizzle}\langle B, M, S \rangle(\text{addr}) = \text{addr} \oplus \left(\left(\left(\text{addr} \gg (M + S)\right) \mathbin{\&} (2^B - 1)\right) \ll M\right)$$

| Variant | `<B, M, S>` | Atom width ($2^M$) | Swizzle span ($2^{M+B}$) | Target use |
|---|---|---|---|---|
| `Swizzle::NONE` | `<0, 4, 3>` | 16 B | 0 (identity) | Ampere / unswizzled |
| `Swizzle::B32` | `<1, 4, 3>` | 16 B | 32 B | 32B TMA/WGMMA/tcgen05 |
| `Swizzle::B64` | `<2, 4, 3>` | 16 B | 64 B | 64B TMA/WGMMA/tcgen05 |
| `Swizzle::B128` | `<3, 4, 3>` | 16 B | 128 B | 128B TMA/WGMMA/tcgen05 |
| `Swizzle::B128_ATOM32B` | `<2, 5, 2>` | 32 B | 128 B | Blackwell 32B atom swizzle |
| `Swizzle::B128_ATOM64B` | `<1, 6, 1>` | 64 B | 128 B | Blackwell 64B atom swizzle |

### Worked 8-row `B128` bank table (`Swizzle<3, 4, 3>`)

For `Swizzle::B128`, $M = 4$ (16-byte atom), $B = 3$ (8 atoms per 128-byte row), and $M + S = 7$ (bits 7..9 hold `row mod 8`). The XOR moves `row mod 8` onto bits 4..6 (`atom_col`), so logical atom `(row, col)` maps to physical atom `(row, col ^ (row & 7))` and 4-byte bank range `[4 * phys_atom .. 4 * phys_atom + 3]`:

| Logical `(row, col=0)` | Raw byte offset | Raw banks | `B128` physical atom `0 ^ row` | `B128` byte offset | `B128` banks |
|---|---:|---|---:|---:|---|
| `(0, 0)` | `0` | `0..3` | `0` | `0` | `0..3` |
| `(1, 0)` | `128` | `0..3` | `1` | `144` | `4..7` |
| `(2, 0)` | `256` | `0..3` | `2` | `288` | `8..11` |
| `(3, 0)` | `384` | `0..3` | `3` | `432` | `12..15` |
| `(4, 0)` | `512` | `0..3` | `4` | `576` | `16..19` |
| `(5, 0)` | `640` | `0..3` | `5` | `720` | `20..23` |
| `(6, 0)` | `768` | `0..3` | `6` | `864` | `24..27` |
| `(7, 0)` | `896` | `0..3` | `7` | `1008` | `28..31` |

All 8 rows land on **32 completely distinct 4-byte banks** in a single cycle. `Rime.Cute.swizzle_apply_u64_spec` and `Rime.Ptx.swizzle_banks` prove self-inverse involution ($\text{swiz}(\text{swiz}(x)) = x$), intra-atom preservation ($x \bmod 2^M$), block containment, and zero bank conflicts for every 8-row tile. `encode_smem_matrix_desc` and `encode_tcgen05_smem_desc` are proved directly against `nvgpu-lean`'s `NV.Async.Wgmma.Desc.decode` and `NV.Async.Tcgen05` decoders.

## 4. `SmemStorage` overlay cursor and Blackwell 128×4 block scales

### Disjoint-lifetime shared-memory overlay (`SmemStorage`)

A kernel's K-loop stages operand tiles (`A`, `B`) in shared memory while its epilogue stages quantized output rows or reduction scratch; the two phases never overlap in time. `rime-cute/src/storage.rs` models shared-memory layout as an aligned copyable cursor (`SmemStorage { end: u32, alignment: u32 }`):

- `tile(rows, cols, elem_bytes)` returns the current `end` and advances to `alignUp(end + rows * cols * elem_bytes, alignment)`, leaving the cursor untouched on `u32` overflow (`Rime.Cute.smem_storage_tile_spec`).
- At a lifetime boundary, clone the cursor, lay out the disjoint phase (even at a different alignment, such as 16B epilogue outputs overlaid onto 128B operand rings), and call `overlay(other)` to advance to $\max(\text{self.end},\; \text{alignUp}(\text{other.end}, \text{alignment}))$ (`smem_storage_overlay_spec`).

```rust
let mut operands = SmemStorage::new(128)?; // 128-byte TMA alignment
let mut epilogue = SmemStorage::new(16)?;  // 16-byte vector store alignment
let a_off = operands.tile(3, 64, 2)?;      // [0..384) -> padded to 384
let out_off = epilogue.tile(7, 16, 4)?;    // [0..448) -> padded to 448
operands.overlay(epilogue)?;               // advances to alignUp(448, 128) = 512
let barrier_off = operands.tile(1, 8, 2)?; // placed safely at 512, never aliasing either phase
```

<!-- ILLUSTRATION: SmemStorage Disjoint-Lifetime Overlay & Blackwell 128x4 Block-Scale Permutation - Two-panel memory layout diagram: left shows 128B-aligned TMA operand ring and 16B-aligned epilogue buffer overlaid on shared base 0 with persistent mbarrier words safely past max(end); right shows logical (row, k_block) coordinates mapping bijectively into 512-byte Blackwell 128x4 scale tiles via ((32, 4, M/128), (4, K_sf/4)). -->

### Sub-byte `PackedLayout` and Blackwell 128×4 block-scale layouts (`subbyte.rs`)

Sub-byte quantized weights (`NVFP4` / `MXFP4` 4-bit = 2 elems/byte, ternary 2-bit = 4 elems/byte) use `PackedLayout::byte_and_bit_offset(idx)`, returning `(bit_off / 8, bit_off % 8)` with exact bit-to-byte conservation proved in `Rime.Cute.packed_layout_byte_and_bit_offset_spec`.

Blackwell's block-scaled `tcgen05.mma` reads scale factors (`UE8M0` for 1×32 MXFP8/MXFP4, `UE4M3` for 1×16 NVFP4) in fixed **512-byte `128×4` swizzled tiles**, not row-major order. `rime-cute` encodes that exact hardware layout once as a 5-mode CuTe `Layout`:

$$\text{Shape} = \bigl((32,\; 4,\; M/128),\; (4,\; K_{\text{sf}}/4)\bigr), \qquad \text{Stride} = \bigl((16,\; 4,\; 512 \cdot (K_{\text{sf}}/4)),\; (1,\; 512)\bigr)$$

For any logical scale coordinate `(row, k_block)`:

$$\text{lane} = (\text{row} \bmod 128) \bmod 32, \quad \text{rep} = \lfloor (\text{row} \bmod 128) / 32 \rfloor, \quad \text{tile} = \lfloor \text{row}/128 \rfloor \cdot (K_{\text{sf}}/4) + \lfloor k_{\text{block}}/4 \rfloor$$

$$\text{offset}(\text{row}, k_{\text{block}}) = 512 \cdot \text{tile} + 16 \cdot \text{lane} + 4 \cdot \text{rep} + (k_{\text{block}} \bmod 4)$$

`Rime.Cute.blackwell_scale_factor_flat_128x4_spec` proves this 5-mode layout is a bijection onto $[0, 512 \cdot m_{\text{tiles}} \cdot k_{\text{sf\_tiles}})$ agreeing pointwise with the allocation-free scalar formula `block_scale_tiled_offset_128x4`.

## 5. `MmaAtom`, `TiledMma`, 2-CTA `cta_group::2`, and TMEM ownership

`rime-cute/src/mma.rs` parameterizes matrix multiply-accumulate instructions across three NVIDIA generations with one `TiledMma { atom, atom_grid: [g_m, g_n, g_k], val_reps: [r_m, r_n, r_k] }` abstraction:

| Hardware atom | `MmaAtomKind` | Participating threads | Cooperating CTAs | Per-CTA TMEM columns |
|---|---|---|---|---|
| Ampere/Ada `mma.sync` | `MmaSync` | 32 (1 warp), $M=16, N=8, K=256/\text{bits}$ | 1 | `0` (RF accumulators) |
| Hopper `wgmma.mma_async` | `Wgmma` | 128 (1 warpgroup), $M=64$ | 1 | `0` (RF accumulators) |
| Blackwell 1-CTA `tcgen05` | `Tcgen05 { cta_group: 1 }` | 1 elected issuer / 128 TMEM lanes, $M \in \{64, 128\}$ | 1 | `n` (M=64 pairs two bands at lane bases 0 & 16) |
| Blackwell 2-CTA `tcgen05` | `Tcgen05 { cta_group: 2 }` | 1 leader issuer / 2 CTAs sharing SMEM & TMEM, $M \in \{128, 256\}$ | 2 | `n / 2` for $M=128$ (second $N$ half in lanes `64..128`), `n` for $M=256$ |

Total CTA tile shape is $[m \cdot g_m \cdot r_m,\; n \cdot g_n \cdot r_n,\; k \cdot g_k \cdot r_k]$. For Blackwell TMEM capacity (512 columns max per SM, allocated in powers of two `{32, 64, 128, 256, 512}`), `TiledMma::tmem_columns(accum_buffers)` computes:

$$\text{tmem\_cols} = \text{atom.tmem\_accum\_columns}() \times \text{bands} \times g_n \cdot r_n \times g_k \times \text{accum\_buffers}$$

where $\text{bands} = \lceil g_m r_m / 2 \rceil$ when $M = 64$ (packing two 64-row bands into 128 TMEM lanes) and $g_m r_m$ otherwise. Notice why `val_reps[2]` (serial $K$ steps) does **not** multiply TMEM columns (serial $K$ steps accumulate into the same $D$ buffer), whereas `atom_grid[2]` (parallel $K$ groups) holds distinct partial sums. For example, a Blackwell 2-CTA $256 \times 256 \times 64$ BF16 `tcgen05` tile with double-buffered accumulators (`accum_buffers = 2`) uses $256 \times 1 \times 2 = 512$ TMEM columns per CTA while each CTA loads only half of $A$ and half of $B$ through TMA multicast.

<!-- ILLUSTRATION: Blackwell 2-CTA cta_group::2 tcgen05 and TMEM Column Ownership - Architecture diagram of two cooperating CTAs in a cluster issuing one 2-CTA tcgen05.mma, splitting A/B TMA loads across peers and laying out 128-lane x 512-column double-buffered TMEM accumulators (contrasting M=128 n/2 lane-split vs M=256 full-lane vs M=64 two-band packing). -->

## 6. One `TiledProgram`, two backends: NVIDIA PTX and Mosaic TPU MLIR

`rime-schedule/src/tile_graph.rs` layers `TiledProgram` over `KernelSchedule` with zero hardware-specific ISA assumptions:

- **`GridRemap`:** bijective logical grid coordinate remaps. `SwizzleGroup { group_x }` walks $g_x$-wide vertical bands along $Y$ so adjacent CTAs reuse $A$/$B$/KV tiles in L2; `CausalBandPartition { group_x, longest_first }` reverses $X$ so heavy bottom-row causal attention tiles launch first and prevent tail stragglers.
- **`ViewTileMap`:** explicit linear maps from `(grid_x, grid_y, grid_z)` and loop counters to global tensor tile windows, mechanically verifying disjoint output tile ownership across CTAs (unless explicitly flagged `DrainMode::ReduceAdd`) and detecting overhang edges needing bounds predicates.
- **`TileOpAttachment` and `PhysicalSmemLayout`:** attach reductions (`Sum`, `Max`, `OnlineSoftmax`), fused prologue/epilogue `Hook` programs, and lifetime-checked physical overlays.

Both hardware backends lower the exact same `TiledProgram`:

| Concern | NVIDIA backend (`rime-ptx::codegen::cute::schedule`) | TPU backend (`rime-mosaic-tpu`) |
|---|---|---|
| On-chip staging | `SmemStorage` (128B aligned) + `B128` XOR swizzle + TMA rings | `#tpu.memory_space<vmem>` padded to `(sublanes=8, lanes=128)` VREG tiles |
| Matrix engine | `mma.sync` (`sm_80`), `wgmma` (`sm_90a`), `tcgen05` + TMEM (`sm_100a`/`sm_103a`) | MXU tiles (`128×128` on `v5e`/`v5p`, `256×256` on `v6e`/`tpu7x`) |
| Loop & grid ownership | Persistent CTAs + `DynamicWorkHeader` + `certify_kernel` | Mosaic `BlockSpecDesc` + in-body `scf.for` loops (`[1, 1, 1]` `"arbitrary"` launch bounds) |
| Booleans / predicates | `.pred` registers | `i1` inside body, `i32` across Mosaic HBM/VMEM boundary |

<!-- ILLUSTRATION: Single TiledProgram Lowering to NVIDIA PTX and Mosaic TPU MLIR - Forking lowering diagram showing one GridRemap + ViewTileMap + TileOpAttachment TiledProgram IR targeting NVIDIA (SmemStorage + B128 TMA + tcgen05/TMEM -> certify_kernel) on the left and Google Cloud TPU (VMEM 8x128 VREG layout + 128x128/256x256 MXU + BlockSpec Mosaic MLIR) on the right. -->

## Next

- See how `certify_kernel` optimizes and audits the lowered PTX in [Architecture and compiler pipeline](/guides/architecture/).
- See how `rime-algebra` selects which ops fuse into a `TiledProgram` in [E-graphs, MILP, and optimality certificates](/guides/egraph-milp-optimality/).
