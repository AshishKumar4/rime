//! What a prefill attention call states beyond its tiles: how its operands lie, which keys each query sees, the state its
//! softmax starts from and which gradients its backward makes; and the PTX that every family's forward and backward share
//! to read them. Hooks on its operands and output (a rotary prologue, a gate) are programs of the shared hook IR.
//!
//! Visibility is Dew's `KeySpans` as given: per batch row and query, `runs` intervals `[start, end)` of keys, document ids
//! a key has to share, and packed bits a key has to have set, on top of the static mask. A forward walks the key tiles from
//! the least start of its rows to their greatest end; a backward walks the query tiles whose rows' intervals meet its keys.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::ir::{PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::tma::TileRows;

use super::{AttentionCodegenSpec, AttentionDirection};

/// How a call lays out its queries, keys, values and outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AttentionLayout {
    /// `[BH, S, D]`: the rows of each head together.
    #[default]
    Bhsd,
    /// `[B, S, H, D]`: the heads of each token together, as a model's projections lay them.
    Bshd,
}

/// Which keys each query sees, read from operands (Dew's `KeySpans`): per batch row and query, `runs` intervals
/// `[start, end)` (`i32 [B, Sq]`, or `[B, Sq, runs]`); with `ids`, document ids of the queries (`i32 [B, Sq]`) and keys
/// (`i32 [B, Skv]`) that a key has to share; with `bits`, packed words (`i32 [B, ceil(Skv / 32), Sq]`) in which bit
/// `k % 32` of word `k / 32` has to be set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeySpans {
    pub runs: u32,
    pub ids: bool,
    pub bits: bool,
}

/// A logit that each query sees beside its keys, of no value, as the softmax takes it (after the scale and cap): one a
/// query head (`f32 [Hq]`) or one a query and head (`f32 [B, Sq, Hq]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sinks {
    Head,
    Query,
}

/// The online softmax's state from before the first key, in logits as the softmax takes them: its peak and total
/// (`f32 [B, Hq, Sq]`, the statistics' layout) and, with `values`, its sum of weighted values (`f32`, the output's
/// layout). A row's sink then joins it as one more key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Carried {
    pub values: bool,
}

/// Where a forward's keys and values lie when they are a cache that each batch row reads its first `kv_lens` (`i32
/// [B]`) keys of, the queries its last ones (a query's position among the keys, which the static mask compares, is its
/// index plus `kv_lens - Sq`). The cache's rows past a batch row's keys hold finite values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeyCache {
    /// Pages of keys (`page_table`, `i32 [B, pages]`: a batch row's key `k` is at offset `k % size` of its page
    /// `page_table[b, k / size]`), else rows of a cache (`[R, Skv, Hkv, D]`).
    pub pages: Option<Pages>,
    /// Without pages: the row of the cache each batch row reads (`sources`, `i32 [B]`), else its own (`R = B`).
    pub sources: bool,
    /// The call writes its parts of the keys (`AttentionCodegenSpec::kv_splits` of them, one or more) for a merge: `f32`
    /// partial outputs `[BH, Sq, splits, Dv]` and their statistics `[BH, Sq, splits]`; else the output in the queries'
    /// type and the statistics.
    pub partials: bool,
    /// The codes the cache holds its keys and values in, which the loader takes exactly into the queries' type, with
    /// their scales after the table or sources (`Codes`); else keys and values in the queries' type.
    pub codes: Option<Codes>,
}

/// A cache's keys and values as codes of `kind`, and the scales that bring them back (`scales`): two operands, the keys'
/// then the values', laid out head-major whatever the codes' layout, `[Hkv, P, size]` for a pool of pages and
/// `[R, Hkv, Skv]` for rows (a value in the keys takes its key's, which both operands hold).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Codes {
    pub kind: CodeKind,
    pub scales: CodeScales,
}

/// What a code is: a byte of an `int8` (on the wire, `u8`), an `e4m3` (`f8e4m3fn`) or an `e5m2` (`f8e5m2`, the high byte
/// of its `f16`). Each is exact in `bf16` and `f16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodeKind {
    S8,
    E4m3,
    E5m2,
}

/// A code's scale: `f32` of its token (`Token`, its key's or value's every column alike), or an `e8m0` exponent byte of
/// each 32 of its token's columns (`Block32`, `u8 [.., D / 32]` after the token's place: `2^(byte - 127)`, `0xFF` NaN).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodeScales {
    Token,
    Block32,
}

/// A pool of pages of `size` keys: `[Hkv, P, size, D]` (`head_major`), else `[P, size, Hkv, D]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pages {
    pub size: u32,
    pub head_major: bool,
}

/// Compact per-query banded additive bias `[B|1, H|1, Sq|1, width]` (`bf16` or `f32`) with per-query
/// key origins `i32 [B|1, Sq]` (`origin_rows`): key `k` takes column `k - origin` where that lies in
/// `[0, width)`, and nothing outside it. Shared across prefill/cache (`Bias::Band`) and vector
/// FlashDecoding (`FlashDecodeOptions::band_bias`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BandBias {
    pub width: u32,
    pub rows: bool,
    pub heads: bool,
    pub queries: bool,
    pub origin_rows: bool,
    pub bf16: bool,
}

impl BandBias {
    /// Encodes the 5 ownership/dtype flags into a single wire byte (bits 0..4).
    pub const fn encode_axes(self) -> u8 {
        (self.rows as u8)
            | ((self.heads as u8) << 1)
            | ((self.queries as u8) << 2)
            | ((self.origin_rows as u8) << 3)
            | ((self.bf16 as u8) << 4)
    }

    /// Decodes a wire axes byte + `width` into a [`BandBias`], rejecting unknown high bits.
    pub const fn decode_axes(axes: u8, width: u32) -> Result<Self, u8> {
        if axes >> 5 != 0 {
            return Err(axes);
        }
        Ok(Self {
            width,
            rows: axes & 1 != 0,
            heads: axes & 2 != 0,
            queries: axes & 4 != 0,
            origin_rows: axes & 8 != 0,
            bf16: axes & 16 != 0,
        })
    }

    /// Converts into [`Bias::Band`].
    pub const fn into_bias(self) -> Bias {
        Bias::Band {
            width: self.width,
            rows: self.rows,
            heads: self.heads,
            queries: self.queries,
            origin_rows: self.origin_rows,
            bf16: self.bf16,
        }
    }
}

/// An additive term of each logit after the cap (Dew's `Biased`), `f32` (or `bf16` for `Band`), for the call's query
/// heads `H`. Each form's operand has its own batch rows and heads where `rows` and `heads` say, and one shared by all
/// (extent 1) otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Bias {
    /// A term a key, `[B|1, H|1, Skv]` (ALiBi's).
    Key { rows: bool, heads: bool },
    /// A term a query and key, `[B|1, H|1, Sq, Skv]`.
    Dense { rows: bool, heads: bool },
    /// A term a query and one a key, `[B, H, Sq]` and `[B, H, Skv]`, which a logit takes as their sum (FoX's).
    Separable,
    /// The terms of `width` keys from each query's origin, `[B|1, H|1, Sq|1, width]` (`bf16` or `f32`), and the
    /// origins, `i32 [B|1, Sq]` (`origin_rows`): key `k` takes column `k - origin` where that lies in the band, and
    /// nothing outside it.
    Band { width: u32, rows: bool, heads: bool, queries: bool, origin_rows: bool, bf16: bool },
}

impl Bias {
    /// Whether its gradient sums the logits' gradients of each key over the rows, which a CTA's warps each add their part
    /// of into the same word (`emit_bias_grad_columns`; in order where the call is deterministic,
    /// `bwd::emit_ordered_columns`): a key's bias, and a separable bias's columns.
    pub(crate) const fn grads_sum_columns(self) -> bool {
        matches!(self, Self::Key { .. } | Self::Separable)
    }

    /// Whether batch rows or heads share its terms, so that CTAs of several of them add into one place of its gradient:
    /// a key's bias, a dense one or a band of no batch rows or heads of its own.
    pub(crate) const fn shared(self) -> bool {
        match self {
            Self::Key { rows, heads } | Self::Dense { rows, heads } | Self::Band { rows, heads, .. } => !rows || !heads,
            Self::Separable => false,
        }
    }

    /// Whether the queries share a band's terms: the column `k - origin` of one is reached by the keys of several tiles,
    /// and by several rows of one tile, which add into it in no order.
    pub(crate) const fn shared_by_queries(self) -> bool {
        matches!(self, Self::Band { queries: false, .. })
    }
}

/// Dropout of the probabilities (Dew's `Draw`): a key a row sees stays where `fmix32(word ^ key) >= keep_above`, its
/// probability then weighing `scale` (the bits of `f32` `1 / (1 - rate)`) in the output, and nothing otherwise; the
/// statistics stay those before the drop. A row's `word` hashes the seed (`u32 [2]`) and the row's places: its batch
/// row's (`u32 [B]`), its query head's (`u32 [Hq]`) and, with `queries`, its query's (`u32 [Sq]`, its index otherwise). With
/// `keys`, a key's place is read (`u32 [Skv]`), its index otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dropout {
    pub keep_above: u32,
    pub scale: u32,
    pub queries: bool,
    pub keys: bool,
}

impl Dropout {
    /// The `keep_above` threshold for `rate` in `[0, 1)`: `int(rate * 2**32)`.
    pub fn keep_above_of_rate(rate: f64) -> u32 {
        (rate * DROP_THRESHOLD_SCALE) as u32
    }

    /// The dropout of `rate`, in `[0, 1)`, as Dew draws it: `int(rate * 2**32)` and `float32(1 / (1 - rate))`.
    pub fn of_rate(rate: f64, queries: bool, keys: bool) -> Self {
        Self { keep_above: Self::keep_above_of_rate(rate), scale: ((1.0 / (1.0 - rate)) as f32).to_bits(), queries, keys }
    }
}

/// Probabilities rounded to codes at each row's maximum (Dew's `Hooks.rounds`, over a quantized call's codes): a first walk
/// over the keys finds each row's largest logit, and the values take `min(round(bound * p), floor(bound))` of each
/// probability `p` at it (rounded half to even) while the sums take `p`. `bound` holds the bits of the `f32` bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rounds {
    pub bound: u32,
}

impl Rounds {
    /// The rounding to codes of at most `bound`, as Dew's `f32` arithmetic takes it.
    pub fn of(bound: f64) -> Self {
        Self { bound: (bound as f32).to_bits() }
    }

    /// The largest code, `floor(bound)`, as `f32` bits.
    fn top(self) -> u32 {
        f32::from_bits(self.bound).floor().to_bits()
    }

    /// Whether every code from 0 to `floor(bound)` stays exact as `P` packs it for the product with the values, in
    /// `dtype`: up to `2^(p + 1)` for `p` bits of mantissa.
    pub(crate) fn codes_exact_in(self, dtype: crate::codegen::ir::MmaDType) -> bool {
        use crate::codegen::ir::MmaDType;
        let mantissa = match dtype {
            MmaDType::Bf16 => 7,
            MmaDType::F16 => 10,
            MmaDType::Tf32 => 10,
            MmaDType::F8E4M3 => 3,
            MmaDType::F8E5M2 => 2,
            MmaDType::NvFp4 | MmaDType::MxFp4 => 1,
        };
        f32::from_bits(self.top()) <= (1u32 << (mantissa + 1)) as f32
    }
}

/// Dew's `DROP_DOMAIN`, which the seed's first word is hashed with.
pub const DROP_DOMAIN: u32 = 0x6A09_E667;

/// Scale converting dropout probability in `[0, 1)` to its `u32` hash threshold (`2**32`).
pub const DROP_THRESHOLD_SCALE: f64 = 4_294_967_296.0;
/// The activation a gate takes, in `f32`: `sigmoid(x)`, `x sigmoid(x)`, `ln(1 + e^x)` and `log2(1 + 2^x)` (softplus at
/// `β = ln 2`), each softplus as `max(x, 0)` plus that of `-|x|`, which stays finite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GateAct {
    Sigmoid,
    Silu,
    Softplus,
    Softplus2,
}

/// The output's gate (a forward, direct decode, or split merge): `O = scale · act(f32(gate)) · O_u` in `f32`, rounded
/// once to the output's type, the gate in its own `dtype` (`bf16`, `f16` or `f32`, independent of Q/K/V) laid out as
/// `[B, S, Hq, Dv]` or one per head (`[B, S, Hq, 1]`, `per_head`), its activation `act`; `scale` holds the bits of the
/// `f32` scale. With `keeps_ungated`, the forward also returns `O_u` in the output's type, after its other results, which
/// the backward's delta call takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Gate {
    pub act: GateAct,
    pub per_head: bool,
    pub scale: u32,
    pub keeps_ungated: bool,
    pub dtype: ReductionIoDType,
}

/// Rotary position embedding of a head's `rotary_dim` channels, the leading ones or, `trailing`, those ending the head,
/// the rest passing through. Pairs are `(2i, 2i + 1)` of them (`interleaved`) or `(i, i + rotary_dim / 2)`, pair `i`
/// turned by angle `i` of the token's row of the tables `cos` and `sin` (`f32 [B|1, S, rotary_dim / 2]`, each batch row's
/// own where `rows`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rope {
    pub rotary_dim: u32,
    pub interleaved: bool,
    pub trailing: bool,
    pub rows: bool,
}

/// What a forward does to its queries before their products (Dew's query prologue): an RMS norm over the head with a
/// weight (`f32 [D]`) where `norm_eps` holds the bits of its `f32` epsilon, and the rotation `rope`, the norm first unless
/// `rope_first`. With `keeps`, it returns the queries it multiplied (`Q'`, the queries' type and layout), after its other
/// results, which the backward takes in their place. Keys come prologued.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QueryPrologue {
    pub norm_eps: Option<u32>,
    pub rope: Option<Rope>,
    pub rope_first: bool,
    pub keeps: bool,
}

/// A backward's pullback of its rotations (Dew's `rotary_stored`): `dQ`, `dK` or both turned back by `rope` with the
/// tables of their tokens, the gradients of what the rotations took, where the rotation was the prologue's last step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RopePullback {
    pub rope: Rope,
    pub query: bool,
    pub key: bool,
}

/// Everything a prefill call states beyond its tiles. The default is the rank-3 call of one batch row a head that sees
/// its static mask, starts empty and goes back to every operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionSurface {
    pub layout: AttentionLayout,
    /// Query heads of a batch row: `B = BH / heads` indexes the operands that each batch row has.
    pub heads: u32,
    pub spans: Option<KeySpans>,
    /// The explicit head axis of [batch, 1 or Hq, keys] IDs.
    /// Absent for the shared rank-two table.
    pub key_id_heads: Option<u32>,
    /// Forward only: each query's sink.
    pub sinks: Option<Sinks>,
    /// Forward only: the state each query starts from.
    pub carried: Option<Carried>,
    /// Forward only: the keys and values are a cache.
    pub cache: Option<KeyCache>,
    /// The values are the leading `value_dim` columns of the keys, which the call passes alone.
    pub values_in_key: bool,
    /// IEEE division for the output's normalization, and the cap's exact form.
    pub accurate: bool,
    /// Backward only: the gradient of the queries alone.
    pub dq_only: bool,
    pub bias: Option<Bias>,
    /// Backward only: the bias's gradient (`f32`, its operands' layouts, added into results that start at zero).
    pub bias_grads: bool,
    /// The logit of every key that the static mask or the spans hide, an `f32` scalar after the cap's (Dew's `Filled`): every
    /// key is then walked, and only keys past the sequences stay out. A finite fill beyond what `f32` holds weighed by
    /// powers of 2 (JAX's `-0.7 * finfo(f32).max`) saturates there, keeping a row of fills its mass; its LSE's tail
    /// (`AttentionCodegenSpec::keeps_tail`) then holds all of `log2(l)` where `m + log2(l)` rounds to `m`.
    pub fill: bool,
    pub dropout: Option<Dropout>,
    /// Forward only: each logit takes its query's scale (`f32 [B, H, Sq]`) before the cap and the bias (Dew's `Scaled`,
    /// over a quantized call's codes).
    pub query_scales: bool,
    /// Forward only: each logit takes its key's scale (`f32 [B, H, Skv]`), as it takes its query's.
    pub key_scales: bool,
    /// Forward only: the values take each row's probabilities rounded to codes at its maximum.
    pub rounds: Option<Rounds>,
    /// Backward only: the call's `D` in place of its gradients (`rime.attention_delta`), each row's `rowsum(dO ∘ O)` by
    /// the backward's own `dP` product (`O` in the place of `D`), or `Σ P z dP` by its own walk (`delta_products`),
    /// added into the other terms the call passes in the place of `dQ`'s zeros.
    pub delta: bool,
    /// A delta call's `D` by the backward's walk, `Σ P z dP` of its exact probabilities, which reads no `O` (a dropout's
    /// always; a gate's pullback is the output form's): every key tile's products again, for rows whose keys carry little
    /// of their mass beside a sink, where `O`'s rounding would stand in `dP - D`. A carried state's part of `D`
    /// (`⟨dO, acc⟩ e^(m - ln 2 LSE)`) comes in with the other terms the call adds into.
    pub delta_products: bool,
    /// The backward differentiates only the output of a complete
    /// softmax over these keys. No earlier state, sink, gradient of
    /// the log normalizer or filled logit contributes.
    pub output_only: bool,
    /// Forward (or a split call's merge): the output's gate.
    pub gate: Option<Gate>,
    /// Forward: what it does to its queries before their products.
    pub query_prologue: Option<QueryPrologue>,
    /// Backward: the rotations it turns `dQ` and `dK` back by.
    pub rope_pullback: Option<RopePullback>,
    /// Backward: `dQ`'s partials add in the order of their key tiles (`emit_turn`), so the call's result is the same bits
    /// every run, from two operands of zeros after `dQ`'s: a turn each head and query tile (`i32 [B, Hq, Sq]`) and the
    /// ticket (`i32 [1]`) its CTAs draw their tiles by.
    pub deterministic: bool,
    /// The call's products at the highest precision (JAX's `Precision.HIGHEST`): fp32 operands, which tensor cores multiply
    /// as TF32, each split into its leading TF32 part and the rest (`hi + lo`), whose three products `lo·hi`, `hi·lo` and
    /// `hi·hi` keep an fp32 product but its `lo·lo` term (`emit_split_products`). Of 16- and 8-bit operands every
    /// product is exact already.
    pub highest: bool,
    /// Backward and delta calls: the output's gradient arrives in fp32 beside 16-bit operands (a gate's pullback, which
    /// rounding to 16 bits would leave too coarse). Each product that reads it, `dP = dO · Vᵀ`, `dV += Pᵀ · dO` and a
    /// delta's `D` of `dO · Oᵀ`, takes it as two parts of the call's type, `hi` its nearest and `lo` the nearest of what
    /// is left, `lo`'s product first and `hi`'s onto it: `mma.sync` from its fp32 words in registers, `wgmma` and `tcgen05`
    /// from tiles of the halves (`plan::halves_tiled`). `D` stays the diagonal of the `dP` the backward forms.
    pub split_grads: bool,
    /// Backward: cost-selected query-stationary `dQ` pass (`R10`): runs `BackwardDq` (no global `dQ` atomics) and
    /// `BackwardDkvDq` (`adds_query_grads = false`) whenever CM02 prices two passes faster than one atomic pass.
    pub separate_dq: bool,
    /// Forward decode over a cache: place batch rows on `grid.x` (`<= CUDA_MAX_GRID_X`) and query tiles on `grid.y`
    /// (`<= 65535`) when `batch > 65535`, while keeping natural `[q_blks, batch, z]` whenever `batch <= 65535`.
    pub batch_on_x: bool,
    /// Backward (`!walks_keys`, `!deterministic`, `!bias_grads`): split `gqa_ratio` query heads across this many
    /// CTAs. Packed heads partition the clipped query-tile range instead.
    /// Each CTA writes its partial `dK`/`dV` once at
    /// epilogue via atomic adds into pre-zeroed `dK`/`dV` outputs (`zeroed_ret_indices`).
    pub gqa_splits: u32,
    /// Forward (`Bf16`/`F16`, non-partial): write `O` directly in the queries' 16-bit dtype instead of FP32,
    /// eliminating trailing host/XLA `convert(O_f32 -> bf16/f16)` kernels in fused prefill attention.
    pub narrow_output: bool,
    /// Forward Blackwell `tcgen05` cache decode (`0` = disabled; `> 0` = clamp batch grid axis to this many CTAs
    /// and stride `%r_batch += %nctaid.y` persistently across all `batch_total` items without CTA teardown).
    pub persistent_batch_ctas: u32,
    /// Backward (`output_only`, sparse spans): read per-row `at_most_one` support flags (`u32`, `0` or `1`)
    /// from the precomputed scratch buffer (`ptr_row_support`) in `O(1)` instead of rescanning spans per KV tile.
    pub precomputed_support: bool,
}

impl Default for AttentionSurface {
    fn default() -> Self {
        Self {
            layout: AttentionLayout::Bhsd,
            heads: 1,
            spans: None,
            key_id_heads: None,
            sinks: None,
            carried: None,
            cache: None,
            values_in_key: false,
            accurate: false,
            dq_only: false,
            bias: None,
            bias_grads: false,
            fill: false,
            dropout: None,
            query_scales: false,
            key_scales: false,
            rounds: None,
            delta: false,
            delta_products: false,
            output_only: false,
            gate: None,
            query_prologue: None,
            rope_pullback: None,
            deterministic: false,
            highest: false,
            split_grads: false,
            separate_dq: false,
            batch_on_x: false,
            gqa_splits: 0,
            narrow_output: false,
            persistent_batch_ctas: 0,
            precomputed_support: false,
        }
    }
}

/// Whether `key_id_heads` obeys the per-head key-ID contract: unset unless `spans.ids`, and when set
/// must be `1` or `heads` (`heads > 0`). Shared by `plan_attention_with_facts` and `emit_attention_row_support_ptx`.
pub(crate) const fn valid_key_id_heads(
    spans: Option<KeySpans>,
    key_id_heads: Option<u32>,
    heads: u32,
) -> bool {
    match key_id_heads {
        None => true,
        Some(n) => {
            heads > 0
                && match spans {
                    Some(s) => s.ids && (n == 1 || n == heads),
                    None => false,
                }
        }
    }
}

/// Effective head planes in `ptr_row_support` (`heads` when per-head `key_ids` `[B, Hq, K]` have `n > 1`, else `1`),
/// shared by `AttentionSurface::support_heads` and `emit_attention_row_support_ptx`.
pub(crate) const fn support_heads_of(key_id_heads: Option<u32>, heads: u32) -> u32 {
    match key_id_heads {
        Some(n) if n > 1 => heads,
        _ => 1,
    }
}

impl AttentionSurface {
    /// Whether an `output_only` backward has sparse spans (`runs > 1 || bits || ids`) whose per-row
    /// `at_most_one` support flag is precomputed once per row instead of rescanned inside every KV tile.
    pub const fn needs_precomputed_support(&self, mask: super::AttentionMask) -> bool {
        self.output_only
            && !self.delta
            && !matches!(mask, super::AttentionMask::SlidingWindow { window_size: 1 })
            && match self.spans {
                Some(spans) => spans.runs > 1 || spans.bits || spans.ids,
                None => false,
            }
    }

    /// Number of head planes in `ptr_row_support` (`heads` when per-head `key_ids` `[B, Hq, K]` are used, else `1`).
    pub const fn support_heads(&self) -> u32 {
        support_heads_of(self.key_id_heads, self.heads)
    }
    /// Whether a carried sum of values is in the output before the first key.
    pub fn starts_with_values(&self) -> bool {
        matches!(self.carried, Some(Carried { values: true }))
    }

    /// Whether prefill/backward attention executes tensor-core MMA (true everywhere except default
    /// output-form delta `delta && !delta_products && !accurate`, matching `attention/plan.rs:2562`
    /// and `attention/bwd.rs:9939`).
    pub const fn uses_tensor_core(&self) -> bool {
        !(self.delta && !self.delta_products) || self.accurate
    }

    /// Whether each row starts from a state: a sink, a carried state, or both.
    pub fn starts_with_state(&self) -> bool {
        self.sinks.is_some() || self.carried.is_some()
    }

    /// Backward: whether the bias's gradient reads probabilities other than those `dV` takes: each visible key's, before
    /// the dropout, where a fill gives hidden keys probabilities or a dropout drops some, in a backward that makes `dV`.
    pub fn keeps_probabilities(&self) -> bool {
        self.bias_grads && !self.dq_only && (self.fill || self.dropout.is_some())
    }

    /// Backward: whether a deterministic call's query-shared band bias gradient stages each step's fp32 logits'
    /// gradients and row origins in shared memory so each CTA sums diagonals in row order into its own key-tile slice.
    pub fn orders_band_grads(&self) -> bool {
        self.deterministic && self.bias_grads && self.bias.is_some_and(Bias::shared_by_queries)
    }

    /// Backward: whether each batch row and query head (and each key-tile CTA for a query-shared band) adds its part of
    /// the bias's gradient into a row of scratch of its own, laid out as the bias's terms, that the composite's next
    /// launch adds over the shared axes in their order.
    pub fn gathers_bias_grads(&self) -> bool {
        self.deterministic
            && self.bias_grads
            && self.bias.is_some_and(|b| b.shared() || b.shared_by_queries())
    }

    /// Whether the forward is a quantized call's: its operands' scales, or its probabilities rounded to codes, which a
    /// backward does not take (Dew differentiates such a call straight through).
    pub fn quantized(&self) -> bool {
        self.query_scales || self.key_scales || self.rounds.is_some()
    }

    /// The codes of a cache that holds them.
    pub fn codes(&self) -> Option<Codes> {
        self.cache.and_then(|cache| cache.codes)
    }

    /// The bytes each key of a cache of codes lands in its stage (`AttentionPlanRequest::staged_key_bytes`), its heads
    /// `head_dim` and its values `value_dim` wide: its key's codes, its value's unless the keys hold them, and the two
    /// scales of each (`CodeScales`); 0 without codes.
    pub fn staged_key_bytes(&self, head_dim: u32, value_dim: u32) -> u32 {
        let Some(codes) = self.codes() else {
            return 0;
        };
        let values = if self.values_in_key { 0 } else { value_dim };
        let scales = match codes.scales {
            CodeScales::Token => 8,
            CodeScales::Block32 => (head_dim + value_dim) / 32,
        };
        head_dim + values + scales
    }
}

/// Which operands' rows an address names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Side {
    Query,
    Key,
}

impl AttentionCodegenSpec {
    /// Key heads of a batch row, where an operand reads batch rows (whose heads are then whole groups of them).
    pub(crate) fn kv_heads(&self) -> u32 {
        self.surface.heads / self.gqa_ratio
    }

    /// Whether a delta call forms `D` over the backward's walk (`AttentionSurface::delta_products`), reading no `O`.
    pub(crate) fn delta_walks(&self) -> bool {
        self.surface.delta && self.surface.delta_products
    }

    /// Whether the call's statistics carry the part of `m + log2(l)` the rounded LSE lost (`lse_tail`), which its forward
    /// returns after the LSE and its backward subtracts after it (`P = 2^((s - lse) - lse_tail)`): every call but a
    /// cache's, whose LSE meets only a merge.
    pub(crate) fn keeps_tail(&self) -> bool {
        self.surface.cache.is_none()
    }

    /// Whether some operand gives each batch row its own: its index is then needed. Rotations' tables of each batch row
    /// are such operands.
    pub(crate) fn reads_rows(&self) -> bool {
        let s = &self.surface;
        let row_tables = s.query_prologue.and_then(|prologue| prologue.rope).is_some_and(|rope| rope.rows)
            || s.rope_pullback.is_some_and(|back| back.rope.rows);
        s.layout == AttentionLayout::Bshd
            || s.spans.is_some()
            || s.starts_with_state()
            || s.cache.is_some()
            || s.bias.is_some()
            || s.dropout.is_some()
            || row_tables
    }

    /// The mask that decides which tiles a CTA walks: every one where a fill gives hidden keys a logit.
    pub(crate) fn walk_mask(&self) -> super::AttentionMask {
        if self.surface.fill { super::AttentionMask::Full } else { self.mask }
    }

    /// A packed forward reads several query heads in one tile. A
    /// backward can traverse several query heads for one KV head.
    /// In either case their ID tables need not agree.
    pub(crate) fn varying_key_ids(&self) -> bool {
        self.surface.key_id_heads.is_some_and(|n| n > 1)
            && (self.packed_heads > 1 || !self.walks_keys() && self.bwd_gqa_group() > 1)
    }

    /// Whether a tile that each row sees whole can skip the mask: ids and bits cut any tile.
    pub(crate) fn tiles_may_be_whole(&self) -> bool {
        self.surface.spans.is_none_or(|spans| !spans.ids && !spans.bits)
    }

    /// Whether a cache's tiles of keys gather their rows one at a time: from pages that no box of a tensor map places,
    /// of fewer than 8 keys or not lined up with the tiles.
    /// Whether the loader gathers a cache's rows by their addresses: those that no box of a tensor map places, and every
    /// cache of codes, which lands its rows past the stage's tiles before the loader takes them in (`codes`).
    pub(crate) fn gathers_keys(&self) -> bool {
        self.surface.cache.is_some_and(|cache| {
            cache.codes.is_some() || cache.pages.is_some_and(|pages| !super::decode_pages_line_up(pages.size, self.block_kv))
        })
    }

    /// The columns of a tile of keys that one 32-bit word of bits covers, then one past, as the bit masks hold them.
    pub(crate) fn bit_words(&self) -> u32 {
        self.block_kv.div_ceil(32)
    }
}

/// The device pointers the surface adds, after the outputs and before the scalars.
pub(crate) fn surface_params(spec: &AttentionCodegenSpec) -> Vec<PtxParam> {
    let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
    let mut params = Vec::new();
    if spec.surface.gate.is_some() {
        params.push(pointer("ptr_gate"));
    }
    if let Some(spans) = spec.surface.spans {
        params.extend([pointer("ptr_span_start"), pointer("ptr_span_end")]);
        if spans.ids {
            params.extend([pointer("ptr_query_ids"), pointer("ptr_key_ids")]);
        }
        if spans.bits {
            params.push(pointer("ptr_key_bits"));
        }
    }
    if spec.surface.cache.is_some() {
        params.push(pointer("ptr_kv_lens"));
    }
    match spec.surface.cache {
        Some(KeyCache { pages: Some(_), .. }) => params.push(pointer("ptr_page_table")),
        Some(KeyCache { sources: true, .. }) => params.push(pointer("ptr_sources")),
        _ => {}
    }
    if spec.surface.codes().is_some() {
        params.extend([pointer("ptr_key_code_scales"), pointer("ptr_value_code_scales")]);
    }
    match spec.surface.bias {
        Some(Bias::Key { .. } | Bias::Dense { .. }) => params.push(pointer("ptr_bias")),
        Some(Bias::Separable) => params.extend([pointer("ptr_bias_rows"), pointer("ptr_bias_cols")]),
        Some(Bias::Band { .. }) => params.extend([pointer("ptr_bias"), pointer("ptr_band_origins")]),
        None => {}
    }
    if spec.surface.bias_grads {
        match spec.surface.bias {
            Some(Bias::Separable) => params.extend([pointer("ptr_dbias_rows"), pointer("ptr_dbias_cols")]),
            Some(_) => params.push(pointer("ptr_dbias")),
            None => {}
        }
    }
    if let Some(dropout) = spec.surface.dropout {
        params.extend([pointer("ptr_drop_seed"), pointer("ptr_drop_rows"), pointer("ptr_drop_heads")]);
        if dropout.queries {
            params.push(pointer("ptr_drop_queries"));
        }
        if dropout.keys {
            params.push(pointer("ptr_drop_keys"));
        }
    }
    if spec.surface.query_scales {
        params.push(pointer("ptr_query_scales"));
    }
    if spec.surface.key_scales {
        params.push(pointer("ptr_key_scales"));
    }
    if spec.surface.sinks.is_some() {
        params.push(pointer("ptr_sinks"));
    }
    if let Some(carried) = spec.surface.carried {
        params.extend([pointer("ptr_initial_m"), pointer("ptr_initial_l")]);
        if carried.values {
            params.push(pointer("ptr_initial_acc"));
        }
    }
    if let Some(query) = spec.surface.query_prologue {
        if query.norm_eps.is_some() {
            params.push(pointer("ptr_query_norm"));
        }
        if query.rope.is_some() {
            params.extend([pointer("ptr_query_cos"), pointer("ptr_query_sin")]);
        }
    }
    if let Some(back) = spec.surface.rope_pullback {
        if back.query {
            params.extend([pointer("ptr_query_cos"), pointer("ptr_query_sin")]);
        }
        if back.key {
            params.extend([pointer("ptr_key_cos"), pointer("ptr_key_sin")]);
        }
    }
    if spec.surface.precomputed_support {
        params.push(pointer("ptr_row_support"));
    }
    params
}

/// The registers the surface's PTX uses, for row slots `slots` (`"0"`, or `"0"` and `"1"` for two-row fragments).
pub(crate) fn surface_registers(spec: &AttentionCodegenSpec, slots: &[&str]) -> Vec<PtxRegDecl> {
    let mut u32s: Vec<String> = ["%r_batch", "%r_q_head", "%r_kv_head"].map(String::from).to_vec();
    if spec.bwd_gqa_splits() > 1 {
        u32s.extend(["%r_bid_dkv", "%r_dkv_head"].map(String::from));
    }
    // The spans' registers hold signed bounds: `.b32` goes with signed and unsigned instructions alike.
    let mut u16s: Vec<String> = Vec::new();
    let mut b32s: Vec<String> = Vec::new();
    let mut u64s: Vec<String> = vec!["%rd_sf".into(), "%rd_sf_ptr".into(), "%rd_o_at".into()];
    let mut b64s: Vec<String> = Vec::new();
    let mut preds: Vec<String> = Vec::new();
    let mut f32s: Vec<String> = Vec::new();
    if spec.surface.output_only {
        preds.extend(slots.iter().map(|s| format!("%p_single{s}")));
        if spec.surface.precomputed_support {
            // Dedicated scratch pointer/offset registers so affine scratch taint stays isolated from span pointers.
            u64s.extend(["%rd_sup_ptr", "%rd_sup_off", "%rd_sup_q"].map(String::from));
        } else {
            u32s.extend(["%r_support_begin", "%r_support_end", "%r_support_q"].map(String::from));
            if spec.surface.spans.is_some_and(|s| s.runs > 1 || s.bits || s.ids) {
                u32s.extend(["%r_support_seen", "%r_support_at", "%r_support_limit"].map(String::from));
            }
        }
    }
    if let Some(spans) = spec.surface.spans {
        b32s.extend(
            [
                "%r_sf_q", "%r_sf_lo", "%r_sf_hi", "%r_sf_a", "%r_sf_b", "%r_sf_w", "%r_sf_l", "%r_sf_t", "%r_sf_kid",
                "%r_sf_kv0",
            ]
            .map(String::from),
        );
        b32s.extend((0..4).flat_map(|j| [format!("%r_sf_a{j}"), format!("%r_sf_b{j}")]));
        u64s.extend(["%rd_sf_start", "%rd_sf_end"].map(String::from));
        preds.extend((0..4).map(|j| format!("%p_sf{j}")));
        preds.extend(["%p_sf", "%p_sf_run", "%p_sf_cut"].map(String::from));
        for slot in slots {
            b32s.extend((0..spans.runs).flat_map(|r| [format!("%r_sf_lo{slot}_{r}"), format!("%r_sf_hi{slot}_{r}")]));
            if spans.ids {
                b32s.push(format!("%r_sf_id{slot}"));
                if spec.varying_key_ids() && spec.packed_heads > 1 {
                    u64s.push(format!("%rd_sf_kids{slot}"));
                }
                b32s.extend((0..spec.bit_words()).map(|j| format!("%r_sf_im{slot}_{j}")));
            }
            if spans.bits {
                b32s.extend((0..spec.bit_words()).map(|j| format!("%r_sf_m{slot}_{j}")));
                u64s.push(format!("%rd_sf_bits{slot}"));
            }
        }
        if spans.ids {
            u64s.extend(["%rd_sf_qids", "%rd_sf_kids"].map(String::from));
            b32s.extend(["%r_sf_kv_last", "%r_sf_kt", "%r_sf_dmin", "%r_sf_dmax"].map(String::from));
        }
        if spans.bits {
            u64s.push("%rd_sf_bits".into());
            b32s.extend(["%r_sf_words", "%r_sf_shift", "%r_sf_word0"].map(String::from));
            b32s.extend((0..=spec.bit_words()).map(|j| format!("%r_sf_v{j}")));
        }
    }
    if spec.surface.starts_with_state() {
        f32s.push("%f_sf_init".into());
    }
    if spec.surface.sinks.is_some() && spec.surface.carried.is_some() {
        // What a row's carried values weigh once its sink joins them (`emit_initial_row`).
        f32s.extend(slots.iter().map(|slot| format!("%f_sf_al{slot}")));
    }
    if let Some(cache) = spec.surface.cache {
        b32s.push("%r_q_shift".into());
        if cache.sources {
            b32s.extend(["%r_kv_batch", "%r_pool_rows"].map(String::from));
        }
        if cache.pages.is_some() {
            u64s.push("%rd_pages".into());
            b32s.extend(["%r_kv_page", "%r_kv_in", "%r_pool_pages", "%r_table_last"].map(String::from));
        }
        b32s.push("%r_kv_reach".into());
    }
    if spec.kv_splits > 1 {
        b32s.extend(["%r_split", "%r_split_tiles"].map(String::from));
    }
    // A forward's part of the value head (`emit_forward_heads`).
    if spec.value_parts() > 1 {
        b32s.extend(["%r_vpart", "%r_vpart_col", "%r_zrest"].map(String::from));
        u64s.push("%rd_vpart_off".into());
        preds.push("%p_vpart0".into());
    }
    if spec.value_parts_overlap() {
        b32s.extend(["%r_vpart_keep", "%r_vkeep_at"].map(String::from));
        preds.push("%p_vkeep".into());
    }
    // The bound of the output's columns where the value head is narrower than its tile (`emit_output_values`).
    if spec.value_dim < spec.value_cols() {
        b32s.push("%r_ocol_at".into());
        preds.push("%p_ocol".into());
    }
    if spec.narrow_output() {
        // The output's pairs in the queries' type (`emit_output_values`).
        b32s.extend((0..8).map(|i| format!("%r_o_pk{i}")));
    }
    for slot in slots {
        let row = query_row(spec, slot);
        for reg in [&row.head, &row.bh, &row.pos] {
            if reg.starts_with("%r_q_hd") || reg.starts_with("%r_q_bh") || reg.starts_with("%r_q_pos") {
                b32s.push(reg.clone());
            }
        }
    }
    if let Some(bias) = spec.surface.bias {
        u64s.push("%rd_bias".into());
        // The terms of the keys: the first slot's, which the others share unless a tile packs heads (`key_terms`).
        if matches!(bias, Bias::Key { .. } | Bias::Separable) {
            let own = if spec.packed_heads > 1 { slots.len() } else { 1 };
            u64s.extend(slots[..own].iter().map(|slot| key_terms(spec, slot)));
        }
        f32s.push("%f_bias".into());
        b32s.extend(["%r_bias_c", "%r_bias_q"].map(String::from));
        preds.push("%p_bias".into());
        if matches!(bias, Bias::Band { .. }) {
            f32s.extend(["%f_bv0", "%f_bv1", "%f_bv2", "%f_bv3"].map(String::from));
            b32s.push("%r_b_al".into());
            preds.extend(["%p_b_v4", "%p_b_skip"].map(String::from));
        }
        if matches!(bias, Bias::Band { bf16: true, .. }) {
            b32s.extend(["%r_bw0", "%r_bw1", "%r_bw2", "%r_bw3", "%r_bu0", "%r_bu1", "%r_bu2"].map(String::from));
            u16s.push("%uh_bias".into());
        }
        for slot in slots {
            match bias {
                Bias::Key { .. } => {}
                Bias::Separable => f32s.push(format!("%f_bias_row{slot}")),
                Bias::Dense { .. } => {
                    u64s.push(format!("%rd_bias_row{slot}"));
                    preds.push(format!("%p_bias_q{slot}"));
                }
                Bias::Band { .. } => {
                    u64s.push(format!("%rd_bias_row{slot}"));
                    preds.push(format!("%p_bias_q{slot}"));
                    b32s.push(format!("%r_bias_o{slot}"));
                }
            }
        }
        if matches!(bias, Bias::Separable | Bias::Band { .. }) {
            u64s.push("%rd_bias_aux".into());
        }
        if spec.surface.bias_grads {
            // The gradient's pointers, and the address of each add into it: registers of their own, so that an address
            // of a gathered gradient's scratch (`AttentionSurface::gathers_bias_grads`) goes into no other.
            u64s.extend(["%rd_dbias", "%rd_dbias_k", "%rd_dbias_at"].map(String::from));
            f32s.extend(["%f_g", "%f_gsum", "%f_gshfl", "%f_gsend", "%f_gkeep"].map(String::from));
            b32s.extend(["%r_gsh_in", "%r_gsh_out", "%r_gcol"].map(String::from));
            // A deterministic call's sums of each column, a tile's, until its warps add them in order
            // (`bwd::emit_ordered_columns`).
            if spec.surface.deterministic && bias_sums_columns(spec) {
                f32s.extend((0..spec.block_kv / 4).map(|i| format!("%f_gcol{i}")));
                b32s.extend(["%r_gc_w", "%r_gc_at"].map(String::from));
                preds.push("%p_gc".into());
            }
            preds.extend(["%p_lead", "%p_lead_row", "%p_bias_v", "%p_bias_s", "%p_g16", "%p_g8", "%p_g4"].map(String::from));
            // The phase of a row of a dense bias or a band and its windows' terms (`emit_bias_grad_points`).
            preds.extend(["%p_bias_n", "%p_bias_h0", "%p_bias_h1", "%p_bias_h2", "%p_bias_h3"].map(String::from));
            b32s.extend(["%r_bias_k0", "%r_bias_h", "%r_bias_e"].map(String::from));
            f32s.extend((0..3).map(|k| format!("%f_gc{k}")).chain((0..4).map(|k| format!("%f_gw{k}"))));
            for slot in slots {
                match bias {
                    Bias::Key { .. } => {}
                    Bias::Separable => {
                        u64s.push(format!("%rd_dbias_q{slot}"));
                        f32s.push(format!("%f_grow{slot}"));
                    }
                    Bias::Dense { .. } | Bias::Band { .. } => {
                        u64s.push(format!("%rd_dbias_row{slot}"));
                        // A gathered row's first term among the scratch's, whose start aligns 16 bytes: its phase.
                        if spec.surface.gathers_bias_grads() && !spec.surface.orders_band_grads() {
                            b32s.push(format!("%r_dbias_ph{slot}"));
                        }
                    }
                }
            }
            if bias == Bias::Separable {
                u64s.push("%rd_dbias_aux".into());
            }
            if spec.surface.orders_band_grads() && !spec.walks_keys() {
                b32s.extend(
                    [
                        "%r_bd_vq", "%r_bd_vk", "%r_bd_r", "%r_bd_c", "%r_bd_j", "%r_bd_jlo", "%r_bd_jhi",
                        "%r_bd_omin", "%r_bd_omax", "%r_bd_o", "%r_bd_at",
                    ]
                    .map(String::from),
                );
                b64s.extend(["%rd_bd_lo", "%rd_bd_hi", "%rd_bd_k0", "%rd_bd_o"].map(String::from));
                preds.extend(["%p_bd_hit", "%p_bd_loop"].map(String::from));
            }
        }
    }
    if spec.surface.fill {
        f32s.extend(["%f_fill", "%f_fill_n"].map(String::from));
        preds.push("%p_valid".into());
    }
    // The part of `m + log2(l)` the LSE lost (`emit_lse_store_regs`), which a backward subtracts after it.
    if spec.keeps_tail() {
        f32s.extend(["%f_lse_tail", "%f_lse_ta"].map(String::from));
        preds.push("%p_lse_tf".into());
        if spec.backward() {
            u64s.push("%rd_lse_tail".into());
            f32s.extend(slots.iter().map(|slot| format!("%f_lse_tail{slot}")));
        }
    }
    if let Some(dropout) = spec.surface.dropout {
        u64s.extend(["%rd_drop_rows", "%rd_drop_heads"].map(String::from));
        if dropout.queries {
            u64s.push("%rd_drop_queries".into());
        }
        if dropout.keys {
            u64s.push("%rd_drop_keys".into());
        }
        b32s.extend(["%r_drop_seed", "%r_drop_t", "%r_drop_h"].map(String::from));
        b32s.extend(slots.iter().map(|slot| format!("%r_drop_w{slot}")));
        f32s.push("%f_drop".into());
        preds.push("%p_drop".into());
    }
    if spec.surface.query_scales {
        f32s.extend(slots.iter().map(|slot| format!("%f_qs{slot}")));
    }
    if spec.surface.key_scales {
        let own = if spec.packed_heads > 1 { slots.len() } else { 1 };
        u64s.extend(slots[..own].iter().map(|slot| key_scales(spec, slot)));
        f32s.push("%f_ks".into());
    }
    if spec.surface.query_scales || spec.surface.key_scales {
        preds.push("%p_sc".into());
    }
    if spec.surface.rounds.is_some() {
        // The first walk's peaks, which the second's maxima start from (`emit_walk_position`).
        f32s.extend(slots.iter().map(|slot| format!("%f_peak{slot}")));
        b32s.extend(["%r_kv_wrap", "%r_kv_shift", "%r_walk", "%r_peak_tx"].map(String::from));
        preds.push("%p_peak".into());
    }
    if spec.surface.delta {
        // Each row's part of `D` (`emit_two_row_bwd_p_and_ds_stage`).
        f32s.extend(slots.iter().map(|slot| format!("%f_dsum{slot}")));
        preds.extend(["%p_dlead", "%p_dvalid"].map(String::from));
        // The lanes' sum (`emit_lane_sum`), whose registers a delta call shares with no bias's gradient.
        b32s.extend(["%r_gsh_in", "%r_gsh_out"].map(String::from));
        f32s.push("%f_gshfl".into());
    }
    if spec.surface.spans.is_some() || spec.surface.starts_with_state() {
        preds.push("%p_sf_in".into());
    }
    // The cap's scratch (`emit_softcap_z`, `emit_softcap_from_z_f32`), which a backward has already; its exact form's sign.
    let exact_cap = spec.softcap && super::exact_softcap(spec);
    if spec.softcap && spec.direction == AttentionDirection::Forward {
        f32s.extend(["%f_sc_z", "%f_t"].map(String::from));
        if exact_cap {
            f32s.extend(["%f_sc_e", "%f_sc_den"].map(String::from));
        }
    }
    if exact_cap {
        preds.push("%p_tmp".into());
    }
    if spec.valid_q_rows() < spec.block_q {
        preds.push("%p_q_pad".into());
    }
    let named = |ty: PtxType, names: &[String]| {
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        PtxRegDecl::named(ty, &names)
    };
    let mut decls = vec![named(PtxType::U32, &u32s), named(PtxType::U64, &u64s)];
    if !u16s.is_empty() {
        decls.push(named(PtxType::U16, &u16s));
    }
    if !b64s.is_empty() {
        decls.push(named(PtxType::B64, &b64s));
    }
    if !b32s.is_empty() {
        decls.push(named(PtxType::B32, &b32s));
    }
    if !preds.is_empty() {
        decls.push(named(PtxType::Pred, &preds));
    }
    if !f32s.is_empty() {
        decls.push(named(PtxType::F32, &f32s));
    }
    decls.extend(gate_registers(spec));
    decls.extend(prologue_registers(spec));
    if spec.backward() {
        decls.extend(super::bwd::turn_registers(spec));
    }
    decls
}

/// Emits `%r_bid_bh`, `%r_bid_kv`, `%r_batch`, `%r_q_head` and `%r_kv_head` of a forward CTA, `%r_split` where the
/// call splits its keys, and where it splits its value head (`AttentionCodegenSpec::value_parts`) its part `%r_vpart`,
/// that part's first column `%r_vpart_col` (the last's moved back to end with the head, the columns before `%r_vpart_keep`
/// the part before's, where the parts overlap) and whether it is the first (`%p_vpart0`, which alone writes what every
/// part shares: the LSE and `Q'`). The grid is `(query tiles, BH, splits * parts)` for `[BH, S, D]` and `(query tiles, B,
/// Hq * splits * parts)` for `[B, S, H, D]`, the part the fastest of the third axis after the heads; a tile of packed
/// heads (`AttentionCodegenSpec::packed_heads`) is one group of a key head's query heads, over `(query tiles * groups, B,
/// Hkv * splits * parts)`, `%r_q_head` its first and `%r_q_row_base` (which the caller set from `%ctaid.x`) its first
/// query.
/// Exact balanced partition of `total_copies` head copies into `num_bands` bands
/// (`hi_bands` bands of `hi_copies` copies followed by `num_bands - hi_bands` bands of `lo_copies`
/// copies, matching [`crate::codegen::cute::schedule::order::emit_causal_tile_outer_remap_banded`] bit-for-bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CausalBandPartition {
    pub hi_bands: u64,
    pub hi_copies: u64,
    pub lo_copies: u64,
}

impl CausalBandPartition {
    pub(crate) const fn uniform(band_copies: u64) -> Self {
        Self { hi_bands: 0, hi_copies: band_copies, lo_copies: band_copies }
    }

    pub(crate) fn scaled(self, mult: u64, total_phys: u64) -> Self {
        let cap = total_phys.max(1);
        Self {
            hi_bands: self.hi_bands,
            hi_copies: self.hi_copies.saturating_mul(mult).min(cap),
            lo_copies: self.lo_copies.saturating_mul(mult).min(cap),
        }
    }

    /// Widest band in this partition (`hi_copies` when `hi_bands > 0`, else `lo_copies`).
    pub(crate) const fn widest_band_copies(self) -> u64 {
        if self.hi_bands > 0 { self.hi_copies } else { self.lo_copies }
    }
}

/// Exact balanced head-band partition matching [`crate::codegen::cute::schedule::order::emit_causal_tile_outer_remap_banded`]:
/// caps `num_bands <= floor(kv_groups / min_k)` when `min_band_ctas > 0` (`min_k = ceil(min_band_ctas / (cpk * T))`)
/// and divides `kv_groups` across `num_bands` into `rem = kv_groups % num_bands` bands of `(q + 1) * cpk` copies and
/// `num_bands - rem` bands of `q * cpk` copies (`q = kv_groups / num_bands >= min_k`), so every band satisfies the
/// wave floor without an undersized trailing band.
pub(crate) fn balanced_l2_band_partition(
    params: Option<(u32, u32, u32)>,
    seq: u32,
    total_tiles: u64,
    total_copies: u64,
) -> CausalBandPartition {
    let total = total_copies.max(1);
    let Some((max_rows, copies_per_kv, min_band_ctas)) = params else {
        return CausalBandPartition::uniform(total);
    };
    let cpk = u64::from(copies_per_kv.max(1));
    let kv_groups = total.div_ceil(cpk).max(1);
    let l2_k = u64::from((max_rows / seq.max(1)).max(1));
    let min_k = if min_band_ctas > 0 {
        u64::from(min_band_ctas)
            .div_ceil(cpk.saturating_mul(total_tiles.max(1)))
            .clamp(1, kv_groups)
    } else {
        1
    };
    let band_k = l2_k.max(min_k).min(kv_groups);
    let l2_bands = kv_groups.div_ceil(band_k).max(1);
    let max_bands = (kv_groups / min_k).max(1);
    let num_bands = l2_bands.min(max_bands);
    let q = kv_groups / num_bands;
    let rem = kv_groups % num_bands;
    let lo_copies = q.saturating_mul(cpk).min(total);
    let hi_copies = if rem > 0 { (q + 1).saturating_mul(cpk).min(total) } else { lo_copies };
    CausalBandPartition { hi_bands: rem, hi_copies, lo_copies }
}

#[cfg(test)]
pub(crate) use crate::codegen::cute::schedule::order::{emit_causal_tile_outer_remap_banded, emit_support_plane};

pub(crate) use crate::codegen::cute::schedule::order::{
    causal_grid_remap_registers, emit_divide, emit_div_rem_const,
};

pub(crate) fn emit_forward_heads(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    let (q_axis, b_axis) = if spec.swaps_decode_grid() {
        ("%ctaid.y", "%ctaid.x")
    } else {
        ("%ctaid.x", "%ctaid.y")
    };
    emit_forward_heads_on(body, spec, q_axis, b_axis, "%ctaid.z");
}

pub(crate) fn emit_forward_heads_on(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    q_axis: &str,
    b_axis: &str,
    z_axis: &str,
) {
    let heads = spec.surface.heads;
    let splits = spec.kv_splits.max(1);
    // The parts of the value head the grid's third axis holds: none where the CTA takes them all, a warpgroup each for each
    // 64 rows of queries past the loader's (`value_warpgroups`), the first part's warpgroups first.
    let parts = spec.part_ctas();
    let packed = spec.packed_heads > 1;
    let part_of = |body: &mut Vec<String>| {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_vpart_col", [vreg_op("%r_vpart"), imm((spec.value_part()) as u64)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_vpart0", [vreg_op("%r_vpart"), imm(0)]));
        if spec.value_parts_overlap() {
            body.emit(Line::scalar(Alu::MovU32, "%r_vpart_keep", [vreg_op("%r_vpart_col")]));
            body.emit(Line::scalar(Alu::MinU32, "%r_vpart_col", [vreg_op("%r_vpart_col"), imm((spec.value_cols() - spec.value_part()) as u64)]));
        }
    };
    if spec.value_warpgroups().is_some() {
        body.emit(Line::scalar(Alu::MaxU32, "%r_vpart", [vreg_op("%r_wg"), imm(1)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_vpart", [vreg_op("%r_vpart"), imm(1)]));
        body.emit(Line::scalar(Alu::DivU32, "%r_vpart", [vreg_op("%r_vpart"), imm((spec.block_q / 64) as u64)]));
        part_of(body);
    }
    // The part, and the split, of what the third axis holds past the heads, `%r_zrest`.
    let split_and_part = |body: &mut Vec<String>| {
        body.emit(Line::scalar(Alu::RemU32, "%r_vpart", [vreg_op("%r_zrest"), imm(parts as u64)]));
        part_of(body);
        if splits > 1 {
            body.emit(Line::scalar(Alu::DivU32, "%r_split", [vreg_op("%r_zrest"), imm(parts as u64)]));
        }
    };
    match spec.surface.layout {
        AttentionLayout::Bhsd => {
            body.emit(Line::scalar(Alu::MovU32, "%r_bid_bh", [vreg_op(b_axis)]));
            if parts > 1 {
                body.emit(Line::scalar(Alu::MovU32, "%r_zrest", [vreg_op(z_axis)]));
                split_and_part(body);
            } else if splits > 1 {
                body.emit(Line::scalar(Alu::MovU32, "%r_split", [vreg_op(z_axis)]));
            }
            if spec.reads_rows() {
                emit_divide(body, "%r_batch", "%r_bid_bh", heads);
                body.emit(Line::scalar(Alu::MulLoU32, "%r_q_head", [vreg_op("%r_batch"), imm(heads as u64)]));
                body.emit(Line::scalar(Alu::SubU32, "%r_q_head", [vreg_op("%r_bid_bh"), vreg_op("%r_q_head")]));
            }
        }
        AttentionLayout::Bshd => {
            body.emit(Line::scalar(Alu::MovU32, "%r_batch", [vreg_op(b_axis)]));
            // The heads the grid's third axis counts (query heads, or key heads where they pack), then the split.
            let (axis, of) = if packed { ("%r_kv_head", heads / spec.gqa_ratio) } else { ("%r_q_head", heads) };
            body.emit(Line::scalar(Alu::MovU32, axis, [vreg_op(z_axis)]));
            if splits > 1 || parts > 1 {
                emit_divide(body, if parts > 1 { "%r_zrest" } else { "%r_split" }, axis, of);
                body.emit(Line::scalar(Alu::RemU32, axis, [vreg_op(axis), imm(of as u64)]));
                if parts > 1 {
                    split_and_part(body);
                }
            }
            if packed {
                // `q_axis` is the logical tile of queries times the groups of a key head's query heads, plus the group.
                let groups = spec.gqa_ratio / spec.packed_heads;
                let q_reg = if q_axis.starts_with("%ctaid.") {
                    body.emit(Line::scalar(Alu::MovU32, "%r_q_row_base", [vreg_op(q_axis)]));
                    "%r_q_row_base"
                } else {
                    q_axis
                };
                if groups == 1 {
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_q_row_base", [vreg_op(q_reg), imm(spec.tile_tokens() as u64)]));
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_q_head", [vreg_op("%r_kv_head"), imm(spec.gqa_ratio as u64)]));
                } else {
                    emit_div_rem_const(body, ("%r_q_row_base", "%r_q_head"), q_reg, groups);
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_q_row_base", [vreg_op("%r_q_row_base"), imm(spec.tile_tokens() as u64)]));
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_q_head", [vreg_op("%r_q_head"), imm(spec.packed_heads as u64)]));
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_q_head", [vreg_op("%r_kv_head"), imm(spec.gqa_ratio as u64), vreg_op("%r_q_head")]));
                }
            }
            body.emit(Line::scalar(Alu::MadLoU32, "%r_bid_bh", [vreg_op("%r_batch"), imm(heads as u64), vreg_op("%r_q_head")]));
        }
    }
    emit_divide(body, "%r_bid_kv", "%r_bid_bh", spec.gqa_ratio);
    // The key head of the query head, which `[B, S, H, D]` rows and a cache's pages (in any layout of the queries) take.
    if !packed && (spec.surface.layout == AttentionLayout::Bshd || spec.reads_rows()) {
        emit_divide(body, "%r_kv_head", "%r_q_head", spec.gqa_ratio);
    }
}

/// A query row's coordinates in registers (`emit_query_row`).
pub(crate) struct QueryRow {
    /// Its query's index, which the operands take.
    pub tok: String,
    /// Its query's position among the keys, which the static mask compares (signed): its index, or past a cache's
    /// earlier keys.
    pub pos: String,
    /// Its query head, and that flattened with its batch row (the row of `[BH, S, D]` and of the statistics).
    pub head: String,
    pub bh: String,
}

/// The registers of row slot `slot`'s coordinates (`"0"`, or `"0"` and `"1"` for two-row fragments).
pub(crate) fn query_row(spec: &AttentionCodegenSpec, slot: &str) -> QueryRow {
    let tok = if slot == "0" { "%r_q_tok".to_string() } else { format!("%r_q_tok{slot}") };
    let positioned = spec.surface.cache.is_some() && spec.walk_mask() != super::AttentionMask::Full;
    let packed = spec.packed_heads > 1;
    QueryRow {
        pos: if positioned { format!("%r_q_pos{slot}") } else { tok.clone() },
        tok,
        head: if packed { format!("%r_q_hd{slot}") } else { "%r_q_head".into() },
        bh: if packed { format!("%r_q_bh{slot}") } else { "%r_bid_bh".into() },
    }
}

/// Emits the coordinates of row slot `slot`, the tile's row `local`: `tile_tokens` queries of `packed_heads` heads each,
/// row `t * packed_heads + g` query `t` of head `g`.
pub(crate) fn emit_query_row<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec, slot: &str, local: &str) -> QueryRow {
    let row = query_row(spec, slot);
    let p = spec.packed_heads;
    if p > 1 {
        let (shift, mask) = (p.trailing_zeros(), p - 1);
        if p.is_power_of_two() {
            body.emit(Line::scalar(Alu::ShrU32, &row.tok, [vreg_op(local), imm(shift as u64)]));
            body.emit(Line::scalar(Alu::AndB32, &row.head, [vreg_op(local), imm(mask as u64)]));
        } else {
            body.emit(Line::scalar(Alu::DivU32, &row.tok, [vreg_op(local), imm(p as u64)]));
            body.emit(Line::scalar(Alu::RemU32, &row.head, [vreg_op(local), imm(p as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU32, &row.tok, [vreg_op(&row.tok), vreg_op("%r_q_row_base")]));
        body.emit(Line::scalar(Alu::AddU32, &row.bh, [vreg_op("%r_bid_bh"), vreg_op(&row.head)]));
        body.emit(Line::scalar(Alu::AddU32, &row.head, [vreg_op("%r_q_head"), vreg_op(&row.head)]));
        // Partial head packs (`valid_q_rows < block_q`, e.g. GQA=7 in 64 rows -> 63 valid rows) mark trailing
        // padding rows out of bounds (`tok = seq_q`) so output, LSE, prologue, bias, and span code ignore them.
        if spec.valid_q_rows() < spec.block_q {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_q_pad", [vreg_op(local), imm(spec.valid_q_rows() as u64)]));
            body.emit(Line::guarded("%p_q_pad", false, Typed::Scalar { op: Alu::MovU32, dst: ins::Reg::from(&row.tok.to_string()[..]), srcs: vec![vreg_op("%r_seq_q")] }));
        }
    } else {
        body.emit(Line::scalar(Alu::AddU32, &row.tok, [vreg_op("%r_q_row_base"), vreg_op(local)]));
    }
    if row.pos != row.tok {
        body.emit(Line::scalar(Alu::AddU32, &row.pos, [vreg_op(&row.tok), vreg_op("%r_q_shift")]));
    }
    row
}

/// Emits `%r_bid_kv`, `%r_batch` and `%r_kv_head` of a backward CTA, whose grid is `(key tiles, BH_kv)` for `[BH, S, D]`
/// and `(key tiles, B, Hkv)` for `[B, S, H, D]`.
pub(crate) fn emit_backward_heads<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec) {
    let y = super::bwd::axis_operand(spec, ins::Axis::Y);
    let z = super::bwd::axis_operand(spec, ins::Axis::Z);
    emit_backward_heads_on(body, spec, y, z);
}

pub(crate) fn emit_backward_heads_on<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec, y: ins::Operand, z: ins::Operand) {
    let kv_heads = spec.kv_heads();
    let gqa_splits = spec.bwd_gqa_splits();
    match spec.surface.layout {
        AttentionLayout::Bhsd => {
            if gqa_splits > 1 {
                body.emit(Line::scalar(Alu::MovU32, "%r_bid_dkv", [y.clone()]));
                emit_divide(body, "%r_bid_kv", "%r_bid_dkv", gqa_splits);
            } else {
                body.emit(Line::scalar(Alu::MovU32, "%r_bid_kv", [y.clone()]));
            }
            if spec.reads_rows() {
                emit_divide(body, "%r_batch", "%r_bid_kv", kv_heads);
                body.emit(Line::scalar(Alu::MulLoU32, "%r_kv_head", [vreg_op("%r_batch"), imm(kv_heads as u64)]));
                body.emit(Line::scalar(Alu::SubU32, "%r_kv_head", [vreg_op("%r_bid_kv"), vreg_op("%r_kv_head")]));
            }
        }
        AttentionLayout::Bshd => {
            if gqa_splits > 1 {
                body.emit(Line::scalar(Alu::MovU32, "%r_batch", [y.clone()]));
                body.emit(Line::scalar(Alu::MovU32, "%r_dkv_head", [z.clone()]));
                emit_divide(body, "%r_kv_head", "%r_dkv_head", gqa_splits);
                body.emit(Line::scalar(Alu::MadLoU32, "%r_bid_kv", [vreg_op("%r_batch"), imm(kv_heads as u64), vreg_op("%r_kv_head")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_bid_dkv", [vreg_op("%r_batch"), imm((kv_heads * gqa_splits) as u64), vreg_op("%r_dkv_head")]));
            } else {
                body.emit(Line::scalar(Alu::MovU32, "%r_batch", [y.clone()]));
                body.emit(Line::scalar(Alu::MovU32, "%r_kv_head", [z.clone()]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_bid_kv", [vreg_op("%r_batch"), imm(kv_heads as u64), vreg_op("%r_kv_head")]));
            }
        }
    }
}

/// Emits `%r_bid_bh`, `%r_bid_kv`, `%r_batch`, `%r_q_head` and `%r_kv_head` of a CTA of a backward's walk of the keys
/// (`AttentionCodegenSpec::walks_keys`), which holds a tile of one head's queries: its grid is a forward's of no split or
/// part, `(query tiles, BH, 1)` for `[BH, S, D]` and `(query tiles, B, Hq)` for `[B, S, H, D]`, and its key head that of
/// its query head's group.
pub(crate) fn emit_query_heads<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec) {
    emit_query_heads_on(body, spec, ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y)), ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z)));
}

pub(crate) fn emit_query_heads_on<B: crate::codegen::inst::EmitPtx>(
    body: &mut B,
    spec: &AttentionCodegenSpec,
    y_axis: ins::Operand,
    z_axis: ins::Operand,
) {
    let (heads, kv_heads) = (spec.surface.heads, spec.kv_heads());
    match spec.surface.layout {
        AttentionLayout::Bhsd => {
            body.emit(Line::scalar(Alu::MovU32, "%r_bid_bh", [y_axis.clone()]));
            emit_divide(body, "%r_bid_kv", "%r_bid_bh", spec.gqa_ratio);
            if spec.reads_rows() {
                emit_divide(body, "%r_batch", "%r_bid_bh", heads);
                body.emit(Line::scalar(Alu::MulLoU32, "%r_q_head", [vreg_op("%r_batch"), imm(heads as u64)]));
                body.emit(Line::scalar(Alu::SubU32, "%r_q_head", [vreg_op("%r_bid_bh"), vreg_op("%r_q_head")]));
                emit_divide(body, "%r_kv_head", "%r_q_head", spec.gqa_ratio);
            }
        }
        AttentionLayout::Bshd => {
            if spec.packed_heads > 1 {
                body.emit(Line::scalar(Alu::MovU32, "%r_batch", [y_axis.clone()]));
                body.emit(Line::scalar(Alu::MovU32, "%r_kv_head", [z_axis.clone()]));
                body.emit(Line::scalar(Alu::MulLoU32, "%r_q_head", [vreg_op("%r_kv_head"), imm(spec.gqa_ratio as u64)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_bid_bh", [vreg_op("%r_batch"), imm(heads as u64), vreg_op("%r_q_head")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_bid_kv", [vreg_op("%r_batch"), imm(kv_heads as u64), vreg_op("%r_kv_head")]));
            } else {
                body.emit(Line::scalar(Alu::MovU32, "%r_batch", [y_axis.clone()]));
                body.emit(Line::scalar(Alu::MovU32, "%r_q_head", [z_axis.clone()]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_bid_bh", [vreg_op("%r_batch"), imm(heads as u64), vreg_op("%r_q_head")]));
                emit_divide(body, "%r_kv_head", "%r_q_head", spec.gqa_ratio);
                body.emit(Line::scalar(Alu::MadLoU32, "%r_bid_kv", [vreg_op("%r_batch"), imm(kv_heads as u64), vreg_op("%r_kv_head")]));
            }
        }
    }
}

/// Zeroes the sums of a separable bias's gradient over a thread's two rows (`%f_grow0`, `%f_grow1`), which a walk of the
/// keys adds every tile's part into (`bwd::emit_query_grads_out`).
pub(crate) fn emit_bias_rows_zero(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    if bias_sums_rows(spec) {
        body.emit(Line::scalar(Alu::MovF32, "%f_grow0", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovF32, "%f_grow1", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
}

/// Where the rows of a tile from token `row` on lie in a tensor map: head `bh` (flattened) of `[BH, S, D]`, or head
/// `head` of batch row `%r_batch` of `[B, S, H, D]`.
pub(crate) fn tile_rows<'a>(spec: &AttentionCodegenSpec, row: &'a str, bh: &'a str, head: &'a str) -> TileRows<'a> {
    match spec.surface.layout {
        AttentionLayout::Bhsd => TileRows::Heads { row, bh },
        AttentionLayout::Bshd => TileRows::Tokens { head, row, batch: "%r_batch" },
    }
}

/// Emits `dst = base + (row of token `token`) * row_bytes`: of head `bh` (flattened) of `[BH, S, W]`, or of head `head`
/// of batch row `%r_batch` of `[B, S, H, W]`, `H` the heads of `side`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_row_address<B: crate::codegen::inst::EmitPtx>(
    body: &mut B,
    spec: &AttentionCodegenSpec,
    side: Side,
    dst: &str,
    base: &str,
    (token, seq): (&str, &str),
    (bh, head): (&str, &str),
    row_bytes: u32,
) {
    match spec.surface.layout {
        AttentionLayout::Bhsd => body.emit(Line::scalar(Alu::MulWideU32, dst, [vreg_op(bh), vreg_op(seq)])),
        AttentionLayout::Bshd => body.emit(Line::scalar(Alu::MulWideU32, dst, [vreg_op("%r_batch"), vreg_op(seq)])),
    }
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op(token)]));
    body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
    if spec.surface.layout == AttentionLayout::Bshd {
        let heads = match side {
            Side::Query => spec.surface.heads,
            Side::Key => spec.kv_heads(),
        };
        body.emit(Line::scalar(Alu::MulLoU64, dst, [vreg_op(dst), imm(heads as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op(head)]));
        body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
    }
    body.emit(Line::scalar(Alu::MulLoU64, dst, [vreg_op(dst), imm(row_bytes as u64)]));
    body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op(base)]));
}

/// Emits what the surface reads before any row: the bias's pointers (`%rd_bias`, and `%rd_bias_aux` for a separable
/// bias's columns or a band's origins), the fill (`%f_fill`, weighed by powers of 2) and the spans' pointers
/// (`emit_span_pointers`).
/// Emits the consumer-side surface pointers and constants (bias, bias grads, fill, LSE tail, dropout, cache)
/// without span pointers, so warp-specialized Hopper kernels can keep these out of the producer's register budget.
pub(crate) fn emit_consumer_surface_setup<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec) {
    let pointer = |body: &mut B, dst: &str, param: &str| {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![dst.into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, dst, [vreg_op(dst)]));
    };
    match spec.surface.bias {
        Some(Bias::Key { .. } | Bias::Dense { .. }) => pointer(body, "%rd_bias", "ptr_bias"),
        Some(Bias::Separable) => {
            pointer(body, "%rd_bias", "ptr_bias_rows");
            pointer(body, "%rd_bias_aux", "ptr_bias_cols");
        }
        Some(Bias::Band { .. }) => {
            pointer(body, "%rd_bias", "ptr_bias");
            pointer(body, "%rd_bias_aux", "ptr_band_origins");
        }
        None => {}
    }
    if spec.surface.bias_grads {
        if spec.surface.bias == Some(Bias::Separable) {
            pointer(body, "%rd_dbias", "ptr_dbias_rows");
            pointer(body, "%rd_dbias_aux", "ptr_dbias_cols");
        } else {
            pointer(body, "%rd_dbias", "ptr_dbias");
        }
    }
    if spec.surface.fill {
        // A finite fill stays finite weighed by powers of 2, as every walk takes it.
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::F32, dst: vec!["%f_fill_n".into()], addr: ins::Addr { base: ins::Operand::Symbol("fill".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::AbsF32, "%f_fill", [vreg_op("%f_fill_n")]));
        body.emit(Line::scalar(Alu::SetpLeF32, "%p_valid", [vreg_op("%f_fill"), ins::Operand::Imm(ins::Imm::F32(0x7F7FFFFF))]));
        body.emit(Line::scalar(Alu::MulF32, "%f_fill", [vreg_op("%f_fill_n"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits()))]));
        body.emit(Line::guarded("%p_valid", false, Typed::Scalar { op: Alu::MaxF32, dst: "%f_fill".into(), srcs: vec![vreg_op("%f_fill"), ins::Operand::Imm(ins::Imm::F32(0xFF7FFFFF))] }));
        body.emit(Line::guarded("%p_valid", false, Typed::Scalar { op: Alu::MinF32, dst: "%f_fill".into(), srcs: vec![vreg_op("%f_fill"), ins::Operand::Imm(ins::Imm::F32(0x7F7FFFFF))] }));
    }
    if let Some(dropout) = spec.surface.dropout {
        // The seed's part of every word: `fmix32(fmix32(seed[0] ^ DROP_DOMAIN) ^ seed[1])`.
        pointer(body, "%rd_drop_rows", "ptr_drop_seed");
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_drop_seed".into()], addr: "%rd_drop_rows".into() }));
        body.emit(Line::scalar(Alu::XorB32, "%r_drop_seed", [vreg_op("%r_drop_seed"), imm(DROP_DOMAIN.into())]));
        super::super::emit_fmix32(body, "%r_drop_seed", "%r_drop_h");
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_drop_t".into()], addr: ins::Addr { base: vreg_op("%rd_drop_rows"), offset: 4 } }));
        body.emit(Line::scalar(Alu::XorB32, "%r_drop_seed", [vreg_op("%r_drop_seed"), vreg_op("%r_drop_t")]));
        super::super::emit_fmix32(body, "%r_drop_seed", "%r_drop_h");
        pointer(body, "%rd_drop_rows", "ptr_drop_rows");
        pointer(body, "%rd_drop_heads", "ptr_drop_heads");
        if dropout.queries {
            pointer(body, "%rd_drop_queries", "ptr_drop_queries");
        }
        if dropout.keys {
            pointer(body, "%rd_drop_keys", "ptr_drop_keys");
        }
    }
    // A cache's keys: the spans' operands lay out its whole reach, each batch row walks its own.
    if let Some(cache) = spec.surface.cache {
        if let Some(pages) = cache.pages {
            // `seq_kv` counts the pages a row of the table holds.
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_pages".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_page_table".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_pages", [vreg_op("%rd_pages")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_batch"), vreg_op("%r_seq_kv")]));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_sf", [vreg_op("%rd_sf"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_pages", [vreg_op("%rd_pages"), vreg_op("%rd_sf")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_pool_pages".into()], addr: ins::Addr { base: ins::Operand::Symbol("pool_pages".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::SubU32, "%r_table_last", [vreg_op("%r_seq_kv"), imm(1)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_seq_kv", [vreg_op("%r_seq_kv"), imm(pages.size as u64)]));
        }
        if cache.sources {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_sf_ptr".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_sources".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_batch"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr"), vreg_op("%rd_sf")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_kv_batch".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
            // Of `[BH, S, D]`, the row of the key head: `bid_kv` moved by the rows between.
            if spec.surface.layout == AttentionLayout::Bhsd {
                body.emit(Line::scalar(Alu::SubU32, "%r_kv_batch", [vreg_op("%r_kv_batch"), vreg_op("%r_batch")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_kv_batch", [vreg_op("%r_kv_batch"), imm(spec.kv_heads() as u64), vreg_op("%r_bid_kv")]));
            }
            // A row past the cache's reads its last, as a table's reads its last entry.
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_pool_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("pool_rows".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::SubU32, "%r_pool_rows", [vreg_op("%r_pool_rows"), imm(1)]));
            body.emit(Line::scalar(Alu::MinU32, "%r_kv_batch", [vreg_op("%r_kv_batch"), vreg_op("%r_pool_rows")]));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_kv_reach", [vreg_op("%r_seq_kv")]));
    }
}

/// Emits batch-invariant cache setup ONCE before a persistent decode CTA's batch loop: loads
/// `%rd_kv_lens_base`, `%r_kv_reach` (full cache capacity), and (when paged/sourced) `%rd_pages_base`,
/// `%r_table_cols`, `%r_table_last`, `%r_pool_pages`, or `%rd_sources_base` / `%r_pool_rows`.
pub(crate) fn emit_persistent_cache_setup(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_kv_lens_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_kv_lens".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_kv_lens_base", [vreg_op("%rd_kv_lens_base")]));
    if let Some(cache) = spec.surface.cache {
        if let Some(pages) = cache.pages {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_pages_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_page_table".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_pages_base", [vreg_op("%rd_pages_base")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_table_cols", [vreg_op("%r_seq_kv")]));
            body.emit(Line::scalar(Alu::SubU32, "%r_table_last", [vreg_op("%r_seq_kv"), imm(1)]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_pool_pages".into()], addr: ins::Addr { base: ins::Operand::Symbol("pool_pages".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_kv_reach", [vreg_op("%r_seq_kv"), imm(pages.size as u64)]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_kv_reach", [vreg_op("%r_seq_kv")]));
        }
        if cache.sources {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_sources_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_sources".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_sources_base", [vreg_op("%rd_sources_base")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_pool_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("pool_rows".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::SubU32, "%r_pool_rows", [vreg_op("%r_pool_rows"), imm(1)]));
        }
    }
}

/// Emits predicated global loads of `kv_lens[batch]` (and optional `sources[batch]`) under `%p_pf_batch`.
fn emit_persistent_batch_load_prefetched(body: &mut Vec<String>, batch_reg: &str, sources: bool) {
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(batch_reg), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_kv_lens_base"), vreg_op("%rd_sf")]));
    body.emit(Line::guarded("%p_pf_batch", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_pf_len".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
    if sources {
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sources_base"), vreg_op("%rd_sf")]));
        body.emit(Line::guarded("%p_pf_batch", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_pf_src".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
    }
}

/// Prefetches the initial batch item's `kv_lens` (and optional `sources` for key-table loaders) into
/// `(%r_pf_len, %r_pf_src)` before entering a persistent decode role's batch loop.
pub(crate) fn emit_persistent_batch_prefetch_init(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    needs_key_tables: bool,
) {
    let sources = needs_key_tables && spec.surface.cache.is_some_and(|cache| cache.sources);
    body.emit(Line::scalar(Alu::MovU32, "%r_pf_len", [imm(0)]));
    if sources {
        body.emit(Line::scalar(Alu::MovU32, "%r_pf_src", [imm(0)]));
    }
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_pf_batch", [vreg_op("%r_batch"), vreg_op("%r_batch_total")]));
    emit_persistent_batch_load_prefetched(body, "%r_batch", sources);
}

/// Consumes the prefetched `(%r_pf_len, %r_pf_src)` for the current `%r_batch` (`%r_batch < %r_batch_total`)
/// into `%r_seq_kv`, `%r_q_shift` (plus `%rd_pages` / `%r_kv_batch` when `needs_key_tables`), and immediately
/// prefetches `%r_batch + %r_batch_stride` so next-item global loads hide behind the current item's tile loop.
pub(crate) fn emit_persistent_batch_consume_and_prefetch(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    needs_key_tables: bool,
) {
    body.emit(Line::scalar(Alu::MaxS32, "%r_q_shift", [vreg_op("%r_pf_len"), imm(0)]));
    body.emit(Line::scalar(Alu::MinU32, "%r_seq_kv", [vreg_op("%r_kv_reach"), vreg_op("%r_q_shift")]));
    body.emit(Line::scalar(Alu::SubU32, "%r_q_shift", [vreg_op("%r_seq_kv"), vreg_op("%r_seq_q")]));
    let sources = needs_key_tables && spec.surface.cache.is_some_and(|cache| cache.sources);
    if needs_key_tables && let Some(cache) = spec.surface.cache {
        if cache.pages.is_some() {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_batch"), vreg_op("%r_table_cols")]));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_sf", [vreg_op("%rd_sf"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_pages", [vreg_op("%rd_pages_base"), vreg_op("%rd_sf")]));
        }
        if cache.sources {
            body.emit(Line::scalar(Alu::MinU32, "%r_kv_batch", [vreg_op("%r_pf_src"), vreg_op("%r_pool_rows")]));
        }
    }
    // Overflow-free guard: `%r_batch < %r_batch_total`, so `(%r_batch_total - %r_batch) > %r_batch_stride`
    // iff `%r_batch + %r_batch_stride < %r_batch_total`.
    body.emit(Line::scalar(Alu::SubU32, "%r_pf_rem", [vreg_op("%r_batch_total"), vreg_op("%r_batch")]));
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_pf_batch", [vreg_op("%r_pf_rem"), vreg_op("%r_batch_stride")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_batch_next", [vreg_op("%r_batch"), vreg_op("%r_batch_stride")]));
    emit_persistent_batch_load_prefetched(body, "%r_batch_next", sources);
}

pub(crate) fn emit_surface_setup<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec) {
    emit_consumer_surface_setup(body, spec);
    emit_span_pointers(body, spec);
    if spec.surface.cache.is_some() {
        // The row's keys, none below 0 and at most what the cache holds; its queries are the last of them.
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_sf_ptr".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_kv_lens".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_batch"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr"), vreg_op("%rd_sf")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_q_shift".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
        body.emit(Line::scalar(Alu::MaxS32, "%r_q_shift", [vreg_op("%r_q_shift"), imm(0)]));
        body.emit(Line::scalar(Alu::MinU32, "%r_seq_kv", [vreg_op("%r_seq_kv"), vreg_op("%r_q_shift")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_q_shift", [vreg_op("%r_seq_kv"), vreg_op("%r_seq_q")]));
    }
}

/// The coordinates of the rows of a tile of keys from key `row` on, in a forward's tensor map of keys or values,
/// reading a paged cache's physical page from `page` and within-page row from `within`.
pub(crate) fn key_tile_rows_placed<'a>(
    spec: &AttentionCodegenSpec,
    row: &'a str,
    page: &'a str,
    within: &'a str,
) -> TileRows<'a> {
    match spec.surface.cache {
        Some(KeyCache { pages: Some(Pages { head_major: true, .. }), .. }) => {
            TileRows::Pages { row: within, page, head: "%r_kv_head" }
        }
        Some(KeyCache { pages: Some(_), .. }) => TileRows::Tokens { head: "%r_kv_head", row: within, batch: page },
        Some(KeyCache { sources: true, .. }) => match spec.surface.layout {
            AttentionLayout::Bshd => TileRows::Tokens { head: "%r_kv_head", row, batch: "%r_kv_batch" },
            AttentionLayout::Bhsd => TileRows::Heads { row, bh: "%r_kv_batch" },
        },
        _ => tile_rows(spec, row, "%r_bid_kv", "%r_kv_head"),
    }
}

/// Keys a forward's tensor map loads at once: a page's where a tile of keys takes several, else the tile.
pub(crate) fn keys_a_load(spec: &AttentionCodegenSpec, tile: u32) -> u32 {
    match spec.surface.cache {
        Some(KeyCache { pages: Some(pages), .. }) => tile.min(pages.size),
        _ => tile,
    }
}

/// Splits key index `kv` into logical page index `page_dst` and within-page offset `%r_kv_in`.
fn emit_page_divmod(body: &mut Vec<String>, size: u32, kv: &str, page_dst: &str) {
    if size.is_power_of_two() {
        body.emit(Line::scalar(Alu::ShrU32, page_dst, [vreg_op(kv), imm(size.trailing_zeros() as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_kv_in", [vreg_op(kv), imm((size - 1) as u64)]));
    } else {
        body.emit(Line::scalar(Alu::DivU32, page_dst, [vreg_op(kv), imm(size as u64)]));
        body.emit(Line::scalar(Alu::RemU32, "%r_kv_in", [vreg_op(kv), imm(size as u64)]));
    }
}

/// Emits where the keys from key `kv` on lie in a pool of pages, for `key_tile_rows_placed` and `emit_key_row_address`:
/// the page's place in the pool (`%r_kv_page`) from the table, and the key's within it (`%r_kv_in`).
pub(crate) fn emit_key_place(body: &mut Vec<String>, spec: &AttentionCodegenSpec, kv: &str) {
    let Some(KeyCache { pages: Some(pages), .. }) = spec.surface.cache else {
        return;
    };
    emit_page_divmod(body, pages.size, kv, "%r_kv_page");
    // A tile past the row's keys may reach past its table, whose last entry stands in (its keys stay hidden).
    body.emit(Line::scalar(Alu::MinU32, "%r_kv_page", [vreg_op("%r_kv_page"), vreg_op("%r_table_last")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_kv_page"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_pages"), vreg_op("%rd_sf")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_kv_page".into()], addr: ins::Addr::from("%rd_sf") }));
}

/// Initializes the same-page cache (`%r_kv_pidx_cur` sentinel and `%r_kv_page`) before a paged tile loop.
pub(crate) fn emit_key_place_cached_init(body: &mut Vec<String>) {
    body.emit(Line::scalar(Alu::MovU32, "%r_kv_pidx_cur", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_kv_page", [imm(0)]));
}

/// Places key `kv` in a multi-tile-per-page pool (`pages.size > block_kv`), carrying `%r_kv_page` across
/// consecutive tiles inside the same clamped page so only page crossings hit global memory.
pub(crate) fn emit_key_place_cached(body: &mut Vec<String>, spec: &AttentionCodegenSpec, kv: &str) {
    let Some(KeyCache { pages: Some(pages), .. }) = spec.surface.cache else {
        return;
    };
    emit_page_divmod(body, pages.size, kv, "%r_kv_pidx");
    body.emit(Line::scalar(Alu::MinU32, "%r_kv_pidx", [vreg_op("%r_kv_pidx"), vreg_op("%r_table_last")]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_pg_miss", [vreg_op("%r_kv_pidx"), vreg_op("%r_kv_pidx_cur")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_kv_pidx"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_pages"), vreg_op("%rd_sf")]));
    body.emit(Line::guarded("%p_pg_miss", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_kv_page".into()], addr: ins::Addr::from("%rd_sf") }));
    body.emit(Line::scalar(Alu::MovU32, "%r_kv_pidx_cur", [vreg_op("%r_kv_pidx")]));
}

/// Typed page offset relative to `%r_kv_pidx` for [`emit_key_place_page_offset`].
#[derive(Clone, Copy)]
pub(crate) enum PageOffset<'a> {
    Imm(u32),
    Reg(&'a str),
}

/// Loads clamped page-table entry `min(%r_kv_pidx + page_off, %r_table_last)` into `dst` (after
/// `emit_page_divmod` initialized `%r_kv_pidx` and `%r_kv_in`).
pub(crate) fn emit_key_place_page_offset(body: &mut Vec<String>, page_off: PageOffset<'_>, dst: &str) {
    match page_off {
        PageOffset::Imm(0) => body.emit(Line::scalar(Alu::MinU32, dst, [vreg_op("%r_kv_pidx"), vreg_op("%r_table_last")])),
        PageOffset::Imm(off) => body.emit_all([
            Line::scalar(Alu::AddU32, dst, [vreg_op("%r_kv_pidx"), imm(off as u64)]),
            Line::scalar(Alu::MinU32, dst, [vreg_op(dst), vreg_op("%r_table_last")]),
        ]),
        PageOffset::Reg(reg) => body.emit_all([
            Line::scalar(Alu::AddU32, dst, [vreg_op("%r_kv_pidx"), vreg_op(reg)]),
            Line::scalar(Alu::MinU32, dst, [vreg_op(dst), vreg_op("%r_table_last")]),
        ]),
    }
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(dst), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_pages"), vreg_op("%rd_sf")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec![dst.into()], addr: ins::Addr::from("%rd_sf") }));
}

/// Batch-prefetches `prefetched` (`>= 1`) consecutive clamped page-table entries starting at key `kv` into
/// `%r_kv_pg0..prefetched`, computing `%r_kv_pidx` and `%r_kv_in` once (`(kv + p * page_size) % page_size == kv % page_size`).
pub(crate) fn emit_key_place_pages_batch(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    kv: &str,
    prefetched: u32,
) {
    let Some(KeyCache { pages: Some(pages), .. }) = spec.surface.cache else {
        return;
    };
    emit_page_divmod(body, pages.size, kv, "%r_kv_pidx");
    for page in 0..prefetched {
        emit_key_place_page_offset(body, PageOffset::Imm(page), &format!("%r_kv_pg{page}"));
    }
}

/// Emits `dst = base + (row of key `kv`) * row_bytes` for the keys or values a forward reads, which a cache lays out
/// as `emit_key_place` finds (run first for `kv`): its page and offset in a pool of `%r_pool_pages`, or its row.
pub(crate) fn emit_key_row_address(body: &mut Vec<String>, spec: &AttentionCodegenSpec, dst: &str, base: &str, kv: &str, row_bytes: u32) {
    let kv_heads = spec.kv_heads();
    match spec.surface.cache {
        Some(KeyCache { pages: Some(pages), .. }) => {
            if pages.head_major {
                body.emit(Line::scalar(Alu::MulWideU32, dst, [vreg_op("%r_kv_head"), vreg_op("%r_pool_pages")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op("%r_kv_page")]));
                body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
                body.emit(Line::scalar(Alu::MulLoU64, dst, [vreg_op(dst), imm(pages.size as u64)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op("%r_kv_in")]));
                body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
            } else {
                body.emit(Line::scalar(Alu::MulWideU32, dst, [vreg_op("%r_kv_page"), imm(pages.size as u64)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op("%r_kv_in")]));
                body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
                body.emit(Line::scalar(Alu::MulLoU64, dst, [vreg_op(dst), imm(kv_heads as u64)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op("%r_kv_head")]));
                body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
            }
            body.emit(Line::scalar(Alu::MulLoU64, dst, [vreg_op(dst), imm(row_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op(base)]));
        }
        Some(KeyCache { sources: true, .. }) => {
            // The row the batch row reads in place of its own (of `[BH, S, D]`, its head's).
            body.emit(Line::scalar(Alu::MulWideU32, dst, [vreg_op("%r_kv_batch"), vreg_op("%r_kv_reach")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op(kv)]));
            body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
            if spec.surface.layout == AttentionLayout::Bshd {
                body.emit(Line::scalar(Alu::MulLoU64, dst, [vreg_op(dst), imm(kv_heads as u64)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf", [vreg_op("%r_kv_head")]));
                body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
            }
            body.emit(Line::scalar(Alu::MulLoU64, dst, [vreg_op(dst), imm(row_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op(base)]));
        }
        Some(KeyCache { .. }) => {
            emit_row_address(body, spec, Side::Key, dst, base, (kv, "%r_kv_reach"), ("%r_bid_kv", "%r_kv_head"), row_bytes)
        }
        None => emit_row_address(body, spec, Side::Key, dst, base, (kv, "%r_seq_kv"), ("%r_bid_kv", "%r_kv_head"), row_bytes),
    }
}

/// Emits the dropout's word of row slot `slot` (`row`, of batch row `%r_batch`) into `%r_drop_w{slot}`: the seed's part
/// hashed with the places of its batch row, head and query, in turn. A row past the queries reads the first query's
/// place, and weighs nothing.
fn emit_drop_row(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, row: &QueryRow) {
    let q_tok = row.tok.as_str();
    let Some(dropout) = spec.surface.dropout else {
        return;
    };
    let word = format!("%r_drop_w{slot}");
    body.emit(Line::scalar(Alu::MovU32, &word, [vreg_op("%r_drop_seed")]));
    let hash = |body: &mut Vec<String>, place: &str| {
        body.emit(Line::scalar(Alu::XorB32, &word, [vreg_op(&word), vreg_op(place)]));
        super::super::emit_fmix32(body, &word, "%r_drop_h");
    };
    for (index, places) in [("%r_batch", "%rd_drop_rows"), (row.head.as_str(), "%rd_drop_heads")] {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(index), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op(places), vreg_op("%rd_sf")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_drop_t".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
        hash(body, "%r_drop_t");
    }
    if dropout.queries {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_drop", [vreg_op(q_tok), vreg_op("%r_seq_q")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_drop_t", [vreg_op(q_tok), imm(0), vreg_op("%p_drop")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_drop_t"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_drop_queries"), vreg_op("%rd_sf")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_drop_t".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
        hash(body, "%r_drop_t");
    } else {
        hash(body, q_tok);
    }
}

/// Emits the dropout's weight of row slot `slot` and key `kv_tok` into `%f_drop`: `scale` for a key it keeps, 0 for one
/// it drops. A key past the keys reads the first key's place; its probability is 0 either way.
pub(crate) fn emit_drop(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, kv_tok: &str) {
    let Some(dropout) = spec.surface.dropout else {
        return;
    };
    if dropout.keys {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_drop", [vreg_op(kv_tok), vreg_op("%r_seq_kv")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_drop_t", [vreg_op(kv_tok), imm(0), vreg_op("%p_drop")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_drop_t"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_drop_keys"), vreg_op("%rd_sf")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_drop_t".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
        body.emit(Line::scalar(Alu::XorB32, "%r_drop_t", [vreg_op(&format!("%r_drop_w{slot}")), vreg_op("%r_drop_t")]));
    } else {
        body.emit(Line::scalar(Alu::XorB32, "%r_drop_t", [vreg_op(&format!("%r_drop_w{slot}")), vreg_op(kv_tok)]));
    }
    super::super::emit_fmix32(body, "%r_drop_t", "%r_drop_h");
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_drop", [vreg_op("%r_drop_t"), imm((dropout.keep_above) as u64)]));
    body.emit(Line::scalar(Alu::SelpF32, "%f_drop", [ins::Operand::Imm(ins::Imm::F32(dropout.scale)), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_drop")]));
}

/// Materializes only `[span_start, span_end)` (and optional doc-id) row pointers, without key-bit
/// pointers, so warp-specialized prologues that compute tile counts before role dispatch do not
/// keep `%rd_sf_bits` / `%r_sf_words` live in non-bitmask warps.
pub(crate) fn emit_span_bound_pointers<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec) {
    let Some(spans) = spec.surface.spans else {
        return;
    };
    let at_row = |body: &mut B, dst: &str, param: &str, seq: &str, elems: u32| {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![dst.into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, dst, [vreg_op(dst)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_batch"), vreg_op(seq)]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_sf", [vreg_op("%rd_sf"), imm((4 * elems) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_sf")]));
    };
    at_row(body, "%rd_sf_start", "ptr_span_start", "%r_seq_q", spans.runs);
    at_row(body, "%rd_sf_end", "ptr_span_end", "%r_seq_q", spans.runs);
    if spans.ids {
        at_row(body, "%rd_sf_qids", "ptr_query_ids", "%r_seq_q", 1);
        emit_key_ids_pointer(body, spec);
    }
}

/// Materializes `%r_sf_words` and `%rd_sf_bits` for `spans.bits` (the key-bitmask word count and
/// batch-row base pointer).
pub(crate) fn emit_span_bit_pointers<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec) {
    if !spec.surface.spans.is_some_and(|s| s.bits) {
        return;
    }
    // A row's words (`key_words`: `bits.shape[1]`). A batch row's, `words * Sq`,
    // pass 2^32 at long sequences: the offset is worked in 64 bits.
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_sf_words".into()], addr: ins::Addr { base: ins::Operand::Symbol("key_words".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_sf_bits".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_key_bits".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_sf_bits", [vreg_op("%rd_sf_bits")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_sf_words"), vreg_op("%r_seq_q")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf_ptr", [vreg_op("%r_batch")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_sf", [vreg_op("%rd_sf"), vreg_op("%rd_sf_ptr")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_sf", [vreg_op("%rd_sf"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sf_bits", [vreg_op("%rd_sf_bits"), vreg_op("%rd_sf")]));
}

/// Emits the pointers that the spans read, at batch row `%r_batch`: `%rd_sf_start` and `%rd_sf_end` at its first query,
/// `%rd_sf_qids` and `%rd_sf_kids` at its first query and key, `%rd_sf_bits` at its first word; `%r_sf_words` words a
/// row, and `%r_sf_kv_last`, the last key.
pub(crate) fn emit_span_pointers<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec) {
    emit_span_bound_pointers(body, spec);
    emit_span_bit_pointers(body, spec);
}

/// Materializes `%rd_sf_kids` (batch row's `ptr_key_ids`) and `%r_sf_kv_last` (`%r_seq_kv - 1`),
/// allowing callers under tight register pressure (e.g., Hopper `D=256` `split_grads` backward) to keep
/// those 3 registers dead across WGMMA stages and rematerialize once per tile before softmax.
pub(crate) fn emit_key_ids_pointer<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec) {
    if !spec.surface.spans.is_some_and(|spans| spans.ids) {
        return;
    }
    if !spec.varying_key_ids() {
        let row = if spec.surface.key_id_heads.unwrap_or(1) == 1 {
            "%r_batch"
        } else if spec.walks_keys() {
            "%r_bid_bh"
        } else if spec.bwd_gqa_splits() > 1 {
            "%r_bid_dkv"
        } else {
            "%r_bid_kv"
        };
        emit_id_plane(body, "%rd_sf_kids", row);
    }
    body.emit(Line::scalar(Alu::SubU32, "%r_sf_kv_last", [vreg_op("%r_seq_kv"), imm(1)]));
}

fn emit_id_plane<B: crate::codegen::inst::EmitPtx>(body: &mut B, dest: &str, row: &str) {
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![dest.into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_key_ids".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, dest, [vreg_op(dest)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(row), vreg_op("%r_seq_kv")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_sf", [vreg_op("%rd_sf"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, dest, [vreg_op(dest), vreg_op("%rd_sf")]));
}

/// Emits the spans of row `q_tok` into slot `slot`: its runs `%r_sf_lo{slot}_{r}..%r_sf_hi{slot}_{r}`, its id and its
/// bits' address. A row past the queries sees no key.
pub(crate) fn emit_span_row<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec, slot: &str, q_tok: &str, tag: &str) {
    let Some(spans) = spec.surface.spans else {
        return;
    };
    for r in 0..spans.runs {
        body.emit(Line::scalar(Alu::MovU32, &format!("%r_sf_lo{slot}_{r}"), [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, &format!("%r_sf_hi{slot}_{r}"), [imm(0)]));
    }
    // A row past the queries reads the first row's bits, which its empty runs leave unread.
    if spans.ids {
        if spec.varying_key_ids() {
            if spec.packed_heads > 1 {
                emit_id_plane(body, &format!("%rd_sf_kids{slot}"), &query_row(spec, slot).bh);
            } else if slot == "0" {
                emit_id_plane(body, "%rd_sf_kids", "%r_bid_bh");
            }
        }
        body.emit(Line::scalar(Alu::MovU32, &format!("%r_sf_id{slot}"), [imm(0)]));
    }
    if spans.bits {
        body.emit(Line::scalar(Alu::MovU64, &format!("%rd_sf_bits{slot}"), [vreg_op("%rd_sf_bits")]));
    }
    // Materialize `ptr_span_start`, `ptr_span_end`, and `ptr_query_ids` on demand from kernel params so
    // those three 64-bit pointers (6 registers) are not held live across the main WGMMA / halves loop.
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_sf", [vreg_op(q_tok), vreg_op("%r_seq_q")]));
    body.emit(Line::guarded("%p_sf", true, Typed::Bra { target: format!("L_SF_ROW_{tag}") }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_batch"), vreg_op("%r_seq_q")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf_ptr", [vreg_op(q_tok)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_sf"), vreg_op("%rd_sf_ptr")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_sf", [vreg_op("%rd_sf"), imm((4 * spans.runs) as u64)]));
    for (bank, param) in [("lo", "ptr_span_start"), ("hi", "ptr_span_end")] {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_sf_ptr".into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr"), vreg_op("%rd_sf")]));
        for r in 0..spans.runs {
            // Bounds below the first key are the first key's, so that keys compare with them unsigned.
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec![format!("%r_sf_{bank}{slot}_{r}").into()], addr: ins::Addr { base: vreg_op("%rd_sf_ptr"), offset: (4 * r) as i64 } }));
            body.emit(Line::scalar(Alu::MaxS32, &format!("%r_sf_{bank}{slot}_{r}"), [vreg_op(&format!("%r_sf_{bank}{slot}_{r}")), imm(0)]));
        }
    }
    if spans.ids {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_batch"), vreg_op("%r_seq_q")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf_ptr", [vreg_op(q_tok)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_sf"), vreg_op("%rd_sf_ptr")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_sf", [vreg_op("%rd_sf"), imm(2)]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_sf_ptr".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_query_ids".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr"), vreg_op("%rd_sf")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec![format!("%r_sf_id{slot}").into()], addr: ins::Addr::from("%rd_sf_ptr") }));
    }
    if spans.bits {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(q_tok), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, &format!("%rd_sf_bits{slot}"), [vreg_op("%rd_sf_bits"), vreg_op("%rd_sf")]));
    }
    body.emit(Line::Label(format!("L_SF_ROW_{tag}")));
}

/// Emits the bits of slot `slot`'s row over `words` 32-key words from `kv0` on, as `%r_sf_m{slot}_{j}`,
/// shifted right by `col` where a thread's columns start there. A word past the row's holds no key.
pub(crate) fn emit_span_bits_words<B: crate::codegen::inst::EmitPtx>(
    body: &mut B,
    spec: &AttentionCodegenSpec,
    slot: &str,
    kv0: &str,
    col: Option<&str>,
    words: u32,
) {
    let Some(spans) = spec.surface.spans else {
        return;
    };
    if !spans.bits {
        return;
    }
    body.emit(Line::scalar(Alu::ShrU32, "%r_sf_word0", [vreg_op(kv0), imm(5)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_sf_shift", [vreg_op(kv0), imm(31)]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_sf0", [vreg_op("%r_sf_shift"), imm(0)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_sf_word0"), vreg_op("%r_seq_q")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_sf", [vreg_op("%rd_sf"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op(&format!("%rd_sf_bits{slot}")), vreg_op("%rd_sf")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_seq_q"), imm(4)]));
    for j in 0..=words {
        body.emit(Line::scalar(Alu::MovU32, &format!("%r_sf_v{j}"), [imm(0)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_t", [vreg_op("%r_sf_word0"), imm(j as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sf", [vreg_op("%r_sf_t"), vreg_op("%r_sf_words")]));
        if j == words {
            // Trailing overlap word is unused when `kv0` is 32-aligned (`%r_sf_shift == 0`).
            body.emit(Line::scalar(Alu::AndPred, "%p_sf", [vreg_op("%p_sf"), vreg_op("%p_sf0")]));
        }
        body.emit(Line::guarded("%p_sf", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec![format!("%r_sf_v{j}").into()], addr: ins::Addr::from("%rd_sf_ptr") }));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr"), vreg_op("%rd_sf")]));
    }
    for j in 0..words {
        body.emit(Line::scalar(Alu::ShfRB32, &format!("%r_sf_m{slot}_{j}"), [vreg_op(&format!("%r_sf_v{j}")), vreg_op(&format!("%r_sf_v{}", j + 1)), vreg_op("%r_sf_shift")]));
        if let Some(col) = col {
            body.emit(Line::scalar(Alu::ShrU32, &format!("%r_sf_m{slot}_{j}"), [vreg_op(&format!("%r_sf_m{slot}_{j}")), vreg_op(col)]));
        }
    }
}

/// Emits the bits of slot `slot`'s row over the tile of keys from `kv0` on, as `bit_words` masks
/// `%r_sf_m{slot}_{j}` of 32 keys from `kv0 + 32 j` on, shifted right by `col` where a thread's columns start there. A
/// word past the row's holds no key.
pub(crate) fn emit_span_bits<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec, slot: &str, kv0: &str, col: Option<&str>) {
    emit_span_bits_words(body, spec, slot, kv0, col, spec.bit_words());
}

/// `dst = rb * Hb + hb`, the bias operand's row of batch row `%r_batch` and query head `head`: each its own where the
/// operand has its own batch rows (`rows`) or heads (`heads`), and the shared one otherwise.
fn emit_bias_head(body: &mut Vec<String>, spec: &AttentionCodegenSpec, dst: &str, (rows, heads): (bool, bool), head: &str) {
    match (rows, heads) {
        (false, false) => body.emit(Line::scalar(Alu::MovU32, dst, [imm(0)])),
        (false, true) => body.emit(Line::scalar(Alu::MovU32, dst, [vreg_op(head)])),
        (true, false) => body.emit(Line::scalar(Alu::MovU32, dst, [vreg_op("%r_batch")])),
        (true, true) => body.emit(Line::scalar(Alu::MadLoU32, dst, [vreg_op("%r_batch"), imm(spec.surface.heads as u64), vreg_op(head)])),
    }
}

/// The register of the pointer to row slot `slot`'s terms of its keys (a key's bias, a separable bias's columns): the
/// CTA's one where its rows share a head, each slot's where a tile packs heads.
fn key_terms(spec: &AttentionCodegenSpec, slot: &str) -> String {
    if spec.packed_heads > 1 { format!("%rd_bias_k{slot}") } else { "%rd_bias_k".into() }
}

/// The register of the keys an operand along a row's keys lays out: a cache's whole reach (`%r_kv_reach`), each batch
/// row walking its own keys of it, and the call's keys otherwise.
pub(crate) fn key_extent(spec: &AttentionCodegenSpec) -> &'static str {
    if spec.surface.cache.is_some() { "%r_kv_reach" } else { "%r_seq_kv" }
}

/// Emits what a row reads once, for row slot `slot` (`query_row`, of batch row `%r_batch`): its dropout's word
/// ([`emit_drop_row`]) and what its bias reads: the pointer to the terms of its keys (`key_terms`, a key's or a separable
/// bias's columns), its own row of a dense bias or a band (`%rd_bias_row{slot}`, with `%p_bias_q{slot}` whether the
/// query exists), its term of a separable bias (`%f_bias_row{slot}`) and its band's origin (`%r_bias_o{slot}`).
pub(crate) fn emit_row_terms(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str) {
    let row = query_row(spec, slot);
    let (q_tok, head) = (row.tok.as_str(), row.head.as_str());
    emit_drop_row(body, spec, slot, &row);
    emit_scale_row(body, spec, slot, &row);
    let Some(bias) = spec.surface.bias else {
        return;
    };
    // `dst = base + (index * extent + at) * elems * elem_bytes`, all in 64 bits.
    let address_bytes =
        |body: &mut Vec<String>, dst: &str, base: &str, (index, extent): (&str, ins::Operand), at: Option<&str>, elems: u32, elem_bytes: u32| {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(index), extent]));
            if let Some(at) = at {
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf_ptr", [vreg_op(&at)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_sf"), vreg_op("%rd_sf_ptr")]));
            }
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_sf", [vreg_op("%rd_sf"), imm(u64::from(elem_bytes) * u64::from(elems))]));
            body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(base), vreg_op("%rd_sf")]));
        };
    let address =
        |body: &mut Vec<String>, dst: &str, base: &str, (index, extent): (&str, &str), at: Option<&str>, elems: u32| {
            address_bytes(body, dst, base, (index, vreg_op(extent)), at, elems, 4);
        };
    // `dst = base + ((index * Sq + %r_bias_q) * keys) * 4`: a dense bias's row of row `index` of the operand.
    let dense_row = |body: &mut Vec<String>, dst: &str, base: &str, keys: &str| {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_bias_c"), vreg_op("%r_seq_q")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf_ptr", [vreg_op("%r_bias_q")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_sf"), vreg_op("%rd_sf_ptr")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf_ptr", [vreg_op(keys)]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_sf", [vreg_op("%rd_sf"), vreg_op("%rd_sf_ptr")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_sf", [vreg_op("%rd_sf"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(base), vreg_op("%rd_sf")]));
    };
    // The terms of the keys are a slot's own where a tile packs heads, the CTA's once otherwise.
    let own_keys = slot == "0" || spec.packed_heads > 1;
    let keys = key_extent(spec);
    match bias {
        Bias::Key { rows, heads } => {
            if own_keys {
                emit_bias_head(body, spec, "%r_bias_c", (rows, heads), head);
                address(body, &key_terms(spec, slot), "%rd_bias", ("%r_bias_c", keys), None, 1);
            }
        }
        Bias::Separable => {
            emit_bias_head(body, spec, "%r_bias_c", (true, true), head);
            if own_keys {
                address(body, &key_terms(spec, slot), "%rd_bias_aux", ("%r_bias_c", keys), None, 1);
            }
            address(body, "%rd_sf_ptr", "%rd_bias", ("%r_bias_c", "%r_seq_q"), Some(q_tok), 1);
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_bias_row{slot}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_bias", [vreg_op(q_tok), vreg_op("%r_seq_q")]));
            body.emit(Line::guarded("%p_bias", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_bias_row{slot}").into()], addr: ins::Addr::from("%rd_sf_ptr") }));
        }
        Bias::Dense { rows, heads } => {
            emit_bias_head(body, spec, "%r_bias_c", (rows, heads), head);
            // A row past the queries reads nothing; its pointer is the first row's. A row is `Skv` terms long, a cache's
            // reach.
            body.emit(Line::scalar(Alu::SetpLtU32, &format!("%p_bias_q{slot}"), [vreg_op(q_tok), vreg_op("%r_seq_q")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_bias_q", [vreg_op(q_tok), imm(0), vreg_op(&format!("%p_bias_q{slot}"))]));
            dense_row(body, &format!("%rd_bias_row{slot}"), "%rd_bias", keys);
        }
        Bias::Band { width, rows, heads, queries, origin_rows, bf16 } => {
            body.emit(Line::scalar(Alu::SetpLtU32, &format!("%p_bias_q{slot}"), [vreg_op(q_tok), vreg_op("%r_seq_q")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_bias_q", [vreg_op(q_tok), imm(0), vreg_op(&format!("%p_bias_q{slot}"))]));
            // The origin of the row's band.
            emit_bias_head(body, spec, "%r_bias_c", (origin_rows, false), head);
            address(body, "%rd_sf_ptr", "%rd_bias_aux", ("%r_bias_c", "%r_seq_q"), Some("%r_bias_q"), 1);
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec![format!("%r_bias_o{slot}").into()], addr: ins::Addr::from("%rd_sf_ptr") }));
            // Its terms: of its own query, or of the one query all share (`2 * width` bytes when `bf16`).
            let elem_bytes = if bf16 { 2 } else { 4 };
            emit_bias_head(body, spec, "%r_bias_c", (rows, heads), head);
            if queries {
                address_bytes(body, &format!("%rd_bias_row{slot}"), "%rd_bias", ("%r_bias_c", vreg_op("%r_seq_q")), Some("%r_bias_q"), width, elem_bytes);
            } else {
                address_bytes(body, &format!("%rd_bias_row{slot}"), "%rd_bias", ("%r_bias_c", imm(1)), None, width, elem_bytes);
            }
        }
    }
    if !spec.surface.bias_grads {
        return;
    }
    if spec.surface.gathers_bias_grads() {
        // The row's part goes to the row of the scratch of its batch row and query head, laid out as the bias's terms
        // (`AttentionSurface::gathers_bias_grads`).
        emit_bias_head(body, spec, "%r_bias_c", (true, true), head);
        let row = format!("%rd_dbias_row{slot}");
        match bias {
            Bias::Key { .. } => {
                if own_keys {
                    address(body, "%rd_dbias_k", "%rd_dbias", ("%r_bias_c", keys), None, 1);
                }
            }
            Bias::Dense { .. } => dense_row(body, &row, "%rd_dbias", keys),
            Bias::Band { width, queries: true, .. } => {
                address(body, &row, "%rd_dbias", ("%r_bias_c", "%r_seq_q"), Some("%r_bias_q"), width);
            }
            Bias::Band { width, queries: false, .. } => {
                if !spec.walks_keys() {
                    body.emit(Line::scalar(Alu::AddU32, "%r_bd_c", [vreg_op("%r_seq_kv"), imm((spec.block_kv - 1) as u64)]));
                    body.emit(Line::scalar(Alu::DivU32, "%r_bd_c", [vreg_op("%r_bd_c"), imm(spec.block_kv as u64)]));
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_bd_c", [vreg_op("%r_bias_c"), vreg_op("%r_bd_c"), vreg_op("%r_bid_kv_blk")]));
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_bd_c"), imm(4 * u64::from(width))]));
                    body.emit(Line::scalar(Alu::AddU64, &row, [vreg_op("%rd_dbias"), vreg_op("%rd_sf")]));
                }
            }
            Bias::Separable => unreachable!("a separable bias's terms are each batch row's and head's own"),
        }
        // `%rd_sf` holds the row's bytes from the scratch's start, whose phase `emit_bias_grad_points` takes.
        if matches!(bias, Bias::Dense { .. } | Bias::Band { queries: true, .. }) {
            body.emit(Line::scalar(Alu::CvtU32U64, &format!("%r_dbias_ph{slot}"), [vreg_op("%rd_sf")]));
            body.emit(Line::scalar(Alu::ShrU32, &format!("%r_dbias_ph{slot}"), [vreg_op(&format!("%r_dbias_ph{slot}")), imm(2)]));
        }
        return;
    }
    // The gradient lies as the bias does: each of its pointers at the bias's offset.
    let moved = |body: &mut Vec<String>, dst: &str, (at, from): (&str, &str), to: &str| {
        body.emit(Line::scalar(Alu::SubU64, "%rd_sf", [vreg_op(&at), vreg_op(&from)]));
        body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(to), vreg_op("%rd_sf")]));
    };
    // A backward's rows share a head: its terms of the keys are the CTA's.
    match bias {
        Bias::Key { .. } if own_keys => moved(body, "%rd_dbias_k", ("%rd_bias_k", "%rd_bias"), "%rd_dbias"),
        Bias::Key { .. } => {}
        Bias::Separable => {
            if own_keys {
                moved(body, "%rd_dbias_k", ("%rd_bias_k", "%rd_bias_aux"), "%rd_dbias_aux");
            }
            // `%rd_sf_ptr` still holds the row's term's address.
            moved(body, &format!("%rd_dbias_q{slot}"), ("%rd_sf_ptr", "%rd_bias"), "%rd_dbias");
        }
        Bias::Dense { .. } | Bias::Band { .. } => {
            moved(body, &format!("%rd_dbias_row{slot}"), (&format!("%rd_bias_row{slot}"), "%rd_bias"), "%rd_dbias");
        }
    }
}

/// The register of the pointer to row slot `slot`'s scales of its keys (`[B * H, Skv]`, of its head): the CTA's one where
/// its rows share a head, each slot's where a tile packs heads.
fn key_scales(spec: &AttentionCodegenSpec, slot: &str) -> String {
    if spec.packed_heads > 1 { format!("%rd_ks{slot}") } else { "%rd_ks".into() }
}

/// Emits a quantized call's scales of row slot `slot` (`row`, of head `b * H + h` in both layouts): its query's into
/// `%f_qs{slot}`, 0 past the queries, and the pointer to its head's keys' (`key_scales`): once, or each slot's where a tile
/// packs heads.
fn emit_scale_row(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, row: &QueryRow) {
    let q_tok = row.tok.as_str();
    if spec.surface.query_scales {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(&row.bh), vreg_op("%r_seq_q")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf_ptr", [vreg_op(q_tok)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_sf"), vreg_op("%rd_sf_ptr")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_sf", [vreg_op("%rd_sf"), imm(2)]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_sf_ptr".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_query_scales".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr"), vreg_op("%rd_sf")]));
        body.emit(Line::scalar(Alu::MovF32, &format!("%f_qs{slot}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sc", [vreg_op(q_tok), vreg_op("%r_seq_q")]));
        body.emit(Line::guarded("%p_sc", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_qs{slot}").into()], addr: ins::Addr::from("%rd_sf_ptr") }));
    }
    if spec.surface.key_scales && (slot == "0" || spec.packed_heads > 1) {
        let ks = key_scales(spec, slot);
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(&row.bh), vreg_op(&key_extent(spec))]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_sf", [vreg_op("%rd_sf"), imm(2)]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![ks.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_key_scales".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, &ks, [vreg_op(&ks)]));
        body.emit(Line::scalar(Alu::AddU64, &ks, [vreg_op(&ks), vreg_op("%rd_sf")]));
    }
}

/// Emits key `kv_tok`'s scale into `%f_ks`, 0 past the keys, where a quantized call scales its keys, from row slot
/// `slot`'s pointer to its head's (`key_scales`).
fn emit_key_scale_of(body: &mut Vec<String>, spec: &AttentionCodegenSpec, kv_tok: &str, slot: &str) {
    body.emit(Line::scalar(Alu::MovF32, "%f_ks", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_sc", [vreg_op(kv_tok), vreg_op("%r_seq_kv")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(kv_tok), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op(&key_scales(spec, slot)), vreg_op("%rd_sf")]));
    body.emit(Line::guarded("%p_sc", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_ks".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
}

/// Emits key `kv_tok`'s scale into `%f_ks` for every row of the tile, which share a head unless the tile packs heads
/// (whose rows read their own in `emit_scales`).
pub(crate) fn emit_key_scale(body: &mut Vec<String>, spec: &AttentionCodegenSpec, kv_tok: &str) {
    if spec.surface.key_scales && spec.packed_heads == 1 {
        emit_key_scale_of(body, spec, kv_tok, "0");
    }
}

/// Multiplies score `s` of row slot `slot` and key `kv_tok` by its query's scale and its key's (`emit_key_scale`, or the
/// row's own of a tile of packed heads), before the cap.
pub(crate) fn emit_scales(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, kv_tok: &str, s: &str) {
    if spec.surface.query_scales {
        body.emit(Line::scalar(Alu::MulF32, s, [vreg_op(s), vreg_op(&format!("%f_qs{slot}"))]));
    }
    if spec.surface.key_scales {
        if spec.packed_heads > 1 {
            emit_key_scale_of(body, spec, kv_tok, slot);
        }
        body.emit(Line::scalar(Alu::MulF32, s, [vreg_op(s), vreg_op("%f_ks")]));
    }
}

/// A call that rounds its probabilities walks its keys twice, the first walk finding each row's peak logit. The walk's
/// coordinate `%r_walk` runs over `[%r_kv, %r_kv_end + W)`, `W` the keys' tiles, and a coordinate before `%r_kv_wrap`
/// is the first walk's; this widens `%r_kv_end` to the walk's end. A call that does not round walks `[%r_kv, %r_kv_end)`.
pub(crate) fn emit_double_walk(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    if spec.surface.rounds.is_none() {
        return;
    }
    let block_kv = spec.block_kv;
    body.emit(Line::scalar(Alu::MaxU32, "%r_kv_shift", [vreg_op("%r_kv_end"), vreg_op("%r_kv")]));
    body.emit(Line::scalar(Alu::SubU32, "%r_kv_shift", [vreg_op("%r_kv_shift"), vreg_op("%r_kv")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_kv_shift", [vreg_op("%r_kv_shift"), imm((block_kv - 1) as u64)]));
    body.emit(Line::scalar(Alu::DivU32, "%r_kv_shift", [vreg_op("%r_kv_shift"), imm(block_kv as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_kv_shift", [vreg_op("%r_kv_shift"), imm(block_kv as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_kv_wrap", [vreg_op("%r_kv"), vreg_op("%r_kv_shift")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_kv_end", [vreg_op("%r_kv_end"), vreg_op("%r_kv_shift")]));
}

/// Emits the keys' position `at` of walk coordinate `walk` (`emit_double_walk`), with `%p_peak` where its tile is the
/// first walk's.
pub(crate) fn emit_walk_position(body: &mut Vec<String>, walk: &str, at: &str) {
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_peak", [vreg_op(walk), vreg_op("%r_kv_wrap")]));
    body.emit(Line::scalar(Alu::SelpU32, at, [imm(0), vreg_op("%r_kv_shift"), vreg_op("%p_peak")]));
    body.emit(Line::scalar(Alu::SubU32, at, [vreg_op(walk), vreg_op(at)]));
}

/// Emits `codes = min(round(bound * p), floor(bound))` of probability `p`, in place, where the call rounds them.
pub(crate) fn emit_round_codes(body: &mut Vec<String>, spec: &AttentionCodegenSpec, p: &str) {
    if let Some(rounds) = spec.surface.rounds {
        body.emit(Line::scalar(Alu::MulF32, p, [vreg_op(p), ins::Operand::Imm(ins::Imm::F32(rounds.bound))]));
        body.emit(Line::scalar(Alu::RoundF32, p, [vreg_op(p)]));
        body.emit(Line::scalar(Alu::MinF32, p, [vreg_op(p), ins::Operand::Imm(ins::Imm::F32(rounds.top()))]));
    }
}

/// Whether the bias's gradient sums the logits' gradients of each key over the rows (a key's, a separable bias's
/// columns).
pub(crate) fn bias_sums_columns(spec: &AttentionCodegenSpec) -> bool {
    spec.surface.bias_grads && spec.surface.bias.is_some_and(Bias::grads_sum_columns)
}

/// Whether the bias's gradient sums the logits' gradients of each row over the keys (a separable bias's rows).
pub(crate) fn bias_sums_rows(spec: &AttentionCodegenSpec) -> bool {
    spec.surface.bias_grads && spec.surface.bias == Some(Bias::Separable)
}

/// Adds `g`, the gradient of the logit of row slot `slot` and key `kv_tok` (`P (dP - D)`), into the bias's gradient
/// where each logit has a term of its own: a dense bias's and a band's. A key past the keys or outside the band, and a
/// query past the queries, add nothing.
pub(crate) fn emit_bias_grad_point(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, kv_tok: &str, g: &str) {
    if !spec.surface.bias_grads || spec.surface.orders_band_grads() {
        return;
    }
    let at = match spec.surface.bias {
        Some(Bias::Dense { .. }) => {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_bias", [vreg_op(kv_tok), vreg_op("%r_seq_kv")]));
            kv_tok.to_string()
        }
        Some(Bias::Band { width, .. }) => {
            body.emit(Line::scalar(Alu::SubU32, "%r_bias_c", [vreg_op(kv_tok), vreg_op(&format!("%r_bias_o{slot}"))]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_bias", [vreg_op("%r_bias_c"), imm(width as u64)]));
            "%r_bias_c".to_string()
        }
        _ => return,
    };
    body.emit(Line::scalar(Alu::AndPred, "%p_bias", [vreg_op("%p_bias"), vreg_op(&format!("%p_bias_q{slot}"))]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(&at), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_dbias_at", [vreg_op(&format!("%rd_dbias_row{slot}")), vreg_op("%rd_sf")]));
    body.emit(Line::guarded("%p_bias", false, Typed::RedGlobal { op: ins::RedOp::AddF32, addr: "%rd_dbias_at".into(), src: vec![vreg_op(&g)] }));
}

/// Adds the gradients `g0..g7` of 8 keys from `kv_first` on into a dense bias's or a band's row of row slot `slot`, where
/// a thread holds a row, a chunk of its keys at a time (`first` and `last` of them): 16 bytes at once at each of the
/// row's aligned places, which its phase `h` (`%r_bias_h`, the columns before its first aligned one) fixes for every
/// chunk. The window that straddles two chunks takes the tail of one (`%f_gc`) with the head of the next; the row's first
/// head and last tail go one term at a time, as does a window that a band's edge or the keys' end cuts.
pub(crate) fn emit_bias_grad_points(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    slot: &str,
    kv_first: &str,
    g: &str,
    (first, last): (bool, bool),
) {
    if spec.surface.orders_band_grads() {
        return;
    }
    let (limit, origin) = match spec.surface.bias {
        Some(Bias::Dense { .. }) if spec.surface.bias_grads => (vreg_op("%r_seq_kv"), None),
        Some(Bias::Band { width, .. }) if spec.surface.bias_grads => (imm(width.into()), Some(format!("%r_bias_o{slot}"))),
        _ => return,
    };
    let row = format!("%rd_dbias_row{slot}");
    let in_row = format!("%p_bias_q{slot}");
    // The chunk's first column of the row; a key before a band's first is past its last, unsigned.
    match &origin {
        Some(origin) => body.emit(Line::scalar(Alu::SubU32, "%r_bias_k0", [vreg_op(kv_first), vreg_op(origin)])),
        None => body.emit(Line::scalar(Alu::MovU32, "%r_bias_k0", [vreg_op(kv_first)])),
    }
    if first {
        // The row's first term's place among 16-byte words: of its address, or of a gathered row, of its place in the
        // scratch, whose start aligns them.
        if spec.surface.gathers_bias_grads() {
            body.emit(Line::scalar(Alu::MovU32, "%r_bias_h", [vreg_op(&format!("%r_dbias_ph{slot}"))]));
        } else {
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_bias_h", [vreg_op(&row)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_bias_h", [vreg_op("%r_bias_h"), imm(2)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_bias_h", [vreg_op("%r_bias_h"), vreg_op("%r_bias_k0")]));
        body.emit(Line::scalar(Alu::NegS32, "%r_bias_h", [vreg_op("%r_bias_h")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_bias_h", [vreg_op("%r_bias_h"), imm(3)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_bias_n", [vreg_op("%r_bias_h"), imm(0)]));
        for h in 0..4 {
            body.emit(Line::scalar(Alu::SetpEqU32, &format!("%p_bias_h{h}"), [vreg_op("%r_bias_h"), imm(h)]));
        }
    }
    // `%r_bias_c`, the column `k0 + off`, past the phase where `phased`.
    let column = |body: &mut Vec<String>, off: i32, phased: bool| {
        body.emit(if phased {
            Line::scalar(Alu::AddU32, "%r_bias_c", [vreg_op("%r_bias_k0"), vreg_op("%r_bias_h")])
        } else { Line::scalar(Alu::MovU32, "%r_bias_c", [vreg_op("%r_bias_k0")]) });
        if off != 0 {
            let op = if off > 0 { Alu::AddU32 } else { Alu::SubU32 };
            body.emit(Line::scalar(op, "%r_bias_c", [vreg_op("%r_bias_c"), imm(off.unsigned_abs().into())]));
        }
    };
    let address = |body: &mut Vec<String>| {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_bias_c"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dbias_at", [vreg_op(&row), vreg_op("%rd_sf")]));
    };
    // One term at column `%r_bias_c`, where `guard` holds and the column is the row's.
    let scalar = |body: &mut Vec<String>, term: &str, guard: &str| {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_bias", [vreg_op("%r_bias_c"), limit.clone()]));
        body.emit(Line::scalar(Alu::AndPred, "%p_bias", [vreg_op("%p_bias"), vreg_op(guard)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_bias", [vreg_op("%p_bias"), vreg_op(&in_row)]));
        address(body);
        body.emit(Line::guarded("%p_bias", false, Typed::RedGlobal { op: ins::RedOp::AddF32, addr: "%rd_dbias_at".into(), src: vec![vreg_op(&term)] }));
    };
    // Four terms from column `%r_bias_c` at once where `active` holds and all four are the row's, else each alone.
    let window = |body: &mut Vec<String>, terms: [String; 4], active: &str| {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_bias_v", [vreg_op("%r_bias_c"), limit.clone()]));
        body.emit(Line::scalar(Alu::AndPred, "%p_bias_v", [vreg_op("%p_bias_v"), vreg_op(active)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_bias_v", [vreg_op("%p_bias_v"), vreg_op(&in_row)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_bias_e", [limit.clone(), vreg_op("%r_bias_c")]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_bias", [vreg_op("%r_bias_e"), imm(4)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_bias_v", [vreg_op("%p_bias_v"), vreg_op("%p_bias")]));
        address(body);
        body.emit(Line::guarded("%p_bias_v", false, Typed::RedGlobal { op: ins::RedOp::AddF32, addr: "%rd_dbias_at".into(), src: terms.iter().map(|v| vreg_op(v)).collect() }));
        body.emit(Line::scalar(Alu::NotPred, "%p_bias_s", [vreg_op("%p_bias_v")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_bias_s", [vreg_op("%p_bias_s"), vreg_op(active)]));
        for (k, term) in terms.iter().enumerate() {
            if k > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_bias_c", [vreg_op("%r_bias_c"), imm(1)]));
            }
            scalar(body, term, "%p_bias_s");
        }
    };
    let term = |k: u32| format!("{g}{k}");
    let windowed = || [0, 1, 2, 3].map(|k| format!("%f_gw{k}"));
    // `%f_gw{k}` takes the term that phase `h` puts at place `k` of a window, `at(h)`.
    let pick = |body: &mut Vec<String>, k: u32, at: &dyn Fn(u32) -> String| {
        for h in 0..4 {
            body.emit(Line::guarded(&format!("%p_bias_h{h}"), false, Typed::Scalar {
                op: Alu::MovF32, dst: format!("%f_gw{k}").into(), srcs: vec![vreg_op(&at(h))],
            }));
        }
    };
    if first {
        // The row's head, before its first aligned column: `h` terms.
        body.emit(Line::scalar(Alu::OrPred, "%p_bias_s", [vreg_op("%p_bias_h2"), vreg_op("%p_bias_h3")]));
        for (k, guard) in [(0, "%p_bias_n"), (1, "%p_bias_s"), (2, "%p_bias_h3")] {
            column(body, k, false);
            scalar(body, &term(k as u32), guard);
        }
    } else {
        // The window the chunk before began: its tail (the first `4 - h` places), then this chunk's head.
        for k in 0..4u32 {
            pick(body, k, &|h| if h == 0 || k + h < 4 { format!("%f_gc{}", k.min(2)) } else { term(k + h - 4) });
        }
        column(body, -4, true);
        window(body, windowed(), "%p_bias_n");
    }
    // The chunk's first aligned window, then its second: whole where `h` is 0, else carried into the next chunk.
    for k in 0..4u32 {
        pick(body, k, &|h| term(k + h));
    }
    column(body, 0, true);
    window(body, windowed(), &in_row);
    column(body, 4, true);
    window(body, [term(4), term(5), term(6), term(7)], "%p_bias_h0");
    for h in 1..4u32 {
        for k in 0..4 - h {
            body.emit(Line::guarded(&format!("%p_bias_h{h}"), false, Typed::Scalar {
                op: Alu::MovF32, dst: format!("%f_gc{k}").into(), srcs: vec![vreg_op(&term(h + 4 + k))],
            }));
        }
    }
    if last {
        // The row's tail, past its last aligned window: `4 - h` terms.
        body.emit(Line::scalar(Alu::OrPred, "%p_bias_s", [vreg_op("%p_bias_h1"), vreg_op("%p_bias_h2")]));
        for (k, guard) in [(0, "%p_bias_n"), (1, "%p_bias_s"), (2, "%p_bias_h1")] {
            column(body, 4 + k, true);
            scalar(body, &format!("%f_gc{k}"), guard);
        }
    }
}

/// Lanes whose bits 4, 3 and 2 pick one of eight columns that [`emit_bias_grad_columns`] sums into each fourth lane: the
/// lane `%r_lane` of thread `tid`, which no map of rows need have made.
pub(crate) fn emit_lane_columns(body: &mut Vec<String>, tid: &str) {
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op(tid), imm(31)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_gcol", [vreg_op("%r_lane"), imm(3)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_lead", [vreg_op("%r_gcol"), imm(0)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_gcol", [vreg_op("%r_lane"), imm(2)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_gcol", [vreg_op("%r_gcol"), imm(7)]));
    for bit in [16u32, 8, 4] {
        body.emit(Line::scalar(Alu::AndB32, "%r_gsh_in", [vreg_op("%r_lane"), imm(bit as u64)]));
        body.emit(Line::scalar(Alu::SetpNeU32, &format!("%p_g{bit}"), [vreg_op("%r_gsh_in"), imm(0)]));
    }
}

/// Sums `g0` to `g7` of bank `g`, the logits' gradients of the eight keys from `kv_first` where each lane of the warp
/// holds a row, over the warp's 32 rows: each exchange sends the half of the columns a lane's partner keeps, so a
/// fourth lane ends with column `(lane >> 2) & 7` ([`emit_lane_columns`]), which it adds into the gradient of a key's
/// bias or a separable bias's columns, or keeps in `keep` for a deterministic call to add in order. Leaves `g` spent.
pub(crate) fn emit_bias_grad_columns(body: &mut Vec<String>, kv_first: &str, g: &str, keep: Option<&str>) {
    for (lane, half) in [(16u32, 4u32), (8, 2), (4, 1)] {
        for j in 0..half {
            let (low, high) = (format!("{g}{j}"), format!("{g}{}", j + half));
            body.emit(Line::scalar(Alu::SelpF32, "%f_gsend", [vreg_op(&low), vreg_op(&high), vreg_op(&format!("%p_g{lane}"))]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_gkeep", [vreg_op(&high), vreg_op(&low), vreg_op(&format!("%p_g{lane}"))]));
            body.emit(Line::scalar(Alu::MovB32, "%r_gsh_in", [vreg_op("%f_gsend")]));
            body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%r_gsh_out".into(), src: "%r_gsh_in".into(), lane: imm(lane as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::scalar(Alu::MovB32, "%f_gshfl", [vreg_op("%r_gsh_out")]));
            body.emit(Line::scalar(Alu::AddF32, &low, [vreg_op("%f_gkeep"), vreg_op("%f_gshfl")]));
        }
    }
    let sum = format!("{g}0");
    emit_lane_sum(body, &sum, &[2, 1]);
    if let Some(keep) = keep {
        body.emit(Line::scalar(Alu::MovF32, keep, [vreg_op(&sum)]));
        return;
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_bias_c", [vreg_op(kv_first), vreg_op("%r_gcol")]));
    emit_bias_grad_column(body, "%r_bias_c", &sum, "%p_lead");
}

/// Adds `sum`, the logits' gradients of key `kv_tok` summed over rows, into the gradient of a key's bias or a separable
/// bias's columns, from the threads `lead` names.
pub(crate) fn emit_bias_grad_column(body: &mut Vec<String>, kv_tok: &str, sum: &str, lead: &str) {
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_bias", [vreg_op(kv_tok), vreg_op("%r_seq_kv")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_bias", [vreg_op("%p_bias"), vreg_op(lead)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(kv_tok), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_dbias_at", [vreg_op("%rd_dbias_k"), vreg_op("%rd_sf")]));
    body.emit(Line::guarded("%p_bias", false, Typed::RedGlobal { op: ins::RedOp::AddF32, addr: "%rd_dbias_at".into(), src: vec![vreg_op(&sum)] }));
}

/// Adds `sum`, the logits' gradients of row slot `slot` (query `q_tok`) summed over keys, into the gradient of a
/// separable bias's rows, from the threads `lead` names.
pub(crate) fn emit_bias_grad_row(body: &mut Vec<String>, slot: &str, q_tok: &str, sum: &str, lead: &str) {
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_bias", [vreg_op(q_tok), vreg_op("%r_seq_q")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_bias", [vreg_op("%p_bias"), vreg_op(lead)]));
    body.emit(Line::guarded("%p_bias", false, Typed::RedGlobal { op: ins::RedOp::AddF32, addr: format!("%rd_dbias_q{slot}").as_str().into(), src: vec![vreg_op(&sum)] }));
}

/// Sums `value` over the lanes that `lanes` (the xor distances, in turn) pair, through `%f_gshfl`; every lane of the warp
/// runs it.
pub(crate) fn emit_lane_sum(body: &mut Vec<String>, value: &str, lanes: &[u32]) {
    for &lane in lanes {
        body.emit(Line::scalar(Alu::MovB32, "%r_gsh_in", [vreg_op(value)]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%r_gsh_out".into(), src: "%r_gsh_in".into(), lane: imm(lane as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%f_gshfl", [vreg_op("%r_gsh_out")]));
        body.emit(Line::scalar(Alu::AddF32, value, [vreg_op(value), vreg_op("%f_gshfl")]));
    }
}

/// Whether a row-a-thread tile takes its keys' terms of a bias (a key's, a separable bias's columns) a tile ahead
/// (`emit_key_terms_ahead`): the rows of a warp share them, as those of one head and batch row do, every tile's but a
/// packed one's.
pub(crate) fn key_terms_ahead(spec: &AttentionCodegenSpec) -> bool {
    matches!(spec.surface.bias, Some(Bias::Key { .. } | Bias::Separable)) && spec.packed_heads <= 1
}

/// Emits `words` 32-key blocks of bias terms from `kv0` on, lane `%r_lane` holding key `kv0 + 32 w + lane`'s
/// in `%r_kb{w}` (none past the keys): `emit_key_bias_ahead` hands each row its key's by shuffle.
pub(crate) fn emit_key_terms_ahead_words(body: &mut Vec<String>, spec: &AttentionCodegenSpec, kv0: &str, words: u32) {
    if !key_terms_ahead(spec) {
        return;
    }
    for word in 0..words {
        body.emit(Line::scalar(Alu::AddU32, "%r_kb_at", [vreg_op("%r_lane"), imm((32 * word) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_kb_at", [vreg_op("%r_kb_at"), vreg_op(kv0)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_bias", [vreg_op("%r_kb_at"), vreg_op("%r_seq_kv")]));
        body.emit(Line::scalar(Alu::MovB32, &format!("%r_kb{word}"), [imm(0)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_kb_at"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op(&key_terms(spec, "0")), vreg_op("%rd_sf")]));
        body.emit(Line::guarded("%p_bias", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![format!("%r_kb{word}").into()], addr: ins::Addr::from("%rd_sf_ptr") }));
    }
}

/// Emits the terms of the tile's keys from `kv0` on, lane `%r_lane` holding key `kv0 + 32 w + lane`'s in `%r_kb{w}` (none
/// past the keys), loads that meet no score: `emit_key_bias_ahead` hands each row its key's by shuffle.
pub(crate) fn emit_key_terms_ahead(body: &mut Vec<String>, spec: &AttentionCodegenSpec, kv0: &str) {
    emit_key_terms_ahead_words(body, spec, kv0, spec.bit_words());
}

/// `emit_bias` of key column `col` of a tile whose terms `emit_key_terms_ahead` loaded, into score `s` of row slot `slot`:
/// the term from the lane that holds it.
pub(crate) fn emit_key_bias_ahead(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, col: u32, s: &str) {
    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%r_kb_col".into(), src: format!("%r_kb{}", col / 32).into(), lane: imm((col % 32) as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(Line::scalar(Alu::MovB32, "%f_bias", [vreg_op("%r_kb_col")]));
    if spec.surface.bias == Some(Bias::Separable) {
        body.emit(Line::scalar(Alu::AddF32, "%f_bias", [vreg_op("%f_bias"), vreg_op(&format!("%f_bias_row{slot}"))]));
    }
    body.emit(Line::scalar(Alu::FmaF32, s, [vreg_op("%f_bias"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits())), vreg_op(s)]));
}

/// Shared partial-tile / band-boundary fallback for both BF16 (`v2.b32`, 8B-aligned) and F32 (`v4.f32`,
/// 16B-aligned) `Bias::Band`: skips fully out-of-band 4-column quads in one branch and vectorizes aligned
/// in-band quads, keeping scalar `emit_bias` loads only for the at-most-two quads straddling `[orig, orig + width)`.
#[allow(clippy::too_many_arguments)]
fn emit_band_quad_fallback(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    slot: &str,
    kv0: &str,
    row: &str,
    orig: &str,
    width: u32,
    block_kv: u32,
    elem_bytes: u32,
    mut emit_quad: impl FnMut(&mut Vec<String>, u32),
) {
    let hi4_skip = u32::MAX.checked_sub(3).filter(|&hi| width <= hi);
    let max4_in = width.checked_sub(4);
    let align_mask = elem_bytes * 4 - 1;
    let mut c = 0u32;
    while c + 4 <= block_kv {
        body.emit(Line::scalar(Alu::AddU32, "%r_kv_tok", [vreg_op(kv0), imm(c as u64)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_bias_c", [vreg_op("%r_kv_tok"), vreg_op(orig)]));
        if let Some(hi4) = hi4_skip {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_b_skip", [vreg_op("%r_bias_c"), imm(width as u64)]));
            body.emit(Line::scalar(Alu::SetpLeU32, "%p_bias", [vreg_op("%r_bias_c"), imm(hi4 as u64)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_b_skip", [vreg_op("%p_b_skip"), vreg_op("%p_bias")]));
            body.emit(Line::guarded("%p_b_skip", false, Typed::Bra { target: format!("L_BAND_Q4_NEXT_{slot}_{c}") }));
        }
        if let Some(max4) = max4_in {
            body.emit(Line::scalar(Alu::SetpLeU32, "%p_bias", [vreg_op("%r_bias_c"), imm(max4 as u64)]));
            body.emit(Line::guarded("%p_bias", true, Typed::Bra { target: format!("L_BAND_Q4_SC_{slot}_{c}") }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_bias_c"), imm(elem_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op(row), vreg_op("%rd_sf")]));
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_b_al", [vreg_op("%rd_sf_ptr")]));
            body.emit(Line::scalar(Alu::AndB32, "%r_b_al", [vreg_op("%r_b_al"), imm(align_mask as u64)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_b_v4", [vreg_op("%r_b_al"), imm(0)]));
            body.emit(Line::guarded("%p_b_v4", true, Typed::Bra { target: format!("L_BAND_Q4_SC_{slot}_{c}") }));
            emit_quad(body, c);
            body.emit(Line::instruction(Typed::Bra { target: format!("L_BAND_Q4_NEXT_{slot}_{c}") }));
            body.emit(Line::Label(format!("L_BAND_Q4_SC_{slot}_{c}")));
        }
        for k in 0..4u32 {
            body.emit(Line::scalar(Alu::AddU32, "%r_kv_tok", [vreg_op(kv0), imm((c + k) as u64)]));
            emit_bias(body, spec, slot, "%r_kv_tok", &format!("%f_s{}", c + k));
        }
        body.emit(Line::Label(format!("L_BAND_Q4_NEXT_{slot}_{c}")));
        c += 4;
    }
    while c < block_kv {
        body.emit(Line::scalar(Alu::AddU32, "%r_kv_tok", [vreg_op(kv0), imm(c as u64)]));
        emit_bias(body, spec, slot, "%r_kv_tok", &format!("%f_s{c}"));
        c += 1;
    }
}

/// Adds a whole KV tile of `Bias::Band` (`block_kv` columns from `kv0` on, `block_kv` a multiple of 4)
/// times `log2(e)` into `%f_s0..%f_s{block_kv-1}` for row slot `slot`:
/// - skips the entire tile when out of band or out of `seq_q` (exact mod-2^32 interval test);
/// - vectorizes ALL 8 two-byte alignments for BF16 (`%rd_sf_ptr & 15 ∈ {0,2,4,6,8,10,12,14}`) and all
///   4 four-byte alignments for F32 on interior tiles (`%r_bias_c <= width - block_kv`) using aligned
///   128-bit `v4` / 64-bit `v2` loads with zero out-of-bounds reads;
/// - skips out-of-band quads and vectorizes aligned in-band quads on band-boundary partial tiles.
pub(crate) fn emit_band_bias_tile(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    slot: &str,
    kv0: &str,
    block_kv: u32,
) {
    let Some(Bias::Band { width, bf16, .. }) = spec.surface.bias else {
        return;
    };
    let row = format!("%rd_bias_row{slot}");
    let orig = format!("%r_bias_o{slot}");
    let q_pred = format!("%p_bias_q{slot}");
    body.emit(Line::guarded(&q_pred, true, Typed::Bra { target: format!("L_BAND_DONE_{slot}") }));
    body.emit(Line::scalar(Alu::SubU32, "%r_bias_c", [vreg_op(kv0), vreg_op(&orig)]));
    if let Some(hi_no_wrap) = u32::MAX.checked_sub(block_kv - 1)
        && width <= hi_no_wrap
    {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_b_skip", [vreg_op("%r_bias_c"), imm(width as u64)]));
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_bias", [vreg_op("%r_bias_c"), imm(hi_no_wrap as u64)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_b_skip", [vreg_op("%p_b_skip"), vreg_op("%p_bias")]));
        body.emit(Line::guarded("%p_b_skip", false, Typed::Bra { target: format!("L_BAND_DONE_{slot}") }));
    }
    if bf16 {
        let emit_pair = |body: &mut Vec<String>, word: &str, col0: u32| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_bu0", [vreg_op(word), imm(16)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_bu1", [vreg_op(word), ins::Operand::Imm(ins::Imm::Hex(0xFFFF0000))]));
            body.emit(Line::scalar(Alu::MovB32, "%f_bv0", [vreg_op("%r_bu0")]));
            body.emit(Line::scalar(Alu::MovB32, "%f_bv1", [vreg_op("%r_bu1")]));
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_s{col0}"), [vreg_op("%f_bv0"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits())), vreg_op(&format!("%f_s{col0}"))]));
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_s{}", col0 + 1), [vreg_op("%f_bv1"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits())), vreg_op(&format!("%f_s{}", col0 + 1))]));
        };
        let emit_v2_at = |body: &mut Vec<String>, col: u32, ptr_base_col: u32| {
            let off = (col - ptr_base_col) * 2;
            if off == 0 {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_bw0".into(), "%r_bw1".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
            } else {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_bw0".into(), "%r_bw1".into()], addr: ins::Addr { base: vreg_op("%rd_sf_ptr"), offset: off as i64 } }));
            }
            emit_pair(body, "%r_bw0", col);
            emit_pair(body, "%r_bw1", col + 2);
        };
        if let Some(max_c0) = width.checked_sub(block_kv + 4)
            && block_kv >= 8
            && block_kv.is_multiple_of(4)
        {
            // Zero-divergence convergent BF16 BandBias across all 8 two-byte alignments:
            // requires `(row & 7) == 0` and `bias_c <= width - block_kv - 4` so
            // `base8 = row + (bias_c & ~3) * 2` is 8-byte aligned and every
            // `[base8 + k*8 .. +8)` for `k <= block_kv / 4` stays strictly within `[row, row + width*2)`.
            body.emit(Line::scalar(Alu::SetpLeU32, "%p_bias", [vreg_op("%r_bias_c"), imm(max_c0 as u64)]));
            body.emit(Line::guarded("%p_bias", true, Typed::Bra { target: format!("L_BAND_SCALAR_{slot}") }));
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_b_al", [vreg_op(&row)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_b_al", [vreg_op("%r_b_al"), imm(7)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_b_v4", [vreg_op("%r_b_al"), imm(0)]));
            body.emit(Line::guarded("%p_b_v4", true, Typed::Bra { target: format!("L_BAND_SCALAR_{slot}") }));
            body.emit(Line::scalar(Alu::AndB32, "%r_b_al", [vreg_op("%r_bias_c"), imm(3)]));
            body.emit(Line::scalar(Alu::SubU32, "%r_kv_tok", [vreg_op("%r_bias_c"), vreg_op("%r_b_al")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_kv_tok"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op(&row), vreg_op("%rd_sf")]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_b_v4", [vreg_op("%r_b_al"), imm(2)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_b_al", [vreg_op("%r_b_al"), imm(1)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_b_al", [vreg_op("%r_b_al"), imm(4)]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_bw0".into(), "%r_bw1".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
            let n_chunks = block_kv / 4;
            for ch in 0..n_chunks {
                let next_off = (ch + 1) * 8;
                let (a0, a1, b0, b1) = if ch % 2 == 0 {
                    ("%r_bw0", "%r_bw1", "%r_bw2", "%r_bw3")
                } else {
                    ("%r_bw2", "%r_bw3", "%r_bw0", "%r_bw1")
                };
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![b0.to_string().into(), b1.to_string().into()], addr: ins::Addr { base: vreg_op("%rd_sf_ptr"), offset: (next_off) as i64 } }));
                body.emit(Line::scalar(Alu::SelpB32, "%r_bu0", [vreg_op(a1), vreg_op(a0), vreg_op("%p_b_v4")]));
                body.emit(Line::scalar(Alu::SelpB32, "%r_bu1", [vreg_op(&b0), vreg_op(&a1), vreg_op("%p_b_v4")]));
                body.emit(Line::scalar(Alu::SelpB32, "%r_bu2", [vreg_op(&b1), vreg_op(&b0), vreg_op("%p_b_v4")]));
                body.emit(Line::scalar(Alu::ShfRB32, a0, [vreg_op("%r_bu0"), vreg_op("%r_bu1"), vreg_op("%r_b_al")]));
                body.emit(Line::scalar(Alu::ShfRB32, a1, [vreg_op("%r_bu1"), vreg_op("%r_bu2"), vreg_op("%r_b_al")]));
                emit_pair(body, a0, ch * 4);
                emit_pair(body, a1, ch * 4 + 2);
            }
            body.emit(Line::instruction(Typed::Bra { target: format!("L_BAND_DONE_{slot}") }));
            body.emit(Line::Label(format!("L_BAND_SCALAR_{slot}")));
        }
        emit_band_quad_fallback(body, spec, slot, kv0, &row, &orig, width, block_kv, 2, |b, c| {
            emit_v2_at(b, c, c);
        });
        body.emit(Line::Label(format!("L_BAND_DONE_{slot}")));
        return;
    }
    if let Some(max_c0) = width.checked_sub(block_kv) {
        let emit_v4_run = |body: &mut Vec<String>, start_col: u32, end_col: u32| {
            let mut c = start_col;
            while c + 4 <= end_col {
                let off = c * 4;
                if off == 0 {
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_bv0".into(), "%f_bv1".into(), "%f_bv2".into(), "%f_bv3".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
                } else {
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_bv0".into(), "%f_bv1".into(), "%f_bv2".into(), "%f_bv3".into()], addr: ins::Addr { base: vreg_op("%rd_sf_ptr"), offset: off as i64 } }));
                }
                for k in 0..4 {
                    body.emit(Line::scalar(Alu::FmaF32, &format!("%f_s{}", c + k), [vreg_op(&format!("%f_bv{k}")), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits())), vreg_op(&format!("%f_s{}", c + k))]));
                }
                c += 4;
            }
        };
        let emit_v2_at = |body: &mut Vec<String>, col: u32| {
            let off = col * 4;
            if off == 0 {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_bv0".into(), "%f_bv1".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
            } else {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_bv0".into(), "%f_bv1".into()], addr: ins::Addr { base: vreg_op("%rd_sf_ptr"), offset: off as i64 } }));
            }
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_s{col}"), [vreg_op("%f_bv0"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits())), vreg_op(&format!("%f_s{col}"))]));
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_s{}", col + 1), [vreg_op("%f_bv1"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits())), vreg_op(&format!("%f_s{}", col + 1))]));
        };
        let emit_f32_at = |body: &mut Vec<String>, col: u32| {
            let off = col * 4;
            if off == 0 {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_bv0".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
            } else {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_bv0".into()], addr: ins::Addr { base: vreg_op("%rd_sf_ptr"), offset: off as i64 } }));
            }
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_s{col}"), [vreg_op("%f_bv0"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits())), vreg_op(&format!("%f_s{col}"))]));
        };
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_bias", [vreg_op("%r_bias_c"), imm(max_c0 as u64)]));
        body.emit(Line::guarded("%p_bias", true, Typed::Bra { target: format!("L_BAND_SCALAR_{slot}") }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_bias_c"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op(&row), vreg_op("%rd_sf")]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_b_al", [vreg_op("%rd_sf_ptr")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_b_al", [vreg_op("%r_b_al"), imm(15)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_b_v4", [vreg_op("%r_b_al"), imm(0)]));
        body.emit(Line::guarded("%p_b_v4", true, Typed::Bra { target: format!("L_BAND_AL8_{slot}") }));
        emit_v4_run(body, 0, block_kv);
        body.emit(Line::instruction(Typed::Bra { target: format!("L_BAND_DONE_{slot}") }));

        body.emit(Line::Label(format!("L_BAND_AL8_{slot}")));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_b_v4", [vreg_op("%r_b_al"), imm(8)]));
        body.emit(Line::guarded("%p_b_v4", true, Typed::Bra { target: format!("L_BAND_AL12_{slot}") }));
        if block_kv >= 4 {
            emit_v2_at(body, 0);
            emit_v4_run(body, 2, block_kv - 2);
            emit_v2_at(body, block_kv - 2);
        } else {
            emit_v2_at(body, 0);
        }
        body.emit(Line::instruction(Typed::Bra { target: format!("L_BAND_DONE_{slot}") }));

        body.emit(Line::Label(format!("L_BAND_AL12_{slot}")));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_b_v4", [vreg_op("%r_b_al"), imm(12)]));
        body.emit(Line::guarded("%p_b_v4", true, Typed::Bra { target: format!("L_BAND_AL4_{slot}") }));
        emit_f32_at(body, 0);
        if block_kv >= 4 {
            emit_v4_run(body, 1, block_kv - 3);
            emit_v2_at(body, block_kv - 3);
            emit_f32_at(body, block_kv - 1);
        }
        body.emit(Line::instruction(Typed::Bra { target: format!("L_BAND_DONE_{slot}") }));

        body.emit(Line::Label(format!("L_BAND_AL4_{slot}")));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_b_v4", [vreg_op("%r_b_al"), imm(4)]));
        body.emit(Line::guarded("%p_b_v4", true, Typed::Bra { target: format!("L_BAND_SCALAR_{slot}") }));
        emit_f32_at(body, 0);
        if block_kv >= 4 {
            emit_v2_at(body, 1);
            emit_v4_run(body, 3, block_kv - 1);
            emit_f32_at(body, block_kv - 1);
        }
        body.emit(Line::instruction(Typed::Bra { target: format!("L_BAND_DONE_{slot}") }));
        body.emit(Line::Label(format!("L_BAND_SCALAR_{slot}")));
    }
    emit_band_quad_fallback(body, spec, slot, kv0, &row, &orig, width, block_kv, 4, |b, c| {
        b.push("ld.global.v4.f32 {%f_bv0, %f_bv1, %f_bv2, %f_bv3}, [%rd_sf_ptr];".into());
        for k in 0..4u32 {
            b.emit(Line::scalar(Alu::FmaF32, &format!("%f_s{}", c + k), [vreg_op(&format!("%f_bv{k}")), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits())), vreg_op(&format!("%f_s{}", c + k))]));
        }
    });
    body.emit(Line::Label(format!("L_BAND_DONE_{slot}")));
}

/// Adds the bias of row slot `slot` and key `kv_tok`, times `log2(e)`, into score `s` (weighed by powers of 2, past the
/// cap). Every tile takes it, whole or cut; a key past the keys or outside a band takes nothing.
pub(crate) fn emit_bias(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, kv_tok: &str, s: &str) {
    let Some(bias) = spec.surface.bias else {
        return;
    };
    let (row, at) = match bias {
        Bias::Key { .. } | Bias::Separable => {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_bias", [vreg_op(kv_tok), vreg_op("%r_seq_kv")]));
            (key_terms(spec, slot), kv_tok.to_string())
        }
        Bias::Dense { .. } => {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_bias", [vreg_op(kv_tok), vreg_op("%r_seq_kv")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_bias", [vreg_op("%p_bias"), vreg_op(&format!("%p_bias_q{slot}"))]));
            (format!("%rd_bias_row{slot}"), kv_tok.to_string())
        }
        Bias::Band { width, bf16, .. } => {
            body.emit(Line::scalar(Alu::SubU32, "%r_bias_c", [vreg_op(kv_tok), vreg_op(&format!("%r_bias_o{slot}"))]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_bias", [vreg_op("%r_bias_c"), imm(width as u64)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_bias", [vreg_op("%p_bias"), vreg_op(&format!("%p_bias_q{slot}"))]));
            if bf16 {
                body.emit(Line::scalar(Alu::MovU16, "%uh_bias", [imm(0)]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_bias_c"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op(&format!("%rd_bias_row{slot}")), vreg_op("%rd_sf")]));
                body.emit(Line::guarded("%p_bias", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U16, dst: vec!["%uh_bias".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
                body.emit(Line::scalar(Alu::CvtU32U16, "%r_bu0", [vreg_op("%uh_bias")]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_bu0", [vreg_op("%r_bu0"), imm(16)]));
                body.emit(Line::scalar(Alu::MovB32, "%f_bias", [vreg_op("%r_bu0")]));
                body.emit(Line::scalar(Alu::FmaF32, s, [vreg_op("%f_bias"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits())), vreg_op(s)]));
                return;
            }
            (format!("%rd_bias_row{slot}"), "%r_bias_c".to_string())
        }
    };
    body.emit(Line::scalar(Alu::MovF32, "%f_bias", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(&at), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op(&row), vreg_op("%rd_sf")]));
    body.emit(Line::guarded("%p_bias", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_bias".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
    if bias == Bias::Separable {
        body.emit(Line::scalar(Alu::AddF32, "%f_bias", [vreg_op("%f_bias"), vreg_op(&format!("%f_bias_row{slot}"))]));
    }
    body.emit(Line::scalar(Alu::FmaF32, s, [vreg_op("%f_bias"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits())), vreg_op(s)]));
}

/// A backward: zeros row slot `slot`'s `lse_tail`, which a row past the queries keeps.
pub(crate) fn emit_lse_tail_zero<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec, slot: &str) {
    if spec.keeps_tail() {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f_lse_tail{slot}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
}

/// A backward: loads row slot `slot`'s `lse_tail` from byte offset `%rd_off`, its LSE's.
/// Loads `ptr_lse_tail` on demand so `%rd_lse_tail` (2 registers) stays dead across the mainloop.
pub(crate) fn emit_lse_tail_load<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec, slot: &str) {
    if spec.keeps_tail() {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_lse_tail".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_lse_tail".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_lse_tail", [vreg_op("%rd_lse_tail")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_lse_tail", [vreg_op("%rd_lse_tail"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_lse_tail{slot}").into()], addr: ins::Addr::from("%rd_lse_tail") }));
    }
}

/// A backward: takes the tail of row slot `slot`'s LSE from `p`, which holds `s - LSE`, before its power of 2.
pub(crate) fn emit_lse_tail(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, p: &str) {
    if spec.keeps_tail() {
        body.emit(Line::scalar(Alu::SubF32, p, [vreg_op(p), vreg_op(&format!("%f_lse_tail{slot}"))]));
    }
}

/// Gives score `s` of a key that `%p_mask` hides its logit: the fill where the call states one, unless the key or query
/// (`kv_tok`, `q_tok`) lies past the sequences, and `-inf` otherwise.
pub(crate) fn emit_hide(body: &mut Vec<String>, spec: &AttentionCodegenSpec, s: &str, toks: (&str, &str)) {
    let exists = emit_hide_backward(body, spec, s, toks);
    body.emit(Line::scalar(Alu::SelpF32, &s, [vreg_op(&s), ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op(&exists)]));
}

/// A backward's form of `emit_hide`: gives a hidden key's score `s` the fill where the call states one and names the
/// predicate of the keys whose probability stands, those that exist (`%p_valid`) with a fill and those seen
/// (`%p_mask`) without one.
pub(crate) fn emit_hide_backward<B: crate::codegen::inst::EmitPtx>(
    body: &mut B,
    spec: &AttentionCodegenSpec,
    s: &str,
    (q_tok, kv_tok): (&str, &str),
) -> &'static str {
    if !spec.surface.fill {
        return "%p_mask";
    }
    body.emit(Line::scalar(Alu::SelpF32, s, [vreg_op(s), vreg_op("%f_fill"), vreg_op("%p_mask")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_valid", [vreg_op(kv_tok), vreg_op("%r_seq_kv")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_m2", [vreg_op(q_tok), vreg_op("%r_seq_q")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_valid", [vreg_op("%p_valid"), vreg_op("%p_m2")]));
    "%p_valid"
}

/// Emits `dst`, the id of key `kv_tok` (the last key's past the keys, which no query sees anyway).
pub(crate) fn emit_key_id<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec, slot: &str, kv_tok: &str) {
    if !spec.surface.spans.is_some_and(|spans| spans.ids) {
        return;
    }
    let plane = if spec.varying_key_ids() && spec.packed_heads > 1 { slot } else { "" };
    body.emit(Line::scalar(Alu::MinU32, "%r_sf_kid", [vreg_op(kv_tok), vreg_op("%r_sf_kv_last")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_sf_kid"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op(&format!("%rd_sf_kids{plane}")), vreg_op("%rd_sf")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_sf_kid".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
}

/// Emits the words `%r_sf_im{slot}_{w}` whose bit `b` says whether key `kv0 + 32 w + b` of a tile is of slot `slot`'s
/// document: a row's ids of a whole tile ahead of its scores, whose loads then never meet them.
pub(crate) fn emit_id_bits(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, kv0: &str) {
    if !spec.surface.spans.is_some_and(|spans| spans.ids) {
        return;
    }
    for word in 0..spec.bit_words() {
        body.emit(Line::scalar(Alu::MovU32, &format!("%r_sf_im{slot}_{word}"), [imm(0)]));
        for bit in 0..32.min(spec.block_kv - 32 * word) {
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_kt", [vreg_op(kv0), imm((32 * word + bit) as u64)]));
            emit_key_id(body, spec, slot, "%r_sf_kt");
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_sf", [vreg_op(&format!("%r_sf_id{slot}")), vreg_op("%r_sf_kid")]));
            body.emit(Line::scalar(Alu::SelpB32, "%r_sf_t", [imm((1u32 << bit) as u64), imm(0), vreg_op("%p_sf")]));
            body.emit(Line::scalar(Alu::OrB32, &format!("%r_sf_im{slot}_{word}"), [vreg_op(&format!("%r_sf_im{slot}_{word}")), vreg_op("%r_sf_t")]));
        }
    }
}

/// Ands into `%p_mask` whether slot `slot`'s row sees key `kv_tok` by its spans: in one of its runs, of its document (the
/// key's id in `%r_sf_kid`, from `emit_key_id`, or bit `bit` of word `chunk` of `emit_id_bits`'s where `id_bits`) and with
/// its bit set, bit `bit` of mask `chunk` (`emit_span_bits`).
pub(crate) fn emit_span_pred<B: crate::codegen::inst::EmitPtx>(
    body: &mut B,
    spec: &AttentionCodegenSpec,
    (slot, id_bits): (&str, bool),
    kv_tok: &str,
    (chunk, bit): (u32, u32),
) {
    let Some(spans) = spec.surface.spans else {
        return;
    };
    for r in 0..spans.runs {
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_sf", [vreg_op(&format!("%r_sf_lo{slot}_{r}")), vreg_op(kv_tok)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sf_in", [vreg_op(kv_tok), vreg_op(&format!("%r_sf_hi{slot}_{r}"))]));
        body.emit(Line::scalar(Alu::AndPred, "%p_sf", [vreg_op("%p_sf"), vreg_op("%p_sf_in")]));
        body.emit(if r == 0 {
                Line::scalar(Alu::MovPred, "%p_sf_run", [vreg_op("%p_sf")])
            } else {
                Line::scalar(Alu::OrPred, "%p_sf_run", [vreg_op("%p_sf_run"), vreg_op("%p_sf")])
            });
    }
    body.emit(Line::scalar(Alu::AndPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_sf_run")]));
    if spans.ids && id_bits {
        body.emit(Line::scalar(Alu::AndB32, "%r_sf_t", [vreg_op(&format!("%r_sf_im{slot}_{chunk}")), imm((1u32 << bit) as u64)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_sf", [vreg_op("%r_sf_t"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_sf")]));
    } else if spans.ids {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_sf", [vreg_op(&format!("%r_sf_id{slot}")), vreg_op("%r_sf_kid")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_sf")]));
    }
    if spans.bits {
        body.emit(Line::scalar(Alu::AndB32, "%r_sf_t", [vreg_op(&format!("%r_sf_m{slot}_{chunk}")), imm((1u32 << bit) as u64)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_sf", [vreg_op("%r_sf_t"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_sf")]));
    }
}

/// Ors into `%p_mask` whether slot `slot`'s row misses some key of `[kv0, kv0 + width)` by its runs: none of
/// them holds the whole range. Ids and bits cut every tile (`tiles_may_be_whole`).
pub(crate) fn emit_span_cut(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, kv0: &str, width: u32) {
    let Some(spans) = spec.surface.spans else {
        return;
    };
    body.emit(Line::scalar(Alu::AddU32, "%r_sf_t", [vreg_op(kv0), imm(width as u64)]));
    for r in 0..spans.runs {
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_sf", [vreg_op(&format!("%r_sf_lo{slot}_{r}")), vreg_op(kv0)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sf_in", [vreg_op(&format!("%r_sf_hi{slot}_{r}")), vreg_op("%r_sf_t")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_sf", [vreg_op("%p_sf"), vreg_op("%p_sf_in")]));
        body.emit(if r == 0 {
            Line::scalar(Alu::MovPred, "%p_sf_run", [vreg_op("%p_sf")])
        } else { Line::scalar(Alu::OrPred, "%p_sf_run", [vreg_op("%p_sf_run"), vreg_op("%p_sf")]) });
    }
    body.emit(Line::scalar(Alu::NotPred, "%p_sf_cut", [vreg_op("%p_sf_run")]));
    body.emit(Line::scalar(Alu::OrPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_sf_cut")]));
}

/// Reduces `reg` by `op` (`min.s32`, `max.u32`, ...) over the warp, whose every lane runs it.
fn emit_warp_reduce<B: crate::codegen::inst::EmitPtx>(body: &mut B, op: Alu, reg: &str) {
    for lanes in [16, 8, 4, 2, 1] {
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%r_sf_a".into(), src: reg.into(), lane: imm(lanes as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(op, reg, [vreg_op(reg), vreg_op("%r_sf_a")]));
    }
}

/// Reduces `%r_sf_lo` (least) and `%r_sf_hi` (greatest) over the CTA's `threads` through `slots_off` and a barrier.
/// When `unsigned` is true, shifts `%r_sf_hi` by `+1` before reducing (`-1 -> 0` for none) and reduces unsigned.
fn emit_cta_range<B: crate::codegen::inst::EmitPtx>(body: &mut B, threads: u32, slots_off: u32, unsigned: bool) {
    let (min_op, max_op) = if unsigned { (Alu::MinU32, Alu::MaxU32) } else { (Alu::MinS32, Alu::MaxS32) };
    emit_warp_reduce(body, min_op, "%r_sf_lo");
    if unsigned {
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_hi", [vreg_op("%r_sf_hi"), imm(1)]));
    }
    emit_warp_reduce(body, max_op, "%r_sf_hi");
    body.emit(Line::scalar(Alu::ShrU32, "%r_sf_w", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_sf_l", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_sf", [vreg_op("%r_sf_l"), imm(0)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_sf_w", [vreg_op("%r_sf_w"), imm(8), vreg_op("%r_smem32")]));
    body.emit(Line::guarded("%p_sf", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_sf_lo"), vreg_op("%r_sf_hi")], addr: ins::Addr { base: vreg_op("%r_sf_w"), offset: (slots_off) as i64 } }));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    for warp in 0..threads / 32 {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_sf_a".into(), "%r_sf_b".into()], addr: ins::Addr { base: vreg_op("%r_smem32"), offset: (slots_off + 8 * warp) as i64 } }));
        body.emit(Line::scalar(min_op, "%r_sf_lo", [vreg_op("%r_sf_lo"), vreg_op("%r_sf_a")]));
        body.emit(Line::scalar(max_op, "%r_sf_hi", [vreg_op("%r_sf_hi"), vreg_op("%r_sf_b")]));
    }
}

/// `dst = src` rounded down to a multiple of `by`.
fn emit_round_down<B: crate::codegen::inst::EmitPtx>(body: &mut B, dst: &str, src: &str, by: u32) {
    if by.is_power_of_two() {
        body.emit(Line::scalar(Alu::AndB32, dst, [vreg_op(src), imm((!(by - 1)).into())]));
    } else {
        body.emit(Line::scalar(Alu::DivU32, dst, [vreg_op(src), imm(by as u64)]));
        body.emit(Line::scalar(Alu::MulLoU32, dst, [vreg_op(dst), imm(by as u64)]));
    }
}

fn visit_token(body: &mut impl ins::EmitPtx, tokens: u32, threads: u32, pass: u32, label: &str, key: bool) {
    let (base, limit) = if key { ("%r_kv_base", "%r_seq_kv") } else { ("%r_q_row_base", "%r_seq_q") };
    body.emit(Line::scalar(Alu::AddU32, "%r_sf_q", [vreg_op("%r_tid"), imm((pass * threads).into())]));
    if (pass + 1) * threads > tokens {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sf", [vreg_op("%r_sf_q"), imm(tokens.into())]));
        body.emit(Line::guarded("%p_sf", false, Typed::Bra { target: label.into() }));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_sf_q", [vreg_op("%r_sf_q"), vreg_op(base)]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_sf", [vreg_op("%r_sf_q"), vreg_op(limit)]));
    body.emit(Line::guarded("%p_sf", false, Typed::Bra { target: label.into() }));
}

fn document_range(
    body: &mut impl ins::EmitPtx, threads: u32, slots_off: u32, tokens: u32, key: bool,
) {
    let (tag, ids) = if key { ("QDK", "%rd_sf_kids") } else { ("KDOCQ", "%rd_sf_qids") };
    for pass in 0..tokens.div_ceil(threads) {
        let label = format!("L_SF_{tag}_{pass}");
        visit_token(body, tokens, threads, pass, &label, key);
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_sf_q"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op(ids), vreg_op("%rd_sf")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_sf_a".into()], addr: "%rd_sf_ptr".into() }));
        body.emit(Line::scalar(Alu::MinS32, "%r_sf_lo", [vreg_op("%r_sf_lo"), vreg_op("%r_sf_a")]));
        body.emit(Line::scalar(Alu::MaxS32, "%r_sf_hi", [vreg_op("%r_sf_hi"), vreg_op("%r_sf_a")]));
        body.emit(Line::Label(label));
    }
    emit_cta_range(body, threads, slots_off, false);
    body.emit(Line::scalar(Alu::MovU32, "%r_sf_dmin", [vreg_op("%r_sf_lo")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_sf_dmax", [vreg_op("%r_sf_hi")]));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
}

/// Narrows a forward's keys `[%r_kv, %r_kv_end)` to the tiles that its block of queries (from `%r_q_row_base`) sees by
/// their spans (`runs >= 1` and, when `spans.ids`, CTA-level disjoint-doc interval `[q_min, q_max]` vs `k_doc_ids`
/// scanned strictly over the already-narrowed `[%r_kv, %r_kv_end)`): from the tile of the least reachable key to the
/// greatest. Every thread of the CTA runs it.
pub(crate) fn emit_key_range<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec, threads: u32, slots_off: u32) {
    let Some(spans) = spec.surface.spans.filter(|_| !spec.surface.fill) else {
        return;
    };
    let tokens = spec.tile_tokens();
    body.emit(Line::scalar(Alu::MovU32, "%r_sf_lo", [imm(2147483647)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_sf_hi", [imm(2147483648)]));
    // The tile's queries: its rows, over the heads it packs.
    for pass in 0..tokens.div_ceil(threads) {
        let label = format!("L_SF_KEYS_{pass}");
        visit_token(body, tokens, threads, pass, &label, false);
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_sf_q"), imm((4 * spans.runs).into())]));
        for r in 0..spans.runs {
            body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_start"), vreg_op("%rd_sf")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_sf_a".into()], addr: ins::Addr { base: vreg_op("%rd_sf_ptr"), offset: (4 * r) as i64 } }));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_end"), vreg_op("%rd_sf")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_sf_b".into()], addr: ins::Addr { base: vreg_op("%rd_sf_ptr"), offset: (4 * r) as i64 } }));
            body.emit(Line::scalar(Alu::SetpLtS32, "%p_sf", [vreg_op("%r_sf_a"), vreg_op("%r_sf_b")]));
            body.emit(Line::guarded("%p_sf", false, Typed::Scalar { op: Alu::MinS32, dst: "%r_sf_lo".into(), srcs: vec![vreg_op("%r_sf_lo"), vreg_op("%r_sf_a")] }));
            body.emit(Line::guarded("%p_sf", false, Typed::Scalar { op: Alu::MaxS32, dst: "%r_sf_hi".into(), srcs: vec![vreg_op("%r_sf_hi"), vreg_op("%r_sf_b")] }));
        }
        body.emit(Line::Label(label.to_string()));
    }
    emit_cta_range(body, threads, slots_off, false);
    // Within the keys; a block that sees none walks none.
    body.emit(Line::scalar(Alu::MaxS32, "%r_sf_lo", [vreg_op("%r_sf_lo"), imm(0)]));
    body.emit(Line::scalar(Alu::MovB32, "%r_sf_t", [vreg_op("%r_seq_kv")]));
    body.emit(Line::scalar(Alu::MinS32, "%r_sf_hi", [vreg_op("%r_sf_hi"), vreg_op("%r_sf_t")]));
    body.emit(Line::scalar(Alu::SetpLeS32, "%p_sf", [vreg_op("%r_sf_hi"), vreg_op("%r_sf_lo")]));
    body.emit(Line::guarded("%p_sf", false, Typed::Scalar { op: Alu::MovU32, dst: "%r_sf_lo".into(), srcs: vec![imm(0)] }));
    body.emit(Line::guarded("%p_sf", false, Typed::Scalar { op: Alu::MovU32, dst: "%r_sf_hi".into(), srcs: vec![imm(0)] }));
    emit_round_down(body, "%r_sf_lo", "%r_sf_lo", spec.block_kv);
    body.emit(Line::scalar(Alu::MaxU32, "%r_kv", [vreg_op("%r_kv"), vreg_op("%r_sf_lo")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_kv_end", [vreg_op("%r_kv_end"), vreg_op("%r_sf_hi")]));
    body.emit(Line::scalar(Alu::MaxU32, "%r_kv_end", [vreg_op("%r_kv_end"), vreg_op("%r_kv")]));
    if spans.ids && !spec.varying_key_ids() {
        // CTA-level disjoint-doc interval skip: compute signed [q_min, q_max] across this CTA's queries, then scan
        // k_doc_ids strictly inside the already-narrowed [%r_kv, %r_kv_end) interval.
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sf", [vreg_op("%r_kv"), vreg_op("%r_kv_end")]));
        body.emit(Line::guarded("%p_sf", false, Typed::Bra { target: "L_SF_DOC_KEYS_SKIP".into() }));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::scalar(Alu::MovU32, "%r_sf_lo", [imm(2147483647)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_sf_hi", [imm(2147483648)]));
        document_range(body, threads, slots_off, tokens, false);
        body.emit(Line::scalar(Alu::MovU32, "%r_sf_lo", [imm(2147483647)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_sf_hi", [imm(4294967295)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_q", [vreg_op("%r_kv"), vreg_op("%r_tid")]));
        body.emit(Line::Label("L_SF_DOC_KEYS".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sf", [vreg_op("%r_sf_q"), vreg_op("%r_kv_end")]));
        body.emit(Line::guarded("%p_sf", false, Typed::Bra { target: "L_SF_DOC_KEYS_DONE".into() }));
        let unroll = 4u32;
        for j in 0..unroll {
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_l", [vreg_op("%r_sf_q"), imm((j * threads) as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, &format!("%p_sf{j}"), [vreg_op("%r_sf_l"), vreg_op("%r_kv_end")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_sf_l"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_kids"), vreg_op("%rd_sf")]));
            body.emit(Line::scalar(Alu::MovU32, &format!("%r_sf_a{j}"), [imm(0)]));
            body.emit(Line::guarded(&format!("%p_sf{j}"), false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec![format!("%r_sf_a{j}").into()], addr: ins::Addr::from("%rd_sf_ptr") }));
        }
        for j in 0..unroll {
            body.emit(Line::scalar(Alu::SetpGeS32, "%p_sf", [vreg_op(&format!("%r_sf_a{j}")), vreg_op("%r_sf_dmin")]));
            body.emit(Line::scalar(Alu::SetpLeS32, "%p_sf_in", [vreg_op(&format!("%r_sf_a{j}")), vreg_op("%r_sf_dmax")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_sf", [vreg_op("%p_sf"), vreg_op("%p_sf_in")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_sf", [vreg_op("%p_sf"), vreg_op(&format!("%p_sf{j}"))]));
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_l", [vreg_op("%r_sf_q"), imm((j * threads) as u64)]));
            body.emit(Line::guarded("%p_sf", false, Typed::Scalar { op: Alu::MinU32, dst: "%r_sf_lo".into(), srcs: vec![vreg_op("%r_sf_lo"), vreg_op("%r_sf_l")] }));
            body.emit(Line::guarded("%p_sf", false, Typed::Scalar { op: Alu::MaxS32, dst: "%r_sf_hi".into(), srcs: vec![vreg_op("%r_sf_hi"), vreg_op("%r_sf_l")] }));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_q", [vreg_op("%r_sf_q"), imm((unroll * threads) as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_SF_DOC_KEYS".into() }));
        body.emit(Line::Label("L_SF_DOC_KEYS_DONE".into()));
        emit_cta_range(body, threads, slots_off, true);
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_sf", [vreg_op("%r_sf_hi"), vreg_op("%r_sf_lo")]));
        body.emit(Line::guarded("%p_sf", false, Typed::Scalar { op: Alu::MovU32, dst: "%r_sf_lo".into(), srcs: vec![imm(0)] }));
        body.emit(Line::guarded("%p_sf", false, Typed::Scalar { op: Alu::MovU32, dst: "%r_sf_hi".into(), srcs: vec![imm(0)] }));
        emit_round_down(body, "%r_sf_lo", "%r_sf_lo", spec.block_kv);
        body.emit(Line::scalar(Alu::MaxU32, "%r_kv", [vreg_op("%r_kv"), vreg_op("%r_sf_lo")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_kv_end", [vreg_op("%r_kv_end"), vreg_op("%r_sf_hi")]));
        body.emit(Line::scalar(Alu::MaxU32, "%r_kv_end", [vreg_op("%r_kv_end"), vreg_op("%r_kv")]));
        body.emit(Line::Label("L_SF_DOC_KEYS_SKIP".into()));
    }
}

/// Narrows a backward's queries `[%r_q, %r_q_end)` to the tiles of the rows whose runs (`runs >= 1`) and, when
/// `spans.ids`, document ids overlapping this CTA's signed `[k_min, k_max]` meet its keys
/// `[%r_kv_base, %r_kv_base + block_kv)`, scanning strictly inside `[%r_q, %r_q_end)`. Every thread of the CTA runs it.
pub(crate) fn emit_query_range<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec, threads: u32, slots_off: u32) {
    let Some(spans) = spec.surface.spans.filter(|_| !spec.surface.fill) else {
        return;
    };
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_sf", [vreg_op("%r_q"), vreg_op("%r_q_end")]));
    body.emit(Line::guarded("%p_sf", false, Typed::Bra { target: "L_SF_QUERIES_SKIP".into() }));
    let shared_ids = spans.ids && !spec.varying_key_ids();
    if shared_ids {
        // Compute CTA-wide signed [k_min, k_max] over this CTA's block_kv keys before scanning queries.
        body.emit(Line::scalar(Alu::MovU32, "%r_sf_lo", [imm(2147483647)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_sf_hi", [imm(2147483648)]));
        document_range(body, threads, slots_off, spec.block_kv, true);
    }
    // Rows four at a time strictly inside [%r_q, %r_q_end), their loads in flight together.
    let unroll = 4;
    body.emit(Line::scalar(Alu::MovU32, "%r_sf_lo", [imm(2147483647)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_sf_hi", [imm(4294967295)]));
    body.emit(Line::scalar(Alu::MovB32, "%r_sf_kv0", [vreg_op("%r_kv_base")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_sf_t", [vreg_op("%r_kv_base"), imm(spec.block_kv as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_sf_q", [vreg_op("%r_q"), vreg_op("%r_tid")]));
    body.emit(Line::Label("L_SF_QUERIES".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_sf", [vreg_op("%r_sf_q"), vreg_op("%r_q_end")]));
    body.emit(Line::guarded("%p_sf", false, Typed::Bra { target: "L_SF_QUERIES_DONE".into() }));
    for j in 0..unroll {
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_l", [vreg_op("%r_sf_q"), imm((j * threads) as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, &format!("%p_sf{j}"), [vreg_op("%r_sf_l"), vreg_op("%r_q_end")]));
        if shared_ids {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_sf_l"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_qids"), vreg_op("%rd_sf")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_sf_a", [imm(0)]));
            body.emit(Line::guarded(&format!("%p_sf{j}"), false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_sf_a".into()], addr: ins::Addr::from("%rd_sf_ptr") }));
            body.emit(Line::scalar(Alu::SetpGeS32, "%p_sf", [vreg_op("%r_sf_a"), vreg_op("%r_sf_dmin")]));
            body.emit(Line::scalar(Alu::SetpLeS32, "%p_sf_in", [vreg_op("%r_sf_a"), vreg_op("%r_sf_dmax")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_sf", [vreg_op("%p_sf"), vreg_op("%p_sf_in")]));
            body.emit(Line::scalar(Alu::AndPred, &format!("%p_sf{j}"), [vreg_op(&format!("%p_sf{j}")), vreg_op("%p_sf")]));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_sf_l"), imm((4 * spans.runs) as u64)]));
        for r in 0..spans.runs {
            // Each run of each row in turn: the last run's loads stand for the row's while the others' compare.
            body.emit(Line::scalar(Alu::MovU32, &format!("%r_sf_a{j}"), [imm(0)]));
            body.emit(Line::scalar(Alu::MovU32, &format!("%r_sf_b{j}"), [imm(0)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_start"), vreg_op("%rd_sf")]));
            body.emit(Line::guarded(&format!("%p_sf{j}"), false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec![format!("%r_sf_a{j}").into()], addr: ins::Addr { base: vreg_op("%rd_sf_ptr"), offset: (4 * r) as i64 } }));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_end"), vreg_op("%rd_sf")]));
            body.emit(Line::guarded(&format!("%p_sf{j}"), false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec![format!("%r_sf_b{j}").into()], addr: ins::Addr { base: vreg_op("%rd_sf_ptr"), offset: (4 * r) as i64 } }));
            if r + 1 < spans.runs {
                emit_meets(body, j, threads);
            }
        }
    }
    for j in 0..unroll {
        emit_meets(body, j, threads);
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_sf_q", [vreg_op("%r_sf_q"), imm((unroll * threads) as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_SF_QUERIES".into() }));
    body.emit(Line::Label("L_SF_QUERIES_DONE".into()));
    emit_cta_range(body, threads, slots_off, true);
    // `%r_sf_hi` is one past the last row; none leaves the tiles empty.
    body.emit(Line::scalar(Alu::SetpLeU32, "%p_sf", [vreg_op("%r_sf_hi"), vreg_op("%r_sf_lo")]));
    body.emit(Line::guarded("%p_sf", false, Typed::Scalar { op: Alu::MovU32, dst: "%r_sf_lo".into(), srcs: vec![imm(0)] }));
    body.emit(Line::guarded("%p_sf", false, Typed::Scalar { op: Alu::MovU32, dst: "%r_sf_hi".into(), srcs: vec![imm(0)] }));
    emit_round_down(body, "%r_sf_lo", "%r_sf_lo", spec.tile_tokens());
    body.emit(Line::scalar(Alu::MaxU32, "%r_q", [vreg_op("%r_q"), vreg_op("%r_sf_lo")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_q_end", [vreg_op("%r_q_end"), vreg_op("%r_sf_hi")]));
    body.emit(Line::scalar(Alu::MaxU32, "%r_q_end", [vreg_op("%r_q_end"), vreg_op("%r_q")]));
    body.emit(Line::Label("L_SF_QUERIES_SKIP".into()));
}

/// Takes row `%r_sf_q + j * threads` (its run in `%r_sf_a{j}..%r_sf_b{j}`, none past the queries) into the least
/// (`%r_sf_lo`) and greatest (`%r_sf_hi`, signed) rows whose runs meet the keys `[%r_sf_kv0, %r_sf_t)`.
fn emit_meets<B: crate::codegen::inst::EmitPtx>(body: &mut B, j: u32, threads: u32) {
    body.emit(Line::scalar(Alu::SetpLtS32, "%p_sf", [vreg_op(&format!("%r_sf_a{j}")), vreg_op(&format!("%r_sf_b{j}"))]));
    body.emit(Line::scalar(Alu::SetpLtS32, "%p_sf_in", [vreg_op(&format!("%r_sf_a{j}")), vreg_op("%r_sf_t")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_sf", [vreg_op("%p_sf"), vreg_op("%p_sf_in")]));
    body.emit(Line::scalar(Alu::SetpGtS32, "%p_sf_in", [vreg_op(&format!("%r_sf_b{j}")), vreg_op("%r_sf_kv0")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_sf", [vreg_op("%p_sf"), vreg_op("%p_sf_in")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_sf_l", [vreg_op("%r_sf_q"), imm((j * threads) as u64)]));
    body.emit(Line::guarded("%p_sf", false, Typed::Scalar { op: Alu::MinU32, dst: "%r_sf_lo".into(), srcs: vec![vreg_op("%r_sf_lo"), vreg_op("%r_sf_l")] }));
    body.emit(Line::guarded("%p_sf", false, Typed::Scalar { op: Alu::MaxS32, dst: "%r_sf_hi".into(), srcs: vec![vreg_op("%r_sf_hi"), vreg_op("%r_sf_l")] }));
}

/// Emits the state row `row` starts from: its peak in `m` (as the kernel weighs, by powers of 2) and total in `l`;
/// `-inf` and `0`, no state, without one. A sink joins a carried state as one more key: the carried values then weigh
/// `alpha` (the carried peak's part of the new one).
pub(crate) fn emit_initial_row(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    row: &QueryRow,
    (m, l, alpha): (&str, &str, &str),
    tag: &str,
) {
    body.emit(Line::scalar(Alu::MovF32, m, [ins::Operand::Imm(ins::Imm::F32(0xFF800000))]));
    body.emit(Line::scalar(Alu::MovF32, l, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    if spec.surface.sinks.is_some() && spec.surface.carried.is_some() {
        body.emit(Line::scalar(Alu::MovF32, alpha, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    if !spec.surface.starts_with_state() {
        return;
    }
    let heads = spec.surface.heads;
    let load_into = |body: &mut Vec<String>, reg: &str, param: &str| {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_sf_ptr".into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr"), vreg_op("%rd_sf")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![reg.into()], addr: ins::Addr::from("%rd_sf_ptr") }));
    };
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_sf_in", [vreg_op(&row.tok), vreg_op("%r_seq_q")]));
    body.emit(Line::guarded("%p_sf_in", true, Typed::Bra { target: format!("L_SF_INIT_{tag}") }));
    if spec.surface.carried.is_some() {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(&row.bh), vreg_op("%r_seq_q")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sf_ptr", [vreg_op(&row.tok)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_sf"), vreg_op("%rd_sf_ptr")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_sf", [vreg_op("%rd_sf"), imm(2)]));
        load_into(body, "%f_sf_init", "ptr_initial_m");
        load_into(body, l, "ptr_initial_l");
        body.emit(Line::scalar(Alu::MulF32, m, [vreg_op("%f_sf_init"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits()))]));
    }
    let Some(sinks) = spec.surface.sinks else {
        body.emit(Line::Label(format!("L_SF_INIT_{tag}")));
        return;
    };
    match sinks {
        Sinks::Head => body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op(&row.head), imm(4)])),
        Sinks::Query => body.emit_all([
            Line::scalar(Alu::MulWideU32, "%rd_sf", [vreg_op("%r_batch"), vreg_op("%r_seq_q")]),
            Line::scalar(Alu::CvtU64U32, "%rd_sf_ptr", [vreg_op(&row.tok)]),
            Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_sf"), vreg_op("%rd_sf_ptr")]),
            Line::scalar(Alu::MulLoU64, "%rd_sf", [vreg_op("%rd_sf"), imm(heads.into())]),
            Line::scalar(Alu::CvtU64U32, "%rd_sf_ptr", [vreg_op(&row.head)]),
            Line::scalar(Alu::AddU64, "%rd_sf", [vreg_op("%rd_sf"), vreg_op("%rd_sf_ptr")]),
            Line::scalar(Alu::ShlB64, "%rd_sf", [vreg_op("%rd_sf"), imm(2)]),
        ]),
    }
    load_into(body, "%f_sf_init", "ptr_sinks");
    body.emit(Line::scalar(Alu::MulF32, "%f_sf_init", [vreg_op("%f_sf_init"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits()))]));
    if spec.surface.carried.is_some() {
        // `m = max(m_c, s)`, `l = l_c 2^(m_c - m) + 2^(s - m)`; a state and sink of no mass stay none.
        body.emit(Line::scalar(Alu::MovF32, alpha, [vreg_op(m)]));
        body.emit(Line::scalar(Alu::MaxF32, m, [vreg_op(m), vreg_op("%f_sf_init")]));
        body.emit(Line::scalar(Alu::SetpEqF32, "%p_sf_in", [vreg_op(m), ins::Operand::Imm(ins::Imm::F32(0xFF800000))]));
        body.emit(Line::scalar(Alu::SubF32, &alpha, [vreg_op(&alpha), vreg_op(&m)]));
        body.emit(Line::scalar(Alu::Ex2F32, alpha, [vreg_op(alpha)]));
        body.emit(Line::scalar(Alu::SubF32, "%f_sf_init", [vreg_op("%f_sf_init"), vreg_op(m)]));
        body.emit(Line::scalar(Alu::Ex2F32, "%f_sf_init", [vreg_op("%f_sf_init")]));
        body.emit(Line::guarded("%p_sf_in", false, Typed::Scalar { op: Alu::MovF32, dst: alpha.to_string().into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
        body.emit(Line::guarded("%p_sf_in", false, Typed::Scalar { op: Alu::MovF32, dst: "%f_sf_init".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
        body.emit(Line::scalar(Alu::FmaF32, &l, [vreg_op(&l), vreg_op(&alpha), vreg_op("%f_sf_init")]));
    } else {
        body.emit(Line::scalar(Alu::MovF32, m, [vreg_op("%f_sf_init")]));
        body.emit(Line::scalar(Alu::MovF32, l, [ins::Operand::Imm(ins::Imm::F32(0x3F800000))]));
    }
    body.emit(Line::Label(format!("L_SF_INIT_{tag}")));
}

/// Whether the forward's output starts from a carried sum of values.
pub(crate) fn starts_with_values(spec: &AttentionCodegenSpec) -> bool {
    spec.surface.starts_with_values()
}

/// Emits `dst = 1 / src`: IEEE where the call is accurate.
pub(crate) fn emit_reciprocal(body: &mut Vec<String>, spec: &AttentionCodegenSpec, dst: &str, src: &str) {
    body.emit(if spec.surface.accurate {
        Line::scalar(Alu::DivF32, dst, [ins::Operand::Imm(ins::Imm::F32(1.0f32.to_bits())), vreg_op(src)])
    } else { Line::scalar(Alu::RcpF32, dst, [vreg_op(src)]) });
}

/// Emits `%rd_off`, the byte offset of the statistic (`f32`) of query `tok` of head `bh` (flattened) in `[BH, Sq]`
/// (`[B, Hq, Sq]`), through `tmp`.
pub(crate) use crate::codegen::cute::schedule::order::emit_stats_row_offset;

/// Emits `dst`, the address of row `row`'s carried sum of values (the output's layout).
pub(crate) fn emit_initial_values_row(body: &mut Vec<String>, spec: &AttentionCodegenSpec, dst: &str, row: &QueryRow) {
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_sf_ptr".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_initial_acc".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_sf_ptr", [vreg_op("%rd_sf_ptr")]));
    emit_row_address(body, spec, Side::Query, dst, "%rd_sf_ptr", (&row.tok, "%r_seq_q"), (&row.bh, &row.head), 4 * spec.value_dim);
    emit_part_columns(body, spec, dst, 4);
}

/// Emits `dst +=` the bytes of the columns before the CTA's part of the value head (`%r_vpart_col`, of `elem` bytes
/// each), where the forward splits it (`AttentionCodegenSpec::value_parts`).
pub(crate) fn emit_part_columns(body: &mut Vec<String>, spec: &AttentionCodegenSpec, dst: &str, elem: u32) {
    if spec.value_parts() > 1 {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_vpart_off", [vreg_op("%r_vpart_col"), imm(elem as u64)]));
        body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_vpart_off")]));
    }
}

/// The register a row's carried values weigh in once its sink joins them (`emit_initial_row`), `None` where they weigh 1.
pub(crate) fn carried_alpha(spec: &AttentionCodegenSpec, slot: &str) -> Option<String> {
    (spec.surface.sinks.is_some() && spec.surface.starts_with_values()).then(|| format!("%f_sf_al{slot}"))
}

/// The gate's registers `emit_gate_act` takes, with those its callers add.
pub(crate) const GATE_ACT_F32S: [&str; 8] = ["%f_gx", "%f_ga", "%f_gd", "%f_gs", "%f_gn", "%f_gt0", "%f_gt1", "%f_gt2"];
pub(crate) const GATE_ACT_PREDS: [&str; 1] = ["%p_gneg"];

/// Emits the gate's activation of `%f_gx` into `%f_ga` and, with `slope`, its derivative into `%f_gd`, in `f32`. All follow
/// from `u = e^(-|x|)` (`2^(-|x|)` for the base-2 softplus) without cancelling: `σ(|x|) = 1 / (1 + u)` and `σ(-|x|) = u σ(|x|)`,
/// so a sigmoid's slope `σ(x) σ(-x)` and a SiLU's `σ(x) (1 + x σ(-x))` keep their tails (at `x = 17`, `4.1e-8`, not 0). A
/// softplus adds to `max(x, 0)` the log of `1 + u` to its own size (`emit_log1p_unit_f32`), however small `u`; its slope is
/// `σ(x)` (of `x ln 2` for base 2, which the same `u` gives).
pub(crate) fn emit_gate_act<B: ins::EmitPtx>(body: &mut B, act: GateAct, slope: bool) {
    let base2 = act == GateAct::Softplus2;
    let scale = if base2 { -1.0 } else { -std::f32::consts::LOG2_E };
    body.emit(Line::scalar(Alu::AbsF32, "%f_gt0", [vreg_op("%f_gx")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_gt0", [vreg_op("%f_gt0"), ins::Operand::Imm(ins::Imm::F32(scale.to_bits()))]));
    body.emit(Line::scalar(Alu::Ex2FtzF32, "%f_gt0", [vreg_op("%f_gt0")]));
    // `%f_gs = σ(x)` and `%f_gn = σ(-x)`.
    let sigmoids = |body: &mut B| {
        body.emit(Line::scalar(Alu::AddF32, "%f_gt1", [vreg_op("%f_gt0"), ins::Operand::Imm(ins::Imm::F32(0x3F800000))]));
        body.emit(Line::scalar(Alu::RcpFtzF32, "%f_gs", [vreg_op("%f_gt1")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_gn", [vreg_op("%f_gt0"), vreg_op("%f_gs")]));
        body.emit(Line::scalar(Alu::SetpLtF32, "%p_gneg", [vreg_op("%f_gx"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_gt2", [vreg_op("%f_gn"), vreg_op("%f_gs"), vreg_op("%p_gneg")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_gn", [vreg_op("%f_gs"), vreg_op("%f_gn"), vreg_op("%p_gneg")]));
        body.emit(Line::scalar(Alu::MovF32, "%f_gs", [vreg_op("%f_gt2")]));
    };
    match act {
        GateAct::Sigmoid => {
            sigmoids(body);
            body.emit(Line::scalar(Alu::MovF32, "%f_ga", [vreg_op("%f_gs")]));
            if slope {
                body.emit(Line::scalar(Alu::MulF32, "%f_gd", [vreg_op("%f_gs"), vreg_op("%f_gn")]));
            }
        }
        GateAct::Silu => {
            sigmoids(body);
            body.emit(Line::scalar(Alu::MulF32, "%f_ga", [vreg_op("%f_gx"), vreg_op("%f_gs")]));
            if slope {
                body.emit(Line::scalar(Alu::FmaF32, "%f_gd", [vreg_op("%f_gx"), vreg_op("%f_gn"), ins::Operand::Imm(ins::Imm::F32(0x3F800000))]));
                body.emit(Line::scalar(Alu::MulF32, "%f_gd", [vreg_op("%f_gd"), vreg_op("%f_gs")]));
            }
        }
        GateAct::Softplus | GateAct::Softplus2 => {
            if slope {
                sigmoids(body);
                body.emit(Line::scalar(Alu::MovF32, "%f_gd", [vreg_op("%f_gs")]));
            }
            crate::codegen::rows::primitives::emit_log1p_unit_f32(body, "%f_gt0", "%f_gt1", "%f_gt2", base2);
            body.emit(Line::scalar(Alu::MaxF32, "%f_ga", [vreg_op("%f_gx"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::AddF32, "%f_ga", [vreg_op("%f_ga"), vreg_op("%f_gt1")]));
        }
    }
}

/// Emits `%f_gx`, a 16-bit gate element (`Bf16` or `F16`) in the word `word` of two: its low half where `!high`.
pub(crate) fn emit_gate_element(body: &mut Vec<String>, dtype: ReductionIoDType, word: &str, high: bool) {
    debug_assert!(matches!(dtype, ReductionIoDType::Bf16 | ReductionIoDType::F16));
    if dtype == ReductionIoDType::F16 {
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h_glo".into(), "%h_ghi".into()], src: word.into() }));
        body.emit(Line::scalar(Alu::CvtF32F16, "%f_gx", [vreg_op(if high { "%h_ghi" } else { "%h_glo" })]));
    } else if high {
        body.emit(Line::scalar(Alu::AndB32, "%r_gcv", [vreg_op(word), ins::Operand::Imm(ins::Imm::Hex(0xFFFF0000))]));
        body.emit(Line::scalar(Alu::MovB32, "%f_gx", [vreg_op("%r_gcv")]));
    } else {
        body.emit(Line::scalar(Alu::ShlB32, "%r_gcv", [vreg_op(word), imm(16)]));
        body.emit(Line::scalar(Alu::MovB32, "%f_gx", [vreg_op("%r_gcv")]));
    }
}

/// Emits the addresses of output row `row`'s gate (`%rd_gate_row`) and, where the forward keeps it, of its output before
/// the gate (`%rd_ou_row`, rows of `out_row_bytes`).
pub(crate) fn emit_gate_rows(body: &mut Vec<String>, spec: &AttentionCodegenSpec, row: &QueryRow, out_row_bytes: u32) {
    let Some(gate) = spec.surface.gate else { return };
    let elem = gate.dtype.element_bytes();
    let width = if gate.per_head { 1 } else { spec.value_dim };
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_gate_at".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_gate".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_gate_at", [vreg_op("%rd_gate_at")]));
    emit_row_address(body, spec, Side::Query, "%rd_gate_row", "%rd_gate_at", (&row.tok, "%r_seq_q"), (&row.bh, &row.head), elem * width);
    if !gate.per_head {
        emit_part_columns(body, spec, "%rd_gate_row", elem);
    }
    if gate.keeps_ungated {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_gate_at".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_o_ungated".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_gate_at", [vreg_op("%rd_gate_at")]));
        emit_row_address(body, spec, Side::Query, "%rd_ou_row", "%rd_gate_at", (&row.tok, "%r_seq_q"), (&row.bh, &row.head), out_row_bytes);
        emit_part_columns(body, spec, "%rd_ou_row", out_row_bytes / spec.value_dim);
    }
}

/// Applies a pre-loaded 16-byte (`4 × b32` = `8` 16-bit elements) gate packet `gw_regs` to `8` FP32
/// output registers `regs` (`scale · act(f32(gate))`). Shared between `emit_gate_values` and
/// pipelined coalesced epilogues so gate math has one single source of truth.
pub(crate) fn emit_gate_apply_16bit_v4(body: &mut Vec<String>, gate: Gate, gw_regs: [&str; 4], regs: &[String]) {
    debug_assert!(gate.dtype != ReductionIoDType::F32 && regs.len() == 8);
    let scale = f32::from_bits(gate.scale);
    for (pair, values) in regs.chunks(2).enumerate() {
        for (high, reg) in values.iter().enumerate() {
            emit_gate_element(body, gate.dtype, gw_regs[pair], high == 1);
            emit_gate_act(body, gate.act, false);
            if scale != 1.0 {
                body.emit(Line::scalar(Alu::MulF32, "%f_ga", [vreg_op("%f_ga"), ins::Operand::Imm(ins::Imm::F32(gate.scale))]));
            }
            body.emit(Line::scalar(Alu::MulF32, reg, [vreg_op(reg), vreg_op("%f_ga")]));
        }
    }
}

/// Gates the output's `regs` of columns from `col` on (`col_reg` a register holding it, else the immediate `col`), each by
/// `scale · act(f32(gate))`, the gate's row at `%rd_gate_row` (`emit_gate_rows`) in `gate.dtype`, its loads under `pred`.
pub(crate) fn emit_gate_values(body: &mut Vec<String>, spec: &AttentionCodegenSpec, (col_reg, col): (Option<&str>, u32), regs: &[String], pred: Option<&str>) {
    let Some(gate) = spec.surface.gate else { return };
    let elem = gate.dtype.element_bytes();
    let scale = f32::from_bits(gate.scale);
    let load_words = |body: &mut Vec<String>, off: u32| {
        let words = ["%r_gw0", "%r_gw1", "%r_gw2", "%r_gw3"];
        for dst in words {
            body.emit(Line::scalar(Alu::MovB32, dst, [imm(0)]));
        }
        body.emit(Line::predicated(pred, Typed::read(ins::Space::Global, PtxTy::B32, ("%rd_gate_at", off), &words)));
    };
    let scaled = |body: &mut Vec<String>| {
        emit_gate_act(body, gate.act, false);
        if scale != 1.0 {
            body.emit(Line::scalar(Alu::MulF32, "%f_ga", [vreg_op("%f_ga"), ins::Operand::Imm(ins::Imm::F32(gate.scale))]));
        }
    };
    if gate.per_head {
        if gate.dtype == ReductionIoDType::F32 {
            body.emit(Line::scalar(Alu::MovF32, "%f_gx", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::predicated(pred, Typed::read(ins::Space::Global, PtxTy::F32, "%rd_gate_row", &["%f_gx"])));
        } else {
            body.emit(Line::scalar(Alu::MovB16, "%h_glo", [imm(0)]));
            body.emit(Line::predicated(pred, Typed::read(ins::Space::Global, PtxTy::B16, "%rd_gate_row", &["%h_glo"])));
            body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%r_gw".into(), srcs: vec!["%h_glo".into(), "%h_glo".into()] }));
            emit_gate_element(body, gate.dtype, "%r_gw", false);
        }
        scaled(body);
        for reg in regs {
            body.emit(Line::scalar(Alu::MulF32, reg, [vreg_op(reg), vreg_op("%f_ga")]));
        }
        return;
    }
    match col_reg {
        Some(reg) => body.emit_all([
            Line::scalar(Alu::MulWideU32, "%rd_gate_at", [vreg_op(reg), imm(elem as u64)]),
            Line::scalar(Alu::AddU64, "%rd_gate_at", [vreg_op("%rd_gate_at"), vreg_op("%rd_gate_row")]),
        ]),
        None => body.emit(Line::scalar(Alu::AddU64, "%rd_gate_at", [vreg_op("%rd_gate_row"), imm((col * elem) as u64)])),
    }
    if gate.dtype == ReductionIoDType::F32 {
        // Issue 16-byte `ld.global.v4.b32` (`LDG.E.128`) whenever 4-element FP32 chunks start on a 16-byte boundary.
        if col_reg.is_none() && col.is_multiple_of(4) && spec.value_dim.is_multiple_of(4) && regs.len().is_multiple_of(4) {
            for (blk, chunk) in regs.chunks(4).enumerate() {
                let off = blk as u32 * 16;
                load_words(body, off);
                for (k, reg) in chunk.iter().enumerate() {
                    body.emit(Line::scalar(Alu::MovB32, "%f_gx", [vreg_op(&format!("%r_gw{k}"))]));
                    scaled(body);
                    body.emit(Line::scalar(Alu::MulF32, reg, [vreg_op(reg), vreg_op("%f_ga")]));
                }
            }
            return;
        }
        for (i, reg) in regs.iter().enumerate() {
            body.emit(Line::scalar(Alu::MovF32, "%f_gx", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::predicated(pred, Typed::read(ins::Space::Global, PtxTy::F32, ("%rd_gate_at", i as u32 * 4), &["%f_gx"])));
            scaled(body);
            body.emit(Line::scalar(Alu::MulF32, reg, [vreg_op(reg), vreg_op("%f_ga")]));
        }
        return;
    }
    // Issue 16-byte `ld.global.v4.b32` (`LDG.E.128`) whenever 8-element 16-bit chunks start on a 16-byte boundary.
    if col_reg.is_none() && col.is_multiple_of(8) && spec.value_dim.is_multiple_of(8) && regs.len().is_multiple_of(8) {
        for (blk, chunk) in regs.chunks(8).enumerate() {
            let off = blk as u32 * 16;
            load_words(body, off);
            emit_gate_apply_16bit_v4(body, gate, ["%r_gw0", "%r_gw1", "%r_gw2", "%r_gw3"], chunk);
        }
        return;
    }
    for (pair, values) in regs.chunks(2).enumerate() {
        body.emit(Line::scalar(Alu::MovB32, "%r_gw", [imm(0)]));
        body.emit(Line::predicated(pred, Typed::read(ins::Space::Global, PtxTy::B32, ("%rd_gate_at", pair as u32 * 2 * elem), &["%r_gw"])));
        for (high, reg) in values.iter().enumerate() {
            emit_gate_element(body, gate.dtype, "%r_gw", high == 1);
            scaled(body);
            body.emit(Line::scalar(Alu::MulF32, reg, [vreg_op(reg), vreg_op("%f_ga")]));
        }
    }
}

/// The registers of a gate's helpers (`emit_gate_act`, `emit_gate_element`, `emit_gate_rows`, `emit_gate_values`).
pub(crate) fn gate_registers(spec: &AttentionCodegenSpec) -> Vec<PtxRegDecl> {
    if spec.surface.gate.is_none() {
        return Vec::new();
    }
    vec![
        PtxRegDecl::named(PtxType::F32, &GATE_ACT_F32S),
        PtxRegDecl::named(PtxType::F32, &["%f_gsum"]),
        PtxRegDecl::named(PtxType::B32, &["%r_gw", "%r_gcv", "%r_gw0", "%r_gw1", "%r_gw2", "%r_gw3", "%r_dg0", "%r_dg1", "%r_dg2", "%r_dg3"]),
        PtxRegDecl::named(PtxType::B16, &["%h_glo", "%h_ghi"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_gate_row", "%rd_ou_row", "%rd_gate_at", "%rd_dg_row", "%rd_de_row"]),
        PtxRegDecl::named(PtxType::Pred, &GATE_ACT_PREDS),
    ]
}

/// How a tile of queries lies in shared memory: as a tensor map lands it, atoms of `pitch` rows swizzled `swizzle`, or
/// rows one after another.
#[derive(Debug, Clone, Copy)]
pub(crate) enum QueryTile {
    Atoms { pitch: u32, swizzle: crate::codegen::ir::SwizzleMode },
    Rows,
}

/// Emits `dst`, the shared address of element `col` (a register) of row `local` (a register) of the tile of queries at
/// `tile` laid out `layout`.
fn emit_query_element(body: &mut Vec<String>, spec: &AttentionCodegenSpec, (tile, layout): (&str, QueryTile), (local, col): (&str, &str), dst: &str) {
    let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
    if elem.is_power_of_two() {
        body.emit(Line::scalar(Alu::ShlB32, "%r_pl_bytes", [vreg_op(col), imm(elem.trailing_zeros() as u64)]));
    } else {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_pl_bytes", [vreg_op(col), imm(elem as u64)]));
    }
    match layout {
        QueryTile::Atoms { pitch, swizzle } => {
            let atom = crate::codegen::tma::tma_atom_bytes(spec.dtype, swizzle, spec.head_cols());
            if atom.is_power_of_two() {
                body.emit(Line::scalar(Alu::ShrU32, "%r_pl_atom", [vreg_op("%r_pl_bytes"), imm(atom.trailing_zeros() as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_pl_bytes", [vreg_op("%r_pl_bytes"), imm((atom - 1) as u64)]));
            } else {
                body.emit(Line::scalar(Alu::DivU32, "%r_pl_atom", [vreg_op("%r_pl_bytes"), imm(atom as u64)]));
                body.emit(Line::scalar(Alu::RemU32, "%r_pl_bytes", [vreg_op("%r_pl_bytes"), imm(atom as u64)]));
            }
            body.emit(Line::scalar(Alu::MadLoU32, &dst, [vreg_op(&local), imm(atom as u64), vreg_op("%r_pl_bytes")]));
            crate::codegen::tma::emit_tma_swizzle(body, dst, "%r_pl_bytes", swizzle);
            body.emit(Line::scalar(Alu::MadLoU32, dst, [vreg_op("%r_pl_atom"), imm((pitch * atom) as u64), vreg_op(dst)]));
        }
        QueryTile::Rows => {
            let row_bytes = elem * spec.head_cols();
            body.emit(Line::scalar(Alu::MadLoU32, dst, [vreg_op(local), imm(row_bytes as u64), vreg_op("%r_pl_bytes")]));
            crate::codegen::tma::emit_swizzle(
                body,
                dst,
                "%r_pl_bytes",
                crate::codegen::tma::row_bank_swizzle(row_bytes),
            );
        }
    }
    body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(dst), vreg_op(tile)]));
}

/// Emits `f32` `dst` of the element in the queries' type at shared address `at`.
fn emit_load_query_element(body: &mut Vec<String>, spec: &AttentionCodegenSpec, at: &str, dst: &str) {
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B16, dst: vec!["%h_pl".into()], addr: ins::Addr { base: vreg_op(at), offset: 0 } }));
    if spec.dtype == crate::codegen::ir::MmaDType::F16 {
        body.emit(Line::scalar(Alu::CvtF32F16, dst, [vreg_op("%h_pl")]));
    } else {
        body.emit(Line::scalar(Alu::CvtU32U16, "%r_pl_bytes", [vreg_op("%h_pl")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_pl_bytes", [vreg_op("%r_pl_bytes"), imm(16)]));
        body.emit(Line::scalar(Alu::MovB32, dst, [vreg_op("%r_pl_bytes")]));
    }
}

/// Emits `f32` `(dst_a, dst_b)` of two adjacent 16-bit elements in one 4-byte aligned shared word at `at`.
fn emit_load_query_pair(body: &mut Vec<String>, spec: &AttentionCodegenSpec, at: &str, (dst_a, dst_b): (&str, &str)) {
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%b_pl_in".into()], addr: ins::Addr { base: vreg_op(at), offset: 0 } }));
    if spec.dtype == crate::codegen::ir::MmaDType::F16 {
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h_pl".into(), "%h_pl1".into()], src: "%b_pl_in".into() }));
        body.emit(Line::scalar(Alu::CvtF32F16, dst_a, [vreg_op("%h_pl")]));
        body.emit(Line::scalar(Alu::CvtF32F16, dst_b, [vreg_op("%h_pl1")]));
    } else {
        body.emit(Line::scalar(Alu::ShlB32, "%r_pl_bytes", [vreg_op("%b_pl_in"), imm(16)]));
        body.emit(Line::scalar(Alu::MovB32, dst_a, [vreg_op("%r_pl_bytes")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_pl_bytes", [vreg_op("%b_pl_in"), ins::Operand::Imm(ins::Imm::Hex(0xFFFF0000))]));
        body.emit(Line::scalar(Alu::MovB32, dst_b, [vreg_op("%r_pl_bytes")]));
    }
}

/// Emits the store of `f32` `src`, rounded once to the queries' type, at shared address `at`.
fn emit_store_query_element(body: &mut Vec<String>, spec: &AttentionCodegenSpec, at: &str, src: &str) {
    let cvt = if spec.dtype == crate::codegen::ir::MmaDType::F16 { Alu::CvtF16F32 } else { Alu::CvtBf16F32 };
    body.emit(Line::scalar(cvt, "%h_pl", [vreg_op(&src)]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B16, src: vec![vreg_op("%h_pl")], addr: ins::Addr { base: vreg_op(at), offset: 0 } }));
}

/// Emits the packed 32-bit store of two adjacent 16-bit elements `(src_a, src_b)` at 4-byte aligned `at`.
fn emit_store_query_pair(body: &mut Vec<String>, spec: &AttentionCodegenSpec, at: &str, (src_a, src_b): (&str, &str)) {
    let cvt = Alu::pack_16x2(spec.dtype != crate::codegen::ir::MmaDType::F16);
    body.emit(Line::scalar(cvt, "%b_pl_out", [vreg_op(&src_b), vreg_op(&src_a)]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%b_pl_out")], addr: ins::Addr { base: vreg_op(at), offset: 0 } }));
}

/// Computes the 64-bit byte offset `((batch * seq + tok) * (rotary_dim / 2)) * 4` into `dst_u64`
/// for token `tok` of head `bh` on `side` without 32-bit overflow even when `B * S * half >= 2^32`.
pub(crate) fn emit_rope_row_byte_offset<B: crate::codegen::inst::EmitPtx>(
    body: &mut B,
    spec: &AttentionCodegenSpec,
    rope: Rope,
    side: Side,
    (tok, bh): (&str, &str),
    (dst_u64, tmp_u64, tmp_u32): (&str, &str, &str),
) {
    let half = rope.rotary_dim / 2;
    let (seq, heads) = match side {
        Side::Query => ("%r_seq_q", spec.surface.heads),
        Side::Key => ("%r_seq_kv", spec.surface.heads / spec.gqa_ratio),
    };
    if rope.rows {
        let batch = match spec.surface.layout {
            AttentionLayout::Bshd => "%r_batch",
            AttentionLayout::Bhsd => {
                if heads == 1 {
                    bh
                } else {
                    emit_divide(body, tmp_u32, bh, heads);
                    tmp_u32
                }
            }
        };
        body.emit(Line::scalar(Alu::MulWideU32, dst_u64, [vreg_op(batch), vreg_op(seq)]));
        body.emit(Line::scalar(Alu::CvtU64U32, tmp_u64, [vreg_op(tok)]));
        body.emit(Line::scalar(Alu::AddU64, dst_u64, [vreg_op(dst_u64), vreg_op(tmp_u64)]));
        body.emit(Line::scalar(Alu::MulLoU64, dst_u64, [vreg_op(dst_u64), imm((4 * half) as u64)]));
    } else {
        body.emit(Line::scalar(Alu::MulWideU32, dst_u64, [vreg_op(tok), imm((4 * half) as u64)]));
    }
}

/// Emits the query prologue (`AttentionSurface::query_prologue`) over rows `0..num_rows` of the tile of queries at
/// `tile` laid out `layout` (with logical block row offset `logical_base`, `None` for 0), striped across `num_warps`
/// warps (`warp_id` in `0..num_warps`). Each warp cooperates across its 32 lanes on one row at a time:
/// - RMSNorm sum-of-squares accumulates across lanes with a 5-step warp butterfly reduction (32× shorter latency chain),
/// - rotary `(cos, sin)` and norm-weight loads coalesce across lanes `0..31`, and
/// - saved `Q'` (`prologue.keeps`) writes 16-byte chunks coalesced along each row after `bar.warp.sync`.
///
/// Rows past `%r_seq_q` stay as they came.
fn emit_prologue_params(body: &mut Vec<String>, prologue: QueryPrologue) {
    body.emit(Line::scalar(Alu::AndB32, "%r_pl_l", [vreg_op("%r_tid"), imm(31)]));
    if prologue.keeps {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_pl_qout".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_q_prologued".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_pl_qout", [vreg_op("%rd_pl_qout")]));
    }
    if prologue.rope.is_some() {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_pl_cos_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_query_cos".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_pl_cos_base", [vreg_op("%rd_pl_cos_base")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_pl_sin_base".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_query_sin".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_pl_sin_base", [vreg_op("%rd_pl_sin_base")]));
    }
    if prologue.norm_eps.is_some() {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_pl_w".into()], addr: ins::Addr { base: ins::Operand::Symbol("ptr_query_norm".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_pl_w", [vreg_op("%rd_pl_w")]));
    }
}

fn emit_keep_prologued_row(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (tile, layout): (&str, QueryTile),
    row: &QueryRow,
    elem: u32,
    tag: &str,
) {
    let d = spec.head_dim;
    body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    emit_row_address(body, spec, Side::Query, "%rd_pl_row", "%rd_pl_qout", (&row.tok, "%r_seq_q"), (&row.bh, &row.head), elem * d);
    let step = 16 / elem;
    body.emit(Line::scalar(Alu::ShlB32, "%r_pl_c", [vreg_op("%r_pl_l"), imm(step.trailing_zeros() as u64)]));
    body.emit(Line::Label(format!("L_PL_KEEP_{tag}")));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_pl_loop", [vreg_op("%r_pl_c"), imm(d as u64)]));
    body.emit(Line::guarded("%p_pl_loop", false, Typed::Bra { target: format!("L_PL_KEEP_END_{tag}") }));
    emit_query_element(body, spec, (tile, layout), ("%r_pl_r", "%r_pl_c"), "%r_pl_a");
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pl_k0".into(), "%r_pl_k1".into(), "%r_pl_k2".into(), "%r_pl_k3".into()], addr: ins::Addr::from("%r_pl_a") }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_pl_ptr", [vreg_op("%r_pl_c"), imm(elem as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_pl_ptr", [vreg_op("%rd_pl_ptr"), vreg_op("%rd_pl_row")]));
    body.emit(Line::predicated((spec.value_parts() > 1).then_some("%p_vpart0"),
        Typed::write(ins::Space::Global, PtxTy::B32, "%rd_pl_ptr", &["%r_pl_k0", "%r_pl_k1", "%r_pl_k2", "%r_pl_k3"])));
    body.emit(Line::scalar(Alu::AddU32, "%r_pl_c", [vreg_op("%r_pl_c"), imm((32 * step) as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_PL_KEEP_{tag}") }));
    body.emit(Line::Label(format!("L_PL_KEEP_END_{tag}")));
}

/// Emits the SMEM address of the partner column `col_a + pairs` for half-split RoPE, reusing
/// `addr_a` via a single `add`/`xor` whenever the layout permits and falling back to `emit_query_element`.
fn emit_half_rope_partner_addr(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (tile, layout): (&str, QueryTile),
    (addr_a, addr_b, col_b): (&str, &str, &str),
    (elem, pairs, first): (u32, u32, u32),
) {
    let half_bytes = elem * pairs;
    match layout {
        QueryTile::Atoms { pitch, swizzle } => {
            let atom = crate::codegen::tma::tma_atom_bytes(spec.dtype, swizzle, spec.head_cols());
            if half_bytes.is_multiple_of(atom) {
                body.emit(Line::scalar(Alu::AddU32, addr_b, [vreg_op(addr_a), imm(((half_bytes / atom) * pitch * atom) as u64)]));
                return;
            }
            if half_bytes < atom
                && half_bytes.is_power_of_two()
                && atom.is_multiple_of(2 * half_bytes)
                && (first * elem).is_multiple_of(2 * half_bytes)
                && 1024u32.is_multiple_of(2 * half_bytes)
            {
                body.emit(Line::scalar(Alu::XorB32, addr_b, [vreg_op(addr_a), imm(half_bytes as u64)]));
                return;
            }
        }
        QueryTile::Rows => {
            let row_bytes = elem * spec.head_cols();
            let swz = crate::codegen::tma::row_bank_swizzle(row_bytes);
            if half_bytes.is_power_of_two()
                && (first * elem).is_multiple_of(2 * half_bytes)
                && row_bytes.is_multiple_of(2 * half_bytes)
                && 1024u32.is_multiple_of(2 * half_bytes)
                && (swz.bits() == 0 || half_bytes < (1u32 << (swz.base() + swz.shift())))
            {
                body.emit(Line::scalar(Alu::XorB32, addr_b, [vreg_op(addr_a), imm(half_bytes as u64)]));
                return;
            }
        }
    }
    emit_query_element(body, spec, (tile, layout), ("%r_pl_r", col_b), addr_b);
}

/// Emits the 5-step warp-butterfly RMSNorm reduction of `%f_pl_ss` into `%f_pl_r = rsqrt(mean(x^2) + eps)`.
fn emit_rmsnorm_warp_rsqrt(body: &mut Vec<String>, d: u32, eps: u32) {
    for delta in [16u32, 8, 4, 2, 1] {
        body.emit(Line::scalar(Alu::MovB32, "%b_pl_in", [vreg_op("%f_pl_ss")]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_pl_out".into(), src: "%b_pl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%f_pl_w", [vreg_op("%b_pl_out")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_pl_ss", [vreg_op("%f_pl_ss"), vreg_op("%f_pl_w")]));
    }
    body.emit(Line::scalar(Alu::MulF32, "%f_pl_ss", [vreg_op("%f_pl_ss"), ins::Operand::Imm(ins::Imm::F32((1.0f32 / d as f32).to_bits()))]));
    body.emit(Line::scalar(Alu::AddF32, "%f_pl_ss", [vreg_op("%f_pl_ss"), ins::Operand::Imm(ins::Imm::F32(eps))]));
    body.emit(Line::scalar(Alu::RsqrtF32, "%f_pl_r", [vreg_op("%f_pl_ss")]));
}

/// Emits one 2D rotary turn `(xa, xb) * (c, s) -> (ya, yb)` (safe when `dst` aliases `src`).
fn emit_rope_turn(body: &mut Vec<String>, (xa, xb): (&str, &str), (c, s): (&str, &str), (ya, yb): (&str, &str)) {
    body.emit(Line::scalar(Alu::MulF32, "%f_pl_ya", [vreg_op(xb), vreg_op(s)]));
    body.emit(Line::scalar(Alu::NegF32, "%f_pl_ya", [vreg_op("%f_pl_ya")]));
    body.emit(Line::scalar(Alu::FmaF32, "%f_pl_ya", [vreg_op(xa), vreg_op(c), vreg_op("%f_pl_ya")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_pl_yb", [vreg_op(xa), vreg_op(s)]));
    body.emit(Line::scalar(Alu::FmaF32, yb, [vreg_op(xb), vreg_op(c), vreg_op("%f_pl_yb")]));
    if ya != "%f_pl_ya" {
        body.emit(Line::scalar(Alu::MovF32, ya, [vreg_op("%f_pl_ya")]));
    }
}

/// Emits the outer prologue loop over rows `0..num_rows`, grouping `packed_heads` heads per token
/// so `on_token` (`cos`/`sin` setup or loads) executes once per token instead of once per head.
fn emit_prologue_row_loop(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (num_rows, logical_base, warp_id, num_warps): (u32, Option<&str>, &str, u32),
    tag: &str,
    keeps: bool,
    on_token: &dyn Fn(&mut Vec<String>, &QueryRow),
    on_row: &dyn Fn(&mut Vec<String>, &QueryRow),
) {
    let p = spec.packed_heads;
    let tok_grouped = p > 1
        && spec.valid_q_rows() == spec.block_q
        && num_rows.is_multiple_of(p)
        && num_rows >= p * num_warps;
    let (iter_reg, limit, skip_lbl, step) = if tok_grouped {
        ("%r_pl_t", num_rows / p, format!("L_PL_TOK_NEXT_{tag}"), num_warps)
    } else {
        ("%r_pl_r", num_rows, format!("L_PL_NEXT_{tag}"), num_warps)
    };
    body.emit(Line::scalar(Alu::MovU32, &iter_reg, [vreg_op(&warp_id)]));
    body.emit(Line::Label(format!("L_PL_ROW_{tag}")));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_pl_in", [vreg_op(&iter_reg), imm(limit as u64)]));
    body.emit(Line::guarded("%p_pl_in", false, Typed::Bra { target: format!("L_PL_DONE_{tag}") }));
    if tok_grouped {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_pl_r", [vreg_op("%r_pl_t"), imm(p as u64)]));
    }
    body.emit(match logical_base {
        Some(base) => Line::scalar(Alu::AddU32, "%r_pl_local", [vreg_op(base), vreg_op("%r_pl_r")]),
        None => Line::scalar(Alu::MovU32, "%r_pl_local", [vreg_op("%r_pl_r")]),
    });
    let row = emit_query_row(body, spec, "p", "%r_pl_local");
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_pl_in", [vreg_op(&row.tok), vreg_op("%r_seq_q")]));
    body.emit(Line::guarded("%p_pl_in", true, Typed::Bra { target: skip_lbl.to_string() }));
    on_token(body, &row);
    if tok_grouped {
        body.emit(Line::scalar(Alu::MovU32, "%r_pl_w", [imm(0)]));
        body.emit(Line::Label(format!("L_PL_HEAD_{tag}")));
        on_row(body, &row);
        body.emit(Line::scalar(Alu::AddU32, "%r_pl_r", [vreg_op("%r_pl_r"), imm(1)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_pl_w", [vreg_op("%r_pl_w"), imm(1)]));
        if keeps {
            body.emit(Line::scalar(Alu::AddU32, &row.bh, [vreg_op(&row.bh), imm(1)]));
            body.emit(Line::scalar(Alu::AddU32, &row.head, [vreg_op(&row.head), imm(1)]));
        }
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_pl_loop", [vreg_op("%r_pl_w"), imm(p as u64)]));
        body.emit(Line::guarded("%p_pl_loop", false, Typed::Bra { target: format!("L_PL_HEAD_{tag}") }));
    } else {
        on_row(body, &row);
    }
    body.emit(Line::Label(skip_lbl.to_string()));
    body.emit(Line::scalar(Alu::AddU32, iter_reg, [vreg_op(iter_reg), imm(step as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_PL_ROW_{tag}") }));
    body.emit(Line::Label(format!("L_PL_DONE_{tag}")));
}

/// One warp holds two 16-bit values per lane for each complete 64-column
/// group. The activation and its register declarations share the same split.
struct QueryGroups {
    prologue: QueryPrologue,
    eps: u32,
    chunks: u32,
    rot_groups: u32,
    interleaved: bool,
    first: u32,
}

fn fast_query_prologue_cfg(spec: &AttentionCodegenSpec) -> Option<QueryGroups> {
    let prologue = spec.surface.query_prologue?;
    let eps = prologue.norm_eps?;
    let elem = spec.dtype.checked_tile_bytes(1)?;
    let d = spec.head_dim;
    if elem != 2 || d == 0 || !d.is_multiple_of(64) {
        return None;
    }
    let (rot_groups, interleaved, first) = match prologue.rope {
        None => (0, false, 0),
        Some(rope) => {
            let start = if rope.trailing { d.checked_sub(rope.rotary_dim)? } else { 0 };
            if rope.rotary_dim == 0 || !rope.rotary_dim.is_multiple_of(64) || !start.is_multiple_of(64) {
                return None;
            }
            (rope.rotary_dim / 64, rope.interleaved, start)
        }
    };
    Some(QueryGroups { prologue, eps, chunks: d / 64, rot_groups, interleaved, first })
}

fn emit_query_prologue_fast(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (tile, layout): (&str, QueryTile),
    loop_cfg: (u32, Option<&str>, &str, u32),
    tag: &str,
    QueryGroups { prologue, eps, chunks, rot_groups, interleaved, first }: QueryGroups,
) {
    let d = spec.head_dim;
    let rot_start_blk = first / 64;
    let rot_end_blk = rot_start_blk + rot_groups;
    let pairs = rot_groups * 32;
    let rope_first = prologue.rope.is_some() && prologue.rope_first;
    let half_rope = prologue.rope.is_some() && !interleaved;
    let lane_pairs: Vec<(u32, u32, bool, Option<u32>)> = (0..chunks)
        .map(|b| {
            let in_rot = b >= rot_start_blk && b < rot_end_blk;
            if half_rope && in_rot {
                let g = b - rot_start_blk;
                (first + g * 32, first + g * 32 + pairs, false, Some(g))
            } else {
                (b * 64, b * 64 + 1, true, (interleaved && in_rot).then(|| b - rot_start_blk))
            }
        })
        .collect();

    emit_prologue_params(body, prologue);
    for (idx, &(base_a, base_b, adjacent, _)) in lane_pairs.iter().enumerate() {
        let (wa, wb) = (format!("%f_pl_w{}", 2 * idx), format!("%f_pl_w{}", 2 * idx + 1));
        if adjacent {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_pl_c", [vreg_op("%r_pl_l"), imm(2), imm(base_a as u64)]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_pl_ptr", [vreg_op("%r_pl_c"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_pl_ptr", [vreg_op("%rd_pl_ptr"), vreg_op("%rd_pl_w")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![wa.to_string().into(), wb.to_string().into()], addr: ins::Addr::from("%rd_pl_ptr") }));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_pl_c", [vreg_op("%r_pl_l"), imm(base_a as u64)]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_pl_ptr", [vreg_op("%r_pl_c"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_pl_ptr", [vreg_op("%rd_pl_ptr"), vreg_op("%rd_pl_w")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![wa.to_string().into()], addr: ins::Addr::from("%rd_pl_ptr") }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![wb.to_string().into()], addr: ins::Addr { base: vreg_op("%rd_pl_ptr"), offset: ((base_b - base_a) * 4) as i64 } }));
        }
    }

    let load_cos_sin = |body: &mut Vec<String>, row: &QueryRow| {
        if let Some(rope) = prologue.rope {
            emit_rope_row_byte_offset(body, spec, rope, Side::Query, (&row.tok, &row.bh), ("%rd_pl_cs", "%rd_pl_ptr", "%r_pl_b"));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_pl_row", [vreg_op("%r_pl_l"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_pl_cs", [vreg_op("%rd_pl_cs"), vreg_op("%rd_pl_row")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_pl_cos", [vreg_op("%rd_pl_cs"), vreg_op("%rd_pl_cos_base")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_pl_cs", [vreg_op("%rd_pl_cs"), vreg_op("%rd_pl_sin_base")]));
            for g in 0..rot_groups {
                let off = if g == 0 { String::new() } else { format!(" + {}", g * 128) };
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_pl_c{g}").into()], addr: ins::Addr::from(format!("%rd_pl_cos{off}").as_str()) }));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_pl_s{g}").into()], addr: ins::Addr::from(format!("%rd_pl_cs{off}").as_str()) }));
            }
        }
    };

    emit_prologue_row_loop(body, spec, loop_cfg, tag, prologue.keeps, &load_cos_sin, &|body, row| {
        for (idx, &(base_a, base_b, adjacent, _)) in lane_pairs.iter().enumerate() {
            let (xa, xb) = (format!("%f_pl_x{}", 2 * idx), format!("%f_pl_x{}", 2 * idx + 1));
            let (aa, ab) = (format!("%r_pl_a{}", 2 * idx), format!("%r_pl_a{}", 2 * idx + 1));
            if adjacent {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_pl_ca", [vreg_op("%r_pl_l"), imm(2), imm(base_a as u64)]));
                emit_query_element(body, spec, (tile, layout), ("%r_pl_r", "%r_pl_ca"), &aa);
                emit_load_query_pair(body, spec, &aa, (&xa, &xb));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_pl_ca", [vreg_op("%r_pl_l"), imm(base_a as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_pl_cb", [vreg_op("%r_pl_l"), imm(base_b as u64)]));
                emit_query_element(body, spec, (tile, layout), ("%r_pl_r", "%r_pl_ca"), &aa);
                emit_half_rope_partner_addr(body, spec, (tile, layout), (&aa, &ab, "%r_pl_cb"), (2, pairs, first));
                emit_load_query_element(body, spec, &aa, &xa);
                emit_load_query_element(body, spec, &ab, &xb);
            }
        }
        let apply_rope = |body: &mut Vec<String>| {
            for (idx, &(_, _, _, rot_g)) in lane_pairs.iter().enumerate() {
                if let Some(g) = rot_g {
                    let (xa, xb) = (format!("%f_pl_x{}", 2 * idx), format!("%f_pl_x{}", 2 * idx + 1));
                    let (cg, sg) = (format!("%f_pl_c{g}"), format!("%f_pl_s{g}"));
                    emit_rope_turn(body, (&xa, &xb), (&cg, &sg), (&xa, &xb));
                }
            }
        };
        if rope_first {
            apply_rope(body);
        }
        body.emit(Line::scalar(Alu::MovF32, "%f_pl_ss", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        for i in 0..(2 * chunks) {
            body.emit(Line::scalar(Alu::FmaF32, "%f_pl_ss", [vreg_op(&format!("%f_pl_x{i}")), vreg_op(&format!("%f_pl_x{i}")), vreg_op("%f_pl_ss")]));
        }
        emit_rmsnorm_warp_rsqrt(body, d, eps);
        for i in 0..(2 * chunks) {
            body.emit(Line::scalar(Alu::MulF32, &format!("%f_pl_x{i}"), [vreg_op(&format!("%f_pl_x{i}")), vreg_op("%f_pl_r")]));
            body.emit(Line::scalar(Alu::MulF32, &format!("%f_pl_x{i}"), [vreg_op(&format!("%f_pl_x{i}")), vreg_op(&format!("%f_pl_w{i}"))]));
        }
        if !rope_first && prologue.rope.is_some() {
            apply_rope(body);
        }
        for (idx, &(_, _, adjacent, _)) in lane_pairs.iter().enumerate() {
            let (xa, xb) = (format!("%f_pl_x{}", 2 * idx), format!("%f_pl_x{}", 2 * idx + 1));
            let (aa, ab) = (format!("%r_pl_a{}", 2 * idx), format!("%r_pl_a{}", 2 * idx + 1));
            if adjacent {
                emit_store_query_pair(body, spec, &aa, (&xa, &xb));
            } else {
                emit_store_query_element(body, spec, &aa, &xa);
                emit_store_query_element(body, spec, &ab, &xb);
            }
        }
        if prologue.keeps {
            emit_keep_prologued_row(body, spec, (tile, layout), row, 2, tag);
        }
    });
}

pub(crate) fn emit_query_prologue(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (tile, layout): (&str, QueryTile),
    loop_cfg: (u32, Option<&str>, &str, u32),
    tag: &str,
) {
    let Some(prologue) = spec.surface.query_prologue else { return };
    if let Some(cfg) = fast_query_prologue_cfg(spec) {
        emit_query_prologue_fast(body, spec, (tile, layout), loop_cfg, tag, cfg);
        return;
    }
    let d = spec.head_dim;
    let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
    let pairs = prologue.rope.map_or(0, |rope| rope.rotary_dim / 2);
    let (first, last) = match prologue.rope {
        Some(rope) => {
            let start = if rope.trailing { d - rope.rotary_dim } else { 0 };
            (start, start + rope.rotary_dim)
        }
        None => (0, 0),
    };
    let rope_first = prologue.rope.is_some() && prologue.rope_first;
    emit_prologue_params(body, prologue);
    let element = |body: &mut Vec<String>, col: &str, dst: &str| emit_query_element(body, spec, (tile, layout), ("%r_pl_r", col), dst);
    let interleaved_vec = prologue.rope.is_some_and(|rope| rope.interleaved) && elem == 2 && first.is_multiple_of(2);
    let pair = |body: &mut Vec<String>| {
        let Some(rope) = prologue.rope else { return };
        if interleaved_vec {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_pl_ca", [vreg_op("%r_pl_p"), imm(2), imm(first as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_pl_cb", [vreg_op("%r_pl_ca"), imm(1)]));
            element(body, "%r_pl_ca", "%r_pl_a");
            emit_load_query_pair(body, spec, "%r_pl_a", ("%f_pl_xa", "%f_pl_xb"));
            return;
        }
        if rope.interleaved {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_pl_ca", [vreg_op("%r_pl_p"), imm(2), imm(first as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_pl_cb", [vreg_op("%r_pl_ca"), imm(1)]));
            element(body, "%r_pl_ca", "%r_pl_a");
            element(body, "%r_pl_cb", "%r_pl_bb");
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_pl_ca", [vreg_op("%r_pl_p"), imm(first as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_pl_cb", [vreg_op("%r_pl_ca"), imm(pairs as u64)]));
            element(body, "%r_pl_ca", "%r_pl_a");
            emit_half_rope_partner_addr(body, spec, (tile, layout), ("%r_pl_a", "%r_pl_bb", "%r_pl_cb"), (elem, pairs, first));
        }
        emit_load_query_element(body, spec, "%r_pl_a", "%f_pl_xa");
        emit_load_query_element(body, spec, "%r_pl_bb", "%f_pl_xb");
    };
    let turn = |body: &mut Vec<String>| {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_pl_row", [vreg_op("%r_pl_p"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_pl_ptr", [vreg_op("%rd_pl_row"), vreg_op("%rd_pl_cos")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_pl_c".into()], addr: ins::Addr::from("%rd_pl_ptr") }));
        body.emit(Line::scalar(Alu::AddU64, "%rd_pl_ptr", [vreg_op("%rd_pl_row"), vreg_op("%rd_pl_cs")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_pl_s".into()], addr: ins::Addr::from("%rd_pl_ptr") }));
        emit_rope_turn(body, ("%f_pl_xa", "%f_pl_xb"), ("%f_pl_c", "%f_pl_s"), ("%f_pl_ya", "%f_pl_yb"));
    };
    // Columns `0..d` striped across the 32 lanes of the warp, skipping `[skip_from, skip_to)`.
    // Vectorizes adjacent 16-bit elements (`ld.shared.b32`) whenever bounds are even.
    let columns = |body: &mut Vec<String>,
                   (skip_from, skip_to): (u32, u32),
                   label: &str,
                   each_one: &dyn Fn(&mut Vec<String>),
                   each_two: &dyn Fn(&mut Vec<String>)| {
        let vec2 = elem == 2 && d.is_multiple_of(2) && skip_from.is_multiple_of(2) && skip_to.is_multiple_of(2);
        let step = if vec2 { 64 } else { 32 };
        body.emit(if vec2 { Line::scalar(Alu::ShlB32, "%r_pl_c", [vreg_op("%r_pl_l"), imm(1)]) }
            else { Line::scalar(Alu::MovU32, "%r_pl_c", [vreg_op("%r_pl_l")]) });
        body.emit(Line::Label(format!("L_PL_{label}_{tag}")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_pl_loop", [vreg_op("%r_pl_c"), imm(d.into())]));
        body.emit(Line::guarded("%p_pl_loop", false, Typed::Bra { target: format!("L_PL_{label}_END_{tag}") }));
        if skip_to > skip_from {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_pl_skip", [vreg_op("%r_pl_c"), imm(skip_from as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_pl_loop", [vreg_op("%r_pl_c"), imm(skip_to as u64)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_pl_skip", [vreg_op("%p_pl_skip"), vreg_op("%p_pl_loop")]));
            body.emit(Line::guarded("%p_pl_skip", false, Typed::Bra { target: format!("L_PL_{label}_NEXT_{tag}") }));
        }
        element(body, "%r_pl_c", "%r_pl_a");
        if vec2 {
            emit_load_query_pair(body, spec, "%r_pl_a", ("%f_pl_xa", "%f_pl_xb"));
            each_two(body);
        } else {
            emit_load_query_element(body, spec, "%r_pl_a", "%f_pl_xa");
            each_one(body);
        }
        body.emit(Line::Label(format!("L_PL_{label}_NEXT_{tag}")));
        body.emit(Line::scalar(Alu::AddU32, "%r_pl_c", [vreg_op("%r_pl_c"), imm(step as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_PL_{label}_{tag}") }));
        body.emit(Line::Label(format!("L_PL_{label}_END_{tag}")));
    };
    let each_pair = |body: &mut Vec<String>, label: &str, each: &dyn Fn(&mut Vec<String>)| {
        body.emit(Line::scalar(Alu::MovU32, "%r_pl_p", [vreg_op("%r_pl_l")]));
        body.emit(Line::Label(format!("L_PL_{label}_{tag}")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_pl_loop", [vreg_op("%r_pl_p"), imm(pairs as u64)]));
        body.emit(Line::guarded("%p_pl_loop", false, Typed::Bra { target: format!("L_PL_{label}_END_{tag}") }));
        pair(body);
        each(body);
        body.emit(Line::scalar(Alu::AddU32, "%r_pl_p", [vreg_op("%r_pl_p"), imm(32)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_PL_{label}_{tag}") }));
        body.emit(Line::Label(format!("L_PL_{label}_END_{tag}")));
    };
    let normed = |body: &mut Vec<String>, x: &str, col: &str| {
        if prologue.norm_eps.is_some() {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_pl_ptr", [vreg_op(col), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_pl_ptr", [vreg_op("%rd_pl_ptr"), vreg_op("%rd_pl_w")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_pl_w".into()], addr: ins::Addr::from("%rd_pl_ptr") }));
            body.emit(Line::scalar(Alu::MulF32, x, [vreg_op(x), vreg_op("%f_pl_r")]));
            body.emit(Line::scalar(Alu::MulF32, x, [vreg_op(x), vreg_op("%f_pl_w")]));
        }
    };
    let normed_adj = |body: &mut Vec<String>, (xa, xb): (&str, &str), col: &str| {
        if prologue.norm_eps.is_some() {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_pl_ptr", [vreg_op(col), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_pl_ptr", [vreg_op("%rd_pl_ptr"), vreg_op("%rd_pl_w")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_pl_w".into()], addr: ins::Addr::from("%rd_pl_ptr") }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_pl_c".into()], addr: ins::Addr { base: vreg_op("%rd_pl_ptr"), offset: 4 } }));
            body.emit(Line::scalar(Alu::MulF32, xa, [vreg_op(xa), vreg_op("%f_pl_r")]));
            body.emit(Line::scalar(Alu::MulF32, xb, [vreg_op(xb), vreg_op("%f_pl_r")]));
            body.emit(Line::scalar(Alu::MulF32, xa, [vreg_op(xa), vreg_op("%f_pl_w")]));
            body.emit(Line::scalar(Alu::MulF32, xb, [vreg_op(xb), vreg_op("%f_pl_c")]));
        }
    };
    let on_token = |body: &mut Vec<String>, row: &QueryRow| {
        if let Some(rope) = prologue.rope {
            emit_rope_row_byte_offset(body, spec, rope, Side::Query, (&row.tok, &row.bh), ("%rd_pl_cs", "%rd_pl_ptr", "%r_pl_b"));
            body.emit(Line::scalar(Alu::AddU64, "%rd_pl_cos", [vreg_op("%rd_pl_cs"), vreg_op("%rd_pl_cos_base")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_pl_cs", [vreg_op("%rd_pl_cs"), vreg_op("%rd_pl_sin_base")]));
        }
    };
    emit_prologue_row_loop(body, spec, loop_cfg, tag, prologue.keeps, &on_token, &|body, row| {
        if let Some(eps) = prologue.norm_eps {
            body.emit(Line::scalar(Alu::MovF32, "%f_pl_ss", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            if rope_first {
                each_pair(body, "SUMPAIR", &|body| {
                    turn(body);
                    body.emit(Line::scalar(Alu::FmaF32, "%f_pl_ss", [vreg_op("%f_pl_ya"), vreg_op("%f_pl_ya"), vreg_op("%f_pl_ss")]));
                    body.emit(Line::scalar(Alu::FmaF32, "%f_pl_ss", [vreg_op("%f_pl_yb"), vreg_op("%f_pl_yb"), vreg_op("%f_pl_ss")]));
                });
            }
            let skip = if rope_first { (first, last) } else { (0, 0) };
            if skip.1 - skip.0 < d {
                columns(
                    body,
                    skip,
                    "SUM",
                    &|body| body.emit(Line::scalar(Alu::FmaF32, "%f_pl_ss", [vreg_op("%f_pl_xa"), vreg_op("%f_pl_xa"), vreg_op("%f_pl_ss")])),
                    &|body| {
                        body.emit(Line::scalar(Alu::FmaF32, "%f_pl_ss", [vreg_op("%f_pl_xa"), vreg_op("%f_pl_xa"), vreg_op("%f_pl_ss")]));
                        body.emit(Line::scalar(Alu::FmaF32, "%f_pl_ss", [vreg_op("%f_pl_xb"), vreg_op("%f_pl_xb"), vreg_op("%f_pl_ss")]));
                    },
                );
            }
            emit_rmsnorm_warp_rsqrt(body, d, eps);
            // Order all lanes' SMEM reads in SUM/SUMPAIR before PAIR/REST writes different columns of the same row.
            body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        }
        if prologue.rope.is_some() {
            each_pair(body, "PAIR", &|body| {
                if !rope_first {
                    if interleaved_vec {
                        normed_adj(body, ("%f_pl_xa", "%f_pl_xb"), "%r_pl_ca");
                    } else {
                        normed(body, "%f_pl_xa", "%r_pl_ca");
                        normed(body, "%f_pl_xb", "%r_pl_cb");
                    }
                }
                turn(body);
                if rope_first {
                    if interleaved_vec {
                        normed_adj(body, ("%f_pl_ya", "%f_pl_yb"), "%r_pl_ca");
                    } else {
                        normed(body, "%f_pl_ya", "%r_pl_ca");
                        normed(body, "%f_pl_yb", "%r_pl_cb");
                    }
                }
                if interleaved_vec {
                    emit_store_query_pair(body, spec, "%r_pl_a", ("%f_pl_ya", "%f_pl_yb"));
                } else {
                    emit_store_query_element(body, spec, "%r_pl_a", "%f_pl_ya");
                    emit_store_query_element(body, spec, "%r_pl_bb", "%f_pl_yb");
                }
            });
        }
        if prologue.norm_eps.is_some() && last - first < d {
            columns(
                body,
                (first, last),
                "REST",
                &|body| {
                    normed(body, "%f_pl_xa", "%r_pl_c");
                    emit_store_query_element(body, spec, "%r_pl_a", "%f_pl_xa");
                },
                &|body| {
                    normed_adj(body, ("%f_pl_xa", "%f_pl_xb"), "%r_pl_c");
                    emit_store_query_pair(body, spec, "%r_pl_a", ("%f_pl_xa", "%f_pl_xb"));
                },
            );
        }
        if prologue.keeps {
            emit_keep_prologued_row(body, spec, (tile, layout), row, elem, tag);
        }
    });
}

/// The registers of `emit_query_prologue`.
pub(crate) fn prologue_registers(spec: &AttentionCodegenSpec) -> Vec<PtxRegDecl> {
    if spec.surface.query_prologue.is_none() {
        return Vec::new();
    }
    let row = query_row(spec, "p");
    let mut u32s: Vec<String> = [
        "%r_pl_bytes", "%r_pl_atom", "%r_pl_a", "%r_pl_bb", "%r_pl_c", "%r_pl_p", "%r_pl_ca", "%r_pl_cb",
        "%r_pl_b", "%r_pl_t", "%r_pl_local", "%r_pl_tile", "%r_pl_w", "%r_pl_l", "%r_pl_r", "%r_pl_base",
        "%r_pl_k0", "%r_pl_k1", "%r_pl_k2", "%r_pl_k3",
    ]
    .map(String::from)
    .to_vec();
    for name in [row.tok, row.pos, row.head, row.bh] {
        if name.ends_with('p') && !u32s.contains(&name) {
            u32s.push(name);
        }
    }
    let names: Vec<&str> = u32s.iter().map(String::as_str).collect();
    let mut decls = vec![
        PtxRegDecl::named(PtxType::U32, &names),
        PtxRegDecl::named(PtxType::B32, &["%b_pl_in", "%b_pl_out"]),
        PtxRegDecl::named(PtxType::F32, &["%f_pl_ss", "%f_pl_r", "%f_pl_w", "%f_pl_xa", "%f_pl_xb", "%f_pl_ya", "%f_pl_yb", "%f_pl_c", "%f_pl_s"]),
        PtxRegDecl::named(PtxType::B16, &["%h_pl", "%h_pl1"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_pl_row", "%rd_pl_ptr", "%rd_pl_w", "%rd_pl_cs", "%rd_pl_cos", "%rd_pl_qout", "%rd_pl_cos_base", "%rd_pl_sin_base"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_pl_in", "%p_pl_loop", "%p_pl_skip"]),
    ];
    if let Some(QueryGroups { chunks, rot_groups, .. }) = fast_query_prologue_cfg(spec) {
        decls.push(PtxRegDecl::bank(PtxType::F32, "%f_pl_w", 2 * chunks));
        decls.push(PtxRegDecl::bank(PtxType::F32, "%f_pl_x", 2 * chunks));
        decls.push(PtxRegDecl::bank(PtxType::U32, "%r_pl_a", 2 * chunks));
        if rot_groups > 0 {
            decls.push(PtxRegDecl::bank(PtxType::F32, "%f_pl_c", rot_groups));
            decls.push(PtxRegDecl::bank(PtxType::F32, "%f_pl_s", rot_groups));
        }
    }
    decls
}
