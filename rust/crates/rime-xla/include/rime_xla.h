#ifndef RIME_XLA_H_
#define RIME_XLA_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Wire protocol and C ABI version. Bumped on any breaking framing change. */
#define RIME_XLA_ABI_VERSION 6u

/* XLA HloCustomCallInstruction target emitted by RimeFusionAndLoweringPass
 * and folded into xla::gpu::CustomKernelThunk by the native handler. */
#define RIME_XLA_CUSTOM_CALL_TARGET "__rime$kernel"

typedef enum RimeXlaStatus {
  RIME_XLA_STATUS_OK = 0,
  RIME_XLA_STATUS_DECLINED = 1,
  RIME_XLA_STATUS_INVALID_INPUT = 2,
  RIME_XLA_STATUS_COMPILE_FAILED = 3,
  RIME_XLA_STATUS_INTERNAL_PANIC = 4,
  RIME_XLA_STATUS_REFERENCE = 5,
} RimeXlaStatus;

/* Owned byte buffer returned by librime_xla.so.
 * Callers must release every non-empty buffer via rime_xla_free_buf().
 * Calling rime_xla_free_buf() on a zeroed or empty buffer is a safe no-op. */
typedef struct RimeXlaBuf {
  uint8_t* ptr;
  size_t len;
  size_t cap;
} RimeXlaBuf;

/* Returns RIME_XLA_ABI_VERSION compiled into librime_xla.so. */
uint32_t rime_xla_abi_version(void);

/* Plans lowering of one stablehlo.composite region inside XLA:GPU's HLO pass.
 *
 * - req_ptr/req_len: canonical binary RegionPlanRequest (magic "RXPL"). When
 *   req_len > 0, [req_ptr, req_ptr + req_len) must be readable for the call
 *   and disjoint from out_plan and out_err.
 * - out_plan: receives canonical RegionPlanResponse (magic "RXPR") on OK;
 *   zeroed on entry and on non-OK return. Must not be NULL or overlap out_err.
 * - out_err: optional (may be NULL). Receives UTF-8 diagnostic bytes on
 *   DECLINED or error; zeroed on entry and on OK return. Must not overlap
 *   out_plan.
 */
int32_t rime_xla_plan_region(const uint8_t* req_ptr,
                             size_t req_len,
                             RimeXlaBuf* out_plan,
                             RimeXlaBuf* out_err);

/* rime_xla_plan_region, but a region Rime launches and leaves to XLA's own
 * kernel, the faster there, returns REFERENCE, with its reason in out_err,
 * where rime_xla_plan_region returns DECLINED: the caller inlines either, and
 * DECLINED here is a region Rime cannot launch. */
int32_t rime_xla_plan_region_or_reference(const uint8_t* req_ptr,
                                          size_t req_len,
                                          RimeXlaBuf* out_plan,
                                          RimeXlaBuf* out_err);

/* Compiles a planned "__rime$kernel" custom call after XLA LayoutAssignment
 * into a verified PTX or CUBIN payload + CustomKernelThunk launch metadata.
 *
 * - req_ptr/req_len: canonical binary CompileKernelRequest (magic "RXCK").
 *   When req_len > 0, [req_ptr, req_ptr + req_len) must be readable for the
 *   call and disjoint from out_kernel and out_err.
 * - out_kernel: receives canonical CompileKernelResponse (magic "RXKR") on OK;
 *   zeroed on entry and on non-OK return. Must not be NULL or overlap out_err.
 * - out_err: optional (may be NULL). Receives UTF-8 diagnostic bytes on error;
 *   zeroed on entry and on OK return. Must not overlap out_kernel.
 */
int32_t rime_xla_compile_kernel(const uint8_t* req_ptr,
                                size_t req_len,
                                RimeXlaBuf* out_kernel,
                                RimeXlaBuf* out_err);

/* Optional persistent on-disk CUBIN cache hooks (same 4-arg ownership contract).
 *
 * - rime_xla_cubin_cache_get: req is opaque versioned key bytes; returns OK
 *   with verified CUBIN bytes in out_cubin, DECLINED on miss or disabled cache,
 *   or an error status on malformed input / corrupt entry / I/O refusal.
 * - rime_xla_cubin_cache_put: req is [u32_le key_len][key][cubin]; returns OK
 *   on durable store, DECLINED if disabled, or an error status on failure.
 */
int32_t rime_xla_cubin_cache_get(const uint8_t* req_ptr,
                                 size_t req_len,
                                 RimeXlaBuf* out_cubin,
                                 RimeXlaBuf* out_err);

int32_t rime_xla_cubin_cache_put(const uint8_t* req_ptr,
                                 size_t req_len,
                                 RimeXlaBuf* out_unused,
                                 RimeXlaBuf* out_err);

/* Runs Stage 5 in-process HLO recognition and product/row hook fusion over
 * one HloComputation serialized as GraphRewriteRequest (magic "RXGW"),
 * returning canonical GraphRewriteResponse (magic "RXGR") in out_rewrites.
 * Same 4-arg ownership and non-aliasing contract as rime_xla_plan_region. */
int32_t rime_xla_rewrite_computation(const uint8_t* req_ptr,
                                     size_t req_len,
                                     RimeXlaBuf* out_rewrites,
                                     RimeXlaBuf* out_err);

/* Releases a buffer allocated by librime_xla. */
void rime_xla_free_buf(RimeXlaBuf buf);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RIME_XLA_H_ */
