// A C++ program of rime_xla.h and rime_xla_wire.hpp alone, as XLA:GPU is one: it loads librime_xla.so, named by its
// argument, and plans, compiles and rewrites through it.
#undef NDEBUG  // Each check is an assert that makes its own call.
#include <cassert>
#include <dlfcn.h>
#include <iostream>
#include <string>
#include "rime_xla.h"
#include "rime_xla_wire.hpp"

int main(int argc, char** argv) {
  assert(argc == 2);
  void* handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    std::cerr << "dlopen failed: " << dlerror() << "\n";
    return 1;
  }
  rime::xla_wire::RimeXlaApi api;
  api.abi_version = reinterpret_cast<uint32_t (*)(void)>(dlsym(handle, "rime_xla_abi_version"));
  api.plan_region = reinterpret_cast<int32_t (*)(const uint8_t*, size_t, RimeXlaBuf*, RimeXlaBuf*)>(
      dlsym(handle, "rime_xla_plan_region"));
  api.compile_kernel =
      reinterpret_cast<int32_t (*)(const uint8_t*, size_t, RimeXlaBuf*, RimeXlaBuf*)>(
          dlsym(handle, "rime_xla_compile_kernel"));
  api.free_buf = reinterpret_cast<void (*)(RimeXlaBuf)>(dlsym(handle, "rime_xla_free_buf"));
  api.plan_region_standalone =
      reinterpret_cast<int32_t (*)(const uint8_t*, size_t, RimeXlaBuf*, RimeXlaBuf*)>(
          dlsym(handle, "rime_xla_plan_region_standalone"));
  api.rewrite_computation =
      reinterpret_cast<int32_t (*)(const uint8_t*, size_t, RimeXlaBuf*, RimeXlaBuf*)>(
          dlsym(handle, "rime_xla_rewrite_computation"));
  assert(api.valid() && api.rewrite_computation != nullptr);
  // A table of the members before `plan_region_standalone`, by position, is no table of this client's.
  assert(!(rime::xla_wire::RimeXlaApi{api.abi_version, api.plan_region, api.compile_kernel, api.free_buf,
                                      api.rewrite_computation}
               .valid()));
  assert(api.abi_version() == RIME_XLA_ABI_VERSION);
  assert(dlsym(handle, "rime_xla_cubin_cache_get") != nullptr);
  assert(dlsym(handle, "rime_xla_cubin_cache_put") != nullptr);

  // Verify RTLD_NOLOAD locates the already-loaded library by its unversioned SONAME.
  void* noload = dlopen("librime_xla.so", RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
  assert(noload == handle);

  rime::xla_wire::RegionPlanRequest req;
  req.composite_name = "rime.gemm";
  req.composite_version = 1;
  req.target.sm_major = 9;
  req.target.sm_minor = 0;
  req.target.arch_suffix = rime::xla_wire::ArchSuffix::kAccelerated;
  req.operands = {
      {rime::xla_wire::Dtype::kBf16, {128, 128}, {1, 0}},
      {rime::xla_wire::Dtype::kBf16, {128, 128}, {1, 0}},
  };
  req.results = {{rime::xla_wire::Dtype::kBf16, {128, 128}, {1, 0}}};
  req.attrs = {};

  rime::xla_wire::RegionPlanResponse plan;
  std::string err;
  assert(rime::xla_wire::PlanRegion(api, req, plan, err) == RIME_XLA_STATUS_OK);
  assert(plan.custom_call_target == RIME_XLA_CUSTOM_CALL_TARGET);

  // A plain bf16 product an A10 runs on XLA's own kernel by Rime's choice, and one no kernel of Rime's launches.
  rime::xla_wire::RegionPlanRequest left = req;
  left.target.sm_major = 8;
  left.target.sm_minor = 6;
  left.target.arch_suffix = rime::xla_wire::ArchSuffix::kBase;
  rime::xla_wire::RegionPlanResponse alone;
  assert(rime::xla_wire::PlanRegion(api, left, alone, err) == RIME_XLA_STATUS_DECLINED);
  assert(rime::xla_wire::PlanRegionStandalone(api, left, alone, err) == RIME_XLA_STATUS_OK);
  left.target.sm_major = 7;
  left.target.sm_minor = 5;
  assert(rime::xla_wire::PlanRegionStandalone(api, left, alone, err) == RIME_XLA_STATUS_DECLINED);

  rime::xla_wire::CompileKernelRequest creq;
  creq.backend_config = plan.backend_config;
  creq.target = req.target;
  creq.operands = req.operands;
  creq.results = req.results;
  rime::xla_wire::CompileKernelResponse kresp;
  assert(rime::xla_wire::CompileKernel(api, creq, kresp, err) == RIME_XLA_STATUS_OK);
  assert(kresp.launches.size() == 1);
  assert(!kresp.launches[0].entry_symbol.empty() && !kresp.launches[0].payload_bytes.empty());

  rime::xla_wire::RegionPlanRequest rows_req;
  rows_req.composite_name = "rime.swiglu";
  rows_req.composite_version = 1;
  rows_req.target = req.target;
  rows_req.operands = {{rime::xla_wire::Dtype::kBf16, {64, 256}, {1, 0}}};
  rows_req.results = {{rime::xla_wire::Dtype::kBf16, {64, 128}, {1, 0}}};
  rows_req.attrs = {{"layout", std::string("packed")}, {"backward", false}};
  rime::xla_wire::RegionPlanResponse rows_plan;
  assert(rime::xla_wire::PlanRegion(api, rows_req, rows_plan, err) == RIME_XLA_STATUS_OK);
  rime::xla_wire::CompileKernelRequest rows_creq;
  rows_creq.backend_config = rows_plan.backend_config;
  rows_creq.target = rows_req.target;
  rows_creq.operands = rows_req.operands;
  rows_creq.results = rows_req.results;
  rime::xla_wire::CompileKernelResponse rows_kresp;
  assert(rime::xla_wire::CompileKernel(api, rows_creq, rows_kresp, err) == RIME_XLA_STATUS_OK);
  assert(rows_kresp.launches.size() == 1);
  assert(rows_kresp.launches[0].arg_bindings.size() == 4);
  assert(rows_kresp.launches[0].arg_bindings[2].kind == rime::xla_wire::KernelArgBindingKind::kScalarU32);
  assert(rows_kresp.launches[0].arg_bindings[2].value == 64);
  assert(rows_kresp.launches[0].arg_bindings[3].kind == rime::xla_wire::KernelArgBindingKind::kScalarU32);
  assert(rows_kresp.launches[0].arg_bindings[3].value == 128);

  rime::xla_wire::RegionPlanRequest bq_req;
  bq_req.composite_name = "rime.block_quantize";
  bq_req.composite_version = 1;
  bq_req.target = req.target;
  bq_req.operands = {{rime::xla_wire::Dtype::kBf16, {128, 256}, {1, 0}}};
  bq_req.results = {
      {rime::xla_wire::Dtype::kF8E4M3Fn, {128, 256}, {1, 0}},
      {rime::xla_wire::Dtype::kU8, {128, 8}, {1, 0}},
  };
  bq_req.attrs = {{"format", std::string("mxfp8")}};
  rime::xla_wire::RegionPlanResponse bq_plan;
  assert(rime::xla_wire::PlanRegion(api, bq_req, bq_plan, err) == RIME_XLA_STATUS_OK);
  rime::xla_wire::CompileKernelRequest bq_creq;
  bq_creq.backend_config = bq_plan.backend_config;
  bq_creq.target = bq_req.target;
  bq_creq.operands = bq_req.operands;
  bq_creq.results = bq_req.results;
  rime::xla_wire::CompileKernelResponse bq_kresp;
  assert(rime::xla_wire::CompileKernel(api, bq_creq, bq_kresp, err) == RIME_XLA_STATUS_OK);
  assert(bq_kresp.launches.size() == 1);
  assert(bq_kresp.launches[0].arg_bindings.size() == 5);
  assert(bq_kresp.launches[0].arg_bindings[3].kind == rime::xla_wire::KernelArgBindingKind::kScalarU32);
  assert(bq_kresp.launches[0].arg_bindings[3].value == 128);
  assert(bq_kresp.launches[0].arg_bindings[4].kind == rime::xla_wire::KernelArgBindingKind::kScalarU32);
  assert(bq_kresp.launches[0].arg_bindings[4].value == 256);

  rime::xla_wire::RegionPlanRequest attn_req;
  attn_req.composite_name = "rime.attention";
  attn_req.composite_version = 1;
  attn_req.target = req.target;
  attn_req.operands = {
      {rime::xla_wire::Dtype::kBf16, {4, 256, 64}, {2, 1, 0}},
      {rime::xla_wire::Dtype::kBf16, {4, 256, 64}, {2, 1, 0}},
      {rime::xla_wire::Dtype::kBf16, {4, 256, 64}, {2, 1, 0}},
  };
  attn_req.results = {
      {rime::xla_wire::Dtype::kF32, {4, 256, 64}, {2, 1, 0}},
      {rime::xla_wire::Dtype::kF32, {4, 256}, {1, 0}},
      {rime::xla_wire::Dtype::kF32, {4, 256}, {1, 0}},
  };
  attn_req.attrs = {
      {"direction", std::string("forward")},
      {"mask", std::string("causal")},
      {"block_q", int64_t{64}},
      {"block_kv", int64_t{64}},
      {"head_dim", int64_t{64}},
      {"scale", double{0.125}},
  };
  rime::xla_wire::RegionPlanResponse attn_plan;
  assert(rime::xla_wire::PlanRegion(api, attn_req, attn_plan, err) == RIME_XLA_STATUS_OK);
  rime::xla_wire::CompileKernelRequest attn_creq;
  attn_creq.backend_config = attn_plan.backend_config;
  attn_creq.target = attn_req.target;
  attn_creq.operands = attn_req.operands;
  attn_creq.results = attn_req.results;
  rime::xla_wire::CompileKernelResponse attn_kresp;
  assert(rime::xla_wire::CompileKernel(api, attn_creq, attn_kresp, err) == RIME_XLA_STATUS_OK);
  assert(attn_kresp.launches.size() == 1);
  assert(attn_kresp.launches[0].tma_descriptors.size() == 3);
  assert(attn_kresp.launches[0].tma_descriptors[0].rank == 3);
  assert(attn_kresp.launches[0].tma_descriptors[0].element_byte_width == 2);
  assert(attn_kresp.launches[0].tma_descriptors[0].global_dims[0] == 64);
  assert(attn_kresp.launches[0].tma_descriptors[0].global_dims[1] == 256);
  assert(attn_kresp.launches[0].tma_descriptors[0].global_dims[2] == 4);

  // Stage 5 C++ <-> Rust GraphRewriteRequest ("RXGW") -> GraphRewriteResponse ("RXGR") smoke:
  // fuse a plain HLO matmul + bias + SiLU into hooked `rime.gemm` and plan+compile it!
  rime::xla_wire::GraphRewriteRequest rw_req;
  rw_req.target = req.target;
  rw_req.values = {
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {128, 256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {256, 256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kF32), {128, 256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {128, 256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kF32), {128, 256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kF32), {128, 256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {128, 256}},
  };
  {
    rime::xla_wire::GraphNode p0; p0.id = 0; p0.tag = rime::xla_wire::GraphOpTag::kParameter; p0.param_or_dim = 0; p0.results = {0};
    rime::xla_wire::GraphNode p1; p1.id = 1; p1.tag = rime::xla_wire::GraphOpTag::kParameter; p1.param_or_dim = 1; p1.results = {1};
    rime::xla_wire::GraphNode p2; p2.id = 2; p2.tag = rime::xla_wire::GraphOpTag::kParameter; p2.param_or_dim = 2; p2.results = {2};
    rime::xla_wire::GraphNode dot; dot.id = 3; dot.tag = rime::xla_wire::GraphOpTag::kDot; dot.lhs_contract = {1}; dot.rhs_contract = {0}; dot.operands = {0, 1}; dot.results = {3};
    rime::xla_wire::GraphNode bcast; bcast.id = 4; bcast.tag = rime::xla_wire::GraphOpTag::kBroadcast; bcast.axes = {1}; bcast.operands = {2}; bcast.results = {4};
    rime::xla_wire::GraphNode add; add.id = 5; add.tag = rime::xla_wire::GraphOpTag::kBinary; add.sub_op = static_cast<uint8_t>(rime::xla_wire::GraphBinaryOp::kAdd); add.operands = {3, 4}; add.results = {5};
    rime::xla_wire::GraphNode silu; silu.id = 6; silu.tag = rime::xla_wire::GraphOpTag::kUnary; silu.sub_op = static_cast<uint8_t>(rime::xla_wire::GraphUnaryOp::kSilu); silu.operands = {5}; silu.results = {6};
    rime::xla_wire::GraphNode cast; cast.id = 7; cast.tag = rime::xla_wire::GraphOpTag::kConvert; cast.operands = {6}; cast.results = {7};
    rw_req.nodes = {p0, p1, p2, dot, bcast, add, silu, cast};
  }
  rw_req.outputs = {7};
  rime::xla_wire::GraphRewriteResponse rw_resp;
  assert(rime::xla_wire::RewriteComputation(api, rw_req, rw_resp, err) == RIME_XLA_STATUS_OK);
  assert(rw_resp.replacements.size() == 1);
  assert(rw_resp.replacements[0].composite_name == "rime.gemm");
  assert(rw_resp.replacements[0].operands.size() == 3);
  std::cout << "RIME_XLA_SMOKE_OK:" << kresp.launches[0].entry_symbol << "\n";
  return 0;
}
