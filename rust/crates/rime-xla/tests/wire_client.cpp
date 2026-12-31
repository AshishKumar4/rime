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
      dlsym(handle, "rime_xla_plan_region_or_reference"));
  api.compile_kernel =
      reinterpret_cast<int32_t (*)(const uint8_t*, size_t, RimeXlaBuf*, RimeXlaBuf*)>(
          dlsym(handle, "rime_xla_compile_kernel"));
  api.free_buf = reinterpret_cast<void (*)(RimeXlaBuf)>(dlsym(handle, "rime_xla_free_buf"));
  api.rewrite_computation =
      reinterpret_cast<int32_t (*)(const uint8_t*, size_t, RimeXlaBuf*, RimeXlaBuf*)>(
          dlsym(handle, "rime_xla_rewrite_computation"));
  assert(api.valid() && api.rewrite_computation != nullptr);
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

  // An A10 runs a plain bf16 product on XLA's own kernel by Rime's choice; a T4's Rime launches none.
  rime::xla_wire::RegionPlanRequest left = req;
  left.target.sm_major = 8;
  left.target.sm_minor = 6;
  left.target.arch_suffix = rime::xla_wire::ArchSuffix::kBase;
  rime::xla_wire::RegionPlanResponse unlaunched;
  assert(rime::xla_wire::PlanRegion(api, left, unlaunched, err) == RIME_XLA_STATUS_REFERENCE && !err.empty());
  left.target.sm_major = 7;
  left.target.sm_minor = 5;
  assert(rime::xla_wire::PlanRegion(api, left, unlaunched, err) == RIME_XLA_STATUS_DECLINED && !err.empty());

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

  // Stage 5 C++ RXGW -> Rust rime.gather_row rewrite + plan + compile smoke (GraphOpTag::kGather = 20):
  // Concat([rows: bf16[16,64], zeros: bf16[1,64]]) gathered by Iota->sort->Select indices,
  // reshaped [4,8,64], widened, weighted, summed, narrowed to bf16[4,64].
  rime::xla_wire::GraphRewriteRequest gr_req;
  gr_req.target = req.target;
  gr_req.values = {
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {16, 64}},   // 0: rows
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kS32), {32}},       // 1: keys
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kPred), {32}},      // 2: keep
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kF32), {4, 8}},     // 3: weights
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kS32), {32}},       // 4: iota
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kS32), {32}},       // 5: sorted keys
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kS32), {32}},       // 6: sorted slots (nonneg)
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kS32), {32}},       // 7: sentinel 16
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kS32), {32}},       // 8: table
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {1, 64}},   // 9: zero pad
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {17, 64}},  // 10: concat
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {32, 64}},  // 11: gathered
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {4, 8, 64}},// 12: reshaped
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kF32), {4, 8, 64}}, // 13: widened
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kF32), {4, 8, 64}}, // 14: w_bcast
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kF32), {4, 8, 64}}, // 15: prod
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kF32), {4, 64}},    // 16: sum
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {4, 64}},   // 17: out
  };
  {
    using rime::xla_wire::GraphNode;
    using rime::xla_wire::GraphOpTag;
    GraphNode p0; p0.id = 0; p0.tag = GraphOpTag::kParameter; p0.param_or_dim = 0; p0.results = {0};
    GraphNode p1; p1.id = 1; p1.tag = GraphOpTag::kParameter; p1.param_or_dim = 1; p1.results = {1};
    GraphNode p2; p2.id = 2; p2.tag = GraphOpTag::kParameter; p2.param_or_dim = 2; p2.results = {2};
    GraphNode p3; p3.id = 3; p3.tag = GraphOpTag::kParameter; p3.param_or_dim = 3; p3.results = {3};
    GraphNode iota; iota.id = 4; iota.tag = GraphOpTag::kIota; iota.param_or_dim = 0; iota.results = {4};
    GraphNode srt; srt.id = 5; srt.tag = GraphOpTag::kOpaque; srt.text = "sort"; srt.operands = {1, 4}; srt.results = {5, 6};
    GraphNode sc; sc.id = 6; sc.tag = GraphOpTag::kConstant; sc.sub_op = 3; sc.scalar_bits = 16; sc.results = {7};
    GraphNode sel; sel.id = 7; sel.tag = GraphOpTag::kSelect; sel.operands = {2, 6, 7}; sel.results = {8};
    GraphNode zp; zp.id = 8; zp.tag = GraphOpTag::kConstant; zp.sub_op = 1; zp.scalar_bits = 0; zp.results = {9};
    GraphNode cat; cat.id = 9; cat.tag = GraphOpTag::kConcatenate; cat.param_or_dim = 0; cat.operands = {0, 9}; cat.results = {10};
    GraphNode g; g.id = 10; g.tag = GraphOpTag::kGather;
    g.gather_offset_dims = {1}; g.gather_collapsed_slice_dims = {0}; g.gather_start_index_map = {0};
    g.gather_index_vector_dim = 1; g.gather_slice_sizes = {1, 64}; g.operands = {10, 8}; g.results = {11};
    GraphNode rsh; rsh.id = 11; rsh.tag = GraphOpTag::kReshape; rsh.operands = {11}; rsh.results = {12};
    GraphNode cvt; cvt.id = 12; cvt.tag = GraphOpTag::kConvert; cvt.operands = {12}; cvt.results = {13};
    GraphNode wb; wb.id = 13; wb.tag = GraphOpTag::kBroadcast; wb.axes = {0, 1}; wb.operands = {3}; wb.results = {14};
    GraphNode mul; mul.id = 14; mul.tag = GraphOpTag::kBinary; mul.sub_op = static_cast<uint8_t>(rime::xla_wire::GraphBinaryOp::kMul); mul.operands = {13, 14}; mul.results = {15};
    GraphNode red; red.id = 15; red.tag = GraphOpTag::kReduce; red.axes = {1}; red.sub_op = static_cast<uint8_t>(rime::xla_wire::GraphReduceKind::kSum); red.operands = {15}; red.results = {16};
    GraphNode out; out.id = 16; out.tag = GraphOpTag::kConvert; out.operands = {16}; out.results = {17};
    gr_req.nodes = {p0, p1, p2, p3, iota, srt, sc, sel, zp, cat, g, rsh, cvt, wb, mul, red, out};
  }
  gr_req.outputs = {17};
  rime::xla_wire::GraphRewriteResponse gr_resp;
  assert(rime::xla_wire::RewriteComputation(api, gr_req, gr_resp, err) == RIME_XLA_STATUS_OK);
  assert(gr_resp.replacements.size() == 1);
  assert(gr_resp.replacements[0].composite_name == "rime.gather_row");
  assert(gr_resp.replacements[0].operands.size() == 3);
  std::cout << "RIME_XLA_SMOKE_OK:" << kresp.launches[0].entry_symbol << "\n";
  return 0;
}
