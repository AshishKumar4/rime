#ifndef RIME_XLA_WIRE_HPP_
#define RIME_XLA_WIRE_HPP_

// Header-only, exception-free (-fno-exceptions safe) C++17 wire codec and RAII
// client matching rust/crates/rime-xla/src/wire.rs verbatim.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "rime_xla.h"

namespace rime::xla_wire {

constexpr uint32_t kMaxScratchAlignBytes = 256u;

enum class ArchSuffix : uint8_t {
  kBase = 0,
  kAccelerated = 1,
};

struct DeviceTarget {
  uint16_t sm_major = 0;
  uint16_t sm_minor = 0;
  ArchSuffix arch_suffix = ArchSuffix::kBase;
  uint32_t sm_count = 0;
  uint32_t clock_mhz = 0;
  uint32_t smem_per_block_optin = 0;
  uint64_t l2_bytes = 0;
  uint16_t driver_ptx_major = 0;
  uint16_t driver_ptx_minor = 0;
};

enum class Dtype : uint8_t {
  kBf16 = 1,
  kF16 = 2,
  kF32 = 3,
  kF64 = 4,
  kF8E4M3Fn = 5,
  kF8E5M2 = 6,
  kS32 = 7,
  kU32 = 8,
  kS64 = 9,
  kU64 = 10,
  kPred = 11,
  kU8 = 12,
  kS8 = 13,
  kF8E8M0Fnu = 14,
  kF4E2M1Fn = 15,
};

struct TensorDesc {
  Dtype dtype = Dtype::kBf16;
  std::vector<uint64_t> dims;
  std::vector<uint32_t> minor_to_major;
};

using AttrValue =
    std::variant<bool, int64_t, double, std::string, std::vector<int64_t>>;

struct NamedAttr {
  std::string key;
  AttrValue value;
};

struct RegionPlanRequest {
  std::string composite_name;
  uint32_t composite_version = 1;
  DeviceTarget target;
  std::vector<TensorDesc> operands;
  std::vector<TensorDesc> results;
  std::vector<NamedAttr> attrs;
  bool has_inplace_accumulator = false;
};

struct OutputAlias {
  uint32_t result_index = 0;
  uint32_t operand_index = 0;
};

struct ScratchBufferSpec {
  uint64_t size_bytes = 0;
  uint32_t align_bytes = 0;
};

struct ScratchZeroRegion {
  uint32_t scratch_index = 0;
  uint64_t offset_bytes = 0;
  uint64_t size_bytes = 0;
};

struct RegionPlanResponse {
  std::array<uint8_t, 32> plan_digest{};
  std::string custom_call_target;
  std::vector<std::vector<uint32_t>> operand_layouts;
  std::vector<std::vector<uint32_t>> result_layouts;
  std::vector<OutputAlias> output_aliases;
  std::vector<ScratchBufferSpec> scratch_buffers;
  std::vector<uint8_t> backend_config;
  std::optional<std::string> output_dims_json;
};

struct CompileKernelRequest {
  std::vector<uint8_t> backend_config;
  DeviceTarget target;
  std::vector<TensorDesc> operands;
  std::vector<TensorDesc> results;
  std::vector<OutputAlias> output_aliases;
  std::optional<std::string> ptxas_path;
  std::optional<std::string> scratch_dir;
};

enum class KernelArgBindingKind : uint8_t {
  kOperand = 0,
  kResult = 1,
  kScalarU32 = 2,
  kScalarU64 = 3,
  kScalarF32Bits = 4,
  kScalarF64Bits = 5,
  kScratch = 6,
};

struct KernelArgBinding {
  KernelArgBindingKind kind = KernelArgBindingKind::kOperand;
  // For kOperand/kResult/kScratch: buffer index; for scalars: scalar bits/value.
  uint64_t value = 0;
  // For kScratch: byte offset inside the scratch buffer; 0 otherwise.
  uint64_t byte_offset = 0;
};

struct TmaDescriptorBinding {
  bool is_result = false;
  uint32_t buffer_index = 0;
  uint8_t rank = 0;
  uint8_t element_byte_width = 0;
  // CUDA CUtensorMapDataType discriminant (0..=12, matching rime_ptx::TmaDataType).
  uint8_t data_type = 0;
  std::vector<uint64_t> global_dims;
  std::vector<uint64_t> global_strides;
  std::vector<uint32_t> box_dims;
  std::vector<uint32_t> element_strides;
  uint8_t interleave = 0;
  uint8_t swizzle = 0;
  uint8_t l2_promotion = 0;
  uint8_t float_oob_fill = 0;
};

enum class PayloadKind : uint8_t {
  kPtx = 0,
  kCubin = 1,
};

struct KernelMetrics {
  uint32_t registers = 0;
  uint32_t frame_bytes = 0;
};

struct KernelLaunchSpec {
  std::string entry_symbol;
  PayloadKind payload_kind = PayloadKind::kPtx;
  std::vector<uint8_t> payload_bytes;
  std::array<uint32_t, 3> grid_dims{};
  std::array<uint32_t, 3> block_dims{};
  std::array<uint32_t, 3> cluster_dims{};
  uint32_t shared_memory_bytes = 0;
  std::vector<KernelArgBinding> arg_bindings;
  std::vector<TmaDescriptorBinding> tma_descriptors;
  std::vector<uint32_t> zeroed_output_indices;
  std::vector<ScratchZeroRegion> zeroed_scratch_regions;
  bool use_pdl = false;
  std::optional<KernelMetrics> metrics;
};

struct CompileKernelResponse {
  std::array<uint8_t, 32> kernel_digest{};
  std::vector<ScratchBufferSpec> scratch_buffers;
  std::vector<KernelLaunchSpec> launches;
};

inline bool IsValidMinorToMajor(const std::vector<uint32_t>& layout) {
  const size_t rank = layout.size();
  for (size_t i = 0; i < rank; ++i) {
    const uint32_t axis = layout[i];
    if (static_cast<size_t>(axis) >= rank) return false;
    for (size_t j = 0; j < i; ++j) {
      if (layout[j] == axis) return false;
    }
  }
  return true;
}

inline bool ValidateLayout(const std::vector<uint32_t>& layout,
                           bool allow_empty,
                           std::optional<size_t> expected_rank,
                           std::string& err) {
  if (layout.empty()) {
    if (allow_empty || (expected_rank.has_value() && *expected_rank == 0)) {
      return true;
    }
    err = "expected non-empty finalized layout";
    return false;
  }
  if (expected_rank.has_value() && layout.size() != *expected_rank) {
    err = "layout rank does not match tensor rank";
    return false;
  }
  if (!IsValidMinorToMajor(layout)) {
    err = "invalid minor_to_major permutation";
    return false;
  }
  return true;
}

// Dynamic C ABI dispatch table populated via dlsym() from librime_xla.so (or
// from direct symbols when compiled with -DRIME_XLA_STATIC_LINK). Passing this
// table ensures every RimeXlaBuf is freed by the exact library that allocated it.
struct RimeXlaApi {
  uint32_t (*abi_version)(void) = nullptr;
  int32_t (*plan_region)(const uint8_t*, size_t, RimeXlaBuf*,
                         RimeXlaBuf*) = nullptr;
  int32_t (*compile_kernel)(const uint8_t*, size_t, RimeXlaBuf*,
                            RimeXlaBuf*) = nullptr;
  void (*free_buf)(RimeXlaBuf) = nullptr;
  // Optional Stage 5 computation-rewrite hook (`rime_xla_rewrite_computation`).
  int32_t (*rewrite_computation)(const uint8_t*, size_t, RimeXlaBuf*,
                                 RimeXlaBuf*) = nullptr;

  bool valid() const {
    return abi_version != nullptr && plan_region != nullptr &&
           compile_kernel != nullptr && free_buf != nullptr;
  }
};

// Move-only RAII wrapper ensuring every buffer returned by librime_xla is
// released via the owning library's free_buf function pointer.
class OwnedBuf {
 public:
  explicit OwnedBuf(void (*free_fn)(RimeXlaBuf))
      : buf_{nullptr, 0, 0}, free_fn_(free_fn) {}
  ~OwnedBuf() {
    if (free_fn_ != nullptr) {
      free_fn_(buf_);
    }
  }

  OwnedBuf(const OwnedBuf&) = delete;
  OwnedBuf& operator=(const OwnedBuf&) = delete;

  OwnedBuf(OwnedBuf&& other) noexcept
      : buf_(other.buf_), free_fn_(other.free_fn_) {
    other.buf_ = {nullptr, 0, 0};
  }
  OwnedBuf& operator=(OwnedBuf&& other) noexcept {
    if (this != &other) {
      if (free_fn_ != nullptr) {
        free_fn_(buf_);
      }
      buf_ = other.buf_;
      free_fn_ = other.free_fn_;
      other.buf_ = {nullptr, 0, 0};
    }
    return *this;
  }

  RimeXlaBuf* mutable_raw() { return &buf_; }
  const uint8_t* data() const { return buf_.ptr; }
  size_t size() const { return buf_.len; }
  bool empty() const { return buf_.ptr == nullptr || buf_.len == 0; }

  std::string ToString() const {
    if (empty()) return {};
    return std::string(reinterpret_cast<const char*>(buf_.ptr), buf_.len);
  }

 private:
  RimeXlaBuf buf_;
  void (*free_fn_)(RimeXlaBuf);
};

namespace detail {

class Writer {
 public:
  Writer(const char magic[4], std::vector<uint8_t>& out) : out_(out) {
    out_.clear();
    out_.reserve(256);
    out_.insert(out_.end(), magic, magic + 4);
    WriteU32(RIME_XLA_ABI_VERSION);
  }

  void WriteU8(uint8_t v) { out_.push_back(v); }
  void WriteBool(bool v) { WriteU8(v ? 1u : 0u); }

  void WriteU16(uint16_t v) {
    out_.push_back(static_cast<uint8_t>(v & 0xffu));
    out_.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
  }

  void WriteU32(uint32_t v) {
    for (int i = 0; i < 4; ++i) {
      out_.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
  }

  void WriteU64(uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      out_.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
  }

  void WriteI64(int64_t v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    WriteU64(bits);
  }

  void WriteF64(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    WriteU64(bits);
  }

  bool WriteBytes(const uint8_t* data, size_t len, std::string& err) {
    if (len > UINT32_MAX) {
      err = "wire byte field exceeds u32 length";
      return false;
    }
    WriteU32(static_cast<uint32_t>(len));
    if (len > 0) {
      out_.insert(out_.end(), data, data + len);
    }
    return true;
  }

  bool WriteStr(const std::string& s, std::string& err) {
    return WriteBytes(reinterpret_cast<const uint8_t*>(s.data()), s.size(), err);
  }

  bool WriteOptStr(const std::optional<std::string>& s, std::string& err) {
    if (!s.has_value()) {
      WriteBool(false);
      return true;
    }
    WriteBool(true);
    return WriteStr(*s, err);
  }

  void WriteDeviceTarget(const DeviceTarget& t) {
    WriteU16(t.sm_major);
    WriteU16(t.sm_minor);
    WriteU8(static_cast<uint8_t>(t.arch_suffix));
    WriteU32(t.sm_count);
    WriteU32(t.clock_mhz);
    WriteU32(t.smem_per_block_optin);
    WriteU64(t.l2_bytes);
    WriteU16(t.driver_ptx_major);
    WriteU16(t.driver_ptx_minor);
  }

  bool WriteLayout(const std::vector<uint32_t>& layout, bool allow_empty,
                   std::optional<size_t> expected_rank, std::string& err) {
    if (!ValidateLayout(layout, allow_empty, expected_rank, err)) return false;
    if (layout.size() > UINT32_MAX) {
      err = "layout length exceeds u32";
      return false;
    }
    WriteU32(static_cast<uint32_t>(layout.size()));
    for (uint32_t axis : layout) {
      WriteU32(axis);
    }
    return true;
  }

  bool WriteTensors(const std::vector<TensorDesc>& tensors, bool allow_empty,
                    std::string& err) {
    if (tensors.size() > UINT32_MAX) {
      err = "tensor count exceeds u32";
      return false;
    }
    WriteU32(static_cast<uint32_t>(tensors.size()));
    for (const TensorDesc& t : tensors) {
      if (t.dims.size() > UINT32_MAX) {
        err = "tensor rank exceeds u32";
        return false;
      }
      WriteU8(static_cast<uint8_t>(t.dtype));
      WriteU32(static_cast<uint32_t>(t.dims.size()));
      for (uint64_t d : t.dims) {
        WriteU64(d);
      }
      if (!WriteLayout(t.minor_to_major, allow_empty, t.dims.size(), err)) {
        return false;
      }
    }
    return true;
  }

  bool WriteAliases(const std::vector<OutputAlias>& aliases, std::string& err) {
    if (aliases.size() > UINT32_MAX) {
      err = "output alias count exceeds u32";
      return false;
    }
    WriteU32(static_cast<uint32_t>(aliases.size()));
    for (const OutputAlias& a : aliases) {
      WriteU32(a.result_index);
      WriteU32(a.operand_index);
    }
    return true;
  }

  bool Finish(std::string& /*err*/) const { return true; }

 private:
  std::vector<uint8_t>& out_;
};

class Reader {
 public:
  Reader(const uint8_t* data, size_t len) : data_(data), len_(len), pos_(0) {}

  bool Init(const char expected_magic[4], std::string& err) {
    if (len_ > 0 && data_ == nullptr) {
      err = "invalid wire buffer";
      return false;
    }
    if (Remaining() < 8) {
      err = "wire buffer truncated before header";
      return false;
    }
    if (std::memcmp(data_, expected_magic, 4) != 0) {
      err = "wire magic mismatch";
      return false;
    }
    pos_ = 4;
    uint32_t version = 0;
    if (!ReadU32(version, err)) return false;
    if (version != RIME_XLA_ABI_VERSION) {
      err = "wire ABI version mismatch";
      return false;
    }
    return true;
  }

  size_t Remaining() const { return len_ - pos_; }

  bool Finish(std::string& err) const {
    if (pos_ != len_) {
      err = "trailing unparsed bytes in wire buffer";
      return false;
    }
    return true;
  }

  bool ReadU8(uint8_t& out, std::string& err) {
    if (Remaining() < 1) {
      err = "unexpected EOF reading u8";
      return false;
    }
    out = data_[pos_++];
    return true;
  }

  bool ReadBool(bool& out, std::string& err) {
    uint8_t raw = 0;
    if (!ReadU8(raw, err)) return false;
    if (raw > 1) {
      err = "invalid boolean byte";
      return false;
    }
    out = (raw == 1);
    return true;
  }

  bool ReadU32(uint32_t& out, std::string& err) {
    if (Remaining() < 4) {
      err = "unexpected EOF reading u32";
      return false;
    }
    out = static_cast<uint32_t>(data_[pos_]) |
          (static_cast<uint32_t>(data_[pos_ + 1]) << 8) |
          (static_cast<uint32_t>(data_[pos_ + 2]) << 16) |
          (static_cast<uint32_t>(data_[pos_ + 3]) << 24);
    pos_ += 4;
    return true;
  }

  bool ReadU64(uint64_t& out, std::string& err) {
    if (Remaining() < 8) {
      err = "unexpected EOF reading u64";
      return false;
    }
    uint64_t val = 0;
    for (int i = 0; i < 8; ++i) {
      val |= static_cast<uint64_t>(data_[pos_ + static_cast<size_t>(i)]) << (8 * i);
    }
    pos_ += 8;
    out = val;
    return true;
  }

  bool ReadFixed32(std::array<uint8_t, 32>& out, std::string& err) {
    if (Remaining() < 32) {
      err = "unexpected EOF reading 32-byte digest";
      return false;
    }
    std::memcpy(out.data(), data_ + pos_, 32);
    pos_ += 32;
    return true;
  }

  bool ReadRemainingBoundedCount(size_t min_item_bytes, size_t& out,
                                 std::string& err) {
    uint32_t raw = 0;
    if (!ReadU32(raw, err)) return false;
    size_t count = static_cast<size_t>(raw);
    if (min_item_bytes > 0 && count > Remaining() / min_item_bytes) {
      err = "wire count exceeds remaining bytes";
      return false;
    }
    out = count;
    return true;
  }

  bool ReadBytes(std::vector<uint8_t>& out, std::string& err) {
    size_t n = 0;
    if (!ReadRemainingBoundedCount(1, n, err)) return false;
    out.assign(data_ + pos_, data_ + pos_ + n);
    pos_ += n;
    return true;
  }

  bool ReadStr(std::string& out, std::string& err) {
    size_t n = 0;
    if (!ReadRemainingBoundedCount(1, n, err)) return false;
    out.assign(reinterpret_cast<const char*>(data_ + pos_), n);
    pos_ += n;
    return true;
  }

  bool ReadOptStr(std::optional<std::string>& out, std::string& err) {
    bool present = false;
    if (!ReadBool(present, err)) return false;
    if (!present) {
      out = std::nullopt;
      return true;
    }
    std::string val;
    if (!ReadStr(val, err)) return false;
    out = std::move(val);
    return true;
  }

  bool ReadLayout(std::vector<uint32_t>& out, bool allow_empty,
                  std::string& err) {
    size_t n = 0;
    if (!ReadRemainingBoundedCount(4, n, err)) return false;
    out.clear();
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      uint32_t axis = 0;
      if (!ReadU32(axis, err)) return false;
      out.push_back(axis);
    }
    return ValidateLayout(out, allow_empty, std::nullopt, err);
  }

  bool ReadAliases(std::vector<OutputAlias>& out, std::string& err) {
    size_t alias_count = 0;
    if (!ReadRemainingBoundedCount(8, alias_count, err)) return false;
    out.clear();
    out.reserve(alias_count);
    for (size_t i = 0; i < alias_count; ++i) {
      OutputAlias alias;
      if (!ReadU32(alias.result_index, err)) return false;
      if (!ReadU32(alias.operand_index, err)) return false;
      out.push_back(alias);
    }
    return true;
  }

 private:
  const uint8_t* data_;
  size_t len_;
  size_t pos_;
};

}  // namespace detail

inline bool EncodeRegionPlanRequest(const RegionPlanRequest& req,
                                    std::vector<uint8_t>& out,
                                    std::string& err) {
  detail::Writer w("RXPL", out);
  if (!w.WriteStr(req.composite_name, err)) return false;
  w.WriteU32(req.composite_version);
  w.WriteDeviceTarget(req.target);
  w.WriteBool(req.has_inplace_accumulator);

  if (!w.WriteTensors(req.operands, true, err)) return false;
  if (!w.WriteTensors(req.results, true, err)) return false;

  if (req.attrs.size() > UINT32_MAX) {
    err = "attribute count exceeds u32";
    return false;
  }
  w.WriteU32(static_cast<uint32_t>(req.attrs.size()));
  for (const NamedAttr& attr : req.attrs) {
    if (!w.WriteStr(attr.key, err)) return false;
    if (const auto* b = std::get_if<bool>(&attr.value)) {
      w.WriteU8(0);
      w.WriteBool(*b);
    } else if (const auto* i = std::get_if<int64_t>(&attr.value)) {
      w.WriteU8(1);
      w.WriteI64(*i);
    } else if (const auto* f = std::get_if<double>(&attr.value)) {
      w.WriteU8(2);
      w.WriteF64(*f);
    } else if (const auto* s = std::get_if<std::string>(&attr.value)) {
      w.WriteU8(3);
      if (!w.WriteStr(*s, err)) return false;
    } else if (const auto* xs = std::get_if<std::vector<int64_t>>(&attr.value)) {
      if (xs->size() > UINT32_MAX) {
        err = "i64 attribute list exceeds u32";
        return false;
      }
      w.WriteU8(4);
      w.WriteU32(static_cast<uint32_t>(xs->size()));
      for (int64_t x : *xs) {
        w.WriteI64(x);
      }
    }
  }
  return w.Finish(err);
}

inline bool ValidateScratchSpec(const ScratchBufferSpec& spec,
                                std::string& err) {
  if (spec.size_bytes == 0) {
    err = "ScratchBufferSpec size_bytes must be positive";
    return false;
  }
  if (spec.align_bytes == 0 || (spec.align_bytes & (spec.align_bytes - 1u)) != 0 ||
      spec.align_bytes > kMaxScratchAlignBytes) {
    err = "ScratchBufferSpec align_bytes must be a power of two in [1, 256]";
    return false;
  }
  return true;
}

inline bool DecodeRegionPlanResponse(const uint8_t* ptr, size_t len,
                                     RegionPlanResponse& out,
                                     std::string& err) {
  detail::Reader r(ptr, len);
  if (!r.Init("RXPR", err)) return false;
  if (!r.ReadFixed32(out.plan_digest, err)) return false;
  if (!r.ReadStr(out.custom_call_target, err)) return false;

  auto read_layouts = [&](std::vector<std::vector<uint32_t>>& layouts) -> bool {
    size_t count = 0;
    if (!r.ReadRemainingBoundedCount(4, count, err)) return false;
    layouts.clear();
    layouts.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      std::vector<uint32_t> layout;
      if (!r.ReadLayout(layout, true, err)) return false;
      layouts.push_back(std::move(layout));
    }
    return true;
  };
  if (!read_layouts(out.operand_layouts)) return false;
  if (!read_layouts(out.result_layouts)) return false;
  if (!r.ReadAliases(out.output_aliases, err)) return false;
  size_t scratch_count = 0;
  if (!r.ReadRemainingBoundedCount(12, scratch_count, err)) {
    return false;
  }
  out.scratch_buffers.clear();
  out.scratch_buffers.reserve(scratch_count);
  for (size_t i = 0; i < scratch_count; ++i) {
    ScratchBufferSpec spec;
    if (!r.ReadU64(spec.size_bytes, err)) return false;
    if (!r.ReadU32(spec.align_bytes, err)) return false;
    if (!ValidateScratchSpec(spec, err)) return false;
    out.scratch_buffers.push_back(spec);
  }
  if (!r.ReadBytes(out.backend_config, err)) {
    return false;
  }
  if (!r.ReadOptStr(out.output_dims_json, err)) {
    return false;
  }
  return r.Finish(err);
}

inline bool EncodeCompileKernelRequest(const CompileKernelRequest& req,
                                       std::vector<uint8_t>& out,
                                       std::string& err) {
  detail::Writer w("RXCK", out);
  if (!w.WriteBytes(req.backend_config.data(), req.backend_config.size(), err)) {
    return false;
  }
  w.WriteDeviceTarget(req.target);
  if (!w.WriteTensors(req.operands, false, err)) return false;
  if (!w.WriteTensors(req.results, false, err)) return false;
  if (!w.WriteAliases(req.output_aliases, err)) return false;
  if (!w.WriteOptStr(req.ptxas_path, err)) return false;
  if (!w.WriteOptStr(req.scratch_dir, err)) return false;
  return w.Finish(err);
}

inline bool DecodeCompileKernelResponse(const uint8_t* ptr, size_t len,
                                        CompileKernelResponse& out,
                                        std::string& err) {
  detail::Reader r(ptr, len);
  if (!r.Init("RXKR", err)) return false;
  if (!r.ReadFixed32(out.kernel_digest, err)) return false;

  size_t scratch_count = 0;
  if (!r.ReadRemainingBoundedCount(12, scratch_count, err)) {
    return false;
  }
  out.scratch_buffers.clear();
  out.scratch_buffers.reserve(scratch_count);
  for (size_t i = 0; i < scratch_count; ++i) {
    ScratchBufferSpec spec;
    if (!r.ReadU64(spec.size_bytes, err)) return false;
    if (!r.ReadU32(spec.align_bytes, err)) return false;
    if (!ValidateScratchSpec(spec, err)) return false;
    out.scratch_buffers.push_back(spec);
  }

  size_t launch_count = 0;
  if (!r.ReadRemainingBoundedCount(67, launch_count, err)) return false;
  if (launch_count == 0) {
    err = "CompileKernelResponse launches must be non-empty";
    return false;
  }
  out.launches.clear();
  out.launches.reserve(launch_count);
  for (size_t li = 0; li < launch_count; ++li) {
    KernelLaunchSpec launch;
    if (!r.ReadStr(launch.entry_symbol, err)) return false;
    uint8_t payload_tag = 0;
    if (!r.ReadU8(payload_tag, err)) return false;
    if (payload_tag == 0) {
      launch.payload_kind = PayloadKind::kPtx;
    } else if (payload_tag == 1) {
      launch.payload_kind = PayloadKind::kCubin;
    } else {
      err = "unknown compiled kernel payload tag";
      return false;
    }
    if (!r.ReadBytes(launch.payload_bytes, err)) return false;
    for (uint32_t& d : launch.grid_dims) {
      if (!r.ReadU32(d, err)) return false;
    }
    for (uint32_t& d : launch.block_dims) {
      if (!r.ReadU32(d, err)) return false;
    }
    for (uint32_t& d : launch.cluster_dims) {
      if (!r.ReadU32(d, err)) return false;
    }
    if (!r.ReadU32(launch.shared_memory_bytes, err)) return false;

    size_t bind_count = 0;
    if (!r.ReadRemainingBoundedCount(5, bind_count, err)) return false;
    launch.arg_bindings.reserve(bind_count);
    for (size_t i = 0; i < bind_count; ++i) {
      uint8_t kind = 0;
      if (!r.ReadU8(kind, err)) return false;
      if (kind == 0 || kind == 1 || kind == 2 || kind == 4) {
        uint32_t v32 = 0;
        if (!r.ReadU32(v32, err)) return false;
        launch.arg_bindings.push_back(
            {static_cast<KernelArgBindingKind>(kind), static_cast<uint64_t>(v32), 0});
      } else if (kind == 3 || kind == 5) {
        uint64_t v64 = 0;
        if (!r.ReadU64(v64, err)) return false;
        launch.arg_bindings.push_back(
            {static_cast<KernelArgBindingKind>(kind), v64, 0});
      } else if (kind == 6) {
        uint32_t sidx = 0;
        uint64_t boff = 0;
        if (!r.ReadU32(sidx, err)) return false;
        if (!r.ReadU64(boff, err)) return false;
        if (sidx >= out.scratch_buffers.size() ||
            boff >= out.scratch_buffers[sidx].size_bytes) {
          err = "KernelArgBinding::kScratch out of range";
          return false;
        }
        launch.arg_bindings.push_back(
            {KernelArgBindingKind::kScratch, static_cast<uint64_t>(sidx), boff});
      } else {
        err = "unknown KernelArgBinding tag";
        return false;
      }
    }

    size_t tma_count = 0;
    if (!r.ReadRemainingBoundedCount(28, tma_count, err)) return false;
    launch.tma_descriptors.reserve(tma_count);
    for (size_t i = 0; i < tma_count; ++i) {
      TmaDescriptorBinding desc;
      if (!r.ReadBool(desc.is_result, err)) return false;
      if (!r.ReadU32(desc.buffer_index, err)) return false;
      if (!r.ReadU8(desc.rank, err)) return false;
      if (!r.ReadU8(desc.element_byte_width, err)) return false;
      if (!r.ReadU8(desc.data_type, err)) return false;
      if (desc.rank < 1 || desc.rank > 5) {
        err = "TMA rank outside [1, 5]";
        return false;
      }
      if (desc.element_byte_width != 1 && desc.element_byte_width != 2 &&
          desc.element_byte_width != 4 && desc.element_byte_width != 8) {
        err = "TMA element_byte_width not in {1, 2, 4, 8}";
        return false;
      }
      uint8_t expected_width = 0;
      switch (desc.data_type) {
        case 0:  // Uint8
          expected_width = 1;
          break;
        case 1:  // Uint16
        case 6:  // Float16
        case 9:  // BFloat16
          expected_width = 2;
          break;
        case 2:   // Uint32
        case 3:   // Int32
        case 7:   // Float32
        case 10:  // Float32Ftz
        case 11:  // TFloat32
        case 12:  // TFloat32Ftz
          expected_width = 4;
          break;
        case 4:  // Uint64
        case 5:  // Int64
        case 8:  // Float64
          expected_width = 8;
          break;
        default:
          err = "unknown TMA data_type tag";
          return false;
      }
      if (expected_width != desc.element_byte_width) {
        err = "TMA data_type does not match element_byte_width";
        return false;
      }
      desc.global_dims.resize(desc.rank);
      for (uint8_t d = 0; d < desc.rank; ++d) {
        if (!r.ReadU64(desc.global_dims[d], err)) return false;
        if (desc.global_dims[d] == 0 || desc.global_dims[d] > (uint64_t{1} << 32)) {
          err = "TMA global_dim outside [1, 2^32]";
          return false;
        }
      }
      desc.global_strides.resize(desc.rank - 1);
      for (uint8_t d = 0; d + 1 < desc.rank; ++d) {
        if (!r.ReadU64(desc.global_strides[d], err)) return false;
        if (desc.global_strides[d] == 0 || (desc.global_strides[d] % 16) != 0 ||
            desc.global_strides[d] >= (uint64_t{1} << 40)) {
          err = "TMA global_stride must be nonzero 16B-aligned < 2^40";
          return false;
        }
        if (d > 0 && (desc.global_strides[d] % desc.global_strides[d - 1]) != 0) {
          err = "TMA global_stride must be a multiple of previous stride";
          return false;
        }
        if (desc.global_strides[d] < desc.global_dims[d]) {
          err = "TMA global_stride must be >= global_dim";
          return false;
        }
      }
      desc.box_dims.resize(desc.rank);
      for (uint8_t d = 0; d < desc.rank; ++d) {
        if (!r.ReadU32(desc.box_dims[d], err)) return false;
        if (desc.box_dims[d] == 0 || desc.box_dims[d] > 256) {
          err = "TMA box_dim outside [1, 256]";
          return false;
        }
      }
      desc.element_strides.resize(desc.rank);
      for (uint8_t d = 0; d < desc.rank; ++d) {
        if (!r.ReadU32(desc.element_strides[d], err)) return false;
        if (desc.element_strides[d] == 0 || desc.element_strides[d] > 8) {
          err = "TMA element_stride outside [1, 8]";
          return false;
        }
      }
      if (desc.element_strides[0] != 1) {
        err = "TMA element_strides[0] must be 1";
        return false;
      }
      if (!r.ReadU8(desc.interleave, err)) return false;
      if (!r.ReadU8(desc.swizzle, err)) return false;
      if (!r.ReadU8(desc.l2_promotion, err)) return false;
      if (!r.ReadU8(desc.float_oob_fill, err)) return false;
      if (desc.interleave > 2 || (desc.interleave != 0 && desc.rank < 3) ||
          desc.swizzle > 3 || desc.l2_promotion > 3 || desc.float_oob_fill > 1) {
        err = "invalid TMA descriptor enum field";
        return false;
      }
      if (desc.interleave == 2) {
        for (uint64_t s : desc.global_strides) {
          if ((s % 32) != 0) {
            err = "TMA 32B interleave requires 32B-aligned global_strides";
            return false;
          }
        }
        if (desc.swizzle != 1) {
          err = "TMA 32B interleave requires 32B swizzle";
          return false;
        }
      } else if (desc.interleave == 0) {
        const uint32_t inner_box_bytes =
            desc.box_dims[0] * static_cast<uint32_t>(desc.element_byte_width);
        if ((inner_box_bytes % 16) != 0) {
          err = "TMA box_dims[0]*element_byte_width must be 16B-aligned";
          return false;
        }
        if ((desc.swizzle == 1 && inner_box_bytes > 32) ||
            (desc.swizzle == 2 && inner_box_bytes > 64) ||
            (desc.swizzle == 3 && inner_box_bytes > 128)) {
          err = "TMA inner box bytes exceed swizzle cap";
          return false;
        }
      }
      bool bound = false;
      for (const auto& b : launch.arg_bindings) {
        if ((!desc.is_result &&
             b.kind == KernelArgBindingKind::kOperand &&
             b.value == desc.buffer_index) ||
            (desc.is_result &&
             b.kind == KernelArgBindingKind::kResult &&
             b.value == desc.buffer_index)) {
          bound = true;
          break;
        }
      }
      if (!bound) {
        err = "TMA descriptor does not match any arg_binding";
        return false;
      }
      for (const auto& prev : launch.tma_descriptors) {
        if (prev.is_result == desc.is_result &&
            prev.buffer_index == desc.buffer_index) {
          err = "duplicate TMA descriptor for same buffer";
          return false;
        }
      }
      launch.tma_descriptors.push_back(std::move(desc));
    }

    size_t zero_count = 0;
    if (!r.ReadRemainingBoundedCount(4, zero_count, err)) return false;
    launch.zeroed_output_indices.reserve(zero_count);
    for (size_t i = 0; i < zero_count; ++i) {
      uint32_t idx = 0;
      if (!r.ReadU32(idx, err)) return false;
      for (uint32_t prev : launch.zeroed_output_indices) {
        if (prev == idx) {
          err = "duplicate zeroed_output_index in launch";
          return false;
        }
      }
      launch.zeroed_output_indices.push_back(idx);
    }

    size_t zero_scratch_count = 0;
    if (!r.ReadRemainingBoundedCount(20, zero_scratch_count, err)) {
      return false;
    }
    launch.zeroed_scratch_regions.reserve(zero_scratch_count);
    for (size_t i = 0; i < zero_scratch_count; ++i) {
      ScratchZeroRegion zr;
      if (!r.ReadU32(zr.scratch_index, err)) return false;
      if (!r.ReadU64(zr.offset_bytes, err)) return false;
      if (!r.ReadU64(zr.size_bytes, err)) return false;
      if (zr.scratch_index >= out.scratch_buffers.size() || zr.size_bytes == 0 ||
          zr.offset_bytes > out.scratch_buffers[zr.scratch_index].size_bytes ||
          zr.size_bytes >
              out.scratch_buffers[zr.scratch_index].size_bytes - zr.offset_bytes) {
        err = "ScratchZeroRegion out of bounds";
        return false;
      }
      launch.zeroed_scratch_regions.push_back(zr);
    }

    if (!r.ReadBool(launch.use_pdl, err)) return false;
    bool has_metrics = false;
    if (!r.ReadBool(has_metrics, err)) return false;
    if (has_metrics) {
      KernelMetrics m;
      if (!r.ReadU32(m.registers, err)) return false;
      if (!r.ReadU32(m.frame_bytes, err)) return false;
      launch.metrics = m;
    } else {
      launch.metrics = std::nullopt;
    }
    out.launches.push_back(std::move(launch));
  }
  return r.Finish(err);
}

inline RimeXlaStatus PlanRegion(const RimeXlaApi& api,
                                const RegionPlanRequest& req,
                                RegionPlanResponse& out, std::string& err) {
  if (!api.valid()) {
    err = "RimeXlaApi table is not initialized";
    return RIME_XLA_STATUS_INVALID_INPUT;
  }
  std::vector<uint8_t> encoded;
  if (!EncodeRegionPlanRequest(req, encoded, err)) {
    return RIME_XLA_STATUS_INVALID_INPUT;
  }
  OwnedBuf plan_buf(api.free_buf);
  OwnedBuf err_buf(api.free_buf);
  int32_t rc = api.plan_region(encoded.data(), encoded.size(),
                               plan_buf.mutable_raw(), err_buf.mutable_raw());
  auto status = static_cast<RimeXlaStatus>(rc);
  if (status != RIME_XLA_STATUS_OK) {
    err = err_buf.ToString();
    return status;
  }
  if (!DecodeRegionPlanResponse(plan_buf.data(), plan_buf.size(), out, err)) {
    return RIME_XLA_STATUS_COMPILE_FAILED;
  }
  return RIME_XLA_STATUS_OK;
}

inline RimeXlaStatus CompileKernel(const RimeXlaApi& api,
                                   const CompileKernelRequest& req,
                                   CompileKernelResponse& out,
                                   std::string& err) {
  if (!api.valid()) {
    err = "RimeXlaApi table is not initialized";
    return RIME_XLA_STATUS_INVALID_INPUT;
  }
  std::vector<uint8_t> encoded;
  if (!EncodeCompileKernelRequest(req, encoded, err)) {
    return RIME_XLA_STATUS_INVALID_INPUT;
  }
  OwnedBuf kernel_buf(api.free_buf);
  OwnedBuf err_buf(api.free_buf);
  int32_t rc =
      api.compile_kernel(encoded.data(), encoded.size(),
                         kernel_buf.mutable_raw(), err_buf.mutable_raw());
  auto status = static_cast<RimeXlaStatus>(rc);
  if (status != RIME_XLA_STATUS_OK) {
    err = err_buf.ToString();
    return status;
  }
  if (!DecodeCompileKernelResponse(kernel_buf.data(), kernel_buf.size(), out,
                                   err)) {
    return RIME_XLA_STATUS_COMPILE_FAILED;
  }
  return RIME_XLA_STATUS_OK;
}

// --- Stage 5 computation-rewrite wire codec ("RXGW" / "RXGR") ---

enum class GraphUnaryOp : uint8_t {
  kNeg = 0, kAbs = 1, kExp = 2, kExp2 = 3, kLog = 4, kLog2 = 5,
  kSqrt = 6, kRsqrt = 7, kRecip = 8, kTanh = 9, kSigmoid = 10,
  kSilu = 11, kGeluTanh = 12, kErf = 13, kFloor = 14, kCeil = 15,
  kRoundEven = 16, kTrunc = 17, kNot = 18,
};

enum class GraphBinaryOp : uint8_t {
  kAdd = 0, kSub = 1, kMul = 2, kDiv = 3, kMax = 4, kMin = 5,
  kAnd = 6, kOr = 7, kXor = 8, kShl = 9, kShr = 10,
};

enum class GraphCompareOp : uint8_t {
  kLt = 0, kLe = 1, kGt = 2, kGe = 3, kEq = 4, kNe = 5,
};

enum class GraphReduceKind : uint8_t {
  kSum = 0, kMax = 1, kMin = 2, kProd = 3, kOther = 4,
};

enum class GraphOpTag : uint8_t {
  kParameter = 1,
  kConstant = 2,
  kUnary = 3,
  kBinary = 4,
  kCompare = 5,
  kSelect = 6,
  kClamp = 7,
  kConvert = 8,
  kBitcast = 9,
  kBroadcast = 10,
  kReshape = 11,
  kTranspose = 12,
  kSlice = 13,
  kConcatenate = 14,
  kDot = 15,
  kReduce = 16,
  kComposite = 17,
  kOpaque = 18,
  kIota = 19,
};

struct GraphShape {
  uint8_t dtype = static_cast<uint8_t>(Dtype::kBf16);
  std::vector<uint64_t> dims;
};

struct GraphNode {
  uint32_t id = 0;
  GraphOpTag tag = GraphOpTag::kOpaque;
  uint32_t param_or_dim = 0;  // Parameter index, Concatenate dim, or Composite version.
  uint8_t sub_op = 0;         // Unary/Binary/Compare/ReduceKind/ScalarConst tag.
  uint64_t scalar_bits = 0;   // Constant bits/value.
  std::vector<uint32_t> axes; // Broadcast dims, Transpose perm, Reduce dims, or Dot lhs_batch.
  std::vector<uint32_t> rhs_batch;
  std::vector<uint32_t> lhs_contract;
  std::vector<uint32_t> rhs_contract;
  std::vector<uint64_t> slice_starts;
  std::vector<uint64_t> slice_limits;
  std::vector<uint64_t> slice_strides;
  std::string text;           // Composite name or Opaque opcode.
  std::vector<NamedAttr> attrs;
  std::vector<uint32_t> operands;
  std::vector<uint32_t> results;
};

struct GraphRewriteOptions {
  bool accurate = false;
  bool fuse_products = true;
  bool fuse_row_hooks = true;
  bool recognize_patterns = true;
  bool use_cost_gate = true;
  bool deterministic = false;
};

struct GraphRewriteRequest {
  DeviceTarget target;
  GraphRewriteOptions options;
  std::vector<GraphShape> values;
  std::vector<GraphNode> nodes;
  std::vector<uint32_t> outputs;
};

struct GraphSlotShape {
  std::optional<uint32_t> value;
  uint8_t dtype = static_cast<uint8_t>(Dtype::kBf16);
  std::vector<uint64_t> composite_dims;
};

struct GraphReplacement {
  uint32_t anchor = 0;
  std::vector<uint32_t> replaced_nodes;
  std::string composite_name;
  std::vector<NamedAttr> attrs;
  std::vector<GraphSlotShape> operands;
  std::vector<GraphSlotShape> results;
  double estimated_saved_seconds = 0.0;
  double model_flops = 0.0;
  double hardware_flops = 0.0;
};

struct GraphRewriteResponse {
  std::vector<GraphReplacement> replacements;
};

namespace detail {

inline bool WriteNamedAttrs(Writer& w, const std::vector<NamedAttr>& attrs,
                            std::string& err) {
  if (attrs.size() > UINT32_MAX) {
    err = "attribute count exceeds u32";
    return false;
  }
  w.WriteU32(static_cast<uint32_t>(attrs.size()));
  for (const NamedAttr& attr : attrs) {
    if (!w.WriteStr(attr.key, err)) return false;
    if (const auto* b = std::get_if<bool>(&attr.value)) {
      w.WriteU8(0);
      w.WriteBool(*b);
    } else if (const auto* i = std::get_if<int64_t>(&attr.value)) {
      w.WriteU8(1);
      w.WriteI64(*i);
    } else if (const auto* f = std::get_if<double>(&attr.value)) {
      w.WriteU8(2);
      w.WriteF64(*f);
    } else if (const auto* s = std::get_if<std::string>(&attr.value)) {
      w.WriteU8(3);
      if (!w.WriteStr(*s, err)) return false;
    } else if (const auto* xs = std::get_if<std::vector<int64_t>>(&attr.value)) {
      if (xs->size() > UINT32_MAX) {
        err = "i64 attribute list exceeds u32";
        return false;
      }
      w.WriteU8(4);
      w.WriteU32(static_cast<uint32_t>(xs->size()));
      for (int64_t x : *xs) w.WriteI64(x);
    }
  }
  return true;
}

inline bool ReadNamedAttrs(Reader& r, std::vector<NamedAttr>& out,
                           std::string& err) {
  size_t n = 0;
  if (!r.ReadRemainingBoundedCount(6, n, err)) return false;
  out.clear();
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    NamedAttr a;
    if (!r.ReadStr(a.key, err)) return false;
    uint8_t tag = 0;
    if (!r.ReadU8(tag, err)) return false;
    if (tag == 0) {
      bool v = false;
      if (!r.ReadBool(v, err)) return false;
      a.value = v;
    } else if (tag == 1) {
      uint64_t raw = 0;
      if (!r.ReadU64(raw, err)) return false;
      int64_t v = 0;
      std::memcpy(&v, &raw, sizeof(v));
      a.value = v;
    } else if (tag == 2) {
      uint64_t raw = 0;
      if (!r.ReadU64(raw, err)) return false;
      double v = 0.0;
      std::memcpy(&v, &raw, sizeof(v));
      a.value = v;
    } else if (tag == 3) {
      std::string v;
      if (!r.ReadStr(v, err)) return false;
      a.value = std::move(v);
    } else if (tag == 4) {
      size_t len = 0;
      if (!r.ReadRemainingBoundedCount(8, len, err)) return false;
      std::vector<int64_t> xs(len);
      for (size_t j = 0; j < len; ++j) {
        uint64_t raw = 0;
        if (!r.ReadU64(raw, err)) return false;
        std::memcpy(&xs[j], &raw, sizeof(int64_t));
      }
      a.value = std::move(xs);
    } else {
      err = "unknown NamedAttr tag";
      return false;
    }
    out.push_back(std::move(a));
  }
  return true;
}

inline void WriteU32Vec(Writer& w, const std::vector<uint32_t>& xs) {
  w.WriteU32(static_cast<uint32_t>(xs.size()));
  for (uint32_t x : xs) w.WriteU32(x);
}

inline bool ReadGraphSlots(Reader& r, std::vector<GraphSlotShape>& out,
                           std::string& err) {
  size_t n = 0;
  if (!r.ReadRemainingBoundedCount(6, n, err)) return false;
  out.clear();
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    GraphSlotShape s;
    bool has_val = false;
    if (!r.ReadBool(has_val, err)) return false;
    if (has_val) {
      uint32_t v = 0;
      if (!r.ReadU32(v, err)) return false;
      s.value = v;
    }
    if (!r.ReadU8(s.dtype, err)) return false;
    size_t rank = 0;
    if (!r.ReadRemainingBoundedCount(8, rank, err)) return false;
    s.composite_dims.resize(rank);
    for (size_t j = 0; j < rank; ++j) {
      if (!r.ReadU64(s.composite_dims[j], err)) return false;
    }
    out.push_back(std::move(s));
  }
  return true;
}

}  // namespace detail

inline bool EncodeGraphRewriteRequest(const GraphRewriteRequest& req,
                                      std::vector<uint8_t>& out,
                                      std::string& err) {
  detail::Writer w("RXGW", out);
  w.WriteDeviceTarget(req.target);
  uint8_t flags = static_cast<uint8_t>(req.options.accurate ? 1u : 0u) |
                  static_cast<uint8_t>(req.options.fuse_products ? 2u : 0u) |
                  static_cast<uint8_t>(req.options.fuse_row_hooks ? 4u : 0u) |
                  static_cast<uint8_t>(req.options.recognize_patterns ? 8u : 0u) |
                  static_cast<uint8_t>(req.options.use_cost_gate ? 16u : 0u) |
                  static_cast<uint8_t>(req.options.deterministic ? 32u : 0u);
  w.WriteU8(flags);

  w.WriteU32(static_cast<uint32_t>(req.values.size()));
  for (const GraphShape& sh : req.values) {
    w.WriteU8(sh.dtype);
    w.WriteU32(static_cast<uint32_t>(sh.dims.size()));
    for (uint64_t d : sh.dims) w.WriteU64(d);
  }

  w.WriteU32(static_cast<uint32_t>(req.nodes.size()));
  for (const GraphNode& node : req.nodes) {
    w.WriteU32(node.id);
    w.WriteU8(static_cast<uint8_t>(node.tag));
    switch (node.tag) {
      case GraphOpTag::kParameter:
      case GraphOpTag::kConcatenate:
      case GraphOpTag::kIota:
        w.WriteU32(node.param_or_dim);
        break;
      case GraphOpTag::kConstant:
        w.WriteU8(node.sub_op);
        if (node.sub_op == 1 || node.sub_op == 4) {
          w.WriteU32(static_cast<uint32_t>(node.scalar_bits));
        } else if (node.sub_op == 2 || node.sub_op == 3) {
          w.WriteU64(node.scalar_bits);
        } else {
          w.WriteBool(node.scalar_bits != 0);
        }
        break;
      case GraphOpTag::kUnary:
      case GraphOpTag::kBinary:
      case GraphOpTag::kCompare:
        w.WriteU8(node.sub_op);
        break;
      case GraphOpTag::kSelect:
      case GraphOpTag::kClamp:
      case GraphOpTag::kConvert:
      case GraphOpTag::kBitcast:
      case GraphOpTag::kReshape:
        break;
      case GraphOpTag::kBroadcast:
      case GraphOpTag::kTranspose:
        detail::WriteU32Vec(w, node.axes);
        break;
      case GraphOpTag::kSlice: {
        if (node.slice_starts.size() != node.slice_limits.size() ||
            node.slice_starts.size() != node.slice_strides.size()) {
          err = "slice bounds length mismatch";
          return false;
        }
        w.WriteU32(static_cast<uint32_t>(node.slice_starts.size()));
        for (size_t i = 0; i < node.slice_starts.size(); ++i) {
          w.WriteU64(node.slice_starts[i]);
          w.WriteU64(node.slice_limits[i]);
          w.WriteU64(node.slice_strides[i]);
        }
        break;
      }
      case GraphOpTag::kDot:
        detail::WriteU32Vec(w, node.axes);
        detail::WriteU32Vec(w, node.rhs_batch);
        detail::WriteU32Vec(w, node.lhs_contract);
        detail::WriteU32Vec(w, node.rhs_contract);
        break;
      case GraphOpTag::kReduce:
        detail::WriteU32Vec(w, node.axes);
        w.WriteU8(node.sub_op);
        break;
      case GraphOpTag::kComposite:
        if (!w.WriteStr(node.text, err)) return false;
        w.WriteU32(node.param_or_dim);
        if (!detail::WriteNamedAttrs(w, node.attrs, err)) return false;
        break;
      case GraphOpTag::kOpaque:
        if (!w.WriteStr(node.text, err)) return false;
        break;
    }
    detail::WriteU32Vec(w, node.operands);
    detail::WriteU32Vec(w, node.results);
  }

  detail::WriteU32Vec(w, req.outputs);
  return w.Finish(err);
}

inline bool DecodeGraphRewriteResponse(const uint8_t* ptr, size_t len,
                                       GraphRewriteResponse& out,
                                       std::string& err) {
  detail::Reader r(ptr, len);
  if (!r.Init("RXGR", err)) return false;
  size_t count = 0;
  if (!r.ReadRemainingBoundedCount(24, count, err)) return false;
  out.replacements.clear();
  out.replacements.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    GraphReplacement rep;
    if (!r.ReadU32(rep.anchor, err)) return false;
    size_t rep_n = 0;
    if (!r.ReadRemainingBoundedCount(4, rep_n, err)) return false;
    rep.replaced_nodes.resize(rep_n);
    for (size_t j = 0; j < rep_n; ++j) {
      if (!r.ReadU32(rep.replaced_nodes[j], err)) return false;
    }
    if (!r.ReadStr(rep.composite_name, err)) return false;
    if (!detail::ReadNamedAttrs(r, rep.attrs, err)) return false;
    if (!detail::ReadGraphSlots(r, rep.operands, err)) return false;
    if (!detail::ReadGraphSlots(r, rep.results, err)) return false;
    uint64_t saved_bits = 0;
    if (!r.ReadU64(saved_bits, err)) return false;
    std::memcpy(&rep.estimated_saved_seconds, &saved_bits, sizeof(double));
    uint64_t model_bits = 0;
    if (!r.ReadU64(model_bits, err)) return false;
    std::memcpy(&rep.model_flops, &model_bits, sizeof(double));
    uint64_t hw_bits = 0;
    if (!r.ReadU64(hw_bits, err)) return false;
    std::memcpy(&rep.hardware_flops, &hw_bits, sizeof(double));
    out.replacements.push_back(std::move(rep));
  }
  return r.Finish(err);
}

inline RimeXlaStatus RewriteComputation(const RimeXlaApi& api,
                                        const GraphRewriteRequest& req,
                                        GraphRewriteResponse& out,
                                        std::string& err) {
  if (!api.valid() || api.rewrite_computation == nullptr) {
    err = "RimeXlaApi::rewrite_computation is not initialized";
    return RIME_XLA_STATUS_INVALID_INPUT;
  }
  std::vector<uint8_t> encoded;
  if (!EncodeGraphRewriteRequest(req, encoded, err)) {
    return RIME_XLA_STATUS_INVALID_INPUT;
  }
  OwnedBuf out_buf(api.free_buf);
  OwnedBuf err_buf(api.free_buf);
  int32_t rc = api.rewrite_computation(
      encoded.data(), encoded.size(), out_buf.mutable_raw(), err_buf.mutable_raw());
  auto status = static_cast<RimeXlaStatus>(rc);
  if (status != RIME_XLA_STATUS_OK) {
    err = err_buf.ToString();
    return status;
  }
  if (!DecodeGraphRewriteResponse(out_buf.data(), out_buf.size(), out, err)) {
    return RIME_XLA_STATUS_COMPILE_FAILED;
  }
  return RIME_XLA_STATUS_OK;
}

#ifdef RIME_XLA_STATIC_LINK
inline RimeXlaApi StaticApi() {
  return RimeXlaApi{&rime_xla_abi_version, &rime_xla_plan_region,
                    &rime_xla_compile_kernel, &rime_xla_free_buf,
                    &rime_xla_rewrite_computation};
}

inline RimeXlaStatus PlanRegion(const RegionPlanRequest& req,
                                RegionPlanResponse& out, std::string& err) {
  return PlanRegion(StaticApi(), req, out, err);
}

inline RimeXlaStatus CompileKernel(const CompileKernelRequest& req,
                                   CompileKernelResponse& out,
                                   std::string& err) {
  return CompileKernel(StaticApi(), req, out, err);
}

inline RimeXlaStatus RewriteComputation(const GraphRewriteRequest& req,
                                        GraphRewriteResponse& out,
                                        std::string& err) {
  return RewriteComputation(StaticApi(), req, out, err);
}
#endif  // RIME_XLA_STATIC_LINK

}  // namespace rime::xla_wire

#endif  // RIME_XLA_WIRE_HPP_
