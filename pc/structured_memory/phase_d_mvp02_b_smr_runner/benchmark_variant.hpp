#ifndef PHASE_D_MVP02_BENCHMARK_VARIANT_HPP
#define PHASE_D_MVP02_BENCHMARK_VARIANT_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace phase_d_mvp02 {

constexpr std::size_t kTokenCount = 4096;
constexpr std::size_t kChannelCount = 64;
constexpr std::size_t kSmrTokenCount = 204;
constexpr std::size_t kTemporalPositionCount = 7;

enum class Layout {
    kNchw1x64x64x64,
    kTokenMajor4096x64,
    kBlockMajor256x16x64,
};

struct FloatView {
    const float *data = nullptr;
    std::size_t size = 0;
    Layout layout = Layout::kNchw1x64x64x64;
};

struct FloatBuffer {
    std::vector<float> values;
    Layout layout = Layout::kNchw1x64x64x64;

    FloatView View() const { return {values.data(), values.size(), layout}; }
};

using SmrIds = std::vector<int64_t>;
using BlockIds = std::vector<int32_t>;
using SharedSmrIds = std::shared_ptr<const SmrIds>;
using SharedBlockIds = std::shared_ptr<const BlockIds>;

// A and B consume the same explicit prepare contract. B uses smr_ids; a future
// A adapter can use block_ids without changing the runner API. The caller keeps
// bank/position buffers alive through Read; variants retain the ID owner.
struct PrepareInput {
    FloatView bank;
    FloatView spatial_token_major;
    FloatView temporal_position;
    SharedSmrIds smr_ids;
    SharedBlockIds block_ids;
    bool filtered = true;
    int tpos = 0;
};

struct OutputWorkspace {
    std::vector<float> feature;
    std::vector<float> position;
    std::vector<int32_t> ids32;
    std::vector<int64_t> ids64;

    void ClearAndReserveB(std::size_t tokens) {
        feature.clear();
        position.clear();
        ids32.clear();
        ids64.clear();
        feature.reserve(tokens * kChannelCount);
        position.reserve(tokens * kChannelCount);
        ids64.reserve(tokens);
    }
};

enum class IdType { kNone, kInt32, kInt64 };

struct OutputView {
    const float *feature = nullptr;
    std::size_t feature_size = 0;
    const float *position = nullptr;
    std::size_t position_size = 0;
    const void *ids = nullptr;
    IdType id_type = IdType::kNone;
    std::size_t output_tokens = 0;
};

struct PrepareStats {
    std::size_t constructor_writes = 0;
    std::size_t reset_build_writes = 0;
    std::size_t validation_reads = 0;
    std::size_t sort_calls = 0;
    std::size_t index_metadata_bytes = 0;
    std::size_t index_dynamic_allocations = 0;
    std::size_t id_values_copied = 0;
    const int64_t *ids_data = nullptr;
    std::size_t ids_owner_use_count = 0;
};

struct ReadStats {
    std::size_t full_token_scans = 0;
    std::size_t find_calls = 0;
    std::size_t find_comparisons = 0;
    std::size_t direct_index_reads = 0;
    std::size_t feature_capacity_bytes = 0;
    std::size_t position_capacity_bytes = 0;
    std::size_t ids_capacity_bytes = 0;
    std::size_t logical_payload_bytes = 0;
};

struct ReadResult {
    OutputView output;
    ReadStats stats;
};

// Framework-free C++17 interface used by the offline runner. Timing and device
// control intentionally remain outside variants. A integration is not included
// in MVP-02-B and requires its own reviewed artifact and separate authorization.
class IVariant {
public:
    virtual ~IVariant() = default;
    virtual std::string Name() const = 0;
    virtual void Write(FloatView source, FloatBuffer *destination) = 0;
    virtual PrepareStats Prepare(const PrepareInput &input) = 0;
    virtual ReadResult Read(OutputWorkspace *workspace) = 0;
};

}  // namespace phase_d_mvp02

#endif  // PHASE_D_MVP02_BENCHMARK_VARIANT_HPP
