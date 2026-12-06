#ifndef PHASE_D_MVP01_B_SELECTION_TABLE_HPP
#define PHASE_D_MVP01_B_SELECTION_TABLE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace phase_d_mvp01_b {

constexpr std::size_t kTokenCount = 4096;
constexpr std::size_t kChannelCount = 64;
constexpr std::size_t kSelectedTokenCount = 204;
constexpr std::size_t kTemporalPositionCount = 7;

// Minimal single-layer selection table for the existing dense FP32 token-major
// bank. It does not own, compact, migrate, or reorder the source feature.
class SelectionTable {
public:
    SelectionTable();

    // The V3 contract is exactly 204 original token IDs in strictly increasing
    // order. Invalid input is rejected rather than silently sorted or deduplicated.
    bool Build(const std::vector<int64_t> &token_ids, std::string *error = nullptr);

    bool valid() const { return valid_; }
    const std::array<int32_t, kTokenCount> &output_by_token() const {
        return output_by_token_;
    }
    const std::array<int32_t, kSelectedTokenCount> &token_by_output() const {
        return token_by_output_;
    }
    constexpr std::size_t metadata_bytes() const {
        return sizeof(output_by_token_) + sizeof(token_by_output_);
    }

private:
    std::array<int32_t, kTokenCount> output_by_token_;
    std::array<int32_t, kSelectedTokenCount> token_by_output_;
    bool valid_;
};

// Prototype counterpart of phase_c_video.cpp::AppendFeature. A null selection
// preserves the unfiltered condition/recent-frame path. A non-null selection
// reads exactly 204 rows directly, with no 4096-token scan and no std::find.
void AppendFeatureIndexed(
    const std::vector<float> &feature_token_major,
    const SelectionTable *selection,
    int tpos,
    const std::vector<float> &maskmem_pos_token_major,
    const std::vector<float> &tpos_enc,
    std::vector<float> *memory,
    std::vector<float> *memory_pos);

}  // namespace phase_d_mvp01_b

#endif  // PHASE_D_MVP01_B_SELECTION_TABLE_HPP
