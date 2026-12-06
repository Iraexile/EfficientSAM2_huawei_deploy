#include "selection_table.hpp"

#include <stdexcept>

namespace phase_d_mvp01_b {

SelectionTable::SelectionTable() : valid_(false) {
    output_by_token_.fill(-1);
    token_by_output_.fill(-1);
}

bool SelectionTable::Build(const std::vector<int64_t> &token_ids, std::string *error) {
    valid_ = false;
    output_by_token_.fill(-1);
    token_by_output_.fill(-1);
    auto fail = [error](const char *message) {
        if (error) *error = message;
        return false;
    };
    if (token_ids.size() != kSelectedTokenCount) {
        return fail("expected exactly 204 token IDs");
    }
    for (std::size_t slot = 0; slot < token_ids.size(); ++slot) {
        const int64_t token = token_ids[slot];
        if (token < 0 || token >= static_cast<int64_t>(kTokenCount)) {
            return fail("token ID outside [0, 4095]");
        }
        if (slot > 0 && token_ids[slot - 1] >= token) {
            return fail("token IDs must be strictly increasing and unique");
        }
        token_by_output_[slot] = static_cast<int32_t>(token);
        output_by_token_[static_cast<std::size_t>(token)] = static_cast<int32_t>(slot);
    }
    valid_ = true;
    if (error) error->clear();
    return true;
}

void AppendFeatureIndexed(
    const std::vector<float> &feature_token_major,
    const SelectionTable *selection,
    int tpos,
    const std::vector<float> &maskmem_pos_token_major,
    const std::vector<float> &tpos_enc,
    std::vector<float> *memory,
    std::vector<float> *memory_pos) {
    if (feature_token_major.size() != kTokenCount * kChannelCount ||
        maskmem_pos_token_major.size() != kTokenCount * kChannelCount ||
        tpos_enc.size() != kTemporalPositionCount * kChannelCount ||
        tpos < 0 || tpos >= static_cast<int>(kTemporalPositionCount) ||
        !memory || !memory_pos) {
        throw std::invalid_argument("AppendFeatureIndexed input contract violation");
    }
    if (selection && !selection->valid()) {
        throw std::invalid_argument("AppendFeatureIndexed requires a valid selection");
    }

    const std::size_t output_count = selection ? kSelectedTokenCount : kTokenCount;
    for (std::size_t slot = 0; slot < output_count; ++slot) {
        const int32_t token = selection ? selection->token_by_output()[slot]
                                        : static_cast<int32_t>(slot);
        const float *feature = feature_token_major.data() +
                               static_cast<std::size_t>(token) * kChannelCount;
        memory->insert(memory->end(), feature, feature + kChannelCount);
        for (std::size_t c = 0; c < kChannelCount; ++c) {
            const std::size_t offset = static_cast<std::size_t>(token) * kChannelCount + c;
            memory_pos->push_back(maskmem_pos_token_major[offset] +
                                  tpos_enc[static_cast<std::size_t>(tpos) * kChannelCount + c]);
        }
    }
}

}  // namespace phase_d_mvp01_b
