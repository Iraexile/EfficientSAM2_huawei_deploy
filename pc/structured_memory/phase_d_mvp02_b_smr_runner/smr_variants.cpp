#include "smr_variants.hpp"

#include <algorithm>
#include <stdexcept>

namespace phase_d_mvp02::smr {
namespace {

void WriteTokenMajor(FloatView source, FloatBuffer *destination) {
    if (!destination || !source.data || source.size != kTokenCount * kChannelCount ||
        source.layout != Layout::kNchw1x64x64x64) {
        throw std::invalid_argument("B write expects NCHW [1,64,64,64] FP32 input");
    }
    destination->layout = Layout::kTokenMajor4096x64;
    destination->values.resize(kTokenCount * kChannelCount);
    for (std::size_t token = 0; token < kTokenCount; ++token) {
        for (std::size_t c = 0; c < kChannelCount; ++c) {
            destination->values[token * kChannelCount + c] = source.data[c * kTokenCount + token];
        }
    }
}

void ValidateCommon(const PrepareInput &input) {
    if (!input.bank.data || input.bank.size != kTokenCount * kChannelCount ||
        input.bank.layout != Layout::kTokenMajor4096x64 ||
        !input.spatial_token_major.data ||
        input.spatial_token_major.size != kTokenCount * kChannelCount ||
        input.spatial_token_major.layout != Layout::kTokenMajor4096x64 ||
        !input.temporal_position.data ||
        input.temporal_position.size != kTemporalPositionCount * kChannelCount ||
        input.tpos < 0 || input.tpos >= static_cast<int>(kTemporalPositionCount) ||
        input.block_ids) {
        throw std::invalid_argument("B prepare input contract violation");
    }
    if (input.filtered != static_cast<bool>(input.smr_ids)) {
        throw std::invalid_argument("filtered and SMR owner must be consistently set");
    }
}

PrepareStats CommonStats(const PrepareInput &input) {
    PrepareStats stats;
    stats.validation_reads = input.filtered ? kSmrTokenCount : 0;
    stats.ids_data = input.smr_ids ? input.smr_ids->data() : nullptr;
    stats.ids_owner_use_count = input.smr_ids.use_count();
    return stats;
}

void AppendRow(const FloatView &bank, const FloatView &spatial,
               const FloatView &temporal, int tpos, int64_t token,
               OutputWorkspace *workspace) {
    const float *feature = bank.data + token * kChannelCount;
    workspace->feature.insert(workspace->feature.end(), feature, feature + kChannelCount);
    for (std::size_t c = 0; c < kChannelCount; ++c) {
        workspace->position.push_back(spatial.data[token * kChannelCount + c] +
                                      temporal.data[tpos * kChannelCount + c]);
    }
    workspace->ids64.push_back(token);
}

ReadResult FinalizeRead(OutputWorkspace *workspace, ReadStats stats) {
    stats.feature_capacity_bytes = workspace->feature.capacity() * sizeof(float);
    stats.position_capacity_bytes = workspace->position.capacity() * sizeof(float);
    stats.ids_capacity_bytes = workspace->ids64.capacity() * sizeof(int64_t);
    stats.logical_payload_bytes = workspace->feature.size() * sizeof(float) +
                                  workspace->position.size() * sizeof(float) +
                                  workspace->ids64.size() * sizeof(int64_t);
    ReadResult result;
    result.stats = stats;
    result.output = {workspace->feature.data(), workspace->feature.size(),
                     workspace->position.data(), workspace->position.size(),
                     workspace->ids64.data(), IdType::kInt64, workspace->ids64.size()};
    return result;
}

void CheckPrepared(bool prepared, const OutputWorkspace *workspace) {
    if (!prepared || !workspace) throw std::logic_error("Prepare must precede Read");
}

}  // namespace

void ValidateSmrIds(const SmrIds &ids) {
    if (ids.size() != kSmrTokenCount) throw std::invalid_argument("expected exactly 204 SMR IDs");
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || ids[i] >= static_cast<int64_t>(kTokenCount)) {
            throw std::invalid_argument("SMR ID outside [0,4095]");
        }
        if (i && ids[i - 1] >= ids[i]) {
            throw std::invalid_argument("SMR IDs must be strictly increasing and unique");
        }
    }
}

void B0ScanFind::Write(FloatView source, FloatBuffer *destination) {
    WriteTokenMajor(source, destination);
}

PrepareStats B0ScanFind::Prepare(const PrepareInput &input) {
    ValidateCommon(input);
    if (input.filtered) ValidateSmrIds(*input.smr_ids);
    bank_ = input.bank;
    spatial_ = input.spatial_token_major;
    temporal_ = input.temporal_position;
    ids_ = input.smr_ids;
    filtered_ = input.filtered;
    tpos_ = input.tpos;
    prepared_ = true;
    return CommonStats(input);
}

ReadResult B0ScanFind::Read(OutputWorkspace *workspace) {
    CheckPrepared(prepared_, workspace);
    workspace->ClearAndReserveB(filtered_ ? kSmrTokenCount : kTokenCount);
    ReadStats stats;
    if (filtered_) {
        stats.full_token_scans = 1;
        stats.find_calls = kTokenCount;
        stats.find_comparisons = (kTokenCount - kSmrTokenCount) * kSmrTokenCount +
                                 kSmrTokenCount * (kSmrTokenCount + 1) / 2;
        for (int64_t token = 0; token < static_cast<int64_t>(kTokenCount); ++token) {
            if (std::find(ids_->begin(), ids_->end(), token) == ids_->end()) continue;
            AppendRow(bank_, spatial_, temporal_, tpos_, token, workspace);
        }
    } else {
        for (int64_t token = 0; token < static_cast<int64_t>(kTokenCount); ++token) {
            AppendRow(bank_, spatial_, temporal_, tpos_, token, workspace);
        }
    }
    return FinalizeRead(workspace, stats);
}

void B1SelectionTable::Write(FloatView source, FloatBuffer *destination) {
    WriteTokenMajor(source, destination);
}

PrepareStats B1SelectionTable::Prepare(const PrepareInput &input) {
    ValidateCommon(input);
    prepared_ = false;
    if (input.filtered) {
        std::string error;
        if (!table_.Build(*input.smr_ids, &error)) throw std::invalid_argument(error);
    }
    bank_ = input.bank;
    spatial_ = input.spatial_token_major;
    temporal_ = input.temporal_position;
    ids_ = input.smr_ids;
    filtered_ = input.filtered;
    tpos_ = input.tpos;
    prepared_ = true;
    PrepareStats stats = CommonStats(input);
    if (input.filtered) {
        stats.constructor_writes = constructor_counted_ ? 0 : kTokenCount + kSmrTokenCount;
        stats.reset_build_writes = kTokenCount + 3 * kSmrTokenCount;
        stats.index_metadata_bytes = table_.metadata_bytes();
        constructor_counted_ = true;
    }
    return stats;
}

ReadResult B1SelectionTable::Read(OutputWorkspace *workspace) {
    CheckPrepared(prepared_, workspace);
    workspace->ClearAndReserveB(filtered_ ? kSmrTokenCount : kTokenCount);
    ReadStats stats;
    const std::size_t count = filtered_ ? kSmrTokenCount : kTokenCount;
    if (filtered_) stats.direct_index_reads = kSmrTokenCount;
    for (std::size_t slot = 0; slot < count; ++slot) {
        const int64_t token = filtered_ ? table_.token_by_output()[slot]
                                        : static_cast<int64_t>(slot);
        AppendRow(bank_, spatial_, temporal_, tpos_, token, workspace);
    }
    return FinalizeRead(workspace, stats);
}

void B2DirectSmr::Write(FloatView source, FloatBuffer *destination) {
    WriteTokenMajor(source, destination);
}

PrepareStats B2DirectSmr::Prepare(const PrepareInput &input) {
    ValidateCommon(input);
    if (input.filtered) ValidateSmrIds(*input.smr_ids);
    bank_ = input.bank;
    spatial_ = input.spatial_token_major;
    temporal_ = input.temporal_position;
    ids_ = input.smr_ids;
    ids_data_ = ids_ ? ids_->data() : nullptr;
    filtered_ = input.filtered;
    tpos_ = input.tpos;
    prepared_ = true;
    return CommonStats(input);
}

ReadResult B2DirectSmr::Read(OutputWorkspace *workspace) {
    CheckPrepared(prepared_, workspace);
    workspace->ClearAndReserveB(filtered_ ? kSmrTokenCount : kTokenCount);
    ReadStats stats;
    const std::size_t count = filtered_ ? kSmrTokenCount : kTokenCount;
    if (filtered_) stats.direct_index_reads = kSmrTokenCount;
    for (std::size_t slot = 0; slot < count; ++slot) {
        const int64_t token = filtered_ ? ids_data_[slot] : static_cast<int64_t>(slot);
        AppendRow(bank_, spatial_, temporal_, tpos_, token, workspace);
    }
    return FinalizeRead(workspace, stats);
}

}  // namespace phase_d_mvp02::smr
