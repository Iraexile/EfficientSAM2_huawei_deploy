#include "benchmark_runner.hpp"

#include "smr_variants.hpp"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace phase_d_mvp02::runner {
namespace {

template <typename T>
std::vector<T> LoadPod(const std::filesystem::path &path, std::size_t expected_count) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open required input");
    const std::streamoff bytes = input.tellg();
    if (bytes != static_cast<std::streamoff>(expected_count * sizeof(T))) {
        throw std::runtime_error("unexpected required input byte size");
    }
    input.seekg(0);
    std::vector<T> values(expected_count);
    input.read(reinterpret_cast<char *>(values.data()), bytes);
    if (!input) throw std::runtime_error("cannot read required input");
    return values;
}

FloatBuffer LoadNchw(const std::filesystem::path &path) {
    FloatBuffer result;
    result.values = LoadPod<float>(path, kTokenCount * kChannelCount);
    result.layout = Layout::kNchw1x64x64x64;
    return result;
}

FloatBuffer TokenMajor(const FloatBuffer &source) {
    if (source.layout != Layout::kNchw1x64x64x64 ||
        source.values.size() != kTokenCount * kChannelCount) {
        throw std::invalid_argument("TokenMajor expects NCHW [1,64,64,64]");
    }
    FloatBuffer result;
    result.layout = Layout::kTokenMajor4096x64;
    result.values.resize(kTokenCount * kChannelCount);
    for (std::size_t token = 0; token < kTokenCount; ++token) {
        for (std::size_t c = 0; c < kChannelCount; ++c) {
            result.values[token * kChannelCount + c] =
                source.values[c * kTokenCount + token];
        }
    }
    return result;
}

std::string FrameName(int frame) {
    const std::string value = std::to_string(frame);
    return "F" + std::string(value.size() < 2 ? 2 - value.size() : 0, '0') + value;
}

void Fn1aBytes(const void *data, std::size_t bytes, std::uint64_t *hash) {
    const auto *cursor = static_cast<const unsigned char *>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        *hash ^= cursor[i];
        *hash *= UINT64_C(1099511628211);
    }
}

}  // namespace

InputSuite LoadInputs(const std::filesystem::path &raw,
                      const std::filesystem::path &models) {
    InputSuite suite;
    suite.spatial_token_major = TokenMajor(LoadNchw(models / "maskmem_pos_enc.bin"));
    suite.temporal = LoadPod<float>(models / "const_maskmem_tpos_enc.bin",
                                    kTemporalPositionCount * kChannelCount);
    std::vector<FloatBuffer> banks;
    for (int frame = 0; frame <= 6; ++frame) {
        banks.push_back(LoadNchw(raw / ("diag_" + FrameName(frame) + "_memory_bank.bin")));
    }
    for (int history_frame = 1; history_frame <= 5; ++history_frame) {
        const int producer_frame = history_frame + 1;
        for (int layer = 0; layer < 4; ++layer) {
            CaseInput item;
            item.spec = {"history_" + FrameName(history_frame) + "_smr_" +
                             FrameName(producer_frame) + "_layer" + std::to_string(layer),
                         "history", history_frame, producer_frame, layer,
                         7 - producer_frame};
            item.source_bank = banks[history_frame];
            item.smr_ids = std::make_shared<const SmrIds>(LoadPod<int64_t>(
                raw / ("diag_" + FrameName(producer_frame) + "_smr_token_ids" +
                       std::to_string(layer) + ".bin"),
                kSmrTokenCount));
            suite.cases.push_back(std::move(item));
        }
    }
    CaseInput condition;
    condition.spec = {"condition_F00", "condition", 0, -1, -1, 6};
    condition.source_bank = banks[0];
    suite.cases.push_back(std::move(condition));
    CaseInput recent;
    recent.spec = {"recent_F06", "recent", 6, -1, -1, 0};
    recent.source_bank = banks[6];
    suite.cases.push_back(std::move(recent));
    if (suite.cases.size() != 22) throw std::logic_error("expected 20 history and 2 dense cases");
    return suite;
}

std::unique_ptr<IVariant> MakeVariant(const std::string &name) {
    if (name == "B0") return std::make_unique<smr::B0ScanFind>();
    if (name == "B1") return std::make_unique<smr::B1SelectionTable>();
    if (name == "B2") return std::make_unique<smr::B2DirectSmr>();
    throw std::invalid_argument("unknown variant: " + name);
}

PrepareInput MakePrepareInput(const CaseInput &item, const FloatBuffer &converted_bank,
                              const InputSuite &suite) {
    PrepareInput input;
    input.bank = converted_bank.View();
    input.spatial_token_major = suite.spatial_token_major.View();
    input.temporal_position = {suite.temporal.data(), suite.temporal.size(), Layout::kTokenMajor4096x64};
    input.smr_ids = item.smr_ids;
    input.filtered = static_cast<bool>(item.smr_ids);
    input.tpos = item.spec.tpos;
    return input;
}

OutputSnapshot Snapshot(const ReadResult &result) {
    if (result.output.id_type != IdType::kInt64 ||
        result.output.feature_size != result.output.output_tokens * kChannelCount ||
        result.output.position_size != result.output.output_tokens * kChannelCount) {
        throw std::runtime_error("unexpected output contract");
    }
    OutputSnapshot copy;
    copy.feature.assign(result.output.feature,
                        result.output.feature + result.output.feature_size);
    copy.position.assign(result.output.position,
                         result.output.position + result.output.position_size);
    const auto *ids = static_cast<const int64_t *>(result.output.ids);
    copy.ids64.assign(ids, ids + result.output.output_tokens);
    copy.read_stats = result.stats;
    return copy;
}

bool OutputsEqual(const OutputSnapshot &a, const OutputSnapshot &b) {
    return a.feature.size() == b.feature.size() && a.position.size() == b.position.size() &&
           a.ids64 == b.ids64 &&
           (a.feature.empty() ||
            std::memcmp(a.feature.data(), b.feature.data(),
                        a.feature.size() * sizeof(float)) == 0) &&
           (a.position.empty() ||
            std::memcmp(a.position.data(), b.position.data(),
                        a.position.size() * sizeof(float)) == 0);
}

std::size_t MismatchBytes(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return std::numeric_limits<std::size_t>::max();
    const auto *aa = reinterpret_cast<const unsigned char *>(a.data());
    const auto *bb = reinterpret_cast<const unsigned char *>(b.data());
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < a.size() * sizeof(float); ++i) mismatches += aa[i] != bb[i];
    return mismatches;
}

std::size_t MismatchValues(const std::vector<int64_t> &a, const std::vector<int64_t> &b) {
    if (a.size() != b.size()) return std::numeric_limits<std::size_t>::max();
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < a.size(); ++i) mismatches += a[i] != b[i];
    return mismatches;
}

bool CapacitiesEqual(const OutputSnapshot &a, const OutputSnapshot &b) {
    return a.read_stats.feature_capacity_bytes == b.read_stats.feature_capacity_bytes &&
           a.read_stats.position_capacity_bytes == b.read_stats.position_capacity_bytes &&
           a.read_stats.ids_capacity_bytes == b.read_stats.ids_capacity_bytes;
}

std::uint64_t ChecksumOutput(const OutputSnapshot &output) {
    std::uint64_t hash = UINT64_C(1469598103934665603);
    Fn1aBytes(output.feature.data(), output.feature.size() * sizeof(float), &hash);
    Fn1aBytes(output.position.data(), output.position.size() * sizeof(float), &hash);
    Fn1aBytes(output.ids64.data(), output.ids64.size() * sizeof(int64_t), &hash);
    return hash;
}

std::uint64_t ChecksumFloats(const std::vector<float> &values) {
    std::uint64_t hash = UINT64_C(1469598103934665603);
    Fn1aBytes(values.data(), values.size() * sizeof(float), &hash);
    return hash;
}

std::string HexChecksum(std::uint64_t checksum) {
    std::ostringstream output;
    output << std::hex << std::setfill('0') << std::setw(16) << checksum;
    return output.str();
}

}  // namespace phase_d_mvp02::runner
