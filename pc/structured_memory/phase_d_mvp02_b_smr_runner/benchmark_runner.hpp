#ifndef PHASE_D_MVP02_B_BENCHMARK_RUNNER_HPP
#define PHASE_D_MVP02_B_BENCHMARK_RUNNER_HPP

#include "benchmark_variant.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace phase_d_mvp02::runner {

struct CaseSpec {
    std::string case_id;
    std::string kind;
    int feature_frame = -1;
    int smr_producer_frame = -1;
    int layer = -1;
    int tpos = 0;
};

struct CaseInput {
    CaseSpec spec;
    FloatBuffer source_bank;
    SharedSmrIds smr_ids;
};

struct InputSuite {
    FloatBuffer spatial_token_major;
    std::vector<float> temporal;
    std::vector<CaseInput> cases;
};

struct OutputSnapshot {
    std::vector<float> feature;
    std::vector<float> position;
    std::vector<int64_t> ids64;
    ReadStats read_stats;
};

InputSuite LoadInputs(const std::filesystem::path &raw,
                      const std::filesystem::path &models);
std::unique_ptr<IVariant> MakeVariant(const std::string &name);
PrepareInput MakePrepareInput(const CaseInput &item, const FloatBuffer &converted_bank,
                              const InputSuite &suite);
OutputSnapshot Snapshot(const ReadResult &result);
bool OutputsEqual(const OutputSnapshot &a, const OutputSnapshot &b);
std::size_t MismatchBytes(const std::vector<float> &a, const std::vector<float> &b);
std::size_t MismatchValues(const std::vector<int64_t> &a, const std::vector<int64_t> &b);
bool CapacitiesEqual(const OutputSnapshot &a, const OutputSnapshot &b);
std::uint64_t ChecksumOutput(const OutputSnapshot &output);
std::uint64_t ChecksumFloats(const std::vector<float> &values);
std::string HexChecksum(std::uint64_t checksum);

}  // namespace phase_d_mvp02::runner

#endif  // PHASE_D_MVP02_B_BENCHMARK_RUNNER_HPP
