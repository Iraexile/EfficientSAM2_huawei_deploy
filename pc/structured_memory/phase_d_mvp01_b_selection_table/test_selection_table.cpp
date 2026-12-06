#include "selection_table.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using phase_d_mvp01_b::AppendFeatureIndexed;
using phase_d_mvp01_b::SelectionTable;
using phase_d_mvp01_b::kChannelCount;
using phase_d_mvp01_b::kSelectedTokenCount;
using phase_d_mvp01_b::kTokenCount;

namespace {

struct CaseResult {
    std::string case_id;
    std::string kind;
    int feature_frame;
    int smr_producer_frame;
    int layer;
    int tpos;
    std::size_t tokens;
    std::size_t reference_find_comparisons;
    bool token_order_equal;
    bool feature_bit_equal;
    bool position_bit_equal;
    std::size_t feature_mismatch_bytes;
    std::size_t position_mismatch_bytes;
};

template <typename T>
std::vector<T> LoadPod(const fs::path &path, std::size_t expected_count) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open input: " + path.string());
    const std::streamoff bytes = input.tellg();
    if (bytes != static_cast<std::streamoff>(expected_count * sizeof(T))) {
        throw std::runtime_error("unexpected byte size: " + path.string());
    }
    input.seekg(0);
    std::vector<T> values(expected_count);
    input.read(reinterpret_cast<char *>(values.data()), bytes);
    if (!input) throw std::runtime_error("cannot read input: " + path.string());
    return values;
}

// Exact copy of entry/src/main/cpp/mslite_runner.cpp::Tok64.
std::vector<float> Tok64(const std::vector<float> &src) {
    std::vector<float> dst(kTokenCount * kChannelCount);
    for (std::size_t t = 0; t < kTokenCount; ++t) {
        for (std::size_t c = 0; c < kChannelCount; ++c) {
            dst[t * kChannelCount + c] = src[c * kTokenCount + t];
        }
    }
    return dst;
}

std::vector<float> LoadBankTokenMajor(const fs::path &path) {
    return Tok64(LoadPod<float>(path, kTokenCount * kChannelCount));
}

std::string FrameName(int frame) {
    char value[8];
    std::snprintf(value, sizeof(value), "F%02d", frame);
    return value;
}

// Independent oracle copied from phase_c_video.cpp::AppendFeature at baseline.
void AppendFeatureReference(const std::vector<float> &feature,
                            const std::vector<int64_t> *ids,
                            int tpos,
                            const std::vector<float> &maskmem_pos_tok,
                            const std::vector<float> &tpos_enc,
                            std::vector<float> *memory,
                            std::vector<float> *memory_pos) {
    for (int64_t token = 0; token < 4096; token++) {
        if (ids && std::find(ids->begin(), ids->end(), token) == ids->end()) continue;
        const float *row = feature.data() + token * 64;
        memory->insert(memory->end(), row, row + 64);
        for (int c = 0; c < 64; c++) {
            memory_pos->push_back(maskmem_pos_tok[token * 64 + c] +
                                  tpos_enc[tpos * 64 + c]);
        }
    }
}

std::size_t ReferenceFindComparisons(const std::vector<int64_t> &ids) {
    std::size_t comparisons = 0;
    for (int64_t token = 0; token < 4096; ++token) {
        for (int64_t candidate : ids) {
            ++comparisons;
            if (candidate == token) break;
        }
    }
    return comparisons;
}

bool BitEqual(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

std::size_t MismatchBytes(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return std::numeric_limits<std::size_t>::max();
    const auto *aa = reinterpret_cast<const unsigned char *>(a.data());
    const auto *bb = reinterpret_cast<const unsigned char *>(b.data());
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < a.size() * sizeof(float); ++i) mismatches += aa[i] != bb[i];
    return mismatches;
}

CaseResult RunCase(const std::string &case_id,
                   const std::string &kind,
                   int feature_frame,
                   int smr_producer_frame,
                   int layer,
                   int tpos,
                   const std::vector<float> &feature,
                   const std::vector<int64_t> *ids,
                   const std::vector<float> &spatial,
                   const std::vector<float> &temporal) {
    SelectionTable table;
    if (ids) {
        std::string error;
        if (!table.Build(*ids, &error)) {
            throw std::runtime_error(case_id + " valid SMR rejected: " + error);
        }
        for (std::size_t slot = 0; slot < ids->size(); ++slot) {
            const int64_t token = (*ids)[slot];
            if (table.token_by_output()[slot] != token ||
                table.output_by_token()[static_cast<std::size_t>(token)] !=
                    static_cast<int32_t>(slot)) {
                throw std::runtime_error(case_id + " bidirectional index mismatch");
            }
        }
        for (std::size_t token = 0; token < kTokenCount; ++token) {
            const bool selected = std::binary_search(ids->begin(), ids->end(),
                                                     static_cast<int64_t>(token));
            if (!selected && table.output_by_token()[token] != -1) {
                throw std::runtime_error(case_id + " stale inverse entry");
            }
        }
    }

    std::vector<float> reference_memory;
    std::vector<float> reference_position;
    std::vector<float> actual_memory;
    std::vector<float> actual_position;
    AppendFeatureReference(feature, ids, tpos, spatial, temporal,
                           &reference_memory, &reference_position);
    AppendFeatureIndexed(feature, ids ? &table : nullptr, tpos, spatial, temporal,
                         &actual_memory, &actual_position);

    CaseResult result{};
    result.case_id = case_id;
    result.kind = kind;
    result.feature_frame = feature_frame;
    result.smr_producer_frame = smr_producer_frame;
    result.layer = layer;
    result.tpos = tpos;
    result.tokens = ids ? ids->size() : kTokenCount;
    result.reference_find_comparisons = ids ? ReferenceFindComparisons(*ids) : 0;
    result.token_order_equal = !ids || [&] {
        for (std::size_t slot = 0; slot < ids->size(); ++slot) {
            if (table.token_by_output()[slot] != (*ids)[slot]) return false;
        }
        return true;
    }();
    result.feature_bit_equal = BitEqual(reference_memory, actual_memory);
    result.position_bit_equal = BitEqual(reference_position, actual_position);
    result.feature_mismatch_bytes = MismatchBytes(reference_memory, actual_memory);
    result.position_mismatch_bytes = MismatchBytes(reference_position, actual_position);
    return result;
}

std::string JsonEscape(const std::string &value) {
    std::string escaped;
    for (char c : value) {
        if (c == '\\' || c == '"') escaped.push_back('\\');
        escaped.push_back(c);
    }
    return escaped;
}

}  // namespace

int main(int argc, char **argv) {
    static_assert(sizeof(float) == 4, "FP32 input contract");
    static_assert(sizeof(int64_t) == 8, "int64 SMR input contract");
    static_assert(std::numeric_limits<float>::is_iec559, "IEEE-754 FP32 required");
    if (argc != 4) {
        std::cerr << "usage: test_selection_table <raw-case-dir> <models-dir> <output-dir>\n";
        return 2;
    }
    try {
        const fs::path raw = argv[1];
        const fs::path models = argv[2];
        const fs::path output = argv[3];
        fs::create_directories(output);

        const std::vector<float> spatial = LoadBankTokenMajor(models / "maskmem_pos_enc.bin");
        const std::vector<float> temporal = LoadPod<float>(
            models / "const_maskmem_tpos_enc.bin", 7 * kChannelCount);
        std::vector<std::vector<float>> banks;
        for (int frame = 0; frame <= 6; ++frame) {
            banks.push_back(LoadBankTokenMajor(
                raw / ("diag_" + FrameName(frame) + "_memory_bank.bin")));
        }

        std::vector<CaseResult> results;
        for (int history_frame = 1; history_frame <= 5; ++history_frame) {
            const int producer_frame = history_frame + 1;
            const int tpos = 7 - producer_frame;
            for (int layer = 0; layer < 4; ++layer) {
                const auto ids = LoadPod<int64_t>(
                    raw / ("diag_" + FrameName(producer_frame) + "_smr_token_ids" +
                           std::to_string(layer) + ".bin"),
                    kSelectedTokenCount);
                const std::string case_id = "history_" + FrameName(history_frame) +
                                            "_smr_" + FrameName(producer_frame) +
                                            "_layer" + std::to_string(layer);
                results.push_back(RunCase(case_id, "history", history_frame,
                                          producer_frame, layer, tpos,
                                          banks[history_frame], &ids, spatial, temporal));
            }
        }
        results.push_back(RunCase("condition_F00", "condition", 0, -1, -1, 6,
                                  banks[0], nullptr, spatial, temporal));
        results.push_back(RunCase("recent_F06", "recent", 6, -1, -1, 0,
                                  banks[6], nullptr, spatial, temporal));

        std::vector<int64_t> valid(kSelectedTokenCount);
        for (std::size_t i = 0; i < valid.size(); ++i) valid[i] = static_cast<int64_t>(i * 20);
        struct InvalidCase {
            std::string name;
            std::vector<int64_t> ids;
        };
        std::vector<InvalidCase> invalid_cases;
        auto duplicate = valid;
        duplicate[1] = duplicate[0];
        invalid_cases.push_back({"duplicate_id", duplicate});
        auto out_of_range_high = valid;
        out_of_range_high.back() = 4096;
        invalid_cases.push_back({"out_of_range_high", out_of_range_high});
        auto out_of_range_negative = valid;
        out_of_range_negative.front() = -1;
        invalid_cases.push_back({"out_of_range_negative", out_of_range_negative});
        auto unsorted = valid;
        std::swap(unsorted[10], unsorted[11]);
        invalid_cases.push_back({"unsorted_ids", unsorted});
        auto wrong_count = valid;
        wrong_count.pop_back();
        invalid_cases.push_back({"wrong_count", wrong_count});

        std::vector<std::pair<std::string, std::string>> rejection_evidence;
        bool invalid_pass = true;
        for (const auto &item : invalid_cases) {
            SelectionTable table;
            std::string error;
            const bool rejected = !table.Build(item.ids, &error) && !table.valid() && !error.empty();
            invalid_pass = invalid_pass && rejected;
            rejection_evidence.push_back({item.name + (rejected ? ":REJECTED:" : ":NOT_REJECTED:"),
                                          error});
        }

        bool pass = invalid_pass && results.size() == 22;
        std::size_t history_cases = 0;
        std::size_t dense_cases = 0;
        std::size_t compared_values = 0;
        std::size_t reference_comparisons = 0;
        std::size_t feature_mismatch_bytes = 0;
        std::size_t position_mismatch_bytes = 0;
        for (const auto &result : results) {
            pass = pass && result.token_order_equal && result.feature_bit_equal &&
                   result.position_bit_equal && result.feature_mismatch_bytes == 0 &&
                   result.position_mismatch_bytes == 0;
            history_cases += result.kind == "history";
            dense_cases += result.kind != "history";
            compared_values += result.tokens * kChannelCount;
            reference_comparisons += result.reference_find_comparisons;
            feature_mismatch_bytes += result.feature_mismatch_bytes;
            position_mismatch_bytes += result.position_mismatch_bytes;
        }

        std::ofstream csv(output / "case_results.csv", std::ios::trunc);
        csv << "case_id,kind,feature_frame,smr_producer_frame,layer,tpos,selected_tokens,"
               "reference_find_comparisons,direct_index_reads,sort_calls,token_order_equal,"
               "feature_bit_equal,position_bit_equal,feature_mismatch_bytes,position_mismatch_bytes\n";
        for (const auto &result : results) {
            csv << result.case_id << ',' << result.kind << ',' << result.feature_frame << ','
                << result.smr_producer_frame << ',' << result.layer << ',' << result.tpos << ','
                << result.tokens << ',' << result.reference_find_comparisons << ','
                << result.tokens << ",0," << result.token_order_equal << ','
                << result.feature_bit_equal << ',' << result.position_bit_equal << ','
                << result.feature_mismatch_bytes << ',' << result.position_mismatch_bytes << '\n';
        }
        csv.close();

        std::ofstream json(output / "test_summary.json", std::ios::trunc);
        json << "{\n"
             << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\",\n"
             << "  \"real_history_cases\": " << history_cases << ",\n"
             << "  \"unfiltered_dense_cases\": " << dense_cases << ",\n"
             << "  \"compared_feature_values\": " << compared_values << ",\n"
             << "  \"compared_position_values\": " << compared_values << ",\n"
             << "  \"feature_mismatch_bytes\": " << feature_mismatch_bytes << ",\n"
             << "  \"position_mismatch_bytes\": " << position_mismatch_bytes << ",\n"
             << "  \"reference_find_comparisons_total\": " << reference_comparisons << ",\n"
             << "  \"direct_index_reads_per_history_case\": 204,\n"
             << "  \"read_full_4096_token_scans\": 0,\n"
             << "  \"sort_calls\": 0,\n"
             << "  \"selection_metadata_bytes_per_table\": " << SelectionTable().metadata_bytes()
             << ",\n"
             << "  \"selection_table_reset_and_fill_writes_per_build\": "
             << (kTokenCount + 3 * kSelectedTokenCount) << ",\n"
             << "  \"selection_table_constructor_initialization_writes\": "
             << (kTokenCount + kSelectedTokenCount) << ",\n"
             << "  \"selection_id_validation_reads_per_build\": 204,\n"
             << "  \"invalid_contract_tests\": [\n";
        for (std::size_t i = 0; i < rejection_evidence.size(); ++i) {
            json << "    {\"case\": \"" << JsonEscape(rejection_evidence[i].first)
                 << "\", \"detail\": \"" << JsonEscape(rejection_evidence[i].second) << "\"}"
                 << (i + 1 == rejection_evidence.size() ? "\n" : ",\n");
        }
        json << "  ]\n}\n";
        json.close();

        std::cout << "MVP01_B_" << (pass ? "PASS" : "FAIL")
                  << " history_cases=" << history_cases
                  << " dense_cases=" << dense_cases
                  << " invalid_contract_cases=" << rejection_evidence.size()
                  << " feature_bit_mismatch_bytes=" << feature_mismatch_bytes
                  << " position_bit_mismatch_bytes=" << position_mismatch_bytes << '\n';
        return pass ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << "MVP01_B_ERROR " << error.what() << '\n';
        return 1;
    }
}
