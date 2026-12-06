#include "benchmark_runner.hpp"
#include "smr_variants.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace phase_d_mvp02;
using namespace phase_d_mvp02::runner;

namespace {

struct Execution {
    PrepareStats prepare;
    OutputSnapshot output;
};

Execution Execute(IVariant *variant, const CaseInput &item, const InputSuite &suite) {
    FloatBuffer converted;
    variant->Write(item.source_bank.View(), &converted);
    const auto input = MakePrepareInput(item, converted, suite);
    Execution execution;
    execution.prepare = variant->Prepare(input);
    OutputWorkspace workspace;
    execution.output = Snapshot(variant->Read(&workspace));
    return execution;
}

bool OperationContract(const std::string &name, const CaseInput &item,
                       const Execution &execution) {
    const bool history = static_cast<bool>(item.smr_ids);
    const auto &p = execution.prepare;
    const auto &r = execution.output.read_stats;
    if (p.sort_calls != 0 || p.id_values_copied != 0 || p.validation_reads != (history ? 204U : 0U)) {
        return false;
    }
    if (!history) {
        return r.full_token_scans == 0 && r.find_calls == 0 && r.find_comparisons == 0 &&
               r.direct_index_reads == 0 && execution.output.ids64.size() == kTokenCount;
    }
    if (name == "B0") {
        return p.constructor_writes == 0 && p.reset_build_writes == 0 &&
               p.index_metadata_bytes == 0 && p.index_dynamic_allocations == 0 &&
               r.full_token_scans == 1 && r.find_calls == kTokenCount &&
               r.find_comparisons == 814878 && r.direct_index_reads == 0;
    }
    if (name == "B1") {
        return p.constructor_writes == 4300 && p.reset_build_writes == 4708 &&
               p.index_metadata_bytes == 17200 && p.index_dynamic_allocations == 0 &&
               r.full_token_scans == 0 && r.find_calls == 0 && r.find_comparisons == 0 &&
               r.direct_index_reads == kSmrTokenCount;
    }
    return p.constructor_writes == 0 && p.reset_build_writes == 0 &&
           p.index_metadata_bytes == 0 && p.index_dynamic_allocations == 0 &&
           p.ids_data == item.smr_ids->data() && p.ids_owner_use_count >= 2 &&
           r.full_token_scans == 0 && r.find_calls == 0 && r.find_comparisons == 0 &&
           r.direct_index_reads == kSmrTokenCount;
}

std::vector<std::pair<std::string, SmrIds>> InvalidCases() {
    SmrIds valid(kSmrTokenCount);
    for (std::size_t i = 0; i < valid.size(); ++i) valid[i] = static_cast<int64_t>(i * 20);
    auto duplicate = valid;
    duplicate[1] = duplicate[0];
    auto high = valid;
    high.back() = 4096;
    auto negative = valid;
    negative.front() = -1;
    auto unsorted = valid;
    std::swap(unsorted[10], unsorted[11]);
    auto wrong_count = valid;
    wrong_count.pop_back();
    return {{"duplicate_id", duplicate},
            {"out_of_range_4096", high},
            {"negative_id", negative},
            {"unsorted_ids", unsorted},
            {"count_203", wrong_count}};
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
    static_assert(sizeof(int64_t) == 8, "int64 SMR contract");
    static_assert(std::numeric_limits<float>::is_iec559, "IEEE-754 FP32 required");
    if (argc != 4) {
        std::cerr << "usage: test_smr_variants <raw-case-dir> <models-dir> <output-dir>\n";
        return 2;
    }
    try {
        const fs::path output = argv[3];
        fs::create_directories(output);
        const InputSuite suite = LoadInputs(argv[1], argv[2]);
        std::ofstream csv(output / "correctness_results.csv", std::ios::trunc);
        csv << "test_type,case_id,variant,kind,feature_frame,smr_producer_frame,layer,tpos,"
               "output_tokens,feature_bit_equal_to_b0,position_bit_equal_to_b0,ids_equal_to_b0,"
               "feature_mismatch_bytes_to_b0,position_mismatch_bytes_to_b0,"
               "id_mismatch_values_to_b0,output_capacity_equal,b2_ids_pointer_preserved,"
               "b2_owner_retained,b2_zero_id_copies,b2_zero_index_metadata,"
               "b2_zero_index_allocations,operation_contract,rejected,status\n";
        bool pass = true;
        std::size_t real_rows = 0;
        std::size_t pair_comparisons = 0;
        std::size_t b2_owner_cases = 0;
        std::size_t compared_values_per_variant = 0;
        std::size_t b0_find_comparisons = 0;
        const std::vector<std::string> names = {"B0", "B1", "B2"};
        for (const auto &item : suite.cases) {
            std::map<std::string, Execution> executions;
            for (const auto &name : names) executions.emplace(name, Execute(MakeVariant(name).get(), item, suite));
            const bool capacities = CapacitiesEqual(executions.at("B0").output, executions.at("B1").output) &&
                                    CapacitiesEqual(executions.at("B0").output, executions.at("B2").output) &&
                                    CapacitiesEqual(executions.at("B1").output, executions.at("B2").output);
            const bool b01 = OutputsEqual(executions.at("B0").output, executions.at("B1").output);
            const bool b02 = OutputsEqual(executions.at("B0").output, executions.at("B2").output);
            const bool b12 = OutputsEqual(executions.at("B1").output, executions.at("B2").output);
            pair_comparisons += 3;
            compared_values_per_variant += executions.at("B0").output.feature.size();
            b0_find_comparisons += executions.at("B0").output.read_stats.find_comparisons;
            for (const auto &name : names) {
                const auto &execution = executions.at(name);
                const auto &baseline = executions.at("B0").output;
                const std::size_t feature_mismatch = MismatchBytes(execution.output.feature, baseline.feature);
                const std::size_t position_mismatch = MismatchBytes(execution.output.position, baseline.position);
                const std::size_t id_mismatch = MismatchValues(execution.output.ids64, baseline.ids64);
                const bool operation_contract = OperationContract(name, item, execution);
                const bool b2 = name == "B2" && item.smr_ids;
                const bool pointer = !b2 || execution.prepare.ids_data == item.smr_ids->data();
                const bool owner = !b2 || execution.prepare.ids_owner_use_count >= 2;
                const bool zero_copies = !b2 || execution.prepare.id_values_copied == 0;
                const bool zero_metadata = !b2 || execution.prepare.index_metadata_bytes == 0;
                const bool zero_allocations = !b2 || execution.prepare.index_dynamic_allocations == 0;
                const bool row_pass = feature_mismatch == 0 && position_mismatch == 0 && id_mismatch == 0 &&
                                      capacities && b01 && b02 && b12 && operation_contract && pointer &&
                                      owner && zero_copies && zero_metadata && zero_allocations;
                pass = pass && row_pass;
                ++real_rows;
                b2_owner_cases += b2 && pointer && owner && zero_copies && zero_metadata && zero_allocations;
                csv << "real_case," << item.spec.case_id << ',' << name << ',' << item.spec.kind << ','
                    << item.spec.feature_frame << ',' << item.spec.smr_producer_frame << ','
                    << item.spec.layer << ',' << item.spec.tpos << ',' << execution.output.ids64.size() << ','
                    << (feature_mismatch == 0) << ',' << (position_mismatch == 0) << ',' << (id_mismatch == 0)
                    << ',' << feature_mismatch << ',' << position_mismatch << ',' << id_mismatch << ','
                    << capacities << ',';
                if (b2) {
                    csv << pointer << ',' << owner << ',' << zero_copies << ',' << zero_metadata << ','
                        << zero_allocations << ',';
                } else {
                    csv << ",,,,,";
                }
                csv << operation_contract << ",," << (row_pass ? "PASS" : "FAIL") << '\n';
            }
        }

        std::size_t rejection_count = 0;
        std::vector<std::pair<std::string, std::string>> rejection_details;
        const auto &valid_item = suite.cases.front();
        for (const auto &name : names) {
            for (const auto &invalid : InvalidCases()) {
                bool rejected = false;
                std::string detail;
                try {
                    auto variant = MakeVariant(name);
                    FloatBuffer converted;
                    variant->Write(valid_item.source_bank.View(), &converted);
                    auto input = MakePrepareInput(valid_item, converted, suite);
                    input.smr_ids = std::make_shared<const SmrIds>(invalid.second);
                    input.filtered = true;
                    variant->Prepare(input);
                } catch (const std::invalid_argument &error) {
                    rejected = true;
                    detail = error.what();
                }
                pass = pass && rejected;
                ++rejection_count;
                rejection_details.push_back({name + "/" + invalid.first + (rejected ? ":REJECTED" : ":NOT_REJECTED"), detail});
                csv << "invalid_contract," << invalid.first << ',' << name;
                for (int field = 3; field <= 21; ++field) csv << ',';
                csv << ',' << rejected << ',' << (rejected ? "PASS" : "FAIL") << '\n';
            }
        }
        csv.close();
        pass = pass && real_rows == 66 && pair_comparisons == 66 && rejection_count == 15 &&
               b2_owner_cases == 20 && b0_find_comparisons == 16297560;
        std::ofstream json(output / "correctness_summary.json", std::ios::trunc);
        json << "{\n"
             << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\",\n"
             << "  \"real_history_cases\": 20,\n"
             << "  \"unfiltered_control_cases\": 2,\n"
             << "  \"real_case_variant_checks\": " << real_rows << ",\n"
             << "  \"all_pairwise_case_comparisons\": " << pair_comparisons << ",\n"
             << "  \"comparison\": \"B0/B1, B0/B2 and B1/B2; raw FP32 memcmp and exact int64 order\",\n"
             << "  \"compared_feature_values_per_variant\": " << compared_values_per_variant << ",\n"
             << "  \"compared_position_values_per_variant\": " << compared_values_per_variant << ",\n"
             << "  \"output_capacity_checks_per_case\": 3,\n"
             << "  \"b2_zero_copy_ownership_cases\": " << b2_owner_cases << ",\n"
             << "  \"b0_history_find_comparisons_total\": " << b0_find_comparisons << ",\n"
             << "  \"invalid_contract_checks\": " << rejection_count << ",\n"
             << "  \"invalid_contract_details\": [\n";
        for (std::size_t i = 0; i < rejection_details.size(); ++i) {
            json << "    {\"case\": \"" << JsonEscape(rejection_details[i].first)
                 << "\", \"detail\": \"" << JsonEscape(rejection_details[i].second) << "\"}"
                 << (i + 1 == rejection_details.size() ? "\n" : ",\n");
        }
        json << "  ]\n}\n";
        json.close();
        std::cout << "MVP02_B_CORRECTNESS_" << (pass ? "PASS" : "FAIL")
                  << " real_case_variant_checks=" << real_rows
                  << " pairwise_comparisons=" << pair_comparisons
                  << " invalid_contract_checks=" << rejection_count
                  << " b2_zero_copy_cases=" << b2_owner_cases
                  << " b0_find_comparisons=" << b0_find_comparisons << '\n';
        return pass ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << "MVP02_B_CORRECTNESS_ERROR " << error.what() << '\n';
        return 1;
    }
}
