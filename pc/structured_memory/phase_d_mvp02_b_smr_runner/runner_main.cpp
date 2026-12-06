#include "benchmark_runner.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using phase_d_mvp02::OutputWorkspace;
using phase_d_mvp02::PrepareStats;
using phase_d_mvp02::ReadResult;
using phase_d_mvp02::runner::CapacitiesEqual;
using phase_d_mvp02::runner::CaseInput;
using phase_d_mvp02::runner::ChecksumFloats;
using phase_d_mvp02::runner::ChecksumOutput;
using phase_d_mvp02::runner::HexChecksum;
using phase_d_mvp02::runner::InputSuite;
using phase_d_mvp02::runner::MakePrepareInput;
using phase_d_mvp02::runner::MakeVariant;
using phase_d_mvp02::runner::OutputSnapshot;
using phase_d_mvp02::runner::OutputsEqual;
using phase_d_mvp02::runner::Snapshot;

namespace {

using Clock = std::chrono::steady_clock;

struct TimingRow {
    std::string case_id;
    std::string variant;
    std::string phase;
    std::int64_t elapsed_ns = 0;
    std::size_t output_tokens = 0;
    std::string status = "PASS";
};

struct Comparison {
    std::string case_id;
    std::string variant;
    std::string phase;
    bool outputs_equal = false;
    bool capacities_equal = false;
};

std::int64_t Nanoseconds(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
}

void WriteObservation(std::ofstream *csv, const CaseInput &item, const std::string &variant,
                      const PrepareStats &prepare, const PrepareStats &full_prepare,
                      const OutputSnapshot &read, const OutputSnapshot &full,
                      const std::string &write_checksum, bool read_equal,
                      bool full_equal, bool read_capacity, bool full_capacity) {
    *csv << item.spec.case_id << ',' << item.spec.kind << ',' << item.spec.feature_frame << ','
         << item.spec.smr_producer_frame << ',' << item.spec.layer << ',' << item.spec.tpos << ','
         << variant << ',' << write_checksum << ',' << HexChecksum(ChecksumOutput(read)) << ','
         << HexChecksum(ChecksumOutput(full)) << ',' << prepare.constructor_writes << ','
         << prepare.reset_build_writes << ',' << prepare.validation_reads << ','
         << prepare.sort_calls << ',' << prepare.index_metadata_bytes << ','
         << prepare.index_dynamic_allocations << ',' << prepare.id_values_copied << ','
         << prepare.ids_owner_use_count << ',' << full_prepare.constructor_writes << ','
         << full_prepare.reset_build_writes << ',' << read.read_stats.full_token_scans << ','
         << read.read_stats.find_calls << ',' << read.read_stats.find_comparisons << ','
         << read.read_stats.direct_index_reads << ',' << read.read_stats.feature_capacity_bytes
         << ',' << read.read_stats.position_capacity_bytes << ','
         << read.read_stats.ids_capacity_bytes << ',' << read.read_stats.logical_payload_bytes
         << ',' << full.read_stats.feature_capacity_bytes << ','
         << full.read_stats.position_capacity_bytes << ',' << full.read_stats.ids_capacity_bytes
         << ',' << full.read_stats.logical_payload_bytes << ',' << read_equal << ',' << full_equal
         << ',' << read_capacity << ',' << full_capacity << '\n';
}

}  // namespace

int main(int argc, char **argv) {
    static_assert(sizeof(float) == 4, "FP32 input contract");
    static_assert(sizeof(int64_t) == 8, "int64 SMR contract");
    if (argc != 4) {
        std::cerr << "usage: smr_runner <raw-case-dir> <models-dir> <output-dir>\n";
        return 2;
    }
    std::vector<TimingRow> timings;
    std::vector<Comparison> comparisons;
    std::size_t b0_find_comparisons = 0;
    bool execution_ok = true;
    try {
        const fs::path output = argv[3];
        fs::create_directories(output);
        const InputSuite suite = phase_d_mvp02::runner::LoadInputs(argv[1], argv[2]);
        std::ofstream timing_csv(output / "runner_smoke.csv", std::ios::trunc);
        timing_csv << "suite,case,variant,pair,round,segment,iteration,phase,elapsed_ns,"
                      "iterations_per_sample,output_tokens,status\n";
        std::ofstream observations(output / "runner_observations.csv", std::ios::trunc);
        observations << "case_id,kind,feature_frame,smr_producer_frame,layer,tpos,variant,"
                        "write_checksum,read_checksum,prepare_read_checksum,constructor_writes,"
                        "reset_build_writes,validation_reads,sort_calls,index_metadata_bytes,"
                        "index_dynamic_allocations,id_values_copied,ids_owner_use_count,"
                        "full_constructor_writes,full_reset_build_writes,full_token_scans,"
                        "find_calls,find_comparisons,direct_index_reads,feature_capacity_bytes,"
                        "position_capacity_bytes,ids_capacity_bytes,logical_payload_bytes,"
                        "full_feature_capacity_bytes,full_position_capacity_bytes,"
                        "full_ids_capacity_bytes,full_logical_payload_bytes,read_equal_to_b0,"
                        "prepare_read_equal_to_b0,read_capacity_equal_to_b0,"
                        "prepare_read_capacity_equal_to_b0\n";
        const std::vector<std::string> names = {"B0", "B1", "B2"};
        for (const auto &item : suite.cases) {
            std::map<std::string, OutputSnapshot> baseline;
            for (const auto &name : names) {
                try {
                    auto variant = MakeVariant(name);
                    phase_d_mvp02::FloatBuffer converted;
                    auto begin = Clock::now();
                    variant->Write(item.source_bank.View(), &converted);
                    auto end = Clock::now();
                    timings.push_back({item.spec.case_id, name, "write", Nanoseconds(begin, end),
                                       phase_d_mvp02::kTokenCount, "PASS"});

                    const auto input = MakePrepareInput(item, converted, suite);
                    begin = Clock::now();
                    const PrepareStats prepare = variant->Prepare(input);
                    end = Clock::now();
                    timings.push_back({item.spec.case_id, name, "prepare", Nanoseconds(begin, end),
                                       item.smr_ids ? item.smr_ids->size() : phase_d_mvp02::kTokenCount,
                                       "PASS"});

                    OutputWorkspace read_workspace;
                    begin = Clock::now();
                    const ReadResult read_result = variant->Read(&read_workspace);
                    end = Clock::now();
                    const OutputSnapshot read = Snapshot(read_result);
                    timings.push_back({item.spec.case_id, name, "read", Nanoseconds(begin, end),
                                       read.ids64.size(), "PASS"});

                    OutputWorkspace full_workspace;
                    PrepareStats full_prepare;
                    OutputSnapshot full;
                    begin = Clock::now();
                    full_prepare = variant->Prepare(input);
                    const ReadResult full_result = variant->Read(&full_workspace);
                    end = Clock::now();
                    full = Snapshot(full_result);
                    timings.push_back({item.spec.case_id, name, "prepare_read",
                                       Nanoseconds(begin, end), full.ids64.size(), "PASS"});

                    const std::string write_checksum = HexChecksum(ChecksumFloats(converted.values));
                    bool read_equal = true;
                    bool full_equal = true;
                    bool read_capacity = true;
                    bool full_capacity = true;
                    if (name == "B0") {
                        baseline.emplace("read", read);
                        baseline.emplace("prepare_read", full);
                        if (item.smr_ids) b0_find_comparisons += read.read_stats.find_comparisons;
                    } else {
                        read_equal = OutputsEqual(read, baseline.at("read"));
                        full_equal = OutputsEqual(full, baseline.at("prepare_read"));
                        read_capacity = CapacitiesEqual(read, baseline.at("read"));
                        full_capacity = CapacitiesEqual(full, baseline.at("prepare_read"));
                        comparisons.push_back({item.spec.case_id, name, "read", read_equal,
                                               read_capacity});
                        comparisons.push_back({item.spec.case_id, name, "prepare_read", full_equal,
                                               full_capacity});
                    }
                    WriteObservation(&observations, item, name, prepare, full_prepare, read, full,
                                     write_checksum, read_equal, full_equal, read_capacity,
                                     full_capacity);
                } catch (const std::exception &error) {
                    execution_ok = false;
                    timings.push_back({item.spec.case_id, name, "exception", 0, 0,
                                       std::string("FAIL:") + error.what()});
                    std::cerr << "RUNNER_CASE_ERROR " << item.spec.case_id << ' ' << name << ' '
                              << error.what() << '\n';
                }
            }
        }
        for (const auto &row : timings) {
            timing_csv << "pc_smoke," << row.case_id << ',' << row.variant
                       << ",single,0,smoke,0," << row.phase << ',' << row.elapsed_ns << ",1,"
                       << row.output_tokens << ',' << row.status << '\n';
        }
        timing_csv.close();
        observations.close();

        bool comparisons_ok = comparisons.size() == 88;
        for (const auto &comparison : comparisons) {
            comparisons_ok = comparisons_ok && comparison.outputs_equal && comparison.capacities_equal;
        }
        const bool pass = execution_ok && comparisons_ok && timings.size() == 264 &&
                          b0_find_comparisons == 16297560;
        std::ofstream summary(output / "runner_summary.json", std::ios::trunc);
        summary << "{\n"
                << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\",\n"
                << "  \"suite\": \"pc_smoke\",\n"
                << "  \"cases\": " << suite.cases.size() << ",\n"
                << "  \"variants\": 3,\n"
                << "  \"phases_per_case_variant\": 4,\n"
                << "  \"timing_rows\": " << timings.size() << ",\n"
                << "  \"expected_timing_rows\": 264,\n"
                << "  \"iterations_per_sample\": 1,\n"
                << "  \"clock\": \"std::chrono::steady_clock\",\n"
                << "  \"elapsed_unit\": \"ns\",\n"
                << "  \"prepare_read_measured_contiguously\": true,\n"
                << "  \"independent_phase_sum_used\": false,\n"
                << "  \"comparison_count\": " << comparisons.size() << ",\n"
                << "  \"expected_comparison_count\": 88,\n"
                << "  \"comparison_scope\": \"B1/B2 read and prepare_read versus B0; FP32 bytes, int64 IDs, capacities\",\n"
                << "  \"checksum\": \"FNV-1a-64 over raw Feature, Position and int64 ID bytes\",\n"
                << "  \"b0_history_find_comparisons_total\": " << b0_find_comparisons << ",\n"
                << "  \"performance_ranking\": false,\n"
                << "  \"device_operations\": false\n"
                << "}\n";
        summary.close();
        std::cout << "MVP02_B_RUNNER_" << (pass ? "PASS" : "FAIL")
                  << " cases=" << suite.cases.size() << " timing_rows=" << timings.size()
                  << " comparisons=" << comparisons.size()
                  << " b0_find_comparisons=" << b0_find_comparisons << '\n';
        return pass ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << "MVP02_B_RUNNER_ERROR " << error.what() << '\n';
        return 1;
    }
}
