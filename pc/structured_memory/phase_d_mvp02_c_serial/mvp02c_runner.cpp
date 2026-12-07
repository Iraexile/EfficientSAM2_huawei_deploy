#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../v3_practical_u50/mvp02_a_cpp/block_memory.h"
#include "../phase_d_mvp02_b_smr_runner/benchmark_runner.hpp"

namespace fs = std::filesystem;
namespace bm = phase_d::mvp02_a;
namespace br = phase_d_mvp02::runner;
using Clock = std::chrono::steady_clock;
using phase_d_mvp02::FloatBuffer;
using br::InputSuite;
using phase_d_mvp02::IVariant;
using br::OutputSnapshot;
using phase_d_mvp02::OutputWorkspace;
using phase_d_mvp02::PrepareInput;
using phase_d_mvp02::PrepareStats;

namespace {

constexpr double kPilotTargetNs = 200000.0;
constexpr std::array<int, 7> kBatches = {1, 2, 4, 8, 16, 32, 64};
constexpr const char* kTask = "urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5";
constexpr const char* kDefinition = "fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9";

std::uint64_t HashBytes(const void* data, std::size_t bytes, std::uint64_t hash =
                        UINT64_C(1469598103934665603)) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        hash ^= p[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

std::string Hex(std::uint64_t value) {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << value;
    return out.str();
}

void Require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename T>
std::vector<T> LoadPod(const fs::path& path, std::size_t count) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    Require(static_cast<bool>(input), "required fixture missing");
    Require(input.tellg() == static_cast<std::streamoff>(count * sizeof(T)),
            "required fixture byte count mismatch");
    input.seekg(0);
    std::vector<T> result(count);
    input.read(reinterpret_cast<char*>(result.data()), count * sizeof(T));
    Require(static_cast<bool>(input), "required fixture read failure");
    return result;
}

std::int64_t Elapsed(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
}

bool FloatsEqual(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool FloatsEqual(const float* a, const float* b, std::size_t count) {
    return std::memcmp(a, b, count * sizeof(float)) == 0;
}

struct AInput {
    std::vector<float> source;
    std::vector<float> stored;
    std::vector<std::int32_t> ids;
};

AInput LoadA(const fs::path& root) {
    return {LoadPod<float>(root / "a/source.bin", bm::kBankFloats),
            LoadPod<float>(root / "a/stored.bin", bm::kBankFloats),
            LoadPod<std::int32_t>(root / "a/blocks.bin", 4 * bm::kSelectedBlocks)};
}

// Integration-only diagnostics. Their concatenation is checked bitwise against
// the fixed ReadA1, but full-path timing always invokes the original ReadA1.
void GatherA1Only(const float* blocks, const bm::Plan& plan, bm::Workspace* output) {
    for (std::size_t i = 0; i < bm::kSelectedBlocks; ++i) {
        std::memcpy(output->scratch.data() + i * bm::kTokensPerBlock * bm::kChannels,
                    blocks + static_cast<std::size_t>(plan.block_ids[i]) *
                                 bm::kTokensPerBlock * bm::kChannels,
                    bm::kTokensPerBlock * bm::kChannels * sizeof(float));
    }
}

void StrictA1Only(const bm::Plan& plan, bm::Workspace* output) {
    for (std::size_t i = 0; i < bm::kSelectedTokens; ++i) {
        const auto id = plan.block_order_ids[i];
        const auto dest = static_cast<std::size_t>(plan.position_for_logical[id]);
        std::memcpy(output->features.data() + dest * bm::kChannels,
                    output->scratch.data() + i * bm::kChannels,
                    bm::kChannels * sizeof(float));
        output->original_ids[dest] = id;
    }
}

void ARead(const std::string& name, const std::vector<float>& bank, const bm::Plan& plan,
           bm::Workspace* workspace) {
    if (name == "A0") bm::ReadA0(bank.data(), bank.size(), plan, workspace);
    else if (name == "A1") bm::ReadA1(bank.data(), bank.size(), plan, workspace);
    else if (name == "A2") bm::ReadA2(bank.data(), bank.size(), plan, workspace);
    else throw std::invalid_argument("unknown A variant");
}

void AWrite(const std::string& name, const AInput& input, std::vector<float>* bank) {
    if (name == "A0") bm::WriteTokenMajor(input.source.data(), input.source.size(),
                                          bank->data(), bank->size());
    else bm::WriteBlockMajor(input.source.data(), input.source.size(), bank->data(), bank->size());
}

std::uint64_t AChecksum(const bm::Workspace& output, std::uint64_t hash =
                        UINT64_C(1469598103934665603)) {
    hash = HashBytes(output.features.data(), output.features.size() * sizeof(float), hash);
    return HashBytes(output.original_ids.data(), output.original_ids.size() * sizeof(std::int32_t),
                     hash);
}

std::size_t PrecheckA(const AInput& input) {
    std::vector<float> token(bm::kBankFloats), block(bm::kBankFloats);
    AWrite("A0", input, &token);
    AWrite("A1", input, &block);
    for (std::int32_t id = 0; id < static_cast<std::int32_t>(bm::kTokens); ++id) {
        const auto slot = bm::LogicalToSlot(id);
        for (std::size_t c = 0; c < bm::kChannels; ++c) {
            const float expected = input.stored[c * bm::kTokens + id];
            Require(FloatsEqual(&token[id * bm::kChannels + c], &expected, 1) &&
                    FloatsEqual(&block[slot * bm::kChannels + c], &expected, 1),
                    "A bank differs from stored R2 bank");
        }
    }
    for (std::size_t layer = 0; layer < 4; ++layer) {
        bm::Plan plan;
        bm::Prepare(input.ids.data() + layer * bm::kSelectedBlocks, bm::kSelectedBlocks, &plan);
        auto a0 = std::make_unique<bm::Workspace>();
        auto a1 = std::make_unique<bm::Workspace>();
        auto a2 = std::make_unique<bm::Workspace>();
        auto diagnostic = std::make_unique<bm::Workspace>();
        bm::ReadA0(token.data(), token.size(), plan, a0.get());
        bm::ReadA1(block.data(), block.size(), plan, a1.get());
        bm::ReadA2(block.data(), block.size(), plan, a2.get());
        GatherA1Only(block.data(), plan, diagnostic.get());
        StrictA1Only(plan, diagnostic.get());
        Require(AChecksum(*a0) == AChecksum(*a1), "A0/A1 Strict mismatch");
        Require(AChecksum(*a1) == AChecksum(*diagnostic), "A1 diagnostic/full mismatch");
        for (std::size_t i = 0; i < bm::kSelectedTokens; ++i) {
            const auto id = a2->original_ids[i];
            Require(id == plan.block_order_ids[i], "A2 original ID mismatch");
            const auto aligned = static_cast<std::size_t>(plan.position_for_logical[id]);
            Require(a0->original_ids[aligned] == id &&
                    FloatsEqual(a0->features.data() + aligned * bm::kChannels,
                                a2->features.data() + i * bm::kChannels, bm::kChannels),
                    "A2 aligned mismatch");
        }
    }
    return 4;
}

struct AContext {
    std::string name;
    std::vector<float> bank = std::vector<float>(bm::kBankFloats);
    std::array<bm::Plan, 4> plans{};
    std::unique_ptr<bm::Workspace> workspace = std::make_unique<bm::Workspace>();
};

AContext MakeAContext(const std::string& name, const AInput& input) {
    AContext context;
    context.name = name;
    AWrite(name, input, &context.bank);
    for (std::size_t layer = 0; layer < 4; ++layer) {
        bm::Prepare(input.ids.data() + layer * bm::kSelectedBlocks, bm::kSelectedBlocks,
                    &context.plans[layer]);
        ARead(name, context.bank, context.plans[layer], context.workspace.get());
    }
    return context;
}

enum class APhase { kWrite, kPrepare, kGather, kStrict, kFull };

void AOperation(AContext& context, const AInput& input, APhase phase) {
    switch (phase) {
        case APhase::kWrite:
            for (std::size_t layer = 0; layer < 4; ++layer) AWrite(context.name, input, &context.bank);
            break;
        case APhase::kPrepare:
            for (std::size_t layer = 0; layer < 4; ++layer) {
                bm::Prepare(input.ids.data() + layer * bm::kSelectedBlocks, bm::kSelectedBlocks,
                            &context.plans[layer]);
            }
            break;
        case APhase::kGather:
            for (std::size_t layer = 0; layer < 4; ++layer) {
                if (context.name == "A1") GatherA1Only(context.bank.data(), context.plans[layer],
                                                       context.workspace.get());
                else ARead(context.name, context.bank, context.plans[layer], context.workspace.get());
            }
            break;
        case APhase::kStrict:
            Require(context.name == "A1", "Strict phase only applies to A1");
            for (std::size_t layer = 0; layer < 4; ++layer) {
                StrictA1Only(context.plans[layer], context.workspace.get());
            }
            break;
        case APhase::kFull:
            for (std::size_t layer = 0; layer < 4; ++layer) {
                bm::Prepare(input.ids.data() + layer * bm::kSelectedBlocks, bm::kSelectedBlocks,
                            &context.plans[layer]);
                ARead(context.name, context.bank, context.plans[layer], context.workspace.get());
            }
            break;
    }
}

const char* APhaseName(APhase phase) {
    switch (phase) {
        case APhase::kWrite: return "write";
        case APhase::kPrepare: return "prepare";
        case APhase::kGather: return "gather";
        case APhase::kStrict: return "strict_reorder";
        case APhase::kFull: return "full_read";
    }
    return "unknown";
}

struct TimingHeader {
    std::ofstream stream;
    explicit TimingHeader(const fs::path& path) : stream(path, std::ios::trunc) {
        stream << "suite,pair,round,segment,order_position,sample_kind,sample_index,variant,phase,"
                  "batch,elapsed_ns,ns_per_iteration,output_checksum,status\n";
        Require(static_cast<bool>(stream), "cannot create timing CSV");
    }
};

void TimingRow(TimingHeader* csv, const std::string& suite, const std::string& pair, int round,
               int segment, int position, const std::string& kind, int sample,
               const std::string& variant, const std::string& phase, int batch,
               std::int64_t elapsed, std::uint64_t checksum = 0) {
    csv->stream << suite << ',' << pair << ',' << round << ',' << segment << ',' << position << ','
                << kind << ',' << sample << ',' << variant << ',' << phase << ',' << batch << ','
                << elapsed << ',' << std::setprecision(17)
                << static_cast<double>(elapsed) / static_cast<double>(batch) << ','
                << (checksum ? Hex(checksum) : "") << ",PASS\n";
}

template <typename Operation>
std::int64_t Measure(int batch, Operation operation) {
    const auto begin = Clock::now();
    for (int i = 0; i < batch; ++i) operation();
    return Elapsed(begin, Clock::now());
}

volatile std::uint64_t g_sink = 0;

struct BContextCase {
    std::unique_ptr<IVariant> variant;
    FloatBuffer bank;
    OutputWorkspace workspace;
    PrepareStats initialization_stats;
};

struct BContext {
    std::string name;
    std::vector<BContextCase> cases;
};

BContext MakeBContext(const std::string& name, const InputSuite& suite) {
    BContext context;
    context.name = name;
    for (std::size_t i = 0; i < 20; ++i) {
        BContextCase item;
        item.variant = br::MakeVariant(name);
        item.variant->Write(suite.cases[i].source_bank.View(), &item.bank);
        const auto input = br::MakePrepareInput(suite.cases[i], item.bank, suite);
        item.initialization_stats = item.variant->Prepare(input);
        const auto result = item.variant->Read(&item.workspace);
        (void)result;
        context.cases.push_back(std::move(item));
    }
    return context;
}

std::size_t PrecheckB(const InputSuite& suite) {
    std::size_t checks = 0;
    for (const auto& item : suite.cases) {
        std::map<std::string, OutputSnapshot> outputs;
        std::map<std::string, FloatBuffer> banks;
        for (const std::string& name : {std::string("B0"), std::string("B1"), std::string("B2")}) {
            auto variant = br::MakeVariant(name);
            FloatBuffer bank;
            variant->Write(item.source_bank.View(), &bank);
            const auto input = br::MakePrepareInput(item, bank, suite);
            const PrepareStats stats = variant->Prepare(input);
            OutputWorkspace workspace;
            const auto snapshot = br::Snapshot(variant->Read(&workspace));
            if (name == "B2" && item.smr_ids) {
                Require(stats.ids_data == item.smr_ids->data() && stats.id_values_copied == 0 &&
                        stats.index_metadata_bytes == 0, "B2 zero-copy ID contract mismatch");
            }
            if (name != "B0") {
                Require(FloatsEqual(banks.at("B0").values, bank.values), "B Write mismatch");
                Require(br::OutputsEqual(outputs.at("B0"), snapshot) &&
                        br::CapacitiesEqual(outputs.at("B0"), snapshot),
                        "B output or capacity mismatch");
                checks += 2;
            }
            outputs.emplace(name, std::move(snapshot));
            banks.emplace(name, std::move(bank));
        }
    }
    return checks;
}

enum class BPhase { kWrite, kPrepare, kGather, kFull };

void BOperation(BContext& context, const InputSuite& suite, BPhase phase) {
    for (std::size_t i = 0; i < context.cases.size(); ++i) {
        auto& item = context.cases[i];
        switch (phase) {
            case BPhase::kWrite:
                item.variant->Write(suite.cases[i].source_bank.View(), &item.bank);
                break;
            case BPhase::kPrepare: {
                const auto input = br::MakePrepareInput(suite.cases[i], item.bank, suite);
                item.variant->Prepare(input);
                break;
            }
            case BPhase::kGather:
                item.variant->Read(&item.workspace);
                break;
            case BPhase::kFull: {
                const auto input = br::MakePrepareInput(suite.cases[i], item.bank, suite);
                item.variant->Prepare(input);
                item.variant->Read(&item.workspace);
                break;
            }
        }
    }
}

const char* BPhaseName(BPhase phase) {
    switch (phase) {
        case BPhase::kWrite: return "write";
        case BPhase::kPrepare: return "prepare";
        case BPhase::kGather: return "gather_position";
        case BPhase::kFull: return "full_read";
    }
    return "unknown";
}

std::uint64_t BChecksum(const BContext& context) {
    std::uint64_t hash = UINT64_C(1469598103934665603);
    for (const auto& item : context.cases) {
        hash = HashBytes(item.workspace.feature.data(),
                         item.workspace.feature.size() * sizeof(float), hash);
        hash = HashBytes(item.workspace.position.data(),
                         item.workspace.position.size() * sizeof(float), hash);
        hash = HashBytes(item.workspace.ids64.data(),
                         item.workspace.ids64.size() * sizeof(std::int64_t), hash);
    }
    return hash;
}

struct PairRun {
    std::string pair;
    std::string baseline;
    std::string candidate;
    std::string suite;
    int batch = 0;
    std::int64_t formal_rows = 0;
    std::int64_t warmup_rows = 0;
};

template <typename Context, typename Input>
int PilotPair(Context& baseline, Context& candidate, const Input& input, const PairRun& run,
              bool is_a, const fs::path& output) {
    TimingHeader csv(output / (run.pair + "_pilot.csv"));
    for (int batch : kBatches) {
        std::array<double, 2> means{};
        for (int arm = 0; arm < 2; ++arm) {
            Context* context = arm == 0 ? &baseline : &candidate;
            const std::string name = arm == 0 ? run.baseline : run.candidate;
            std::vector<std::int64_t> values;
            for (int sample = 0; sample < 10; ++sample) {
                const bool warmup = sample < 5;
                std::int64_t elapsed = 0;
                std::uint64_t checksum = 0;
                if constexpr (std::is_same_v<Context, AContext>) {
                    elapsed = Measure(batch, [&] { AOperation(*context, input, APhase::kFull); });
                    checksum = AChecksum(*context->workspace);
                } else {
                    elapsed = Measure(batch, [&] { BOperation(*context, input, BPhase::kFull); });
                    checksum = BChecksum(*context);
                }
                g_sink = g_sink ^ checksum;
                TimingRow(&csv, run.suite, run.pair, 0, batch - 1, arm,
                          warmup ? "warmup" : "pilot", warmup ? sample : sample - 5,
                          name, "full_read", batch, elapsed, checksum);
                if (!warmup) values.push_back(elapsed);
            }
            means[arm] = static_cast<double>(std::accumulate(values.begin(), values.end(),
                                                             std::int64_t{0})) /
                         static_cast<double>(values.size());
        }
        if (means[0] >= kPilotTargetNs && means[1] >= kPilotTargetNs) return batch;
    }
    return kBatches.back();
}

template <typename Context, typename Input>
void FormalPair(Context& baseline, Context& candidate, const Input& input, PairRun* run,
                bool is_a, const fs::path& output) {
    TimingHeader csv(output / (run->pair + "_raw.csv"));
    for (int round = 1; round <= 3; ++round) {
        const std::array<int, 4> arms = {0, 1, 1, 0};
        for (std::size_t position = 0; position < arms.size(); ++position) {
            const int arm = arms[position];
            Context* context = arm == 0 ? &baseline : &candidate;
            const std::string name = arm == 0 ? run->baseline : run->candidate;
            const int segment = (round - 1) * 4 + static_cast<int>(position) + 1;
            for (int sample = 0; sample < 15; ++sample) {
                const bool warmup = sample < 5;
                const std::string kind = warmup ? "warmup" : "formal";
                const int sample_index = warmup ? sample : sample - 5;
                const int phase_count = is_a && name == "A1" ? 5 : 4;
                for (int phase_index = 0; phase_index < phase_count; ++phase_index) {
                    std::int64_t elapsed = 0;
                    std::uint64_t checksum = 0;
                    std::string phase_name;
                    if constexpr (std::is_same_v<Context, AContext>) {
                        const APhase phase = name == "A1"
                            ? std::array<APhase, 5>{APhase::kWrite, APhase::kPrepare,
                                                   APhase::kGather, APhase::kStrict,
                                                   APhase::kFull}[phase_index]
                            : std::array<APhase, 4>{APhase::kWrite, APhase::kPrepare,
                                                   APhase::kGather, APhase::kFull}[phase_index];
                        phase_name = APhaseName(phase);
                        elapsed = Measure(run->batch, [&] { AOperation(*context, input, phase); });
                        if (phase == APhase::kFull) checksum = AChecksum(*context->workspace);
                    } else {
                        const BPhase phase = std::array<BPhase, 4>{BPhase::kWrite, BPhase::kPrepare,
                                                                  BPhase::kGather,
                                                                  BPhase::kFull}[phase_index];
                        phase_name = BPhaseName(phase);
                        elapsed = Measure(run->batch, [&] { BOperation(*context, input, phase); });
                        if (phase == BPhase::kFull) checksum = BChecksum(*context);
                    }
                    g_sink = g_sink ^ checksum;
                    TimingRow(&csv, run->suite, run->pair, round, segment,
                              static_cast<int>(position), kind, sample_index, name, phase_name,
                              run->batch, elapsed, checksum);
                    if (warmup) ++run->warmup_rows;
                    else ++run->formal_rows;
                }
            }
        }
    }
}

void WriteJson(const fs::path& path, const std::string& text) {
    std::ofstream output(path, std::ios::trunc);
    Require(static_cast<bool>(output), "cannot create JSON evidence");
    output << text;
}

int Run(const fs::path& root, const fs::path& output, bool auto_run) {
    fs::create_directories(output);
    const AInput a_input = LoadA(root);
    const InputSuite b_input = br::LoadInputs(root / "b/raw", root / "b/models");
    const std::size_t a_checks = PrecheckA(a_input);
    const std::size_t b_checks = PrecheckB(b_input);
    WriteJson(output / "correctness.json",
              std::string("{\n  \"schema\": \"phase-d-mvp02-c-correctness/v1\",\n") +
              "  \"status\": \"PASS\",\n  \"task_id\": \"" + kTask + "\",\n" +
              "  \"definition_sha256\": \"" + kDefinition + "\",\n" +
              "  \"a_layers\": " + std::to_string(a_checks) + ",\n" +
              "  \"a_strict_bitwise\": true,\n  \"a2_aligned_bitwise\": true,\n" +
              "  \"a1_diagnostic_equals_fixed_read\": true,\n" +
              "  \"b_cases\": 22,\n  \"b_checks\": " + std::to_string(b_checks) + ",\n" +
              "  \"b_feature_position_bitwise\": true,\n  \"b_ids_equal\": true,\n" +
              "  \"b_capacities_equal\": true,\n  \"b2_id_zero_copy_verified\": true\n}\n");
    if (!auto_run) {
        std::cout << "MVP02C_CORRECTNESS_PASS A_layers=4 B_cases=22\n";
        return 0;
    }

    const std::array<PairRun, 4> specifications = {
        PairRun{"A0_A1", "A0", "A1", "A_R2"},
        PairRun{"A0_A2", "A0", "A2", "A_R2"},
        PairRun{"B0_B1", "B0", "B1", "B_M2"},
        PairRun{"B0_B2", "B0", "B2", "B_M2"}};
    std::vector<PairRun> completed;
    for (const auto& spec : specifications) {
        PairRun run = spec;
        if (run.suite == "A_R2") {
            AContext baseline = MakeAContext(run.baseline, a_input);
            AContext candidate = MakeAContext(run.candidate, a_input);
            run.batch = PilotPair(baseline, candidate, a_input, run, true, output);
            FormalPair(baseline, candidate, a_input, &run, true, output);
        } else {
            BContext baseline = MakeBContext(run.baseline, b_input);
            BContext candidate = MakeBContext(run.candidate, b_input);
            run.batch = PilotPair(baseline, candidate, b_input, run, false, output);
            FormalPair(baseline, candidate, b_input, &run, false, output);
        }
        completed.push_back(run);
        WriteJson(output / (run.pair + "_run.json"),
                  std::string("{\n  \"status\": \"PASS\",\n  \"suite\": \"") + run.suite +
                  "\",\n  \"pair\": \"" + run.pair + "\",\n  \"batch\": " +
                  std::to_string(run.batch) + ",\n  \"pilot_target_ns\": 200000,\n" +
                  "  \"rounds\": 3,\n  \"segments\": 12,\n  \"warmup_per_segment\": 5,\n" +
                  "  \"formal_per_segment\": 10,\n  \"formal_csv_rows_including_phases\": " +
                  std::to_string(run.formal_rows) + ",\n" +
                  "  \"warmup_csv_rows_including_phases\": " + std::to_string(run.warmup_rows) +
                  ",\n  \"clock\": \"std::chrono::steady_clock\",\n" +
                  "  \"full_read_measured_contiguously\": true,\n" +
                  "  \"independent_phase_sum_used\": false,\n" +
                  "  \"single_thread_native\": true\n}\n");
        std::cout << "MVP02C_PAIR_COMPLETE " << run.pair << " batch=" << run.batch << '\n';
    }
    WriteJson(output / "run_summary.json",
              std::string("{\n  \"schema\": \"phase-d-mvp02-c-device-run/v1\",\n") +
              "  \"status\": \"PASS\",\n  \"task_id\": \"" + kTask + "\",\n" +
              "  \"pairs_completed\": 4,\n  \"execution_order\": " +
              "\"A0_A1,A0_A2,B0_B1,B0_B2\",\n" +
              "  \"correctness_precheck\": \"PASS\",\n" +
              "  \"a_sample_scope\": \"four serial layers\",\n" +
              "  \"b_sample_scope\": \"20 history cases only\",\n" +
              "  \"formal_result\": false,\n  \"task_state_changed\": false,\n" +
              "  \"model_inference\": false,\n  \"gpu_npu\": false\n}\n");
    std::cout << "MVP02C_RUN_PASS pairs=4 sink=" << g_sink << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4 || (std::string(argv[3]) != "check" && std::string(argv[3]) != "auto")) {
            std::cerr << "usage: mvp02c_runner <fixture-root> <output-dir> <check|auto>\n";
            return 2;
        }
        return Run(argv[1], argv[2], std::string(argv[3]) == "auto");
    } catch (const std::exception& error) {
        std::cerr << "MVP02C_RUN_FAIL " << error.what() << '\n';
        return 1;
    }
}
