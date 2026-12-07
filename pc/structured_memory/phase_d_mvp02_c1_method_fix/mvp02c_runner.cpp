#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../v3_practical_u50/mvp02_a_cpp/block_memory.h"

namespace fs = std::filesystem;
namespace bm = phase_d::mvp02_a;
using Clock = std::chrono::steady_clock;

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

bool FloatsEqual(const float* a, const float* b, std::size_t count) {
    return std::memcmp(a, b, count * sizeof(float)) == 0;
}

// A volatile compiler memory barrier makes every preceding Bank/Plan/Workspace
// write observable without hashing inside the timed region. Applying it after
// every layer and every batch iteration prevents dead-store and repeat elision.
void ObserveMemory(const void* address, std::size_t bytes) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "r"(address), "r"(bytes) : "memory");
#else
#error "C.1 observability requires the frozen GCC/Clang-compatible toolchain"
#endif
}

void ObserveBank(const std::vector<float>& bank) {
    ObserveMemory(bank.data(), bank.size() * sizeof(float));
}

void ObservePlan(const bm::Plan& plan) {
    ObserveMemory(&plan, sizeof(plan));
}

void ObserveWorkspace(const bm::Workspace& workspace) {
    ObserveMemory(&workspace, sizeof(workspace));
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

// Integration-only diagnostics. Each layer owns its scratch; their outputs are
// checked bitwise against fixed ReadA1, but full timing always invokes ReadA1.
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

std::uint64_t ALayerChecksum(const bm::Workspace& output,
                             std::uint64_t hash = UINT64_C(1469598103934665603)) {
    hash = HashBytes(output.features.data(), output.features.size() * sizeof(float), hash);
    return HashBytes(output.original_ids.data(), output.original_ids.size() * sizeof(std::int32_t),
                     hash);
}

std::size_t PrecheckA(const AInput& input) {
    std::vector<float> token(bm::kBankFloats), block(bm::kBankFloats);
    // Exactly one real NCHW -> Bank write per layout, checked against stored R2.
    AWrite("A0", input, &token);
    AWrite("A1", input, &block);
    ObserveBank(token);
    ObserveBank(block);
    for (std::int32_t id = 0; id < static_cast<std::int32_t>(bm::kTokens); ++id) {
        const auto slot = bm::LogicalToSlot(id);
        for (std::size_t c = 0; c < bm::kChannels; ++c) {
            const float expected = input.stored[c * bm::kTokens + id];
            Require(FloatsEqual(&token[id * bm::kChannels + c], &expected, 1) &&
                    FloatsEqual(&block[slot * bm::kChannels + c], &expected, 1),
                    "single A bank write differs from stored R2 bank");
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
        Require(ALayerChecksum(*a0) == ALayerChecksum(*a1), "A0/A1 Strict mismatch");
        Require(ALayerChecksum(*a1) == ALayerChecksum(*diagnostic),
                "A1 layerwise diagnostic/full mismatch");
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
    std::array<std::unique_ptr<bm::Workspace>, 4> workspaces{};
};

AContext MakeAContext(const std::string& name, const AInput& input) {
    AContext context;
    context.name = name;
    AWrite(name, input, &context.bank);
    ObserveBank(context.bank);
    for (std::size_t layer = 0; layer < 4; ++layer) {
        context.workspaces[layer] = std::make_unique<bm::Workspace>();
        bm::Prepare(input.ids.data() + layer * bm::kSelectedBlocks, bm::kSelectedBlocks,
                    &context.plans[layer]);
        ARead(name, context.bank, context.plans[layer], context.workspaces[layer].get());
        ObserveWorkspace(*context.workspaces[layer]);
    }
    return context;
}

enum class APhase { kWrite, kPrepare, kGather, kStrict, kFull };

void PrepareStrictScratch(AContext& context) {
    Require(context.name == "A1", "Strict scratch preparation only applies to A1");
    // Outside timing: layer L scratch is gathered with layer L IDs and bank.
    // Strict reads but never modifies scratch, so batch repeats retain semantics.
    for (std::size_t layer = 0; layer < 4; ++layer) {
        GatherA1Only(context.bank.data(), context.plans[layer], context.workspaces[layer].get());
        ObserveWorkspace(*context.workspaces[layer]);
    }
}

void AOperation(AContext& context, const AInput& input, APhase phase) {
    switch (phase) {
        case APhase::kWrite:
            // C1-Fix-01: one real conditional-frame write per iteration, not four.
            AWrite(context.name, input, &context.bank);
            ObserveBank(context.bank);
            break;
        case APhase::kPrepare:
            for (std::size_t layer = 0; layer < 4; ++layer) {
                bm::Prepare(input.ids.data() + layer * bm::kSelectedBlocks, bm::kSelectedBlocks,
                            &context.plans[layer]);
                ObservePlan(context.plans[layer]);
            }
            break;
        case APhase::kGather:
            for (std::size_t layer = 0; layer < 4; ++layer) {
                if (context.name == "A1") {
                    GatherA1Only(context.bank.data(), context.plans[layer],
                                 context.workspaces[layer].get());
                } else {
                    ARead(context.name, context.bank, context.plans[layer],
                          context.workspaces[layer].get());
                }
                ObserveWorkspace(*context.workspaces[layer]);
            }
            break;
        case APhase::kStrict:
            Require(context.name == "A1", "Strict phase only applies to A1");
            // C1-Fix-02: PrepareStrictScratch has populated each layer's own input.
            for (std::size_t layer = 0; layer < 4; ++layer) {
                StrictA1Only(context.plans[layer], context.workspaces[layer].get());
                ObserveWorkspace(*context.workspaces[layer]);
            }
            break;
        case APhase::kFull:
            for (std::size_t layer = 0; layer < 4; ++layer) {
                bm::Prepare(input.ids.data() + layer * bm::kSelectedBlocks, bm::kSelectedBlocks,
                            &context.plans[layer]);
                ARead(context.name, context.bank, context.plans[layer],
                      context.workspaces[layer].get());
                // C1-Fix-03: same per-layer/per-repeat observation for A0/A1/A2.
                ObserveWorkspace(*context.workspaces[layer]);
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

struct AChecksumSet {
    std::array<std::uint64_t, 4> layers{};
    std::uint64_t combined = UINT64_C(1469598103934665603);
};

AChecksumSet AChecksums(const AContext& context) {
    AChecksumSet result;
    for (std::size_t layer = 0; layer < 4; ++layer) {
        result.layers[layer] = ALayerChecksum(*context.workspaces[layer]);
        result.combined = ALayerChecksum(*context.workspaces[layer], result.combined);
    }
    return result;
}

struct TimingHeader {
    std::ofstream stream;
    explicit TimingHeader(const fs::path& path) : stream(path, std::ios::trunc) {
        stream << "suite,pair,round,segment,order_position,sample_kind,sample_index,variant,phase,"
                  "batch,elapsed_ns,ns_per_iteration,output_checksum,layer0_checksum,"
                  "layer1_checksum,layer2_checksum,layer3_checksum,status\n";
        Require(static_cast<bool>(stream), "cannot create timing CSV");
    }
};

void TimingRow(TimingHeader* csv, const std::string& pair, int round, int segment, int position,
               const std::string& kind, int sample, const std::string& variant,
               const std::string& phase, int batch, std::int64_t elapsed,
               const AChecksumSet* checksum = nullptr) {
    csv->stream << "A_R2," << pair << ',' << round << ',' << segment << ',' << position << ','
                << kind << ',' << sample << ',' << variant << ',' << phase << ',' << batch << ','
                << elapsed << ',' << std::setprecision(17)
                << static_cast<double>(elapsed) / static_cast<double>(batch) << ','
                << (checksum ? Hex(checksum->combined) : "");
    for (std::size_t layer = 0; layer < 4; ++layer) {
        csv->stream << ',' << (checksum ? Hex(checksum->layers[layer]) : "");
    }
    csv->stream << ",PASS\n";
}

template <typename Operation>
std::int64_t Measure(int batch, Operation operation) {
    const auto begin = Clock::now();
    for (int i = 0; i < batch; ++i) operation();
    return Elapsed(begin, Clock::now());
}

volatile std::uint64_t g_sink = 0;

void RecordChecksum(const AChecksumSet& checksum) {
    g_sink = g_sink ^ checksum.combined;
}

struct PairRun {
    std::string pair;
    std::string baseline;
    std::string candidate;
    int batch = 0;
    std::int64_t formal_rows = 0;
    std::int64_t warmup_rows = 0;
};

int PilotPair(AContext& baseline, AContext& candidate, const AInput& input, const PairRun& run,
              const fs::path& output) {
    TimingHeader csv(output / (run.pair + "_pilot.csv"));
    for (int batch : kBatches) {
        std::array<double, 2> means{};
        for (int arm = 0; arm < 2; ++arm) {
            AContext* context = arm == 0 ? &baseline : &candidate;
            const std::string name = arm == 0 ? run.baseline : run.candidate;
            std::vector<std::int64_t> values;
            for (int sample = 0; sample < 10; ++sample) {
                const bool warmup = sample < 5;
                const std::int64_t elapsed = Measure(batch, [&] {
                    AOperation(*context, input, APhase::kFull);
                });
                const auto checksum = AChecksums(*context);
                RecordChecksum(checksum);
                TimingRow(&csv, run.pair, 0, batch - 1, arm, warmup ? "warmup" : "pilot",
                          warmup ? sample : sample - 5, name, "full_read", batch, elapsed,
                          &checksum);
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

void FormalPair(AContext& baseline, AContext& candidate, const AInput& input, PairRun* run,
                const fs::path& output) {
    TimingHeader csv(output / (run->pair + "_raw.csv"));
    for (int round = 1; round <= 3; ++round) {
        const std::array<int, 4> arms = {0, 1, 1, 0};
        for (std::size_t position = 0; position < arms.size(); ++position) {
            const int arm = arms[position];
            AContext* context = arm == 0 ? &baseline : &candidate;
            const std::string name = arm == 0 ? run->baseline : run->candidate;
            const int segment = (round - 1) * 4 + static_cast<int>(position) + 1;
            for (int sample = 0; sample < 15; ++sample) {
                const bool warmup = sample < 5;
                const std::string kind = warmup ? "warmup" : "formal";
                const int sample_index = warmup ? sample : sample - 5;
                const int phase_count = name == "A1" ? 5 : 4;
                for (int phase_index = 0; phase_index < phase_count; ++phase_index) {
                    const auto a1_phases = std::array<APhase, 5>{
                        APhase::kWrite, APhase::kPrepare, APhase::kGather, APhase::kStrict,
                        APhase::kFull};
                    const auto other_phases = std::array<APhase, 4>{
                        APhase::kWrite, APhase::kPrepare, APhase::kGather, APhase::kFull};
                    const APhase phase = name == "A1" ? a1_phases[phase_index]
                                                       : other_phases[phase_index];
                    if (phase == APhase::kStrict) PrepareStrictScratch(*context);
                    const std::int64_t elapsed = Measure(run->batch, [&] {
                        AOperation(*context, input, phase);
                    });
                    AChecksumSet checksum;
                    const bool observe_full = phase == APhase::kFull;
                    if (observe_full) {
                        checksum = AChecksums(*context);
                        RecordChecksum(checksum);
                    }
                    TimingRow(&csv, run->pair, round, segment, static_cast<int>(position), kind,
                              sample_index, name, APhaseName(phase), run->batch, elapsed,
                              observe_full ? &checksum : nullptr);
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
    const std::size_t a_checks = PrecheckA(a_input);
    WriteJson(output / "correctness.json",
              std::string("{\n  \"schema\": \"phase-d-mvp02-c1-correctness/v1\",\n") +
              "  \"status\": \"PASS\",\n  \"task_id\": \"" + kTask + "\",\n" +
              "  \"definition_sha256\": \"" + kDefinition + "\",\n" +
              "  \"a_layers\": " + std::to_string(a_checks) + ",\n" +
              "  \"a_single_bank_write_bitwise\": true,\n" +
              "  \"a_write_count_per_iteration\": 1,\n" +
              "  \"a_strict_bitwise\": true,\n  \"a2_aligned_bitwise\": true,\n" +
              "  \"a1_layerwise_diagnostic_equals_fixed_read\": true,\n" +
              "  \"a_strict_layer_scratch_preprepared_outside_timing\": true,\n" +
              "  \"a_four_layer_independent_checksums\": true,\n" +
              "  \"a_full_hash_inside_timing\": false,\n" +
              "  \"a_compiler_observation\": \"volatile asm memory barrier after each layer and write iteration\",\n" +
              "  \"a_batch_repeat_elision_blocked\": true,\n" +
              "  \"a0_a1_a2_same_observation\": true,\n" +
              "  \"b_executed\": false\n}\n");
    if (!auto_run) {
        std::cout << "MVP02C1_CORRECTNESS_PASS A_layers=4 single_write=1 observability=4 B=NOT_RUN\n";
        return 0;
    }

    const std::array<PairRun, 2> specifications = {
        PairRun{"A0_A1", "A0", "A1"}, PairRun{"A0_A2", "A0", "A2"}};
    for (const auto& spec : specifications) {
        PairRun run = spec;
        AContext baseline = MakeAContext(run.baseline, a_input);
        AContext candidate = MakeAContext(run.candidate, a_input);
        run.batch = PilotPair(baseline, candidate, a_input, run, output);
        FormalPair(baseline, candidate, a_input, &run, output);
        WriteJson(output / (run.pair + "_run.json"),
                  std::string("{\n  \"schema\": \"phase-d-mvp02-c1-pair-run/v1\",\n") +
                  "  \"status\": \"PASS\",\n  \"suite\": \"A_R2\",\n  \"pair\": \"" + run.pair +
                  "\",\n  \"batch\": " + std::to_string(run.batch) + ",\n" +
                  "  \"pilot_target_ns\": 200000,\n  \"rounds\": 3,\n  \"segments\": 12,\n" +
                  "  \"warmup_per_segment\": 5,\n  \"formal_per_segment\": 10,\n" +
                  "  \"formal_csv_rows_including_phases\": " + std::to_string(run.formal_rows) +
                  ",\n  \"warmup_csv_rows_including_phases\": " + std::to_string(run.warmup_rows) +
                  ",\n  \"clock\": \"std::chrono::steady_clock\",\n" +
                  "  \"full_read_measured_contiguously\": true,\n" +
                  "  \"independent_phase_sum_used\": false,\n" +
                  "  \"single_thread_native\": true,\n" +
                  "  \"write_scope\": \"one NCHW-to-Bank write per iteration\",\n" +
                  "  \"full_read_scope\": \"four serial Prepare+Read layers per iteration\",\n" +
                  "  \"per_layer_observability\": 4,\n" +
                  "  \"full_hash_inside_timing\": false\n}\n");
        std::cout << "MVP02C1_PAIR_COMPLETE " << run.pair << " batch=" << run.batch << '\n';
    }
    WriteJson(output / "run_summary.json",
              std::string("{\n  \"schema\": \"phase-d-mvp02-c1-device-run/v1\",\n") +
              "  \"status\": \"PASS\",\n  \"task_id\": \"" + kTask + "\",\n" +
              "  \"pairs_completed\": 2,\n  \"execution_order\": \"A0_A1,A0_A2\",\n" +
              "  \"formal_full_read_samples_total\": 240,\n" +
              "  \"correctness_precheck\": \"PASS\",\n" +
              "  \"a_sample_scope\": \"one write or four serial reads per iteration by phase\",\n" +
              "  \"b_retested\": false,\n  \"formal_result\": false,\n" +
              "  \"task_state_changed\": false,\n  \"model_inference\": false,\n" +
              "  \"gpu_npu\": false\n}\n");
    std::cout << "MVP02C1_RUN_PASS pairs=2 formal_full_read_samples=240 sink=" << g_sink << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4 || (std::string(argv[3]) != "check" && std::string(argv[3]) != "auto")) {
            std::cerr << "usage: mvp02c1_runner <fixture-root> <output-dir> <check|auto>\n";
            return 2;
        }
        return Run(argv[1], argv[2], std::string(argv[3]) == "auto");
    } catch (const std::exception& error) {
        std::cerr << "MVP02C1_RUN_FAIL " << error.what() << '\n';
        return 1;
    }
}
