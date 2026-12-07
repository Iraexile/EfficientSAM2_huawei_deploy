#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../v3_practical_u50/mvp02_a_cpp/block_memory.h"

namespace fs = std::filesystem;
namespace bm = phase_d::mvp02_a;

namespace {

constexpr const char* kTask = "urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5";
constexpr const char* kDefinition = "fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9";
constexpr const char* kBaseCommit = "1f789ada975d6c6f1f8dc36535f374df3b7c0459";
constexpr const char* kReviewCommit = "bd884da5c4302541848142ccc078c3f1ec9c9acb";
constexpr std::size_t kFeatureBytes = bm::kOutputFloats * sizeof(float);
constexpr std::size_t kOriginalIdBytes = bm::kSelectedTokens * sizeof(std::int32_t);
constexpr std::size_t kBankBytes = bm::kBankFloats * sizeof(float);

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

std::uint64_t ALayerChecksum(const bm::Workspace& output,
                             std::uint64_t hash = UINT64_C(1469598103934665603)) {
    hash = HashBytes(output.features.data(), kFeatureBytes, hash);
    return HashBytes(output.original_ids.data(), kOriginalIdBytes, hash);
}

// Retain the C.1 compiler observation mechanism, but do not measure time.
void ObserveMemory(const void* address, std::size_t bytes) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "r"(address), "r"(bytes) : "memory");
#else
#error "C.2 correctness evidence requires the frozen GCC/Clang-compatible toolchain"
#endif
}

void ObserveBank(const std::vector<float>& bank) {
    ObserveMemory(bank.data(), bank.size() * sizeof(float));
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

void AWrite(const std::string& name, const AInput& input, std::vector<float>* bank) {
    if (name == "A0") bm::WriteTokenMajor(input.source.data(), input.source.size(),
                                          bank->data(), bank->size());
    else bm::WriteBlockMajor(input.source.data(), input.source.size(), bank->data(), bank->size());
}

// Fixed C.1 layer-local diagnostic operations; algorithm code is unchanged.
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

struct ByteComparison {
    std::size_t bytes = 0;
    std::size_t mismatch_count = 0;
    std::int64_t first_mismatch_byte = -1;
    bool memcmp_equal = false;
};

// memcmp is the acceptance gate. The byte scan only reports diagnostics after
// a nonzero memcmp result; mismatch_count and first_mismatch_byte are byte units.
ByteComparison CompareBytes(const void* expected, const void* actual, std::size_t bytes) {
    ByteComparison result;
    result.bytes = bytes;
    result.memcmp_equal = std::memcmp(expected, actual, bytes) == 0;
    if (result.memcmp_equal) return result;
    const auto* a = static_cast<const unsigned char*>(expected);
    const auto* b = static_cast<const unsigned char*>(actual);
    for (std::size_t i = 0; i < bytes; ++i) {
        if (a[i] == b[i]) continue;
        if (result.first_mismatch_byte < 0) result.first_mismatch_byte = static_cast<std::int64_t>(i);
        ++result.mismatch_count;
    }
    return result;
}

struct LayerEvidence {
    ByteComparison strict_features;
    ByteComparison strict_original_ids;
    ByteComparison diagnostic_features;
    ByteComparison diagnostic_original_ids;
    ByteComparison a2_block_order_original_ids;
    ByteComparison a2_aligned_features;
    ByteComparison a2_aligned_original_ids;
    std::uint64_t a0_hash = 0;
    std::uint64_t a1_hash = 0;
    std::uint64_t diagnostic_hash = 0;
    bool strict_hash_equal = false;
    bool diagnostic_hash_equal = false;
};

struct PrecheckEvidence {
    ByteComparison token_bank;
    ByteComparison block_bank;
    std::array<LayerEvidence, 4> layers{};
};

PrecheckEvidence PrecheckA(const AInput& input) {
    PrecheckEvidence evidence;
    std::vector<float> token(bm::kBankFloats), block(bm::kBankFloats);
    std::vector<float> expected_token(bm::kBankFloats), expected_block(bm::kBankFloats);
    AWrite("A0", input, &token);
    AWrite("A1", input, &block);
    ObserveBank(token);
    ObserveBank(block);
    for (std::int32_t id = 0; id < static_cast<std::int32_t>(bm::kTokens); ++id) {
        const auto slot = bm::LogicalToSlot(id);
        for (std::size_t c = 0; c < bm::kChannels; ++c) {
            const float expected = input.stored[c * bm::kTokens + id];
            expected_token[id * bm::kChannels + c] = expected;
            expected_block[slot * bm::kChannels + c] = expected;
        }
    }
    evidence.token_bank = CompareBytes(expected_token.data(), token.data(), kBankBytes);
    evidence.block_bank = CompareBytes(expected_block.data(), block.data(), kBankBytes);

    for (std::size_t layer = 0; layer < 4; ++layer) {
        bm::Plan plan;
        bm::Prepare(input.ids.data() + layer * bm::kSelectedBlocks, bm::kSelectedBlocks, &plan);
        auto a0 = std::make_unique<bm::Workspace>();
        auto a1 = std::make_unique<bm::Workspace>();
        auto a2 = std::make_unique<bm::Workspace>();
        auto a2_aligned = std::make_unique<bm::Workspace>();
        auto diagnostic = std::make_unique<bm::Workspace>();
        bm::ReadA0(token.data(), token.size(), plan, a0.get());
        bm::ReadA1(block.data(), block.size(), plan, a1.get());
        bm::ReadA2(block.data(), block.size(), plan, a2.get());
        GatherA1Only(block.data(), plan, diagnostic.get());
        StrictA1Only(plan, diagnostic.get());
        ObserveWorkspace(*a0);
        ObserveWorkspace(*a1);
        ObserveWorkspace(*a2);
        ObserveWorkspace(*diagnostic);

        LayerEvidence& item = evidence.layers[layer];
        item.strict_features = CompareBytes(a0->features.data(), a1->features.data(), kFeatureBytes);
        item.strict_original_ids = CompareBytes(a0->original_ids.data(), a1->original_ids.data(),
                                                kOriginalIdBytes);
        item.diagnostic_features = CompareBytes(a1->features.data(), diagnostic->features.data(),
                                                kFeatureBytes);
        item.diagnostic_original_ids = CompareBytes(a1->original_ids.data(),
                                                    diagnostic->original_ids.data(), kOriginalIdBytes);
        item.a0_hash = ALayerChecksum(*a0);
        item.a1_hash = ALayerChecksum(*a1);
        item.diagnostic_hash = ALayerChecksum(*diagnostic);
        item.strict_hash_equal = item.a0_hash == item.a1_hash;
        item.diagnostic_hash_equal = item.a1_hash == item.diagnostic_hash;

        item.a2_block_order_original_ids = CompareBytes(plan.block_order_ids.data(),
                                                        a2->original_ids.data(), kOriginalIdBytes);
        for (std::size_t i = 0; i < bm::kSelectedTokens; ++i) {
            const auto id = a2->original_ids[i];
            Require(id >= 0 && id < static_cast<std::int32_t>(bm::kTokens),
                    "A2 original ID outside logical Token range");
            const auto aligned = static_cast<std::size_t>(plan.position_for_logical[id]);
            std::memcpy(a2_aligned->features.data() + aligned * bm::kChannels,
                        a2->features.data() + i * bm::kChannels, bm::kChannels * sizeof(float));
            a2_aligned->original_ids[aligned] = id;
        }
        item.a2_aligned_features = CompareBytes(a0->features.data(), a2_aligned->features.data(),
                                                kFeatureBytes);
        item.a2_aligned_original_ids = CompareBytes(a0->original_ids.data(),
                                                    a2_aligned->original_ids.data(), kOriginalIdBytes);
    }
    return evidence;
}

bool Passes(const ByteComparison& comparison) {
    return comparison.memcmp_equal && comparison.mismatch_count == 0 &&
           comparison.first_mismatch_byte == -1;
}

bool StrictPass(const PrecheckEvidence& evidence) {
    for (const auto& layer : evidence.layers) {
        if (!Passes(layer.strict_features) || !Passes(layer.strict_original_ids)) return false;
    }
    return true;
}

bool DiagnosticPass(const PrecheckEvidence& evidence) {
    for (const auto& layer : evidence.layers) {
        if (!Passes(layer.diagnostic_features) || !Passes(layer.diagnostic_original_ids)) return false;
    }
    return true;
}

bool A2Pass(const PrecheckEvidence& evidence) {
    for (const auto& layer : evidence.layers) {
        if (!Passes(layer.a2_block_order_original_ids) || !Passes(layer.a2_aligned_features) ||
            !Passes(layer.a2_aligned_original_ids)) return false;
    }
    return true;
}

bool AuxiliaryHashesPass(const PrecheckEvidence& evidence) {
    for (const auto& layer : evidence.layers) {
        if (!layer.strict_hash_equal || !layer.diagnostic_hash_equal) return false;
    }
    return true;
}

bool AllPass(const PrecheckEvidence& evidence) {
    return Passes(evidence.token_bank) && Passes(evidence.block_bank) && StrictPass(evidence) &&
           DiagnosticPass(evidence) && A2Pass(evidence) && AuxiliaryHashesPass(evidence);
}

void WriteComparison(std::ostream& out, const ByteComparison& comparison) {
    out << "{\"bytes\":" << comparison.bytes
        << ",\"mismatch_count\":" << comparison.mismatch_count
        << ",\"first_mismatch_byte\":";
    if (comparison.first_mismatch_byte < 0) out << "null";
    else out << comparison.first_mismatch_byte;
    out << ",\"memcmp_equal\":" << (comparison.memcmp_equal ? "true" : "false") << '}';
}

void WriteLayerComparisons(std::ostream& out, const LayerEvidence& layer, bool diagnostic) {
    out << "{\"features\":";
    WriteComparison(out, diagnostic ? layer.diagnostic_features : layer.strict_features);
    out << ",\"original_ids\":";
    WriteComparison(out, diagnostic ? layer.diagnostic_original_ids : layer.strict_original_ids);
    out << ",\"auxiliary_hashes\":{";
    if (diagnostic) {
        out << "\"fixed_read_a1\":\"" << Hex(layer.a1_hash)
            << "\",\"gather_plus_strict\":\"" << Hex(layer.diagnostic_hash)
            << "\",\"equal\":" << (layer.diagnostic_hash_equal ? "true" : "false");
    } else {
        out << "\"a0\":\"" << Hex(layer.a0_hash) << "\",\"a1\":\"" << Hex(layer.a1_hash)
            << "\",\"equal\":" << (layer.strict_hash_equal ? "true" : "false");
    }
    out << "}}";
}

std::size_t PrimaryMismatchCount(const PrecheckEvidence& evidence) {
    std::size_t total = 0;
    for (const auto& layer : evidence.layers) {
        total += layer.strict_features.mismatch_count + layer.strict_original_ids.mismatch_count +
                 layer.diagnostic_features.mismatch_count + layer.diagnostic_original_ids.mismatch_count;
    }
    return total;
}

void WriteCorrectness(const fs::path& path, const PrecheckEvidence& evidence, bool pass) {
    std::ofstream out(path, std::ios::trunc);
    Require(static_cast<bool>(out), "cannot create correctness JSON");
    out << "{\n  \"schema\": \"phase-d-mvp02-c2-byte-correctness/v1\",\n"
        << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\",\n"
        << "  \"task_id\": \"" << kTask << "\",\n"
        << "  \"definition_sha256\": \"" << kDefinition << "\",\n"
        << "  \"base_commit\": \"" << kBaseCommit << "\",\n"
        << "  \"codex_review_commit\": \"" << kReviewCommit << "\",\n"
        << "  \"comparison_primitive\": \"std::memcmp\",\n"
        << "  \"mismatch_unit\": \"byte\",\n"
        << "  \"first_mismatch_position_unit\": \"zero-based byte offset\",\n"
        << "  \"pass_rule\": \"all memcmp comparisons equal and all mismatch counts zero; auxiliary hashes also equal\",\n"
        << "  \"a_layers\": 4,\n"
        << "  \"feature_bytes_per_layer\": " << kFeatureBytes << ",\n"
        << "  \"original_id_bytes_per_layer\": " << kOriginalIdBytes << ",\n"
        << "  \"a_strict_bitwise\": " << (StrictPass(evidence) ? "true" : "false") << ",\n"
        << "  \"a1_layerwise_diagnostic_equals_fixed_read\": " << (DiagnosticPass(evidence) ? "true" : "false") << ",\n"
        << "  \"bank_writes\": {\"token_major_vs_stored_r2\":";
    WriteComparison(out, evidence.token_bank);
    out << ",\"block_major_vs_stored_r2\":";
    WriteComparison(out, evidence.block_bank);
    out << "},\n  \"layers\": [\n";
    for (std::size_t layer = 0; layer < 4; ++layer) {
        const auto& item = evidence.layers[layer];
        out << "    {\"layer\":" << layer << ",\"a0_a1_strict\":";
        WriteLayerComparisons(out, item, false);
        out << ",\"a1_gather_plus_strict_vs_fixed_read_a1\":";
        WriteLayerComparisons(out, item, true);
        out << ",\"a2_block_order_original_ids\":";
        WriteComparison(out, item.a2_block_order_original_ids);
        out << ",\"a2_aligned_vs_a0\":{\"features\":";
        WriteComparison(out, item.a2_aligned_features);
        out << ",\"original_ids\":";
        WriteComparison(out, item.a2_aligned_original_ids);
        out << "}}" << (layer == 3 ? "\n" : ",\n");
    }
    out << "  ],\n  \"primary_comparison_totals\": {\n"
        << "    \"a0_a1_strict_feature_bytes\": " << 4 * kFeatureBytes << ",\n"
        << "    \"a0_a1_strict_original_id_bytes\": " << 4 * kOriginalIdBytes << ",\n"
        << "    \"diagnostic_feature_bytes\": " << 4 * kFeatureBytes << ",\n"
        << "    \"diagnostic_original_id_bytes\": " << 4 * kOriginalIdBytes << ",\n"
        << "    \"combined_feature_bytes\": " << 8 * kFeatureBytes << ",\n"
        << "    \"combined_original_id_bytes\": " << 8 * kOriginalIdBytes << ",\n"
        << "    \"mismatch_count\": " << PrimaryMismatchCount(evidence) << "\n"
        << "  },\n"
        << "  \"hash_mechanism_retained_as_auxiliary\": true,\n"
        << "  \"performance_executed\": false,\n"
        << "  \"abba_executed\": false,\n"
        << "  \"b_executed\": false,\n"
        << "  \"formal_result\": false,\n"
        << "  \"task_state_changed\": false\n}\n";
}

int Run(const fs::path& root, const fs::path& output) {
    fs::create_directories(output);
    const auto evidence = PrecheckA(LoadA(root));
    const bool pass = AllPass(evidence);
    WriteCorrectness(output / "correctness.json", evidence, pass);
    std::cout << "MVP02C2_CORRECTNESS_" << (pass ? "PASS" : "FAIL")
              << " A_layers=4 primary_feature_bytes=" << 8 * kFeatureBytes
              << " primary_original_id_bytes=" << 8 * kOriginalIdBytes
              << " primary_mismatches=" << PrimaryMismatchCount(evidence)
              << " B=NOT_RUN PERFORMANCE=NOT_RUN\n";
    return pass ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4 || std::string(argv[3]) != "check") {
            std::cerr << "usage: mvp02c2_correctness <fixture-root> <output-dir> check\n";
            return 2;
        }
        return Run(argv[1], argv[2]);
    } catch (const std::exception& error) {
        std::cerr << "MVP02C2_CORRECTNESS_ERROR " << error.what() << '\n';
        return 1;
    }
}
