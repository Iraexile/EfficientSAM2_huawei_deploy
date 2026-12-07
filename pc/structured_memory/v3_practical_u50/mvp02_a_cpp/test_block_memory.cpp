#include "block_memory.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bm = phase_d::mvp02_a;

void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::uint32_t Bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float FloatBits(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(bits));
  return value;
}

template <typename T>
std::vector<T> ReadExact(const std::string& path, std::size_t count) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  Check(file.good(), "fixture file missing");
  Check(static_cast<std::size_t>(file.tellg()) == count * sizeof(T),
        "fixture byte count mismatch");
  std::vector<T> values(count);
  file.seekg(0);
  file.read(reinterpret_cast<char*>(values.data()), count * sizeof(T));
  Check(file.good(), "fixture read failed");
  return values;
}

void TestMapping() {
  std::array<bool, bm::kTokens> seen{};
  for (std::int32_t id = 0; id < static_cast<std::int32_t>(bm::kTokens); ++id) {
    const auto slot = bm::LogicalToSlot(id);
    Check(slot >= 0 && slot < static_cast<std::int32_t>(bm::kTokens), "slot range");
    Check(!seen[slot], "duplicate slot");
    seen[slot] = true;
    Check(bm::SlotToLogical(slot) == id, "inverse mapping");
    const auto y = id / 64, x = id % 64;
    const auto block = (y / 4) * 16 + x / 4;
    const auto within = (y % 4) * 4 + x % 4;
    Check(slot == block * 16 + within, "spatial mapping");
  }
  Check(std::all_of(seen.begin(), seen.end(), [](bool x) { return x; }),
        "missing slot");
}

void TestContracts() {
  auto source = std::make_unique<std::array<float, bm::kBankFloats>>();
  auto bank = std::make_unique<std::array<float, bm::kBankFloats>>();
  (*source)[0] = FloatBits(0x3f808000u);  // even midpoint rounds down
  (*source)[1] = FloatBits(0x3f818000u);  // odd midpoint rounds up
  bm::WriteTokenMajor(source->data(), source->size(), bank->data(), bank->size());
  Check(Bits((*bank)[0]) == 0x3f800000u, "BF16 RNE even midpoint");
  Check(Bits((*bank)[64]) == 0x3f820000u, "BF16 RNE odd midpoint");
  bm::WriteBlockMajor(source->data(), source->size(), bank->data(), bank->size());
  Check(Bits((*bank)[0]) == 0x3f800000u, "block BF16 RNE even");
  Check(Bits((*bank)[64]) == 0x3f820000u, "block BF16 RNE odd");

  std::array<std::int32_t, bm::kSelectedBlocks> ids{};
  for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<std::int32_t>(i * 2);
  bm::Plan plan;
  bm::Prepare(ids.data(), ids.size(), &plan);
  ids[1] = ids[0];
  bool rejected = false;
  try { bm::Prepare(ids.data(), ids.size(), &plan); }
  catch (const std::invalid_argument&) { rejected = true; }
  Check(rejected, "duplicate Block IDs must fail");
  rejected = false;
  try { bm::WriteTokenMajor(source->data(), source->size() - 1,
                            bank->data(), bank->size()); }
  catch (const std::invalid_argument&) { rejected = true; }
  Check(rejected, "wrong buffer length must fail");
}

void VerifyLayer(const std::vector<float>& old_nchw,
                 const std::vector<float>& token_bank,
                 const std::vector<float>& block_bank,
                 const std::int32_t* block_ids) {
  bm::Plan plan;
  bm::Prepare(block_ids, bm::kSelectedBlocks, &plan);
  auto a0 = std::make_unique<bm::Workspace>();
  auto a1 = std::make_unique<bm::Workspace>();
  auto a2 = std::make_unique<bm::Workspace>();
  const auto* a0_backing = a0->features.data();
  const auto* a1_backing = a1->features.data();
  const auto* a2_backing = a2->features.data();
  for (int repeat = 0; repeat < 2; ++repeat) {
  bm::ReadA0(token_bank.data(), token_bank.size(), plan, a0.get());
  bm::ReadA1(block_bank.data(), block_bank.size(), plan, a1.get());
  bm::ReadA2(block_bank.data(), block_bank.size(), plan, a2.get());
  Check(a0_backing == a0->features.data() && a1_backing == a1->features.data() &&
        a2_backing == a2->features.data(), "workspace backing changed");
  std::array<bool, bm::kTokens> seen{};
  for (std::size_t i = 0; i < bm::kSelectedTokens; ++i) {
    const auto id = static_cast<std::size_t>(plan.strict_order_ids[i]);
    Check(a0->original_ids[i] == static_cast<std::int32_t>(id) &&
          a1->original_ids[i] == static_cast<std::int32_t>(id), "strict ID order");
    for (std::size_t c = 0; c < bm::kChannels; ++c) {
      const auto expected = Bits(old_nchw[c * bm::kTokens + id]);
      Check(Bits(a0->features[i * bm::kChannels + c]) == expected, "A0 vs old Bank");
      Check(Bits(a1->features[i * bm::kChannels + c]) == expected, "A1 vs old Bank");
    }
    const auto block_id = a2->original_ids[i];
    Check(block_id == plan.block_order_ids[i], "A2 original ID");
    Check(!seen[block_id], "duplicate selected Token ID");
    seen[block_id] = true;
    const auto aligned = static_cast<std::size_t>(plan.position_for_logical[block_id]);
    for (std::size_t c = 0; c < bm::kChannels; ++c) {
      Check(Bits(a2->features[i * bm::kChannels + c]) ==
            Bits(a0->features[aligned * bm::kChannels + c]), "A2 aligned value");
    }
  }
  Check(std::count(seen.begin(), seen.end(), true) ==
        static_cast<std::ptrdiff_t>(bm::kSelectedTokens), "selected Token count");
  }
}

void TestReal(const std::string& directory) {
  const auto source = ReadExact<float>(directory + "/source.bin", bm::kBankFloats);
  const auto old = ReadExact<float>(directory + "/stored.bin", bm::kBankFloats);
  const auto blocks = ReadExact<std::int32_t>(directory + "/blocks.bin", 4 * bm::kSelectedBlocks);
  std::vector<float> token_bank(bm::kBankFloats);
  std::vector<float> block_bank(bm::kBankFloats);
  bm::WriteTokenMajor(source.data(), source.size(), token_bank.data(), token_bank.size());
  bm::WriteBlockMajor(source.data(), source.size(), block_bank.data(), block_bank.size());
  for (std::int32_t id = 0; id < static_cast<std::int32_t>(bm::kTokens); ++id) {
    const auto slot = bm::LogicalToSlot(id);
    for (std::size_t c = 0; c < bm::kChannels; ++c) {
      const auto expected = Bits(old[c * bm::kTokens + id]);
      Check(Bits(token_bank[id * bm::kChannels + c]) == expected, "full A0 bank");
      Check(Bits(block_bank[slot * bm::kChannels + c]) == expected, "full block bank");
    }
  }
  for (std::size_t layer = 0; layer < 4; ++layer) {
    VerifyLayer(old, token_bank, block_bank, blocks.data() + layer * bm::kSelectedBlocks);
  }
}

int main(int argc, char** argv) {
  try {
    TestMapping();
    TestContracts();
    if (argc == 2) TestReal(argv[1]);
    else Check(argc == 1, "expected optional fixture directory");
    std::cout << "{\"status\":\"PASS\",\"mapping_tokens\":4096,"
                 "\"layers\":" << (argc == 2 ? 4 : 0) << ","
                 "\"selected_blocks_per_layer\":128,\"selected_tokens_per_layer\":2048,"
                 "\"a0_a1_bitwise\":" << (argc == 2 ? "true" : "null") << ","
                 "\"a2_aligned_bitwise\":" << (argc == 2 ? "true" : "null") << "}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
