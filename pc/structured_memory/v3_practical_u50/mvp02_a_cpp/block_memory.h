#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace phase_d::mvp02_a {

constexpr std::size_t kChannels = 64;
constexpr std::size_t kGrid = 64;
constexpr std::size_t kTokens = 4096;
constexpr std::size_t kBlocks = 256;
constexpr std::size_t kTokensPerBlock = 16;
constexpr std::size_t kSelectedBlocks = 128;
constexpr std::size_t kSelectedTokens = 2048;
constexpr std::size_t kBankFloats = kTokens * kChannels;
constexpr std::size_t kOutputFloats = kSelectedTokens * kChannels;

// Input is contiguous FP32 NCHW [1,64,64,64]. Both banks are FP32 containers
// with the frozen BF16-RNE numerical values. Caller owns all buffers.
void WriteTokenMajor(const float* nchw, std::size_t source_floats,
                     float* tok64, std::size_t bank_floats);
void WriteBlockMajor(const float* nchw, std::size_t source_floats,
                     float* blocks, std::size_t bank_floats);

std::int32_t LogicalToSlot(std::int32_t logical_id);
std::int32_t SlotToLogical(std::int32_t slot);

struct Plan {
  std::array<std::int32_t, kSelectedTokens> block_order_ids{};
  std::array<std::int32_t, kSelectedTokens> strict_order_ids{};
  std::array<std::int32_t, kTokens> position_for_logical{};
  std::array<std::int32_t, kSelectedBlocks> block_ids{};
};

// Index preparation is deliberately separate from reading and does not allocate.
void Prepare(const std::int32_t* block_ids, std::size_t count, Plan* plan);

struct Workspace {
  std::array<float, kOutputFloats> features{};
  std::array<std::int32_t, kSelectedTokens> original_ids{};
  // A1 alone uses this fixed scratch; all arms receive the same workspace type.
  std::array<float, kOutputFloats> scratch{};
};

// A0: sorted original Token IDs -> discrete Token-major reads.
void ReadA0(const float* tok64, std::size_t bank_floats,
            const Plan& plan, Workspace* output);
// A1: contiguous Block reads into scratch -> Strict original-ID reorder.
void ReadA1(const float* blocks, std::size_t bank_floats,
            const Plan& plan, Workspace* output);
// A2: contiguous Block reads directly to Block Order, carrying original IDs.
void ReadA2(const float* blocks, std::size_t bank_floats,
            const Plan& plan, Workspace* output);

}  // namespace phase_d::mvp02_a
