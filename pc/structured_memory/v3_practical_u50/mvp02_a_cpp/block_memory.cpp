#include "block_memory.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace phase_d::mvp02_a {
namespace {

void Require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}

float BF16Rne(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  bits = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
  std::memcpy(&value, &bits, sizeof(bits));
  return value;
}

void CheckWrite(const float* source, std::size_t source_floats,
                const float* target, std::size_t bank_floats) {
  Require(source && target, "null bank/source");
  Require(source_floats == kBankFloats && bank_floats == kBankFloats,
          "NCHW/bank must each contain 262144 floats");
  Require(source != target, "source and destination must differ");
}

void CheckRead(const float* bank, std::size_t bank_floats, Workspace* output) {
  Require(bank && output, "null bank/workspace");
  Require(bank_floats == kBankFloats, "bank must contain 262144 floats");
}

}  // namespace

std::int32_t LogicalToSlot(std::int32_t logical_id) {
  Require(logical_id >= 0 && logical_id < static_cast<std::int32_t>(kTokens),
          "logical ID outside [0,4095]");
  const auto y = logical_id / 64;
  const auto x = logical_id % 64;
  return ((y / 4) * 16 + x / 4) * 16 + (y % 4) * 4 + x % 4;
}

std::int32_t SlotToLogical(std::int32_t slot) {
  Require(slot >= 0 && slot < static_cast<std::int32_t>(kTokens),
          "slot outside [0,4095]");
  const auto block = slot / 16;
  const auto within = slot % 16;
  return ((block / 16) * 4 + within / 4) * 64 + (block % 16) * 4 + within % 4;
}

void WriteTokenMajor(const float* nchw, std::size_t source_floats,
                     float* tok64, std::size_t bank_floats) {
  CheckWrite(nchw, source_floats, tok64, bank_floats);
  for (std::size_t token = 0; token < kTokens; ++token) {
    for (std::size_t channel = 0; channel < kChannels; ++channel) {
      tok64[token * kChannels + channel] =
          BF16Rne(nchw[channel * kTokens + token]);
    }
  }
}

void WriteBlockMajor(const float* nchw, std::size_t source_floats,
                     float* blocks, std::size_t bank_floats) {
  CheckWrite(nchw, source_floats, blocks, bank_floats);
  for (std::int32_t block = 0; block < static_cast<std::int32_t>(kBlocks); ++block) {
    for (std::int32_t within = 0; within < 16; ++within) {
      const auto token = static_cast<std::size_t>(SlotToLogical(block * 16 + within));
      const auto slot = static_cast<std::size_t>(block * 16 + within);
      for (std::size_t channel = 0; channel < kChannels; ++channel) {
        blocks[slot * kChannels + channel] =
            BF16Rne(nchw[channel * kTokens + token]);
      }
    }
  }
}

void Prepare(const std::int32_t* block_ids, std::size_t count, Plan* plan) {
  Require(block_ids && plan, "null Block IDs/plan");
  Require(count == kSelectedBlocks, "expected 128 Block IDs");
  std::array<bool, kBlocks> seen{};
  for (std::size_t i = 0; i < count; ++i) {
    const auto block = block_ids[i];
    Require(block >= 0 && block < static_cast<std::int32_t>(kBlocks),
            "Block ID outside [0,255]");
    Require(!seen[block], "duplicate Block ID");
    seen[block] = true;
    plan->block_ids[i] = block;
    for (std::int32_t within = 0; within < 16; ++within) {
      plan->block_order_ids[i * 16 + within] = SlotToLogical(block * 16 + within);
    }
  }
  plan->strict_order_ids = plan->block_order_ids;
  std::sort(plan->strict_order_ids.begin(), plan->strict_order_ids.end());
  plan->position_for_logical.fill(-1);
  for (std::size_t i = 0; i < kSelectedTokens; ++i) {
    plan->position_for_logical[plan->strict_order_ids[i]] = static_cast<std::int32_t>(i);
  }
}

void ReadA0(const float* tok64, std::size_t bank_floats,
            const Plan& plan, Workspace* output) {
  CheckRead(tok64, bank_floats, output);
  for (std::size_t i = 0; i < kSelectedTokens; ++i) {
    const auto id = plan.strict_order_ids[i];
    std::memcpy(output->features.data() + i * kChannels,
                tok64 + static_cast<std::size_t>(id) * kChannels,
                kChannels * sizeof(float));
    output->original_ids[i] = id;
  }
}

void ReadA1(const float* blocks, std::size_t bank_floats,
            const Plan& plan, Workspace* output) {
  CheckRead(blocks, bank_floats, output);
  for (std::size_t i = 0; i < kSelectedBlocks; ++i) {
    std::memcpy(output->scratch.data() + i * kTokensPerBlock * kChannels,
                blocks + static_cast<std::size_t>(plan.block_ids[i]) * kTokensPerBlock * kChannels,
                kTokensPerBlock * kChannels * sizeof(float));
  }
  for (std::size_t i = 0; i < kSelectedTokens; ++i) {
    const auto id = plan.block_order_ids[i];
    const auto dest = static_cast<std::size_t>(plan.position_for_logical[id]);
    std::memcpy(output->features.data() + dest * kChannels,
                output->scratch.data() + i * kChannels, kChannels * sizeof(float));
    output->original_ids[dest] = id;
  }
}

void ReadA2(const float* blocks, std::size_t bank_floats,
            const Plan& plan, Workspace* output) {
  CheckRead(blocks, bank_floats, output);
  for (std::size_t i = 0; i < kSelectedBlocks; ++i) {
    std::memcpy(output->features.data() + i * kTokensPerBlock * kChannels,
                blocks + static_cast<std::size_t>(plan.block_ids[i]) * kTokensPerBlock * kChannels,
                kTokensPerBlock * kChannels * sizeof(float));
  }
  output->original_ids = plan.block_order_ids;
}

}  // namespace phase_d::mvp02_a
