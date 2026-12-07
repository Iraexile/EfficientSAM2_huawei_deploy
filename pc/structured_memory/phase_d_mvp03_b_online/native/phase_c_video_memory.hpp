#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sam2::mvp03a {

struct SmrEntry {
    int frame = -1;
    std::array<std::vector<int64_t>, 4> ids;
};

template <typename BankEntryT>
void AppendFeature(const BankEntryT &entry, const std::vector<int64_t> *ids, int tpos,
                   const std::vector<float> &maskmemPosTok,
                   const std::vector<float> &tposEnc,
                   std::vector<float> *memory, std::vector<float> *memoryPos,
                   bool directSmrIds, std::vector<int64_t> *selectedIds = nullptr) {
    const auto append = [&](int64_t token) {
        const float *feature = entry.feat.data() + token * 64;
        memory->insert(memory->end(), feature, feature + 64);
        for (int c = 0; c < 64; c++) {
            memoryPos->push_back(maskmemPosTok[token * 64 + c] + tposEnc[tpos * 64 + c]);
        }
        if (ids && selectedIds) selectedIds->push_back(token);
    };
    if (ids && directSmrIds) {
        // The caller has already validated all five FIFO entries. Borrow only
        // during this synchronous call; never retain data() across FIFO edits.
        for (int64_t token : *ids) append(token);
        return;
    }
    for (int64_t token = 0; token < 4096; token++) {
        if (ids && std::find(ids->begin(), ids->end(), token) == ids->end()) continue;
        append(token);
    }
}

template <typename BankEntryT>
void ValidateDirectInput(int frame, int layer, const std::vector<BankEntryT> &bank,
                         const std::vector<SmrEntry> &fifo,
                         const std::vector<float> &maskmemPosTok,
                         const std::vector<float> &tposEnc,
                         const std::vector<float> &projW,
                         const std::vector<float> &projB) {
    if (layer < 0 || layer >= 4 || bank.empty() ||
        frame != static_cast<int>(bank.size()) || fifo.size() > 5 ||
        maskmemPosTok.size() != 4096 * 64 || tposEnc.size() != 7 * 64 ||
        projW.size() != 64 * 256 || projB.size() != 64) {
        throw std::runtime_error("Direct SMR input shape/layer/frame contract");
    }
    for (size_t i = 0; i < bank.size(); ++i) {
        if (bank[i].frame != static_cast<int>(i) || bank[i].isCond != (i == 0) ||
            bank[i].feat.size() != 4096 * 64 || bank[i].ptr.size() != 256) {
            throw std::runtime_error("Direct SMR bank/feature contract");
        }
    }
    if ((bank.size() >= 7 && fifo.size() != 5) ||
        (bank.size() < 7 && fifo.size() == 5)) {
        throw std::runtime_error("Direct SMR full FIFO required");
    }
    if (fifo.size() == 5) {
        const size_t historyBegin = bank.size() - 6;
        for (size_t i = 0; i < 5; ++i) {
            if (fifo[i].frame != bank[historyBegin + i].frame + 1) {
                throw std::runtime_error("Direct SMR producer/consumer frame mismatch");
            }
            for (const auto &ids : fifo[i].ids) {
                if (ids.size() != 204) throw std::runtime_error("Direct SMR ID count");
                for (size_t j = 0; j < ids.size(); ++j) {
                    if (ids[j] < 0 || ids[j] >= 4096 || (j && ids[j - 1] >= ids[j])) {
                        throw std::runtime_error("Direct SMR ID order/range");
                    }
                }
            }
        }
    } else {
        // Before first full FIFO, the historical path does not filter.
        for (size_t i = 0; i < fifo.size(); ++i) {
            if (fifo[i].frame != static_cast<int>(i) + 2) {
                throw std::runtime_error("Direct SMR partial FIFO frame mismatch");
            }
        }
    }
}

template <typename BankEntryT, typename TensorT, typename SinePeT>
void BuildVideoMemory(int frame, int layer, const std::vector<BankEntryT> &bank,
                      const std::vector<SmrEntry> &fifo,
                      const std::vector<float> &maskmemPosTok,
                      const std::vector<float> &tposEnc,
                      const std::vector<float> &projW,
                      const std::vector<float> &projB,
                      TensorT *memory, TensorT *memoryPos, SinePeT sinePE,
                      bool directSmrIds = false,
                      std::vector<int64_t> *selectedIds = nullptr) {
    if (directSmrIds) {
        // Reject before changing any output, including condition memory.
        ValidateDirectInput(frame, layer, bank, fifo, maskmemPosTok, tposEnc, projW, projB);
    }
    for (size_t index = 0; index < bank.size(); index++) {
        if (bank[index].frame != static_cast<int>(index) || bank[index].isCond != (index == 0)) {
            throw std::runtime_error("Non-causal or reordered memory bank");
        }
    }
    AppendFeature(bank[0], nullptr, 6, maskmemPosTok, tposEnc,
                  &memory->data, &memoryPos->data, directSmrIds);
    const size_t historyBegin = bank.size() > 7 ? bank.size() - 6 : 1;
    for (size_t index = historyBegin; index + 1 < bank.size(); index++) {
        const BankEntryT &entry = bank[index];
        const std::vector<int64_t> *ids = nullptr;
        if (fifo.size() == 5) {
            if (bank.size() < 7 || historyBegin < 1 || index < historyBegin ||
                index >= historyBegin + 5 || historyBegin + 5 >= bank.size()) {
                throw std::runtime_error("SMR FIFO/history cardinality mismatch");
            }
            const size_t fifoIndex = index - historyBegin;
            if (fifo[fifoIndex].frame != entry.frame + 1) {
                throw std::runtime_error("SMR FIFO producer/consumer frame mismatch");
            }
            ids = &fifo[fifoIndex].ids[layer];
        }
        AppendFeature(entry, ids, frame - entry.frame - 1, maskmemPosTok, tposEnc,
                      &memory->data, &memoryPos->data, directSmrIds, selectedIds);
    }
    if (bank.size() > 1) {
        const BankEntryT &recent = bank.back();
        AppendFeature(recent, nullptr, frame - recent.frame - 1, maskmemPosTok, tposEnc,
                      &memory->data, &memoryPos->data, directSmrIds);
    }
    std::vector<std::pair<int, const std::vector<float> *>> pointers;
    pointers.push_back({frame, &bank[0].ptr});
    const size_t pointerBegin = bank.size() > 16 ? bank.size() - 15 : 1;
    for (size_t index = bank.size(); index-- > pointerBegin;) {
        pointers.push_back({frame - bank[index].frame, &bank[index].ptr});
    }
    std::vector<double> positions;
    for (const auto &item : pointers) positions.push_back(item.first / 15.0);
    std::vector<float> pe;
    sinePE(positions, &pe);
    for (size_t n = 0; n < pointers.size(); n++) {
        for (int j = 0; j < 4; j++) {
            const float *ptr = pointers[n].second->data() + j * 64;
            memory->data.insert(memory->data.end(), ptr, ptr + 64);
            for (int o = 0; o < 64; o++) {
                double value = projB[o];
                for (int k = 0; k < 256; k++) value += projW[o * 256 + k] * pe[n * 256 + k];
                memoryPos->data.push_back(static_cast<float>(value));
            }
        }
    }
    if (memory->data.size() != memoryPos->data.size() || memory->data.size() % 64 != 0) {
        throw std::runtime_error("Invalid assembled video memory");
    }
    memory->shape = {static_cast<int64_t>(memory->data.size() / 64), 1, 64};
    memoryPos->shape = memory->shape;
}

}  // namespace sam2::mvp03a
