// KVR-02 per-layer split memory build for the R0/R1/R4 online graphs.
//
// Reuses the frozen mvp03a AppendFeature/pointer semantics, but splits the
// assembled memory into the graph ABI:
//   cond_raw/cond_pos   [4096,1,64]      condition (F0) tokens, tpos=6
//   tail_raw/tail_pos   [5116+ptr,1,64]  history(SMR 204x5)+recent(4096)+ptr
//   tail_pos_ids        [5116] int64     layout ids: history=4096+slot,
//                                        recent=24576..28671
// The pointer position uses the same sine-projection as BuildVideoMemory.
#pragma once

#include <vector>

#include "phase_c_video_memory.hpp"

namespace sam2::kvr02 {

template <typename BankEntryT, typename TensorT, typename SinePeT>
void BuildKvrMemory(int frame, int layer, const std::vector<BankEntryT> &bank,
                    const std::vector<mvp03a::SmrEntry> &fifo,
                    const std::vector<float> &maskmemPosTok,
                    const std::vector<float> &tposEnc,
                    const std::vector<float> &projW,
                    const std::vector<float> &projB,
                    TensorT *condRaw, TensorT *condPos,
                    TensorT *tailRaw, TensorT *tailPos,
                    std::vector<int64_t> *tailPosIds, SinePeT sinePE) {
    // KVR frames always run with a full FIFO (bank>=7, online F7+).
    mvp03a::ValidateDirectInput(frame, layer, bank, fifo, maskmemPosTok, tposEnc, projW, projB);
    condRaw->data.clear();
    condPos->data.clear();
    tailRaw->data.clear();
    tailPos->data.clear();
    tailPosIds->clear();

    // Condition tokens: identical to BuildVideoMemory's first AppendFeature.
    mvp03a::AppendFeature(bank[0], nullptr, 6, maskmemPosTok, tposEnc,
                          &condRaw->data, &condPos->data, true);
    condRaw->shape = {4096, 1, 64};
    condPos->shape = {4096, 1, 64};

    const size_t historyBegin = bank.size() - 6;
    for (size_t index = historyBegin; index + 1 < bank.size(); index++) {
        const BankEntryT &entry = bank[index];
        const size_t fifoIndex = index - historyBegin;
        if (fifoIndex >= fifo.size() || fifo[fifoIndex].frame != entry.frame + 1) {
            throw std::runtime_error("KVR SMR FIFO producer/consumer frame mismatch");
        }
        std::vector<int64_t> selected;
        mvp03a::AppendFeature(entry, &fifo[fifoIndex].ids[layer],
                              frame - entry.frame - 1, maskmemPosTok, tposEnc,
                              &tailRaw->data, &tailPos->data, true, &selected);
        if (selected.size() != 204) throw std::runtime_error("KVR SMR selection count");
        for (int64_t token : selected) {
            tailPosIds->push_back(4096 + static_cast<int64_t>(fifoIndex * 4096) + token);
        }
    }
    const BankEntryT &recent = bank.back();
    mvp03a::AppendFeature(recent, nullptr, frame - recent.frame - 1, maskmemPosTok,
                          tposEnc, &tailRaw->data, &tailPos->data, true);
    for (int64_t slot = 24576; slot < 28672; ++slot) tailPosIds->push_back(slot);

    // Object-pointer tokens: same sine-projection as BuildVideoMemory.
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
            tailRaw->data.insert(tailRaw->data.end(), ptr, ptr + 64);
            for (int o = 0; o < 64; o++) {
                double value = projB[o];
                for (int k = 0; k < 256; k++) value += projW[o * 256 + k] * pe[n * 256 + k];
                tailPos->data.push_back(static_cast<float>(value));
            }
        }
    }
    if (tailPosIds->size() != 5116) throw std::runtime_error("KVR tail_pos_ids contract");
    if (tailRaw->data.size() != tailPos->data.size() || tailRaw->data.size() % 64 != 0) {
        throw std::runtime_error("Invalid assembled KVR tail memory");
    }
    tailRaw->shape = {static_cast<int64_t>(tailRaw->data.size() / 64), 1, 64};
    tailPos->shape = tailRaw->shape;
}

}  // namespace sam2::kvr02
