#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "frozen_oracle.hpp"  // Generated verbatim from f90cda7 Git blobs.
#include "../v3_practical_u50/native/phase_c_video_memory.hpp"

template <typename T> std::vector<T> Load(const std::string &path, size_t count) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || static_cast<size_t>(in.tellg()) != count * sizeof(T))
        throw std::runtime_error("missing or wrong-size private asset");
    in.seekg(0);
    std::vector<T> out(count);
    if (!in.read(reinterpret_cast<char *>(out.data()), count * sizeof(T)))
        throw std::runtime_error("private asset read error");
    return out;
}
struct Diff { size_t bytes, bad, first; };
template <typename T> Diff ByteDiff(const std::vector<T> &a, const std::vector<T> &b) {
    if (a.size() != b.size()) return {std::max(a.size(), b.size()) * sizeof(T), 1, 0};
    const size_t bytes = a.size() * sizeof(T);
    const auto *pa = reinterpret_cast<const unsigned char *>(a.data());
    const auto *pb = reinterpret_cast<const unsigned char *>(b.data());
    size_t bad = 0, first = bytes;
    for (size_t i = 0; i < bytes; ++i) {
        if (pa[i] != pb[i]) { if (!bad) first = i; ++bad; }
    }
    return {bytes, bad, first};
}
bool Finite(const std::vector<float> &v) {
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}
struct Inputs {
    std::vector<frozen_oracle::BankEntry> bank;
    std::vector<frozen_oracle::SmrEntry> originalFifo;
    std::vector<sam2::mvp03a::SmrEntry> candidateFifo;
    std::vector<float> spatial, temporal, projW, projB;
};
Inputs ReadInputs(const std::string &root) {
    Inputs x;
    for (int f = 0; f <= 6; ++f) {
        const std::string fn = "F0" + std::to_string(f);
        frozen_oracle::BankEntry entry{f, f == 0, {}, {}};
        frozen_oracle::Tok64(Load<float>(root + "/diag_" + fn + "_memory_bank.bin", 4096 * 64),
                             &entry.feat);
        // This is the captured effective BankEntry.ptr, after score fallback.
        entry.ptr = Load<float>(root + "/diag_" + fn + "_bank_entry_ptr.bin", 256);
        x.bank.push_back(std::move(entry));
    }
    for (int f = 2; f <= 6; ++f) {
        frozen_oracle::SmrEntry original;
        sam2::mvp03a::SmrEntry candidate;
        original.frame = candidate.frame = f;
        for (int layer = 0; layer < 4; ++layer) {
            auto ids = Load<int64_t>(root + "/diag_F0" + std::to_string(f) +
                                     "_smr_token_ids" + std::to_string(layer) + ".bin", 204);
            original.ids[layer] = ids;
            candidate.ids[layer] = std::move(ids);
        }
        x.originalFifo.push_back(std::move(original));
        x.candidateFifo.push_back(std::move(candidate));
    }
    x.spatial = Load<float>(root + "/diag_const_maskmem_pos_token.bin", 4096 * 64);
    x.temporal = Load<float>(root + "/diag_const_maskmem_tpos_enc.bin", 7 * 64);
    x.projW = Load<float>(root + "/diag_const_obj_ptr_tpos_proj_w.bin", 64 * 256);
    x.projB = Load<float>(root + "/diag_const_obj_ptr_tpos_proj_b.bin", 64);
    return x;
}
size_t ExpectedTokens(int frame) {
    if (frame == 7) return 4096 + 5 * 204 + 4096 + 4 * frame;
    return static_cast<size_t>(frame) * 4096 + 4 * frame;
}
void WriteDiff(std::ostream &out, const Diff &d) { out << ',' << d.bad << ',' << d.first; }

int main(int argc, char **argv) {
    try {
        if (argc != 4) throw std::runtime_error("usage: test_a1_full_memory RAW_DIR COMPARISON_CSV NEGATIVE_CSV");
        const std::string root = argv[1];
        Inputs all = ReadInputs(root);
        std::ofstream comparisons(argv[2]), negatives(argv[3]);
        if (!comparisons || !negatives) throw std::runtime_error("cannot create result CSV");
        comparisons << "frame,layer,tokens,shape_pass,token_order_pass,finite_pass,feature_bytes,position_bytes,"
            "b0_b2_feature_bad_bytes,b0_b2_feature_first_bad_byte,b0_b2_position_bad_bytes,b0_b2_position_first_bad_byte,"
            "frozen_b0_feature_bad_bytes,frozen_b0_feature_first_bad_byte,frozen_b0_position_bad_bytes,frozen_b0_position_first_bad_byte,"
            "device_b0_feature_bad_bytes,device_b0_feature_first_bad_byte,device_b0_position_bad_bytes,device_b0_position_first_bad_byte,"
            "device_b2_feature_bad_bytes,device_b2_feature_first_bad_byte,device_b2_position_bad_bytes,device_b2_position_first_bad_byte,status\n";
        bool primaryPass = true;
        int deviceFeatureExact = 0, devicePositionExact = 0;
        for (int frame = 1; frame <= 7; ++frame) {
            std::vector<frozen_oracle::BankEntry> bank(all.bank.begin(), all.bank.begin() + frame);
            const size_t nFifo = frame >= 3 ? static_cast<size_t>(frame - 2) : 0;
            std::vector<frozen_oracle::SmrEntry> frozenFifo(all.originalFifo.begin(), all.originalFifo.begin() + nFifo);
            std::vector<sam2::mvp03a::SmrEntry> fifo(all.candidateFifo.begin(), all.candidateFifo.begin() + nFifo);
            for (int layer = 0; layer < 4; ++layer) {
                frozen_oracle::FTensor frozen, frozenPos, b0, b0Pos, b2, b2Pos;
                std::vector<int64_t> b0Trace, b2Trace, expectedTrace;
                frozen_oracle::BuildVideoMemory(frame, layer, bank, frozenFifo, all.spatial,
                    all.temporal, all.projW, all.projB, &frozen, &frozenPos);
                sam2::mvp03a::BuildVideoMemory(frame, layer, bank, fifo, all.spatial,
                    all.temporal, all.projW, all.projB, &b0, &b0Pos,
                    frozen_oracle::SinePE1D, false, &b0Trace);
                sam2::mvp03a::BuildVideoMemory(frame, layer, bank, fifo, all.spatial,
                    all.temporal, all.projW, all.projB, &b2, &b2Pos,
                    frozen_oracle::SinePE1D, true, &b2Trace);
                if (frame == 7) for (const auto &item : fifo)
                    expectedTrace.insert(expectedTrace.end(), item.ids[layer].begin(), item.ids[layer].end());
                const auto trace = ByteDiff(b0Trace, b2Trace), sourceTrace = ByteDiff(b2Trace, expectedTrace);
                bool tokenOrder = trace.bad == 0 && sourceTrace.bad == 0 &&
                    b0Trace.size() == (frame == 7 ? 5 * 204 : 0);
                const size_t tokens = ExpectedTokens(frame);
                const std::vector<int64_t> shape{static_cast<int64_t>(tokens), 1, 64};
                bool shapePass = frozen.shape == shape && frozenPos.shape == shape &&
                    b0.shape == shape && b0Pos.shape == shape && b2.shape == shape && b2Pos.shape == shape &&
                    frozen.data.size() == tokens * 64 && frozenPos.data.size() == tokens * 64 &&
                    b0.data.size() == tokens * 64 && b0Pos.data.size() == tokens * 64 &&
                    b2.data.size() == tokens * 64 && b2Pos.data.size() == tokens * 64;
                bool finite = Finite(frozen.data) && Finite(frozenPos.data) && Finite(b0.data) &&
                    Finite(b0Pos.data) && Finite(b2.data) && Finite(b2Pos.data);
                const auto b0b2F = ByteDiff(b0.data, b2.data), b0b2P = ByteDiff(b0Pos.data, b2Pos.data);
                const auto oracleF = ByteDiff(frozen.data, b0.data), oracleP = ByteDiff(frozenPos.data, b0Pos.data);
                auto deviceF = Load<float>(root + "/diag_F0" + std::to_string(frame) +
                    "_build_memory" + std::to_string(layer) + ".bin", tokens * 64);
                auto deviceP = Load<float>(root + "/diag_F0" + std::to_string(frame) +
                    "_build_memory_pos" + std::to_string(layer) + ".bin", tokens * 64);
                const auto devB0F = ByteDiff(deviceF, b0.data), devB0P = ByteDiff(deviceP, b0Pos.data);
                const auto devB2F = ByteDiff(deviceF, b2.data), devB2P = ByteDiff(deviceP, b2Pos.data);
                deviceFeatureExact += devB0F.bad == 0;
                devicePositionExact += devB0P.bad == 0;
                bool pass = shapePass && tokenOrder && finite && !b0b2F.bad && !b0b2P.bad &&
                    !oracleF.bad && !oracleP.bad;
                primaryPass &= pass;
                comparisons << frame << ',' << layer << ',' << tokens << ',' << shapePass << ','
                    << tokenOrder << ',' << finite << ',' << b0b2F.bytes << ',' << b0b2P.bytes;
                WriteDiff(comparisons, b0b2F); WriteDiff(comparisons, b0b2P);
                WriteDiff(comparisons, oracleF); WriteDiff(comparisons, oracleP);
                WriteDiff(comparisons, devB0F); WriteDiff(comparisons, devB0P);
                WriteDiff(comparisons, devB2F); WriteDiff(comparisons, devB2P);
                comparisons << ',' << (pass ? "PASS" : "FAIL") << '\n';
            }
        }
        negatives << "case,rejected,outputs_unchanged,status\n";
        // Reuse actual new-run F7 Bank and FIFO; only the named invalid field changes.
        auto Reject = [&](const std::string &name, std::vector<sam2::mvp03a::SmrEntry> fifo,
                          int layer, int frame, std::vector<frozen_oracle::BankEntry> bank) {
            frozen_oracle::FTensor m{{91}, {1.25f}}, p{{92}, {2.5f}};
            std::vector<int64_t> trace{77};
            bool rejected = false;
            try { sam2::mvp03a::BuildVideoMemory(frame, layer, bank, fifo, all.spatial,
                      all.temporal, all.projW, all.projB, &m, &p,
                      frozen_oracle::SinePE1D, true, &trace); }
            catch (const std::runtime_error &) { rejected = true; }
            bool intact = m.shape == std::vector<int64_t>{91} && p.shape == std::vector<int64_t>{92} &&
                m.data == std::vector<float>{1.25f} && p.data == std::vector<float>{2.5f} &&
                trace == std::vector<int64_t>{77};
            negatives << name << ',' << rejected << ',' << intact << ',' <<
                (rejected && intact ? "PASS" : "FAIL") << '\n';
            primaryPass &= rejected && intact;
        };
        auto f = all.candidateFifo; auto b = all.bank;
        f[0].ids[0][1] = f[0].ids[0][0]; Reject("duplicate", f, 0, 7, b);
        f = all.candidateFifo; std::swap(f[0].ids[0][0], f[0].ids[0][1]); Reject("out_of_order", f, 0, 7, b);
        f = all.candidateFifo; f[0].ids[0][0] = -1; Reject("negative_id", f, 0, 7, b);
        f = all.candidateFifo; f[0].ids[0].back() = 4096; Reject("id_4096", f, 0, 7, b);
        f = all.candidateFifo; f[0].ids[0].pop_back(); Reject("count_203", f, 0, 7, b);
        f = all.candidateFifo; f[0].ids[0].push_back(4095); Reject("count_205", f, 0, 7, b);
        f = all.candidateFifo; f[0].frame = 9; Reject("producer_consumer", f, 0, 7, b);
        f = all.candidateFifo; f[0].ids[3].clear(); Reject("missing_layer_ids", f, 0, 7, b);
        Reject("layer_minus_one", all.candidateFifo, -1, 7, b);
        Reject("layer_four", all.candidateFifo, 4, 7, b);
        b[3].feat.pop_back(); Reject("feature_shape", all.candidateFifo, 0, 7, b);
        f = all.candidateFifo; f.pop_back(); Reject("full_fifo_missing", f, 0, 7, all.bank);
        comparisons.close(); negatives.close();
        std::cout << "PRIMARY=" << (primaryPass ? "PASS" : "FAIL")
                  << " DEVICE_FEATURE_EXACT=" << deviceFeatureExact
                  << " DEVICE_POSITION_EXACT=" << devicePositionExact << "\n";
        return primaryPass ? 0 : 1;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 2;
    }
}
