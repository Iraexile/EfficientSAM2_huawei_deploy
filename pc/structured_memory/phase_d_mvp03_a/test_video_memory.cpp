#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "../v3_practical_u50/native/phase_c_video_memory.hpp"

struct FTensor { std::vector<int64_t> shape; std::vector<float> data; };
struct BankEntry { int frame; bool isCond; std::vector<float> feat, ptr; };
using sam2::mvp03a::SmrEntry;

template <typename T> std::vector<T> Load(const std::string &path, size_t n) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || static_cast<size_t>(in.tellg()) != n * sizeof(T))
        throw std::runtime_error("asset missing or wrong size: " + path);
    in.seekg(0);
    std::vector<T> out(n);
    if (!in.read(reinterpret_cast<char *>(out.data()), n * sizeof(T)))
        throw std::runtime_error("asset read failure: " + path);
    return out;
}
void Tok64(const std::vector<float> &src, std::vector<float> *out) {
    out->resize(4096 * 64);
    for (int t = 0; t < 4096; ++t)
        for (int c = 0; c < 64; ++c) (*out)[t * 64 + c] = src[c * 4096 + t];
}
// Identical formula to frozen mslite_runner.cpp; both branches share this callback.
void SinePE1D(const std::vector<double> &pos, std::vector<float> *out) {
    out->resize(pos.size() * 256);
    for (size_t n = 0; n < pos.size(); ++n)
        for (int i = 0; i < 128; ++i) {
            double pe = pos[n] / pow(10000.0, 2.0 * (i / 2) / 128.0);
            (*out)[n * 256 + i] = static_cast<float>(sin(pe));
            (*out)[n * 256 + 128 + i] = static_cast<float>(cos(pe));
        }
}
struct Inputs {
    std::vector<BankEntry> bank;
    std::vector<SmrEntry> fifo;
    std::vector<float> spatial, temporal, projW, projB;
};
Inputs LoadReal(const std::string &raw, const std::string &bundle,
                bool contractOnly, int lastBankFrame) {
    Inputs x;
    auto noObj = Load<float>(bundle + "/models/no_obj_ptr.bin", 256);
    for (int f = 0; f <= lastBankFrame; ++f) {
        const std::string fn = "F0" + std::to_string(f);
        BankEntry b{f, f == 0, {}, {}};
        Tok64(Load<float>(raw + "/diag_" + fn + "_memory_bank.bin", 4096 * 64), &b.feat);
        if (contractOnly) b.ptr = noObj;  // Synthetic pointer, never a full-real acceptance input.
        else if (f == 0) b.ptr = Load<float>(bundle + "/inputs/F00/obj_ptr.bin", 256);
        else b.ptr = Load<float>(raw + "/diag_" + fn + "_obj_ptr.bin", 256);
        if (Load<float>(raw + "/diag_" + fn + "_object_score.bin", 1)[0] <= 0)
            b.ptr = noObj;
        x.bank.push_back(std::move(b));
    }
    for (int f = 2; f <= lastBankFrame; ++f) {
        SmrEntry e; e.frame = f;
        for (int l = 0; l < 4; ++l)
            e.ids[l] = Load<int64_t>(raw + "/diag_F0" + std::to_string(f) +
                                     "_smr_token_ids" + std::to_string(l) + ".bin", 204);
        x.fifo.push_back(std::move(e));
    }
    Tok64(Load<float>(bundle + "/models/maskmem_pos_enc.bin", 4096 * 64), &x.spatial);
    x.temporal = Load<float>(bundle + "/models/const_maskmem_tpos_enc.bin", 7 * 64);
    x.projW = Load<float>(bundle + "/models/const_obj_ptr_tpos_proj_w.bin", 64 * 256);
    x.projB = Load<float>(bundle + "/models/const_obj_ptr_tpos_proj_b.bin", 64);
    return x;
}
void Build(const Inputs &x, int frame, int layer, bool direct, FTensor *m, FTensor *p,
           std::vector<int64_t> *trace) {
    sam2::mvp03a::BuildVideoMemory(frame, layer, x.bank, x.fifo, x.spatial, x.temporal,
                                   x.projW, x.projB, m, p, SinePE1D, direct, trace);
}
std::pair<size_t, size_t> Diff(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return {std::max(a.size(), b.size()), 0};
    size_t count = 0, first = a.size();
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float))) { if (!count) first = i; ++count; }
    return {count, first};
}
bool Finite(const std::vector<float> &v) {
    return std::all_of(v.begin(), v.end(), [](float f) { return std::isfinite(f); });
}
void Compare(const char *label, const Inputs &x, int frame, int layer, bool filtered) {
    FTensor a, b, ap, bp;
    std::vector<int64_t> at, bt, expected;
    Build(x, frame, layer, false, &a, &ap, &at);
    Build(x, frame, layer, true, &b, &bp, &bt);
    if (filtered) for (const auto &e : x.fifo)
        expected.insert(expected.end(), e.ids[layer].begin(), e.ids[layer].end());
    auto fd = Diff(a.data, b.data), pd = Diff(ap.data, bp.data);
    size_t tokens = filtered ? 4096 + 5 * 204 + 4096 + 4 * frame
                             : 4096 + 4096 * (frame - 1) + 4 * frame;
    bool shape = a.shape == b.shape && ap.shape == bp.shape &&
                 a.shape == std::vector<int64_t>({static_cast<int64_t>(tokens), 1, 64}) &&
                 a.data.size() == tokens * 64 && ap.data.size() == a.data.size();
    bool trace = at == bt && at == expected &&
                 (at.empty() || std::memcmp(at.data(), bt.data(), at.size() * 8) == 0);
    bool pass = shape && trace && !fd.first && !pd.first && Finite(a.data) && Finite(ap.data) &&
                Finite(b.data) && Finite(bp.data);
    std::cout << "COMPARE," << label << ',' << frame << ',' << layer << ','
              << (pass ? "PASS" : "FAIL") << ',' << tokens << ',' << a.data.size() * 4 << ','
              << fd.first << ',' << fd.second << ',' << pd.first << ',' << pd.second << ','
              << at.size() << ',' << (trace ? 1 : 0) << '\n';
    if (!pass) throw std::runtime_error("full memory bytewise mismatch");
}
void Reject(const char *label, const Inputs &x, int frame, int layer) {
    FTensor m{{91}, {1.25f}}, p{{92}, {2.5f}};
    std::vector<int64_t> trace{77};
    bool rejected = false;
    try { Build(x, frame, layer, true, &m, &p, &trace); }
    catch (const std::runtime_error &) { rejected = true; }
    bool intact = m.shape == std::vector<int64_t>{91} && p.shape == std::vector<int64_t>{92} &&
                  m.data == std::vector<float>{1.25f} && p.data == std::vector<float>{2.5f} &&
                  trace == std::vector<int64_t>{77};
    std::cout << "NEGATIVE," << label << ',' << (rejected && intact ? "PASS" : "FAIL")
              << ',' << (rejected ? 1 : 0) << ',' << (intact ? 1 : 0) << '\n';
    if (!rejected || !intact) throw std::runtime_error("invalid input not rejected atomically");
}
int main(int argc, char **argv) {
    try {
        if (argc != 3 && argc != 4)
            throw std::runtime_error("usage: test_video_memory RAW BUNDLE [--contract-only|--real-f1]");
        bool contractOnly = argc == 4 && std::string(argv[3]) == "--contract-only";
        bool realF1 = argc == 4 && std::string(argv[3]) == "--real-f1";
        if (argc == 4 && !contractOnly && !realF1) throw std::runtime_error("unknown mode");
        Inputs x = LoadReal(argv[1], argv[2], contractOnly, realF1 ? 0 : 6);
        if (realF1) {
            for (int l = 0; l < 4; ++l) Compare("M2_bank_bundle_F00_ptr_F1_diagnostic", x, 1, l, false);
            std::cout << "RESULT,PASS\n";
            return 0;
        }
        if (!contractOnly) {
            for (int l = 0; l < 4; ++l) Compare("real_M2_F7", x, 7, l, true);
            for (int f = 1; f <= 6; ++f) {
                Inputs partial = x;
                partial.bank.resize(f);
                partial.fifo.resize(f > 2 ? f - 2 : 0);
                for (int l = 0; l < 4; ++l) Compare("real_underfull", partial, f, l, false);
            }
        }
        Inputs slide = x;
        slide.bank.push_back(slide.bank.back()); slide.bank.back().frame = 7;
        slide.fifo.erase(slide.fifo.begin());
        SmrEntry next = slide.fifo.back(); next.frame = 7; slide.fifo.push_back(next);
        for (int l = 0; l < 4; ++l) Compare("synthetic_F8_slide", slide, 8, l, true);
        Inputs bad = x;
        bad.fifo[0].ids[0][1] = bad.fifo[0].ids[0][0]; Reject("duplicate", bad, 7, 0);
        bad = x; std::swap(bad.fifo[0].ids[0][0], bad.fifo[0].ids[0][1]); Reject("order", bad, 7, 0);
        bad = x; bad.fifo[0].ids[0][0] = -1; Reject("negative", bad, 7, 0);
        bad = x; bad.fifo[0].ids[0].back() = 4096; Reject("out_of_range", bad, 7, 0);
        bad = x; bad.fifo[0].ids[0].pop_back(); Reject("count_203", bad, 7, 0);
        bad = x; bad.fifo[0].ids[0].push_back(4095); Reject("count_205", bad, 7, 0);
        bad = x; bad.fifo[0].frame = 9; Reject("producer_consumer", bad, 7, 0);
        bad = x; bad.fifo[0].ids[3].clear(); Reject("missing_layer_ids", bad, 7, 0);
        Reject("layer_minus_one", x, 7, -1); Reject("layer_four", x, 7, 4);
        bad = x; bad.bank[3].feat.pop_back(); Reject("feature_shape", bad, 7, 0);
        bad = x; bad.fifo.pop_back(); Reject("full_fifo_missing", bad, 7, 0);
        std::cout << "RESULT,PASS\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "RESULT,FAIL," << e.what() << '\n';
        return 1;
    }
}
