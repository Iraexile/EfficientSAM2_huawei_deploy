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

struct BankEntry { std::vector<float> feat; };

template <typename T> std::vector<T> Load(const std::string &path, size_t count) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || static_cast<size_t>(in.tellg()) != count * sizeof(T))
        throw std::runtime_error("missing or wrong size input");
    in.seekg(0);
    std::vector<T> out(count);
    if (!in.read(reinterpret_cast<char *>(out.data()), count * sizeof(T)))
        throw std::runtime_error("input read failure");
    return out;
}

void Tok64(const std::vector<float> &src, std::vector<float> *dst) {
    dst->resize(4096 * 64);
    for (int token = 0; token < 4096; ++token)
        for (int c = 0; c < 64; ++c)
            (*dst)[token * 64 + c] = src[c * 4096 + token];
}

struct Diff { size_t bytes, bad, first; };
template <typename T> Diff CompareBytes(const std::vector<T> &a, const std::vector<T> &b) {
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

int main(int argc, char **argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: test_f7_append_feature RAW_DIR MODELS_DIR");
        const std::string raw = argv[1], models = argv[2];
        std::vector<float> spatial, temporal = Load<float>(models + "/const_maskmem_tpos_enc.bin", 7 * 64);
        Tok64(Load<float>(models + "/maskmem_pos_enc.bin", 4096 * 64), &spatial);
        std::cout << "history_frame,producer_frame,layer,tpos,status,tokens,feature_bytes,feature_bad_bytes,feature_first_bad_byte,position_bytes,position_bad_bytes,position_first_bad_byte,id_bytes,id_bad_bytes,id_first_bad_byte,id_source_bad_bytes,finite\n";
        bool all = true;
        for (int history = 1; history <= 5; ++history) {
            BankEntry bank;
            Tok64(Load<float>(raw + "/diag_F0" + std::to_string(history) + "_memory_bank.bin", 4096 * 64), &bank.feat);
            const int producer = history + 1, tpos = 7 - history - 1;
            for (int layer = 0; layer < 4; ++layer) {
                auto ids = Load<int64_t>(raw + "/diag_F0" + std::to_string(producer) +
                                         "_smr_token_ids" + std::to_string(layer) + ".bin", 204);
                bool valid = true;
                for (size_t i = 0; i < ids.size(); ++i)
                    valid &= ids[i] >= 0 && ids[i] < 4096 && (!i || ids[i - 1] < ids[i]);
                if (!valid) throw std::runtime_error("invalid original M2 ID contract");
                std::vector<float> b0Feat, b0Pos, b2Feat, b2Pos;
                std::vector<int64_t> b0Ids, b2Ids;
                sam2::mvp03a::AppendFeature(bank, &ids, tpos, spatial, temporal,
                                             &b0Feat, &b0Pos, false, &b0Ids);
                sam2::mvp03a::AppendFeature(bank, &ids, tpos, spatial, temporal,
                                             &b2Feat, &b2Pos, true, &b2Ids);
                const auto fd = CompareBytes(b0Feat, b2Feat), pd = CompareBytes(b0Pos, b2Pos);
                const auto id = CompareBytes(b0Ids, b2Ids), source = CompareBytes(ids, b2Ids);
                bool finite = std::all_of(b0Feat.begin(), b0Feat.end(), [](float x) { return std::isfinite(x); }) &&
                              std::all_of(b0Pos.begin(), b0Pos.end(), [](float x) { return std::isfinite(x); }) &&
                              std::all_of(b2Feat.begin(), b2Feat.end(), [](float x) { return std::isfinite(x); }) &&
                              std::all_of(b2Pos.begin(), b2Pos.end(), [](float x) { return std::isfinite(x); });
                const bool pass = fd.bad == 0 && pd.bad == 0 && id.bad == 0 && source.bad == 0 &&
                                  b0Feat.size() == 204 * 64 && b0Pos.size() == 204 * 64 &&
                                  b0Ids.size() == 204 && b2Ids.size() == 204 && finite;
                all &= pass;
                std::cout << history << ',' << producer << ',' << layer << ',' << tpos << ','
                          << (pass ? "PASS" : "FAIL") << ',' << b0Ids.size() << ','
                          << fd.bytes << ',' << fd.bad << ',' << fd.first << ','
                          << pd.bytes << ',' << pd.bad << ',' << pd.first << ','
                          << id.bytes << ',' << id.bad << ',' << id.first << ','
                          << source.bad << ',' << (finite ? 1 : 0) << '\n';
            }
        }
        return all ? 0 : 1;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 2;
    }
}
