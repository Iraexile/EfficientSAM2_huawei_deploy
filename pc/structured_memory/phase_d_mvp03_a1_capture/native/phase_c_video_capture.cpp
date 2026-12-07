// Phase C video-only native orchestration. The existing runner implementation is
// included in this separate shared library to reuse its validated CPU/FP32 helpers
// without changing the legacy 18-frame pipeline.
#include <array>
#include <stdexcept>

#include "mslite_runner.cpp"

namespace sam2 {
namespace {

struct IntTensor {
    std::vector<int64_t> shape;
    std::vector<int64_t> data;
};

bool GetOutI64(const OH_AI_TensorHandleArray &outs, const std::string &name, IntTensor *dst) {
    for (size_t i = 0; i < outs.handle_num; i++) {
        OH_AI_TensorHandle t = outs.handle_list[i];
        if (name != OH_AI_TensorGetName(t)) continue;
        size_t rank = 0;
        const int64_t *shape = OH_AI_TensorGetShape(t, &rank);
        dst->shape.assign(shape, shape + rank);
        size_t n = 1;
        for (int64_t d : dst->shape) n *= static_cast<size_t>(d);
        dst->data.resize(n);
        const void *src = OH_AI_TensorGetData(t);
        if (!src) return false;
        auto type = OH_AI_TensorGetDataType(t);
        if (type == OH_AI_DATATYPE_NUMBERTYPE_INT64) {
            memcpy(dst->data.data(), src, n * sizeof(int64_t));
        } else if (type == OH_AI_DATATYPE_NUMBERTYPE_INT32) {
            const int32_t *v = static_cast<const int32_t *>(src);
            for (size_t j = 0; j < n; j++) dst->data[j] = v[j];
        } else {
            return false;
        }
        return true;
    }
    return false;
}

bool LoadF32(const std::string &path, FTensor *dst, std::vector<int64_t> shape = {}) {
    dst->shape = std::move(shape);
    struct stat st {};
    if (stat(path.c_str(), &st) != 0 || st.st_size % 4 != 0) return false;
    dst->data.resize(static_cast<size_t>(st.st_size) / 4);
    return ReadFile(path, dst->data.data(), dst->data.size() * sizeof(float));
}

bool FileExists(const std::string &path) {
    struct stat st {};
    return stat(path.c_str(), &st) == 0;
}

void WriteF32(const std::string &path, const FTensor &value) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(value.data.data()), value.data.size() * sizeof(float));
}

void WriteI64(const std::string &path, const IntTensor &value) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(value.data.data()), value.data.size() * sizeof(int64_t));
}

bool ValidIdContract(const IntTensor &value, size_t count, int64_t maximum) {
    if (value.data.size() != count) return false;
    for (size_t i = 0; i < count; i++) {
        if (value.data[i] < 0 || value.data[i] > maximum) return false;
        if (i && value.data[i - 1] >= value.data[i]) return false;
    }
    return true;
}

bool AllFinite(const FTensor &value) {
    for (float item : value.data) if (!std::isfinite(item)) return false;
    return true;
}

int LoadInteger(const std::string &path, int fallback) {
    std::ifstream input(path);
    int value = fallback;
    if (!input.is_open() || !(input >> value) || value <= 0) return fallback;
    return value;
}

int CompareIds(const std::vector<int64_t> &actual, const std::string &path) {
    std::vector<int64_t> expected(actual.size());
    if (!ReadFile(path, expected.data(), expected.size() * sizeof(int64_t))) return -1;
    int bad = 0;
    for (size_t i = 0; i < actual.size(); i++) bad += actual[i] != expected[i];
    return bad;
}

double NowMs() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct SmrEntry {
    int frame = -1;
    std::array<std::vector<int64_t>, 4> ids;
};

std::string FrameName(int frame) {
    char value[8];
    snprintf(value, sizeof(value), "F%02d", frame);
    return value;
}

void AppendFeature(const BankEntry &entry, const std::vector<int64_t> *ids, int tpos,
                   const std::vector<float> &maskmemPosTok,
                   const std::vector<float> &tposEnc,
                   std::vector<float> *memory, std::vector<float> *memoryPos) {
    for (int64_t token = 0; token < 4096; token++) {
        if (ids && std::find(ids->begin(), ids->end(), token) == ids->end()) continue;
        const float *feature = entry.feat.data() + token * 64;
        memory->insert(memory->end(), feature, feature + 64);
        for (int c = 0; c < 64; c++) {
            memoryPos->push_back(maskmemPosTok[token * 64 + c] + tposEnc[tpos * 64 + c]);
        }
    }
}

void BuildVideoMemory(
    int frame, int layer, const std::vector<BankEntry> &bank,
    const std::vector<SmrEntry> &fifo, const std::vector<float> &maskmemPosTok,
    const std::vector<float> &tposEnc, const std::vector<float> &projW,
    const std::vector<float> &projB, FTensor *memory, FTensor *memoryPos) {
    for (size_t index = 0; index < bank.size(); index++) {
        if (bank[index].frame != static_cast<int>(index) || bank[index].isCond != (index == 0)) {
            throw std::runtime_error("Non-causal or reordered memory bank");
        }
    }
    AppendFeature(bank[0], nullptr, 6, maskmemPosTok, tposEnc, &memory->data, &memoryPos->data);
    // bank = [condition, non-condition 1, ..., non-condition N]. Append up to
    // five oldest history entries first, then the latest entry as recent.
    const size_t historyBegin = bank.size() > 7 ? bank.size() - 6 : 1;
    for (size_t index = historyBegin; index + 1 < bank.size(); index++) {
        const BankEntry &entry = bank[index];
        const std::vector<int64_t> *ids = nullptr;
        if (fifo.size() == 5) {
            if (bank.size() < 7 || historyBegin < 1 || index < historyBegin ||
                index >= historyBegin + 5 || historyBegin + 5 >= bank.size()) {
                throw std::runtime_error("SMR FIFO/history cardinality mismatch");
            }
            const size_t fifoIndex = index - historyBegin;
            // An SMR entry produced at frame N+1 masks history frame N.
            if (fifo[fifoIndex].frame != entry.frame + 1) {
                throw std::runtime_error("SMR FIFO producer/consumer frame mismatch");
            }
            ids = &fifo[fifoIndex].ids[layer];
        }
        AppendFeature(entry, ids, frame - entry.frame - 1, maskmemPosTok, tposEnc,
                      &memory->data, &memoryPos->data);
    }
    if (bank.size() > 1) {
        const BankEntry &recent = bank.back();
        AppendFeature(recent, nullptr, frame - recent.frame - 1, maskmemPosTok, tposEnc,
                      &memory->data, &memoryPos->data);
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
    SinePE1D(positions, &pe);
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

void TokensFromNchw(const FTensor &source, FTensor *target) {
    target->shape = {4096, 1, 256};
    target->data.resize(4096 * 256);
    for (int t = 0; t < 4096; t++) {
        for (int c = 0; c < 256; c++) target->data[t * 256 + c] = source.data[c * 4096 + t];
    }
}

void NchwFromTokens(const FTensor &source, FTensor *target) {
    target->shape = {1, 256, 64, 64};
    target->data.resize(4096 * 256);
    for (int t = 0; t < 4096; t++) {
        for (int c = 0; c < 256; c++) target->data[c * 4096 + t] = source.data[t * 256 + c];
    }
}

}  // namespace

std::string RunPhaseCVideo(const std::string &root, int threads) {
    const double clipStart = NowMs();
    std::ofstream csv(root + "/samples.csv");
    csv << "frame,encoder_ms,mask_prompt_or_ma_ms,track_ms,memory_encoder_ms,frame_wall_ms\n";
    int violations = 0;
    auto checkFloat = [&](const FTensor &value, const std::string &path,
                          const std::string &label, std::ofstream &report) {
        CmpStat cmp = CompareGolden(value, path);
        violations += cmp.fail ? 1 : 0;
        char line[256];
        snprintf(line, sizeof(line), "CHECK %s max_abs=%.9g cos=%.9g violations=%d\n",
                 label.c_str(), cmp.maxdiff, cmp.cos, cmp.fail ? 1 : 0);
        report << line;
        if (cmp.fail) {
            std::vector<float> expected(value.data.size());
            if (ReadFile(path, expected.data(), expected.size() * sizeof(float))) {
                size_t index = 0;
                for (size_t i = 1; i < value.data.size(); i++) {
                    if (std::fabs(static_cast<double>(value.data[i]) - expected[i]) >
                        std::fabs(static_cast<double>(value.data[index]) - expected[index])) index = i;
                }
                report << "DIFF_DETAIL " << label << " index=" << index << " token=" << index / 64
                       << " channel=" << index % 64 << " actual=" << value.data[index]
                       << " expected=" << expected[index] << "\n";
            }
        }
        report.flush();
    };
    auto checkIds = [&](const IntTensor &value, const std::string &path,
                        const std::string &label, std::ofstream &report) {
        int bad = CompareIds(value.data, path);
        violations += bad != 0 ? 1 : 0;
        report << "CHECK_INT " << label << " different=" << bad << " total=" << value.data.size() << "\n";
        if (bad != 0) {
            std::vector<int64_t> expected(value.data.size());
            bool loaded = ReadFile(path, expected.data(), expected.size() * sizeof(int64_t));
            report << "ID_DETAIL " << label << " actual=";
            for (size_t i = 0; i < std::min<size_t>(8, value.data.size()); i++) report << value.data[i] << ',';
            report << " expected=";
            if (loaded) {
                for (size_t i = 0; i < std::min<size_t>(8, expected.size()); i++) report << expected[i] << ',';
            } else {
                report << "unavailable";
            }
            report << "\n";
        }
        report.flush();
    };
    auto checkBank = [&](const FTensor &value, const std::string &path,
                         const std::string &label, std::ofstream &report) {
        std::vector<float> expected(value.data.size());
        if (!ReadFile(path, expected.data(), expected.size() * sizeof(float))) {
            violations++;
            report << "CHECK_BANK " << label << " read_error=1\n";
            return;
        }
        int different = 0;
        double maxAbs = 0;
        size_t first = 0;
        for (size_t i = 0; i < value.data.size(); i++) {
            uint32_t actualBits = 0, expectedBits = 0;
            memcpy(&actualBits, &value.data[i], sizeof(float));
            memcpy(&expectedBits, &expected[i], sizeof(float));
            if (actualBits != expectedBits) {
                if (different == 0) first = i;
                different++;
            }
            maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(value.data[i]) - expected[i]));
        }
        violations += different != 0 ? 1 : 0;
        report << "CHECK_BANK " << label << " different_bits=" << different
               << " total=" << value.data.size() << " max_abs=" << maxAbs;
        if (different != 0) {
            report << " first_index=" << first << " actual=" << value.data[first]
                   << " expected=" << expected[first];
        }
        report << "\n";
        report.flush();
    };
    try {
        ModelGuard encoder, maskPrompt, track, memB, memS;
        std::string err;
        const std::string models = root + "/models/";
        std::ifstream modeInput(models + "native_mode.txt");
        std::string mode;
        std::getline(modeInput, mode);
        while (!mode.empty() && (mode.back() == '\r' || mode.back() == '\n' ||
                                 mode.back() == ' ' || mode.back() == '\t')) mode.pop_back();
        if (mode != "C0" && mode != "C2") return "ERR native_mode.txt must contain C0 or C2";
        const bool onlineMode = mode == "C2";
        const bool captureA1 = FileExists(models + "mvp03_a1_capture.txt");
        const bool phaseC2 = FileExists(models + "phase_c2.txt") || captureA1;
        const int frameCount = phaseC2 ? LoadInteger(models + "native_frames.txt", 18) : 8;
        const int onlineStart = phaseC2 ? LoadInteger(models + "native_online_start.txt", 7) : 7;
        if (captureA1 && (!onlineMode || frameCount != 8 || onlineStart != 7)) {
            return "ERR invalid MVP-03-A.1 capture contract";
        }
        if (phaseC2 && !captureA1 && (frameCount != 18 || onlineStart != 7)) {
            return "ERR invalid Phase C.2 frame contract";
        }
        bool referenceInjection = false;
        const std::vector<std::pair<ModelGuard *, std::string>> shared = {
            {&encoder, "image_encoder.ms"}, {&maskPrompt, "mask_prompt.ms"},
            {&track, "samheads_track.ms"}, {&memB, "memenc_binarize.ms"},
            {&memS, "memenc_sigmoid.ms"},
        };
        std::ofstream report(root + "/video_report.txt");
        report << "BACKEND MindSpore Lite CPU FP32 threads=" << threads
               << " boundary=bundle-ready cold native clip; includes builds, graph scheduling, tensor transfer and glue; excludes JPEG decode/upload\n";
        for (const auto &item : shared) {
            double start = NowMs();
            if (!item.first->Load(models + item.second, threads, &err, "cpu")) {
                return "ERR " + item.second + " " + err;
            }
            report << "BUILD " << item.second << " ms=" << NowMs() - start << "\n";
        }
        std::vector<float> noObjPtr, tposEnc, projW, projB, maskmemPos, maskmemPosTok;
        auto loadConst = [&](const char *name, std::vector<float> *dst, size_t n) {
            dst->resize(n);
            return ReadFile(models + name, dst->data(), n * sizeof(float));
        };
        if (!loadConst("no_obj_ptr.bin", &noObjPtr, 256) ||
            !loadConst("const_maskmem_tpos_enc.bin", &tposEnc, 7 * 64) ||
            !loadConst("const_obj_ptr_tpos_proj_w.bin", &projW, 64 * 256) ||
            !loadConst("const_obj_ptr_tpos_proj_b.bin", &projB, 64) ||
            !loadConst("maskmem_pos_enc.bin", &maskmemPos, 64 * 4096)) {
            return "ERR video constants";
        }
        Tok64(maskmemPos, &maskmemPosTok);
        if (captureA1) {
            auto writeVector = [&](const std::string &name, const std::vector<float> &value) {
                std::ofstream out(root + "/" + name, std::ios::binary | std::ios::trunc);
                out.write(reinterpret_cast<const char *>(value.data()), value.size() * sizeof(float));
            };
            writeVector("diag_const_no_obj_ptr.bin", noObjPtr);
            writeVector("diag_const_maskmem_tpos_enc.bin", tposEnc);
            writeVector("diag_const_obj_ptr_tpos_proj_w.bin", projW);
            writeVector("diag_const_obj_ptr_tpos_proj_b.bin", projB);
            writeVector("diag_const_maskmem_pos_nchw.bin", maskmemPos);
            writeVector("diag_const_maskmem_pos_token.bin", maskmemPosTok);
        }
        std::vector<BankEntry> bank;
        std::vector<SmrEntry> fifo;
        for (int frame = 0; frame < frameCount; frame++) {
            const double frameStart = NowMs();
            const std::string fn = FrameName(frame);
            const bool online = onlineMode && frame >= onlineStart;
            report << "FRAME " << fn << " bank=" << bank.size() << " fifo=" << fifo.size() << "\n";
            FTensor image, fpn0, fpn1, fpn2, pos0, pos1, pos2;
            if (!LoadF32(root + "/inputs/" + fn + "/image.bin", &image, {1, 3, 1024, 1024})) {
                return "ERR load " + fn + " image";
            }
            double encoderMs = 0;
            {
                std::map<std::string, std::vector<char>> inputs{{"image", AsBytes(image)}};
                std::string e = FeedInputs(encoder.model(), inputs);
                OH_AI_TensorHandleArray outputs{};
                if (e.empty()) e = PredictTimed(encoder.model(), &outputs, &encoderMs);
                if (!e.empty()) return fn + " " + e;
                if (!GetOutF32(outputs, "fpn0", &fpn0) || !GetOutF32(outputs, "fpn1", &fpn1) ||
                    !GetOutF32(outputs, "fpn2", &fpn2) || !GetOutF32(outputs, "pos0", &pos0) ||
                    !GetOutF32(outputs, "pos1", &pos1) || !GetOutF32(outputs, "pos2", &pos2)) {
                    return fn + " ERR encoder outputs";
                }
            }
            FTensor maskHr, score, objPtr;
            double maOrPromptMs = 0, trackMs = 0;
            if (frame == 0) {
                FTensor maskBinary;
                if (!LoadF32(root + "/inputs/F00/mask_binary.bin", &maskBinary, {1, 1, 1024, 1024})) {
                    return "ERR F00 mask binary";
                }
                std::map<std::string, std::vector<char>> inputs{
                    {"backbone_features", AsBytes(fpn2)}, {"fpn0", AsBytes(fpn0)},
                    {"fpn1", AsBytes(fpn1)}, {"mask_binary", AsBytes(maskBinary)},
                };
                std::string e = FeedInputs(maskPrompt.model(), inputs);
                OH_AI_TensorHandleArray outputs{};
                if (e.empty()) e = PredictTimed(maskPrompt.model(), &outputs, &maOrPromptMs);
                if (!e.empty()) return "F00 " + e;
                FTensor highMask, ious;
                if (!GetOutF32(outputs, "high_res_masks", &highMask) ||
                    !GetOutF32(outputs, "ious", &ious) || !GetOutF32(outputs, "obj_ptr", &objPtr) ||
                    !GetOutF32(outputs, "object_score_logits", &score)) return "ERR F00 prompt outputs";
                maskHr = highMask;
                maskHr.shape = {1, 1, 1024, 1024};
                checkFloat(maskHr, root + "/inputs/F00/mask_logits.bin", "F00 mask_logits", report);
                checkFloat(score, root + "/inputs/F00/object_score_logits.bin", "F00 object_score", report);
                checkFloat(objPtr, root + "/inputs/F00/obj_ptr.bin", "F00 obj_ptr", report);
            } else {
                FTensor curr, currPos;
                TokensFromNchw(fpn2, &curr);
                TokensFromNchw(pos2, &currPos);
                checkFloat(curr, root + "/inputs/" + fn + "/encoder_curr.bin", fn + " encoder_curr", report);
                checkFloat(currPos, root + "/inputs/" + fn + "/encoder_curr_pos.bin", fn + " encoder_curr_pos", report);
                std::map<std::string, std::vector<char>> inputs{
                    {"curr", AsBytes(curr)}, {"curr_pos", AsBytes(currPos)},
                };
                std::vector<FTensor> memories(4), memoryPositions(4);
                for (int layer = 0; layer < 4; layer++) {
                    BuildVideoMemory(frame, layer, bank, fifo, maskmemPosTok, tposEnc, projW, projB,
                                     &memories[layer], &memoryPositions[layer]);
                    if (captureA1) {
                        const std::string suffix = std::to_string(layer) + ".bin";
                        WriteF32(root + "/diag_" + fn + "_build_memory" + suffix, memories[layer]);
                        WriteF32(root + "/diag_" + fn + "_build_memory_pos" + suffix, memoryPositions[layer]);
                    }
                    checkFloat(memories[layer], root + "/models/" + fn + "/ref_memory" + std::to_string(layer) + ".bin",
                               fn + " memory" + std::to_string(layer), report);
                    checkFloat(memoryPositions[layer], root + "/models/" + fn + "/ref_memory_pos" + std::to_string(layer) + ".bin",
                               fn + " memory_pos" + std::to_string(layer), report);
                    const std::string injection = root + "/models/" + fn + "/inject_memory" + std::to_string(layer) + ".bin";
                    if (FileExists(injection)) {
                        FTensor frozen;
                        if (!LoadF32(injection, &frozen, memories[layer].shape)) return fn + " ERR injected memory";
                        memories[layer] = std::move(frozen);
                        referenceInjection = true;
                        report << "REFERENCE_INJECTION " << fn << " memory" << layer << " diagnostic_only=1\n";
                    }
                    inputs["memory" + std::to_string(layer)] = AsBytes(memories[layer]);
                    inputs["memory_pos" + std::to_string(layer)] = AsBytes(memoryPositions[layer]);
                }
                ModelGuard ma;
                double buildStart = NowMs();
                if (!ma.Load(models + fn + ".ms", threads, &err, "cpu")) return fn + " ERR " + err;
                report << "BUILD " << fn << ".ms ms=" << NowMs() - buildStart << "\n";
                std::string e = FeedInputs(ma.model(), inputs);
                OH_AI_TensorHandleArray outputs{};
                if (e.empty()) e = PredictTimed(ma.model(), &outputs, &maOrPromptMs);
                if (!e.empty()) return fn + " " + e;
                FTensor maOutput;
                if (!GetOutF32(outputs, "output", &maOutput)) return fn + " ERR MA output";
                if (phaseC2 && !AllFinite(maOutput)) return fn + " ERR nonfinite MA output";
                checkFloat(maOutput, root + "/models/" + fn + "/ref_0.bin", fn + " MA", report);
                if (online) {
                    for (int layer = 0; layer < 4; layer++) {
                        IntTensor ids;
                        std::string name = "block_ids" + std::to_string(layer);
                        if (!GetOutI64(outputs, name, &ids)) return fn + " ERR " + name;
                        if (phaseC2 && !ValidIdContract(ids, 128, 255)) return fn + " ERR Block ID contract";
                        checkIds(ids, root + "/models/" + fn + "/ref_" + std::to_string(1 + layer) + ".bin",
                                 fn + " " + name, report);
                        if (phaseC2 || frame == 7) WriteI64(root + "/diag_" + fn + "_" + name + ".bin", ids);
                        if (phaseC2) {
                            FTensor scores;
                            const std::string scoreName = "block_scores" + std::to_string(layer);
                            if (!GetOutF32(outputs, scoreName, &scores) || scores.data.size() != 256 ||
                                !AllFinite(scores)) return fn + " ERR " + scoreName;
                            checkFloat(scores, root + "/models/" + fn + "/ref_" + std::to_string(13 + layer) + ".bin",
                                       fn + " " + scoreName, report);
                            WriteF32(root + "/diag_" + fn + "_" + scoreName + ".bin", scores);
                        }
                    }
                }
                if (frame >= 2) {
                    SmrEntry entry;
                    entry.frame = frame;
                    const int base = online ? 5 : 1;
                    for (int layer = 0; layer < 4; layer++) {
                        IntTensor ids;
                        std::string name = "smr_token_ids" + std::to_string(layer);
                        if (!GetOutI64(outputs, name, &ids) || ids.data.size() != 204) return fn + " ERR " + name;
                        if (phaseC2 && !ValidIdContract(ids, 204, 4095)) return fn + " ERR SMR ID contract";
                        checkIds(ids, root + "/models/" + fn + "/ref_" + std::to_string(base + layer) + ".bin",
                                 fn + " " + name, report);
                        if (phaseC2 || frame == 7) WriteI64(root + "/diag_" + fn + "_" + name + ".bin", ids);
                        entry.ids[layer] = std::move(ids.data);
                        if (phaseC2 || frame == 7) {
                            FTensor mass;
                            const std::string massName = "smr_mass" + std::to_string(layer);
                            if (!GetOutF32(outputs, massName, &mass) || mass.data.size() != 4096 ||
                                (phaseC2 && !AllFinite(mass))) {
                                return fn + " ERR diagnostic " + massName;
                            }
                            const int massBase = online ? 9 : 5;
                            checkFloat(mass, root + "/models/" + fn + "/ref_" + std::to_string(massBase + layer) + ".bin",
                                       fn + " " + massName, report);
                            WriteF32(root + "/diag_" + fn + "_" + massName + ".bin", mass);
                        }
                    }
                    fifo.push_back(std::move(entry));
                    if (fifo.size() > 5) fifo.erase(fifo.begin());
                }
                FTensor backbone;
                NchwFromTokens(maOutput, &backbone);
                std::map<std::string, std::vector<char>> trackInputs{
                    {"backbone_features", AsBytes(backbone)}, {"fpn0", AsBytes(fpn0)}, {"fpn1", AsBytes(fpn1)},
                };
                e = FeedInputs(track.model(), trackInputs);
                OH_AI_TensorHandleArray trackOutputs{};
                if (e.empty()) e = PredictTimed(track.model(), &trackOutputs, &trackMs);
                if (!e.empty()) return fn + " " + e;
                FTensor lowMulti, highMulti, ious, lowMask, highMask;
                if (!GetOutF32(trackOutputs, "low_res_multimasks", &lowMulti) ||
                    !GetOutF32(trackOutputs, "high_res_multimasks", &highMulti) ||
                    !GetOutF32(trackOutputs, "ious", &ious) || !GetOutF32(trackOutputs, "low_res_masks", &lowMask) ||
                    !GetOutF32(trackOutputs, "high_res_masks", &highMask) || !GetOutF32(trackOutputs, "obj_ptr", &objPtr) ||
                    !GetOutF32(trackOutputs, "object_score_logits", &score)) return fn + " ERR track outputs";
                int best = 0;
                for (size_t i = 1; i < ious.data.size(); i++) if (ious.data[i] > ious.data[best]) best = static_cast<int>(i);
                maskHr.shape = {1, 1, 1024, 1024};
                maskHr.data.assign(highMulti.data.begin() + static_cast<size_t>(best) * 1024 * 1024,
                                   highMulti.data.begin() + static_cast<size_t>(best + 1) * 1024 * 1024);
                checkFloat(maskHr, root + "/inputs/" + fn + "/mask_logits.bin", fn + " mask_logits", report);
                checkFloat(score, root + "/inputs/" + fn + "/object_score_logits.bin", fn + " object_score", report);
            }
            if (captureA1) {
                if (objPtr.data.size() != 256 || score.data.empty() || !AllFinite(objPtr)) {
                    return fn + " ERR invalid raw object pointer";
                }
                WriteF32(root + "/diag_" + fn + "_raw_obj_ptr.bin", objPtr);
            }
            if (phaseC2) {
                if (!AllFinite(maskHr) || !AllFinite(score) || !AllFinite(fpn2)) {
                    return fn + " ERR nonfinite prediction or encoder feature";
                }
                WriteF32(root + "/diag_" + fn + "_mask_logits.bin", maskHr);
                WriteF32(root + "/diag_" + fn + "_object_score.bin", score);
            }
            ModelGuard &memoryModel = frame == 0 ? memB : memS;
            double memoryMs = 0;
            std::map<std::string, std::vector<char>> memoryInputs{
                {"pix_feat", AsBytes(fpn2)}, {"pred_masks_high_res", AsBytes(maskHr)},
                {"object_score_logits", AsBytes(score)},
            };
            std::string e = FeedInputs(memoryModel.model(), memoryInputs);
            OH_AI_TensorHandleArray memoryOutputs{};
            if (e.empty()) e = PredictTimed(memoryModel.model(), &memoryOutputs, &memoryMs);
            if (!e.empty()) return fn + " " + e;
            FTensor memoryFeature;
            if (!GetOutF32(memoryOutputs, "maskmem_features", &memoryFeature)) return fn + " ERR memory feature";
            if (phaseC2 && !AllFinite(memoryFeature)) return fn + " ERR nonfinite Memory Encoder output";
            WriteF32(root + "/diag_" + fn + "_memory_encoder.bin", memoryFeature);
            checkFloat(memoryFeature, root + "/inputs/" + fn + "/memory_encoder.bin", fn + " memory_encoder", report);
            const std::string frozenPixPath = root + "/inputs/" + fn + "/diag_pix_feat.bin";
            if (FileExists(frozenPixPath)) {
                if (frame == 0) {
                    WriteF32(root + "/diag_F00_causal_pix_feat.bin", fpn2);
                    WriteF32(root + "/diag_F00_causal_mask.bin", maskHr);
                    WriteF32(root + "/diag_F00_causal_score.bin", score);
                }
                FTensor frozenPix, frozenMask, frozenScore;
                if (!LoadF32(frozenPixPath, &frozenPix, fpn2.shape) ||
                    !LoadF32(root + "/inputs/" + fn + "/diag_mask.bin", &frozenMask, maskHr.shape) ||
                    !LoadF32(root + "/inputs/" + fn + "/diag_score.bin", &frozenScore, score.shape)) {
                    return fn + " ERR frozen same-input diagnostic tensors";
                }
                std::map<std::string, std::vector<char>> frozenInputs{
                    {"pix_feat", AsBytes(frozenPix)}, {"pred_masks_high_res", AsBytes(frozenMask)},
                    {"object_score_logits", AsBytes(frozenScore)},
                };
                std::string frozenError = FeedInputs(memoryModel.model(), frozenInputs);
                OH_AI_TensorHandleArray frozenOutputs{};
                double frozenMs = 0;
                if (frozenError.empty()) frozenError = PredictTimed(memoryModel.model(), &frozenOutputs, &frozenMs);
                if (!frozenError.empty()) return fn + " frozen same-input diagnostic " + frozenError;
                FTensor frozenFeature;
                if (!GetOutF32(frozenOutputs, "maskmem_features", &frozenFeature)) {
                    return fn + " ERR frozen same-input diagnostic output";
                }
                WriteF32(root + "/diag_" + fn + "_frozen_memory_encoder.bin", frozenFeature);
                checkFloat(frozenFeature, root + "/inputs/" + fn + "/memory_encoder.bin",
                           fn + " frozen_same_input_memory_encoder", report);
                report << "DIAGNOSTIC " << fn
                       << " frozen_same_input_memory_encoder affects_causal_state=0 final_acceptance_eligible=0\n";
            }
            const std::string memoryInjection = root + "/inputs/" + fn + "/inject_memory_encoder.bin";
            if (FileExists(memoryInjection)) {
                FTensor frozen;
                if (!LoadF32(memoryInjection, &frozen, memoryFeature.shape) ||
                    frozen.data.size() != memoryFeature.data.size()) return fn + " ERR injected memory encoder";
                memoryFeature = std::move(frozen);
                referenceInjection = true;
                report << "REFERENCE_INJECTION " << fn << " memory_encoder diagnostic_only=1\n";
            }
            FTensor rounded = memoryFeature;
            for (float &value : rounded.data) value = BF16Round(value);
            if (phaseC2) WriteF32(root + "/diag_" + fn + "_memory_bank.bin", rounded);
            checkBank(rounded, root + "/inputs/" + fn + "/memory_bank.bin", fn + " memory_bank", report);
            BankEntry entry;
            entry.frame = frame;
            entry.isCond = frame == 0;
            Tok64(rounded.data, &entry.feat);
            entry.ptr = objPtr.data;
            if (score.data[0] <= 0) entry.ptr = noObjPtr;
            if (captureA1) {
                const std::vector<float> &expectedPtr = score.data[0] <= 0 ? noObjPtr : objPtr.data;
                if (entry.ptr.size() != 256 || expectedPtr.size() != 256 ||
                    memcmp(entry.ptr.data(), expectedPtr.data(), 256 * sizeof(float)) != 0) {
                    return fn + " ERR effective bank pointer mismatch";
                }
                FTensor effectivePtr;
                effectivePtr.shape = objPtr.shape;
                effectivePtr.data = entry.ptr;
                WriteF32(root + "/diag_" + fn + "_bank_entry_ptr.bin", effectivePtr);
                report << "POINTER " << fn << " source="
                       << (score.data[0] <= 0 ? "no_obj_ptr" : "raw_obj_ptr")
                       << " elements=256 exact=1\n";
            }
            bank.push_back(std::move(entry));
            double frameWall = NowMs() - frameStart;
            csv << frame << ',' << encoderMs << ',' << maOrPromptMs << ',' << trackMs << ','
                << memoryMs << ',' << frameWall << '\n';
            csv.flush();
            report << "FRAME_END " << fn << " wall_ms=" << frameWall << " violations=" << violations << "\n";
            report.flush();
        }
        double total = NowMs() - clipStart;
        if (phaseC2) {
            const bool structuralPass = !referenceInjection;
            report << "PHASE_C2_VIDEO_" << (structuralPass ? "PASS" : "FAIL")
                   << " frames=" << frameCount << " diagnostic_failures=" << violations
                   << " clip_wall_ms=" << total << " mode=" << mode
                   << " reference_injection=" << (referenceInjection ? 1 : 0)
                   << " capture_a1=" << (captureA1 ? 1 : 0) << " b2_enabled=0\n";
            csv.close();
            return structuralPass ? "PHASE_C2_VIDEO_PASS frames=" + std::to_string(frameCount)
                                  : "PHASE_C2_VIDEO_FAIL";
        }
        const bool accepted = violations == 0 && !referenceInjection;
        report << "PHASE_C_VIDEO_SMOKE_" << (accepted ? "PASS" : "FAIL")
               << " frames=8 violations=" << violations << " clip_wall_ms=" << total
               << " mode=" << mode << " reference_injection=" << (referenceInjection ? 1 : 0) << "\n";
        csv.close();
        return accepted ? "PHASE_C_VIDEO_SMOKE_PASS frames=8" : "PHASE_C_VIDEO_SMOKE_FAIL";
    } catch (const std::exception &e) {
        return std::string("ERR Phase C video exception: ") + e.what();
    }
}

}  // namespace sam2
