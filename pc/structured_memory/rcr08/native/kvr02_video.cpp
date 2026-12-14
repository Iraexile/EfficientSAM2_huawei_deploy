// KVR-02 native causal video orchestration: R0/R1/R4 online variants over a
// variable-length video. Reuses the validated mslite_runner CPU/FP32 helpers
// and the frozen mvp03a memory semantics; only the F7+ MA stage is replaced by
// the KVR split-input graphs with per-shape caching.
//
// Run contract:
//   root      bundle directory (models/, inputs/, spot/)
//   mode      R0 | R1 | R4
//   kind      profile (no diagnostic outputs) | precheck (diagnostic outputs)
//   frames    total video frames (50..99)
//   diag      write diagnostic bins for PC-side comparison
// Timing columns are appended at the end of each frame row; per-shape graph
// builds are reported once in the report log.
#include <map>
#include <memory>
#include <stdexcept>

#include "mslite_runner.cpp"
#include "kvr02_memory.hpp"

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

void EnvironmentSnapshot(std::ofstream &report, const char *stage) {
    std::string line;
    long rss = -1, hwm = -1, threads = -1;
    std::ifstream status("/proc/self/status");
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) sscanf(line.c_str(), "VmRSS: %ld kB", &rss);
        if (line.rfind("VmHWM:", 0) == 0) sscanf(line.c_str(), "VmHWM: %ld kB", &hwm);
        if (line.rfind("Threads:", 0) == 0) sscanf(line.c_str(), "Threads: %ld", &threads);
    }
    report << "PROCESS stage=" << stage << " vmrss_kb=" << rss
           << " vmhwm_kb=" << hwm << " threads=" << threads << "\n";
    const char *temperaturePaths[] = {
        "/sys/class/thermal/thermal_zone0/temp",
        "/sys/class/thermal/thermal_zone1/temp",
        "/sys/devices/virtual/thermal/thermal_zone0/temp",
    };
    for (const char *temperaturePath : temperaturePaths) {
        std::ifstream temperature(temperaturePath);
        if (temperature && std::getline(temperature, line)) {
            report << "TEMP stage=" << stage << " path=" << temperaturePath << " value=" << line << "\n";
        }
    }
    for (int cpu = 0; cpu < 8; ++cpu) {
        char frequencyPath[128];
        snprintf(frequencyPath, sizeof(frequencyPath),
                 "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", cpu);
        std::ifstream frequency(frequencyPath);
        if (frequency && std::getline(frequency, line)) {
            report << "CPU_FREQ stage=" << stage << " cpu=" << cpu << " value=" << line << "\n";
        }
    }
    report.flush();
}

double NowMs() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

using mvp03a::SmrEntry;

std::string FrameName(int frame) {
    char value[8];
    snprintf(value, sizeof(value), "F%02d", frame);
    return value;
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

std::vector<int64_t> BlockTokens() {
    // 4x4 spatial blocks over the row-major 64x64 grid; identical to BLOCK_TOKENS.
    std::vector<int64_t> tokens(256 * 16);
    for (int block = 0; block < 256; ++block) {
        const int by = block / 16, bx = block % 16;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                tokens[block * 16 + r * 4 + c] =
                    static_cast<int64_t>((4 * by + r) * 64 + (4 * bx + c));
            }
        }
    }
    return tokens;
}

std::vector<char> AsBytesI32(const std::vector<int64_t> &value) {
    // This MS Lite build lowers ONNX INT64 Gather indices to INT32. All position
    // IDs are in [0,28671], so the conversion is exact and preserves graph semantics.
    std::vector<int32_t> converted;
    converted.reserve(value.size());
    for (int64_t item : value) {
        if (item < INT32_MIN || item > INT32_MAX) throw std::out_of_range("position ID exceeds INT32");
        converted.push_back(static_cast<int32_t>(item));
    }
    return std::vector<char>(reinterpret_cast<const char *>(converted.data()),
                             reinterpret_cast<const char *>(converted.data() + converted.size()));
}

}  // namespace

std::string RunKvr02Video(const std::string &root, int threads, const std::string &mode,
                          const std::string &kind, int frameCount, bool writeDiagnostics) {
    const double clipStart = NowMs();
    std::ofstream csv(root + "/samples.csv");
    csv << "frame,encoder_predict_ms,build_memory_ms,build_memory_l0_ms,build_memory_l1_ms,"
           "build_memory_l2_ms,build_memory_l3_ms,kvr_init_ms,kvr_cache_ms,ma_graph_load_ms,"
           "ma_or_prompt_predict_ms,ma_module_ms,track_predict_ms,memory_encoder_predict_ms,"
           "model_predict_ms,frame_wall_ms\n";
    std::ofstream report(root + "/video_report.txt");
    const bool diagnostic = kind == "precheck";
    if (mode != "R0" && mode != "R1" && mode != "R4" && mode != "E" && mode != "Q75" && mode != "Q50R1") return "ERR mode must be R0/R1/R4";
    if (kind != "profile" && kind != "precheck") return "ERR kind must be profile/precheck";
    if (frameCount < 8) return "ERR frame count below F7 control contract";
    const int onlineStart = 7;
    const bool needsCondK = mode == "R1" || mode == "R4";
    const std::vector<int64_t> blockTokens = BlockTokens();
    try {
        ModelGuard encoder, maskPrompt, track, memB, memS;
        std::string err;
        const std::string models = root + "/models/";
        const std::vector<std::pair<ModelGuard *, std::string>> shared = {
            {&encoder, "image_encoder.ms"}, {&maskPrompt, "mask_prompt.ms"},
            {&track, "samheads_track.ms"}, {&memB, "memenc_binarize.ms"},
            {&memS, "memenc_sigmoid.ms"},
        };
        report << "CONFIG kvr_mode=" << mode << " kind=" << kind
               << " frames=" << frameCount << " diagnostics=" << (writeDiagnostics ? 1 : 0) << "\n";
        EnvironmentSnapshot(report, "start");
        report << "BACKEND MindSpore Lite CPU FP32 threads=" << threads << "\n";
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
        const double initializationMs = NowMs() - clipStart;
        double framesWallMs = 0, onlineFramesWallMs = 0;
        report << "INITIALIZATION_MS " << initializationMs << "\n";
        std::vector<BankEntry> bank;
        std::vector<SmrEntry> fifo;
        // KVR per-shape graph cache; each shape is built at most once per run.
        std::map<int, std::unique_ptr<ModelGuard>> kvrGraphs;
        std::unique_ptr<ModelGuard> condKInit;
        std::map<std::string, FTensor> condK;      // R1/R4 merged Post-RoPE K [4096,256]
        std::map<std::string, FTensor> condV;      // R4 lazily built V cache [4096,256]
        std::map<std::string, FTensor> vValid;     // R4 valid flags [4096]
        for (int frame = 0; frame < frameCount; frame++) {
            const double frameStart = NowMs();
            const std::string fn = FrameName(frame);
            const bool online = frame >= onlineStart;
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
            double buildMemoryMs[4] = {0, 0, 0, 0};
            double buildMemoryTotalMs = 0, maGraphLoadMs = 0, maModuleMs = 0;
            double kvrInitMs = 0, kvrCacheMs = 0;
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
                if (writeDiagnostics) {
                    WriteF32(root + "/diag_F00_mask_logits.bin", maskHr);
                    WriteF32(root + "/diag_F00_object_score.bin", score);
                    WriteF32(root + "/diag_F00_obj_ptr.bin", objPtr);
                }
            } else {
                const double maModuleStart = NowMs();
                FTensor curr, currPos;
                TokensFromNchw(fpn2, &curr);
                TokensFromNchw(pos2, &currPos);
                if (writeDiagnostics && frame == 7) {
                    WriteF32(root + "/diag_F07_curr.bin", curr);
                    WriteF32(root + "/diag_F07_curr_pos.bin", currPos);
                }
                std::map<std::string, std::vector<char>> inputs{
                    {"curr", AsBytes(curr)}, {"curr_pos", AsBytes(currPos)},
                };
                OH_AI_TensorHandleArray outputs{};
                std::string e;
                FTensor maOutput;
                if (!online) {
                    // Legacy C0 graph with frozen full-memory semantics (F1-F6).
                    std::vector<FTensor> memories(4), memoryPositions(4);
                    for (int layer = 0; layer < 4; layer++) {
                        const double memoryStart = NowMs();
                        mvp03a::BuildVideoMemory(frame, layer, bank, fifo, maskmemPosTok,
                                                 tposEnc, projW, projB, &memories[layer],
                                                 &memoryPositions[layer], SinePE1D, true);
                        buildMemoryMs[layer] = NowMs() - memoryStart;
                        buildMemoryTotalMs += buildMemoryMs[layer];
                        inputs["memory" + std::to_string(layer)] = AsBytes(memories[layer]);
                        inputs["memory_pos" + std::to_string(layer)] =
                            AsBytes(memoryPositions[layer]);
                    }
                    ModelGuard ma;
                    double buildStart = NowMs();
                    if (!ma.Load(models + fn + ".ms", threads, &err, "cpu")) return fn + " ERR " + err;
                    maGraphLoadMs = NowMs() - buildStart;
                    report << "BUILD " << fn << ".ms ms=" << maGraphLoadMs << "\n";
                    e = FeedInputs(ma.model(), inputs);
                    if (e.empty()) e = PredictTimed(ma.model(), &outputs, &maOrPromptMs);
                    if (!e.empty()) return fn + " " + e;
                    if (!GetOutF32(outputs, "output", &maOutput)) return fn + " ERR MA output";
                    if (frame >= 2) {
                        SmrEntry entry;
                        entry.frame = frame;
                        for (int layer = 0; layer < 4; layer++) {
                            IntTensor ids;
                            std::string name = "smr_token_ids" + std::to_string(layer);
                            if (!GetOutI64(outputs, name, &ids) || ids.data.size() != 204) {
                                return fn + " ERR " + name;
                            }
                            if (!ValidIdContract(ids, 204, 4095)) return fn + " ERR SMR ID contract";
                            if (writeDiagnostics) WriteI64(root + "/diag_" + fn + "_" + name + ".bin", ids);
                            entry.ids[layer] = std::move(ids.data);
                        }
                        fifo.push_back(std::move(entry));
                        if (fifo.size() > 5) fifo.erase(fifo.begin());
                    }
                } else {
                    // KVR online frame: split cond/tail inputs per layer.
                    const int shapeIndex = std::min(frame, 16);
                    std::vector<FTensor> condRaw(4), condPos(4), tailRaw(4), tailPos(4);
                    std::vector<std::vector<int64_t>> tailIds(4);
                    for (int layer = 0; layer < 4; layer++) {
                        const double memoryStart = NowMs();
                        kvr02::BuildKvrMemory(frame, layer, bank, fifo, maskmemPosTok, tposEnc,
                                              projW, projB, &condRaw[layer], &condPos[layer],
                                              &tailRaw[layer], &tailPos[layer], &tailIds[layer],
                                              SinePE1D);
                        buildMemoryMs[layer] = NowMs() - memoryStart;
                        buildMemoryTotalMs += buildMemoryMs[layer];
                    }
                    if (writeDiagnostics && frame >= 7 && frame <= 16) {
                        WriteF32(root + "/diag_" + fn + "_cond_raw.bin", condRaw[0]);
                        WriteF32(root + "/diag_" + fn + "_cond_pos.bin", condPos[0]);
                        for (int layer = 0; layer < 4; layer++) {
                            WriteF32(root + "/diag_" + fn + "_tail_raw" + std::to_string(layer) + ".bin",
                                     tailRaw[layer]);
                            WriteF32(root + "/diag_" + fn + "_tail_pos" + std::to_string(layer) + ".bin",
                                     tailPos[layer]);
                            IntTensor ids{ {static_cast<int64_t>(tailIds[layer].size())}, tailIds[layer] };
                            WriteI64(root + "/diag_" + fn + "_tail_pos_ids" + std::to_string(layer) + ".bin",
                                     ids);
                        }
                    }
                    // One-time per-round condition K init (R1/R4) at F7.
                    if (needsCondK && frame == onlineStart) {
                        const double initStart = NowMs();
                        condKInit = std::make_unique<ModelGuard>();
                        if (!condKInit->Load(models + "kvr/cond_k_init/" + kind + ".ms", threads,
                                             &err, "cpu")) return fn + " ERR cond_k_init " + err;
                        std::map<std::string, std::vector<char>> initInputs{
                            {"cond_raw", AsBytes(condRaw[0])}, {"cond_pos", AsBytes(condPos[0])},
                        };
                        e = FeedInputs(condKInit->model(), initInputs);
                        OH_AI_TensorHandleArray initOutputs{};
                        double initPredict = 0;
                        if (e.empty()) e = PredictTimed(condKInit->model(), &initOutputs, &initPredict);
                        if (!e.empty()) return fn + " ERR cond_k_init predict " + e;
                        for (int layer = 0; layer < 4; layer++) {
                            FTensor value;
                            const std::string name = "cond_k" + std::to_string(layer);
                            if (!GetOutF32(initOutputs, name, &value) ||
                                value.data.size() != 4096 * 256 || !AllFinite(value)) {
                                return fn + " ERR cond_k_init " + name;
                            }
                            if (writeDiagnostics) {
                                WriteF32(root + "/diag_cond_k" + std::to_string(layer) + ".bin", value);
                            }
                            condK[name] = std::move(value);
                            if (mode == "R4") {
                                FTensor cache{{4096, 256}, std::vector<float>(4096 * 256, 0.0f)};
                                condV["cond_v" + std::to_string(layer)] = cache;
                                FTensor flags{{4096}, std::vector<float>(4096, 0.0f)};
                                vValid["v_valid" + std::to_string(layer)] = flags;
                            }
                        }
                        kvrInitMs = NowMs() - initStart;
                        report << "KVR_INIT cond_k_init build+predict ms=" << kvrInitMs << "\n";
                    }
                    ModelGuard *ma = nullptr;
                    auto found = kvrGraphs.find(shapeIndex);
                    if (found == kvrGraphs.end()) {
                        auto guard = std::make_unique<ModelGuard>();
                        double buildStart = NowMs();
                        const std::string path = models + "kvr/" + mode + "/" + kind +
                            "/S" + (shapeIndex < 10 ? "0" : "") + std::to_string(shapeIndex) + ".ms";
                        if (!guard->Load(path, threads, &err, "cpu")) return fn + " ERR " + path + " " + err;
                        maGraphLoadMs = NowMs() - buildStart;
                        report << "BUILD kvr S" << shapeIndex << " ms=" << maGraphLoadMs << "\n";
                        auto inserted = kvrGraphs.emplace(shapeIndex, std::move(guard));
                        ma = inserted.first->second.get();
                    } else {
                        ma = found->second.get();
                    }
                    for (int layer = 0; layer < 4; layer++) {
                        inputs["cond_raw" + std::to_string(layer)] = AsBytes(condRaw[layer]);
                        if (!needsCondK) {
                            inputs["cond_pos" + std::to_string(layer)] = AsBytes(condPos[layer]);
                        } else {
                            inputs["cond_k" + std::to_string(layer)] =
                                AsBytes(condK["cond_k" + std::to_string(layer)]);
                        }
                        if (mode == "R4") {
                            inputs["cond_v" + std::to_string(layer)] =
                                AsBytes(condV["cond_v" + std::to_string(layer)]);
                            inputs["v_valid" + std::to_string(layer)] =
                                AsBytes(vValid["v_valid" + std::to_string(layer)]);
                        }
                        inputs["tail_raw" + std::to_string(layer)] = AsBytes(tailRaw[layer]);
                        inputs["tail_pos" + std::to_string(layer)] = AsBytes(tailPos[layer]);
                        inputs["tail_pos_ids" + std::to_string(layer)] = AsBytesI32(tailIds[layer]);
                    }
                    e = FeedInputs(ma->model(), inputs);
                    if (e.empty()) e = PredictTimed(ma->model(), &outputs, &maOrPromptMs);
                    if (!e.empty()) return fn + " " + e;
                    if (!GetOutF32(outputs, "output", &maOutput)) return fn + " ERR MA output";
                    if (!AllFinite(maOutput)) return fn + " ERR nonfinite MA output";

                    // RCR08 control-only outputs; downstream final output is retained.
                    if (writeDiagnostics && frame == 7) {
                        for (int layer = 0; layer < 4; layer++) {
                            FTensor compact, restored;
                            const std::string cn = "compact_update_l" + std::to_string(layer);
                            const std::string rn = "restored_update_l" + std::to_string(layer);
                            if (GetOutF32(outputs, cn, &compact)) {
                                if (compact.data.size() != 2048*256 || !AllFinite(compact)) return fn + " ERR compact control";
                                if (!GetOutF32(outputs, rn, &restored) || restored.data.size() != 4096*256 || !AllFinite(restored)) return fn + " ERR restore control";
                                WriteF32(root + "/diag_F07_" + cn + ".bin", compact);
                                WriteF32(root + "/diag_F07_" + rn + ".bin", restored);
                                report << "COMPACT_R1 layer=" << layer << " rows=2048 channels=256 restored_rows=4096\n";
                            }
                        }
                    }

                    if (writeDiagnostics) WriteF32(root + "/diag_" + fn + "_ma_output.bin", maOutput);
                    SmrEntry entry;
                    entry.frame = frame;
                    std::vector<std::vector<int64_t>> selectedTokens(4);
                    for (int layer = 0; layer < 4; layer++) {
                        if (mode != "E") {
                        IntTensor blockIds;
                        const std::string blockName = "block_ids" + std::to_string(layer);
                        if (!GetOutI64(outputs, blockName, &blockIds)) return fn + " ERR " + blockName;
                        if (!ValidIdContract(blockIds, 128, 255)) return fn + " ERR Block ID contract";
                        if (writeDiagnostics) WriteI64(root + "/diag_" + fn + "_" + blockName + ".bin", blockIds);
                        // Reconstruct the sorted selected condition tokens for the R4 writeback.
                        std::vector<int64_t> tokens;
                        tokens.reserve(2048);
                        for (int64_t block : blockIds.data) {
                            for (int j = 0; j < 16; j++) tokens.push_back(blockTokens[block * 16 + j]);
                        }
                        std::sort(tokens.begin(), tokens.end());
                        selectedTokens[layer] = std::move(tokens);
                        }
                        IntTensor ids;
                        const std::string smrName = "smr_token_ids" + std::to_string(layer);
                        if (!GetOutI64(outputs, smrName, &ids) || ids.data.size() != 204) {
                            return fn + " ERR " + smrName;
                        }
                        if (!ValidIdContract(ids, 204, 4095)) return fn + " ERR SMR ID contract";
                        if (writeDiagnostics) WriteI64(root + "/diag_" + fn + "_" + smrName + ".bin", ids);
                        entry.ids[layer] = std::move(ids.data);
                        FTensor gap;
                        const std::string gapName = "smr_boundary_gap" + std::to_string(layer);
                        if (!GetOutF32(outputs, gapName, &gap) || gap.data.empty() ||
                            !AllFinite(gap)) return fn + " ERR " + gapName;
                        if (writeDiagnostics) WriteF32(root + "/diag_" + fn + "_" + gapName + ".bin", gap);
                        if (diagnostic && mode != "E") {
                            FTensor scores;
                            const std::string scoreName = "block_scores" + std::to_string(layer);
                            if (!GetOutF32(outputs, scoreName, &scores) || scores.data.size() != 256 ||
                                !AllFinite(scores)) return fn + " ERR " + scoreName;
                            if (writeDiagnostics) {
                                WriteF32(root + "/diag_" + fn + "_" + scoreName + ".bin", scores);
                            }
                            FTensor mass;
                            const std::string massName = "smr_mass" + std::to_string(layer);
                            if (!GetOutF32(outputs, massName, &mass) || mass.data.size() != 4096 ||
                                !AllFinite(mass)) return fn + " ERR " + massName;
                            if (writeDiagnostics) {
                                WriteF32(root + "/diag_" + fn + "_" + massName + ".bin", mass);
                            }
                        }
                    }
                    if (mode == "R4") {
                        const double cacheStart = NowMs();
                        for (int layer = 0; layer < 4; layer++) {
                            FTensor flags, values;
                            const std::string flagName = "v_miss_flags" + std::to_string(layer);
                            const std::string valueName = "v_miss_values" + std::to_string(layer);
                            if (!GetOutF32(outputs, flagName, &flags) || flags.data.size() != 2048 ||
                                !GetOutF32(outputs, valueName, &values) ||
                                values.data.size() != 2048 * 256) {
                                return fn + " ERR R4 miss outputs " + std::to_string(layer);
                            }
                            if (writeDiagnostics && frame >= 7 && frame <= 16) {
                                WriteF32(root + "/diag_" + fn + "_" + flagName + ".bin", flags);
                                WriteF32(root + "/diag_" + fn + "_" + valueName + ".bin", values);
                            }
                            FTensor &cache = condV["cond_v" + std::to_string(layer)];
                            FTensor &valid = vValid["v_valid" + std::to_string(layer)];
                            int misses = 0;
                            for (size_t i = 0; i < 2048; i++) {
                                if (flags.data[i] > 0.0f) {
                                    const int64_t token = selectedTokens[layer][i];
                                    memcpy(cache.data.data() + token * 256,
                                           values.data.data() + i * 256, 256 * sizeof(float));
                                    valid.data[token] = 1.0f;
                                    misses++;
                                }
                            }
                            report << "R4_CACHE " << fn << " layer=" << layer
                                   << " misses=" << misses << "\n";
                        }
                        kvrCacheMs = NowMs() - cacheStart;
                    }
                    fifo.push_back(std::move(entry));
                    if (fifo.size() > 5) fifo.erase(fifo.begin());
                }
                FTensor backbone;
                NchwFromTokens(maOutput, &backbone);
                // Include graph release in the full MA interval after copying outputs.
                kvrGraphs.clear();
                maModuleMs = NowMs() - maModuleStart;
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
                if (!AllFinite(maskHr) || !AllFinite(score)) return fn + " ERR nonfinite prediction";
                if (writeDiagnostics) {
                    WriteF32(root + "/diag_" + fn + "_mask_logits.bin", maskHr);
                    WriteF32(root + "/diag_" + fn + "_object_score.bin", score);
                }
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
            if (!AllFinite(memoryFeature)) return fn + " ERR nonfinite Memory Encoder output";
            if (writeDiagnostics) WriteF32(root + "/diag_" + fn + "_memory_encoder.bin", memoryFeature);
            FTensor rounded = memoryFeature;
            for (float &value : rounded.data) value = BF16Round(value);
            if (writeDiagnostics) WriteF32(root + "/diag_" + fn + "_memory_bank.bin", rounded);
            BankEntry entry;
            entry.frame = frame;
            entry.isCond = frame == 0;
            Tok64(rounded.data, &entry.feat);
            entry.ptr = objPtr.data;
            if (score.data[0] <= 0) entry.ptr = noObjPtr;
            if (writeDiagnostics) {
                WriteF32(root + "/diag_" + fn + "_raw_obj_ptr.bin", objPtr);
                FTensor effectivePtr;
                effectivePtr.shape = {256};
                effectivePtr.data = entry.ptr;
                WriteF32(root + "/diag_" + fn + "_bank_entry_ptr.bin", effectivePtr);
            }
            bank.push_back(std::move(entry));
            double frameWall = NowMs() - frameStart;
            // Quality evidence is written after the measured frame wall interval.
            if (!writeDiagnostics) WriteF32(root + "/diag_" + fn + "_mask_logits.bin", maskHr);
            // Phase C observation only, outside both measured intervals.
            // Hashes show state identity/divergence, not numerical error bounds.
            auto stateHash = [](const std::vector<float>& values) {
                uint64_t h = UINT64_C(14695981039346656037);
                const unsigned char* bytes = reinterpret_cast<const unsigned char*>(values.data());
                for (size_t i = 0; i < values.size() * sizeof(float); ++i) {
                    h ^= bytes[i]; h *= UINT64_C(1099511628211);
                }
                return h;
            };
            report << "STATE " << fn << " bank_fnv64=" << stateHash(bank.back().feat)
                   << " ptr_fnv64=" << stateHash(bank.back().ptr) << "\n";
            if (!fifo.empty() && fifo.back().frame == frame) {
                for (int layer = 0; layer < 4; ++layer) {
                    report << "FIFO_IDS " << fn << " layer=" << layer;
                    for (int64_t id : fifo.back().ids[layer]) report << ' ' << id;
                    report << "\n";
                }
            }
            const double modelPredictMs = encoderMs + maOrPromptMs + trackMs + memoryMs;
            framesWallMs += frameWall;
            if (frame >= onlineStart) onlineFramesWallMs += frameWall;
            csv << frame << ',' << encoderMs << ',' << buildMemoryTotalMs << ','
                << buildMemoryMs[0] << ',' << buildMemoryMs[1] << ',' << buildMemoryMs[2] << ','
                << buildMemoryMs[3] << ',' << kvrInitMs << ',' << kvrCacheMs << ',' << maGraphLoadMs << ','
                << maOrPromptMs << ',' << maModuleMs << ',' << trackMs << ',' << memoryMs << ','
                << modelPredictMs << ',' << frameWall << '\n';
            csv.flush();
            report << "FRAME_END " << fn << " wall_ms=" << frameWall << "\n";
            report.flush();
        }
        double total = NowMs() - clipStart;
        report << "TIMING_SUMMARY initialization_ms=" << initializationMs
               << " frames_wall_ms=" << framesWallMs
               << " online_frames_wall_ms=" << onlineFramesWallMs
               << " clip_wall_ms=" << total << "\n";
        EnvironmentSnapshot(report, "end");
        report << "KVR02_VIDEO_PASS frames=" << frameCount << " mode=" << mode
               << " kind=" << kind << " clip_wall_ms=" << total << "\n";
        csv.close();
        return "KVR02_VIDEO_PASS frames=" + std::to_string(frameCount) + " mode=" + mode;
    } catch (const std::exception &e) {
        return std::string("ERR KVR-02 video exception: ") + e.what();
    }
}

}  // namespace sam2
