#include <mindspore/context.h>
#include <mindspore/model.h>
#include <mindspore/tensor.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {
double NowMs() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Spec { std::string file; std::string dtype; std::vector<int64_t> shape; };

bool ReadCase(const std::string& dir, std::map<std::string, Spec>* specs) {
    std::ifstream input(dir + "/case.txt");
    if (!input) return false;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) continue;
        std::istringstream stream(line);
        std::string tag, key, dtype;
        int rank = 0;
        stream >> tag;
        if (tag != "tensor") continue;
        stream >> key >> dtype >> rank;
        Spec spec; spec.dtype = dtype;
        for (int i = 0; i < rank; ++i) { int64_t dim; stream >> dim; spec.shape.push_back(dim); }
        stream >> spec.file;
        (*specs)[key] = spec;
    }
    return !specs->empty();
}

bool ReadFile(const std::string& path, void* data, size_t bytes) {
    std::ifstream input(path, std::ios::binary);
    return input && input.read(static_cast<char*>(data), bytes).gcount() == static_cast<std::streamsize>(bytes);
}

void Rss(const char* stage) {
    std::ifstream input("/proc/self/status");
    std::string line; long rss = -1, hwm = -1;
    while (std::getline(input, line)) {
        if (line.rfind("VmRSS:", 0) == 0) rss = std::strtol(line.c_str() + 6, nullptr, 10);
        if (line.rfind("VmHWM:", 0) == 0) hwm = std::strtol(line.c_str() + 6, nullptr, 10);
    }
    std::printf("RSS stage=%s vmrss_kb=%ld vmhwm_kb=%ld\n", stage, rss, hwm);
}
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc != 8) {
        std::fprintf(stderr, "usage: mvp05_cpu model.ms case_dir output.csv output.bin warmup samples threads\n");
        return 2;
    }
    const std::string model_path = argv[1], case_dir = argv[2], csv_path = argv[3], output_path = argv[4];
    const int warmup = std::atoi(argv[5]), samples = std::atoi(argv[6]), threads = std::atoi(argv[7]);
    if (warmup < 0 || samples <= 0 || threads <= 0) return 2;
    std::map<std::string, Spec> specs;
    if (!ReadCase(case_dir, &specs)) { std::puts("ERROR case.txt"); return 3; }
    OH_AI_ContextHandle context = OH_AI_ContextCreate();
    if (!context) return 4;
    OH_AI_ContextSetThreadNum(context, threads);
    OH_AI_DeviceInfoHandle cpu = OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_CPU);
    if (!cpu) return 5;
    OH_AI_DeviceInfoSetEnableFP16(cpu, false);
    OH_AI_ContextAddDeviceInfo(context, cpu);
    OH_AI_ModelHandle model = OH_AI_ModelCreate();
    if (!model) return 6;
    double start = NowMs();
    OH_AI_Status status = OH_AI_ModelBuildFromFile(model, model_path.c_str(), OH_AI_MODELTYPE_MINDIR, context);
    std::printf("BUILD backend=CPU fp16=false threads=%d status=%d ms=%.3f\n", threads, int(status), NowMs() - start);
    if (status != OH_AI_STATUS_SUCCESS) return 7;
    Rss("after_build");
    auto inputs = OH_AI_ModelGetInputs(model);
    auto load_inputs = [&](const std::string& prefix, bool describe) {
        for (size_t i = 0; i < inputs.handle_num; ++i) {
            auto tensor = inputs.handle_list[i];
            std::string name = OH_AI_TensorGetName(tensor);
            auto found = specs.find("in_" + name);
            if (found == specs.end()) { std::printf("ERROR missing input %s\n", name.c_str()); return false; }
            size_t bytes = OH_AI_TensorGetDataSize(tensor);
            if (describe) {
                size_t shape_num = 0; const int64_t* shape = OH_AI_TensorGetShape(tensor, &shape_num);
                std::printf("INPUT index=%zu name=%s dtype=%d bytes=%zu shape=", i, name.c_str(), int(OH_AI_TensorGetDataType(tensor)), bytes);
                for (size_t j = 0; j < shape_num; ++j) std::printf("%lld,", static_cast<long long>(shape[j]));
                std::printf("\n");
            }
            void* data = OH_AI_TensorGetMutableData(tensor);
            if (!data) {
                std::printf("ERROR input_load prefix=%s name=%s\n", prefix.c_str(), name.c_str()); return false;
            }
            if (name.rfind("block_ids", 0) == 0) {
                if (found->second.dtype != "int64") {
                    std::printf("ERROR source_id_dtype name=%s dtype=%s\n", name.c_str(), found->second.dtype.c_str());
                    return false;
                }
                const auto runtime_dtype = OH_AI_TensorGetDataType(tensor);
                const bool runtime_int64 = runtime_dtype == OH_AI_DATATYPE_NUMBERTYPE_INT64 && bytes == 128 * sizeof(int64_t);
                const bool runtime_int32 = runtime_dtype == OH_AI_DATATYPE_NUMBERTYPE_INT32 && bytes == 128 * sizeof(int32_t);
                if (!runtime_int64 && !runtime_int32) {
                    std::printf("ERROR runtime_id_dtype name=%s dtype=%d bytes=%zu\n", name.c_str(), int(runtime_dtype), bytes);
                    return false;
                }
                std::vector<int64_t> source_ids(128);
                if (!ReadFile(case_dir + "/" + prefix + found->second.file, source_ids.data(), 128 * sizeof(int64_t))) {
                    std::printf("ERROR input_load prefix=%s name=%s source_bytes=1024\n", prefix.c_str(), name.c_str());
                    return false;
                }
                bool valid = true;
                for (size_t j = 0; j < 128; ++j) {
                    if (source_ids[j] < 0 || source_ids[j] >= 256) valid = false;
                    for (size_t k = 0; k < j; ++k) if (source_ids[j] == source_ids[k]) valid = false;
                }
                std::printf("RUNTIME_ID_CONTRACT input=%s source_dtype=int64 runtime_dtype=%s count=128 unique=%d range=0_255 order=block_major\n",
                            name.c_str(), runtime_int64 ? "int64" : "int32", valid ? 1 : 0);
                if (!valid) return false;
                if (runtime_int64) {
                    std::memcpy(data, source_ids.data(), bytes);
                } else {
                    int32_t* runtime_ids = static_cast<int32_t*>(data);
                    for (size_t j = 0; j < 128; ++j) runtime_ids[j] = static_cast<int32_t>(source_ids[j]);
                }
                continue;
            }
            if (!ReadFile(case_dir + "/" + prefix + found->second.file, data, bytes)) {
                std::printf("ERROR input_load prefix=%s name=%s\n", prefix.c_str(), name.c_str()); return false;
            }
        }
        return true;
    };
    if (!load_inputs("", true)) return 8;
    auto outputs = OH_AI_ModelGetOutputs(model);
    auto compare_outputs = [&](const std::string& reference_prefix, const std::string& phase,
                               bool save_output, std::vector<float>* observed) {
        int result = 0;
        for (size_t i = 0; i < outputs.handle_num; ++i) {
            auto tensor = outputs.handle_list[i];
            size_t bytes = OH_AI_TensorGetDataSize(tensor);
            const float* values = static_cast<const float*>(OH_AI_TensorGetData(tensor));
            if (!values || OH_AI_TensorGetDataType(tensor) != OH_AI_DATATYPE_NUMBERTYPE_FLOAT32) { result = 11; continue; }
            if (observed && i == 0) observed->assign(values, values + bytes / sizeof(float));
            if (save_output && i == 0) {
                std::ofstream output(output_path, std::ios::binary);
                if (!output.write(reinterpret_cast<const char*>(values), bytes)) result = 12;
            }
            std::string name = OH_AI_TensorGetName(tensor);
            auto found = specs.find("out_" + name);
            if (found == specs.end() && outputs.handle_num == 1) {
                for (auto it = specs.begin(); it != specs.end(); ++it) if (it->first.rfind("out_", 0) == 0) { found = it; break; }
            }
            if (found == specs.end()) { std::printf("ERROR golden output %s\n", name.c_str()); result = 13; continue; }
            std::vector<float> golden(bytes / sizeof(float));
            if (!ReadFile(case_dir + "/" + reference_prefix + found->second.file, golden.data(), bytes)) { result = 14; continue; }
            size_t violations = 0, nonfinite = 0; double max_abs = 0.0, diff2 = 0.0, ref2 = 0.0;
            for (size_t j = 0; j < golden.size(); ++j) {
                if (!std::isfinite(values[j]) || !std::isfinite(golden[j])) { ++nonfinite; continue; }
                double diff = std::fabs(double(values[j]) - golden[j]);
                max_abs = std::max(max_abs, diff); diff2 += diff * diff; ref2 += double(golden[j]) * golden[j];
                if (diff > 1e-4 + 1e-4 * std::fabs(double(golden[j]))) ++violations;
            }
            double relative_l2 = ref2 > 0 ? std::sqrt(diff2 / ref2) : 0.0;
            std::printf("COMPARE phase=%s output=%s max_abs=%.9g relative_l2=%.9g violations=%zu total=%zu nonfinite=%zu atol=1e-4 rtol=1e-4\n",
                        phase.c_str(), name.c_str(), max_abs, relative_l2, violations, golden.size(), nonfinite);
            if (violations || nonfinite) result = 15;
        }
        return result;
    };
    auto predict = [&](const std::string& phase) {
        start = NowMs();
        status = OH_AI_ModelPredict(model, inputs, &outputs, nullptr, nullptr);
        std::printf("PREFLIGHT phase=%s status=%d ms=%.3f\n", phase.c_str(), int(status), NowMs() - start);
        return status == OH_AI_STATUS_SUCCESS;
    };
    std::vector<float> primary_output, alternate_output;
    if (!predict("primary")) return 16;
    int validation = compare_outputs("", "primary", false, &primary_output);
    if (validation != 0) return validation;
    std::ifstream alternate_reference(case_dir + "/alternate_ref_output_0.bin", std::ios::binary);
    const bool dynamic_required = alternate_reference.good();
    alternate_reference.close();
    if (dynamic_required) {
        if (!load_inputs("alternate_", false) || !predict("alternate")) return 17;
        validation = compare_outputs("alternate_", "alternate", false, &alternate_output);
        if (validation != 0) return validation;
        if (!load_inputs("", false) || !predict("primary_restored")) return 18;
        validation = compare_outputs("", "primary_restored", false, nullptr);
        if (validation != 0) return validation;
        bool different = primary_output.size() == alternate_output.size() && !primary_output.empty();
        bool any_difference = false;
        for (size_t i = 0; different && i < primary_output.size(); ++i) {
            if (primary_output[i] != alternate_output[i]) { any_difference = true; break; }
        }
        std::printf("DYNAMIC_ID_CHECK same_build=1 sequence=primary_alternate_primary primary_alternate_output_different=%d restored_primary_pass=1\n",
                    (different && any_difference) ? 1 : 0);
        if (!different || !any_difference) return 19;
    } else {
        std::printf("DYNAMIC_ID_CHECK required=0 same_build=1 sequence=primary\n");
    }
    Rss("after_preflight");
    std::ofstream csv(csv_path, std::ios::trunc);
    csv << "phase,iteration,ms\n";
    int exit_code = 0;
    for (int iteration = 0; iteration < warmup + samples; ++iteration) {
        const bool formal = iteration >= warmup;
        const int index = formal ? iteration - warmup : iteration;
        start = NowMs();
        status = OH_AI_ModelPredict(model, inputs, &outputs, nullptr, nullptr);
        const double elapsed = NowMs() - start;
        std::printf("SAMPLE phase=%s iteration=%d status=%d ms=%.3f\n", formal ? "formal" : "warmup", index, int(status), elapsed);
        csv << (formal ? "formal" : "warmup") << ',' << index << ',' << elapsed << '\n';
        csv.flush();
        if (status != OH_AI_STATUS_SUCCESS) { exit_code = 10; break; }
        if (iteration == 0) Rss("after_first_timed_predict");
    }
    csv.close();
    if (exit_code == 0) exit_code = compare_outputs("", "formal_final", true, nullptr);
    Rss("after_samples");
    std::printf("HARDWARE_EXECUTION backend=CPU scope=ModelPredict excludes_input_load_build_and_dynamic_preflight includes_exported_graph_ops exit_code=%d\n", exit_code);
    OH_AI_ModelDestroy(&model); OH_AI_ContextDestroy(&context);
    return exit_code;
}
