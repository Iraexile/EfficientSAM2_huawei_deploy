#include <mindspore/context.h>
#include <mindspore/model.h>
#include <mindspore/tensor.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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
        std::string tag, key, dtype, file;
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
        std::fprintf(stderr, "usage: track_b_cpu model.ms case_dir output.csv output.bin warmup samples threads\n");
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
    for (size_t i = 0; i < inputs.handle_num; ++i) {
        auto tensor = inputs.handle_list[i];
        std::string name = OH_AI_TensorGetName(tensor);
        auto found = specs.find("in_" + name);
        if (found == specs.end()) { std::printf("ERROR missing input %s\n", name.c_str()); return 8; }
        size_t bytes = OH_AI_TensorGetDataSize(tensor);
        size_t shape_num = 0; const int64_t* shape = OH_AI_TensorGetShape(tensor, &shape_num);
        std::printf("INPUT index=%zu name=%s dtype=%d bytes=%zu shape=", i, name.c_str(), int(OH_AI_TensorGetDataType(tensor)), bytes);
        for (size_t j = 0; j < shape_num; ++j) std::printf("%lld,", static_cast<long long>(shape[j]));
        std::printf("\n");
        void* data = OH_AI_TensorGetMutableData(tensor);
        if (!data || !ReadFile(case_dir + "/" + found->second.file, data, bytes)) return 9;
    }
    auto outputs = OH_AI_ModelGetOutputs(model);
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
        if (iteration == 0) Rss("after_first_predict");
    }
    csv.close();
    if (exit_code == 0) {
        for (size_t i = 0; i < outputs.handle_num; ++i) {
            auto tensor = outputs.handle_list[i];
            size_t bytes = OH_AI_TensorGetDataSize(tensor);
            const float* values = static_cast<const float*>(OH_AI_TensorGetData(tensor));
            if (!values || OH_AI_TensorGetDataType(tensor) != OH_AI_DATATYPE_NUMBERTYPE_FLOAT32) { exit_code = 11; continue; }
            if (i == 0) {
                std::ofstream output(output_path, std::ios::binary);
                if (!output.write(reinterpret_cast<const char*>(values), bytes)) exit_code = 12;
            }
            std::string name = OH_AI_TensorGetName(tensor);
            auto found = specs.find("out_" + name);
            if (found == specs.end() && outputs.handle_num == 1) {
                for (auto it = specs.begin(); it != specs.end(); ++it) if (it->first.rfind("out_", 0) == 0) { found = it; break; }
            }
            if (found == specs.end()) { std::printf("ERROR golden output %s\n", name.c_str()); exit_code = 13; continue; }
            std::vector<float> golden(bytes / sizeof(float));
            if (!ReadFile(case_dir + "/" + found->second.file, golden.data(), bytes)) { exit_code = 14; continue; }
            size_t violations = 0, nonfinite = 0; double max_abs = 0.0, diff2 = 0.0, ref2 = 0.0;
            for (size_t j = 0; j < golden.size(); ++j) {
                if (!std::isfinite(values[j]) || !std::isfinite(golden[j])) { ++nonfinite; continue; }
                double diff = std::fabs(double(values[j]) - golden[j]);
                max_abs = std::max(max_abs, diff); diff2 += diff * diff; ref2 += double(golden[j]) * golden[j];
                if (diff > 1e-4 + 1e-4 * std::fabs(double(golden[j]))) ++violations;
            }
            double relative_l2 = ref2 > 0 ? std::sqrt(diff2 / ref2) : 0.0;
            std::printf("COMPARE output=%s max_abs=%.9g relative_l2=%.9g violations=%zu total=%zu nonfinite=%zu atol=1e-4 rtol=1e-4\n",
                        name.c_str(), max_abs, relative_l2, violations, golden.size(), nonfinite);
            if (violations || nonfinite) exit_code = 15;
        }
    }
    Rss("after_samples");
    std::printf("HARDWARE_EXECUTION backend=CPU scope=ModelPredict excludes_input_load_and_build includes_exported_graph_ops exit_code=%d\n", exit_code);
    OH_AI_ModelDestroy(&model); OH_AI_ContextDestroy(&context);
    return exit_code;
}
