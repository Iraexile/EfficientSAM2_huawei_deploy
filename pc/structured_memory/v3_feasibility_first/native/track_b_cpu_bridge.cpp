#include <napi/native_api.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

#define main track_b_cpu_program_main
#include "track_b_cpu.cpp"
#undef main

static napi_value Run(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value argv[5];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    auto get_string = [env](napi_value value) {
        size_t length = 0;
        napi_get_value_string_utf8(env, value, nullptr, 0, &length);
        std::string result(length, '\0');
        napi_get_value_string_utf8(env, value, &result[0], length + 1, &length);
        return result;
    };
    if (argc < 5) { napi_throw_error(env, nullptr, "dir, log, warmup, samples, threads required"); return nullptr; }
    std::string dir = get_string(argv[0]), log = get_string(argv[1]);
    int32_t warmup = 0, samples = 1, threads = 4;
    napi_get_value_int32(env, argv[2], &warmup);
    napi_get_value_int32(env, argv[3], &samples);
    napi_get_value_int32(env, argv[4], &threads);
    std::string model = dir + "/model.ms", csv = dir + "/samples.csv", output = dir + "/output_0.bin";
    FILE* file = fopen(log.c_str(), "w");
    if (!file) { napi_throw_error(env, nullptr, "cannot open Track B CPU log"); return nullptr; }
    fflush(stdout); int old = dup(1); dup2(fileno(file), 1);
    char warmup_text[32], samples_text[32], threads_text[32];
    snprintf(warmup_text, sizeof(warmup_text), "%d", warmup);
    snprintf(samples_text, sizeof(samples_text), "%d", samples);
    snprintf(threads_text, sizeof(threads_text), "%d", threads);
    char* args[] = {const_cast<char*>("track_b_cpu"), &model[0], &dir[0], &csv[0], &output[0],
                    warmup_text, samples_text, threads_text};
    int rc = track_b_cpu_program_main(8, args);
    printf("TRACK_B_CPU_EXIT=%d\n", rc); fflush(stdout);
    dup2(old, 1); close(old); fclose(file);
    std::ifstream input(log); std::stringstream buffer; buffer << input.rdbuf();
    std::string result = buffer.str(); napi_value value;
    napi_create_string_utf8(env, result.c_str(), result.size(), &value);
    return value;
}

static napi_value Init(napi_env env, napi_value exports) {
    napi_property_descriptor property = {"run", nullptr, Run, nullptr, nullptr, nullptr, napi_default, nullptr};
    napi_define_properties(env, exports, 1, &property); return exports;
}
static napi_module module = {1, 0, nullptr, Init, "track_b_cpu_probe", nullptr, {0}};
extern "C" __attribute__((constructor)) void RegisterTrackBCpu() { napi_module_register(&module); }
