#include <napi/native_api.h>
#include <hilog/log.h>
#include <unistd.h>
#include <fstream>
#include <sstream>
#include <string>
#include "gpu_fa_perf_graph.cpp"

static std::string Arg(napi_env env, napi_value value) {
    size_t len = 0; napi_get_value_string_utf8(env, value, nullptr, 0, &len);
    std::string s(len + 1, '\0'); napi_get_value_string_utf8(env, value, &s[0], s.size(), &len); s.resize(len); return s;
}
static napi_value Run(napi_env env, napi_callback_info info) {
    size_t argc = 6; napi_value argv[6]; napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    if (argc != 6) { napi_throw_error(env, nullptr, "Expected path/case/variant/round/position/run"); return nullptr; }
    std::string path = Arg(env, argv[0]), caseName = Arg(env, argv[1]), variant = Arg(env, argv[2]);
    int round = 0, position = 0, run = 0;
    napi_get_value_int32(env, argv[3], &round); napi_get_value_int32(env, argv[4], &position); napi_get_value_int32(env, argv[5], &run);
    fflush(stdout); fflush(stderr); int out = dup(1), err = dup(2);
    FILE *file = fopen(path.c_str(), "w"); if (!file) { napi_throw_error(env, nullptr, "Cannot open log"); return nullptr; }
    FILE *errorFile = fopen((path + ".stderr").c_str(), "w"); if (!errorFile) { fclose(file); napi_throw_error(env, nullptr, "Cannot open stderr"); return nullptr; }
    dup2(fileno(file), 1); dup2(fileno(errorFile), 2);
    std::string base = path.substr(0, path.find_last_of('/'));
    int rc = RunGpuFaPerfGraph(base.c_str(), caseName.c_str(), variant.c_str(), round, position, run);
    printf("APP_P31_PROBE_EXIT=%d\n", rc); fflush(stdout); fflush(stderr); dup2(out, 1); dup2(err, 2); close(out); close(err); fclose(file); fclose(errorFile);
    std::ifstream f(path); std::stringstream s; s << f.rdbuf(); std::string text = s.str(), line; std::istringstream lines(text);
    while (std::getline(lines, line)) OH_LOG_Print(LOG_APP, LOG_INFO, 0x1237, "SAM2P31GPU", "%{public}s", line.c_str());
    napi_value result; napi_create_string_utf8(env, text.c_str(), text.size(), &result); return result;
}
static napi_value Init(napi_env env, napi_value exports) {
    napi_property_descriptor d = {"run", nullptr, Run, nullptr, nullptr, nullptr, napi_default, nullptr};
    napi_define_properties(env, exports, 1, &d); return exports;
}
static napi_module module = {1, 0, nullptr, Init, "gpu_fa_perf_probe", nullptr, {0}};
extern "C" __attribute__((constructor)) void RegisterGpuFaPerf() { napi_module_register(&module); }
