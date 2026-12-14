#include <napi/native_api.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

namespace sam2 {
std::string RunKvr02Video(const std::string &root, int threads, const std::string &mode,
                          const std::string &kind, int frameCount, bool writeDiagnostics);
}

static std::string S(napi_env env, napi_value value) {
    size_t n = 0;
    napi_get_value_string_utf8(env, value, nullptr, 0, &n);
    std::string result(n, '\0');
    napi_get_value_string_utf8(env, value, &result[0], n + 1, &n);
    return result;
}

static napi_value RunVideo(napi_env env, napi_callback_info info) {
    size_t argc = 7;
    napi_value argv[7];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    if (argc < 7) return nullptr;
    std::string dir = S(env, argv[0]), log = S(env, argv[1]);
    int32_t threads = 4, frames = 0;
    bool writeDiagnostics = false;
    std::string mode = S(env, argv[2]), kind = S(env, argv[3]);
    napi_get_value_int32(env, argv[4], &threads);
    napi_get_value_int32(env, argv[5], &frames);
    napi_get_value_bool(env, argv[6], &writeDiagnostics);
    FILE *file = fopen(log.c_str(), "w");
    if (!file) return nullptr;
    fflush(stdout);
    int old = dup(1);
    dup2(fileno(file), 1);
    int rc = 0;
    std::string result = sam2::RunKvr02Video(dir, threads, mode, kind, frames, writeDiagnostics);
    if (result.rfind("KVR02_VIDEO_PASS", 0) != 0) rc = 1;
    std::printf("%s\nKVR02_VIDEO_EXIT=%d\n", result.c_str(), rc);
    fflush(stdout);
    dup2(old, 1);
    close(old);
    fclose(file);
    std::ifstream input(log);
    std::stringstream buffer;
    buffer << input.rdbuf();
    std::string text = buffer.str();
    napi_value output;
    napi_create_string_utf8(env, text.c_str(), text.size(), &output);
    return output;
}

static napi_value Init(napi_env env, napi_value exports) {
    napi_property_descriptor properties[] = {
        {"runVideo", nullptr, RunVideo, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, 1, properties);
    return exports;
}

static napi_module module = {1, 0, nullptr, Init, "kvr02_probe", nullptr, {0}};
extern "C" __attribute__((constructor)) void RegisterKvr02() { napi_module_register(&module); }
