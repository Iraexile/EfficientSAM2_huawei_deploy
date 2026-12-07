#include <napi/native_api.h>

#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

#define main mvp02c2_correctness_program_main
#include "mvp02c2_correctness.cpp"
#undef main

namespace {

std::string GetString(napi_env env, napi_value value) {
    std::size_t length = 0;
    napi_get_value_string_utf8(env, value, nullptr, 0, &length);
    std::string result(length, '\0');
    napi_get_value_string_utf8(env, value, &result[0], length + 1, &length);
    return result;
}

napi_value Run(napi_env env, napi_callback_info info) {
    std::size_t argc = 3;
    napi_value argv[3] = {nullptr};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    if (argc != 3) {
        napi_throw_error(env, nullptr, "fixture root, output directory and check required");
        return nullptr;
    }
    const std::string root = GetString(env, argv[0]);
    const std::string output = GetString(env, argv[1]);
    const std::string mode = GetString(env, argv[2]);
    const std::string log_path = output + "/native.log";
    FILE* log = fopen(log_path.c_str(), "w");
    if (!log) {
        napi_throw_error(env, nullptr, "cannot open MVP02C2 native log");
        return nullptr;
    }
    fflush(stdout);
    fflush(stderr);
    const int old_stdout = dup(1);
    const int old_stderr = dup(2);
    dup2(fileno(log), 1);
    dup2(fileno(log), 2);
    char* args[] = {const_cast<char*>("mvp02c2_correctness"), const_cast<char*>(root.c_str()),
                    const_cast<char*>(output.c_str()), const_cast<char*>(mode.c_str())};
    const int code = mvp02c2_correctness_program_main(4, args);
    printf("MVP02C2_NATIVE_EXIT=%d\n", code);
    fflush(stdout);
    fflush(stderr);
    dup2(old_stdout, 1);
    dup2(old_stderr, 2);
    close(old_stdout);
    close(old_stderr);
    fclose(log);
    std::ifstream input(log_path);
    std::stringstream buffer;
    buffer << input.rdbuf();
    const std::string result = buffer.str();
    napi_value value;
    napi_create_string_utf8(env, result.c_str(), result.size(), &value);
    return value;
}

napi_value Init(napi_env env, napi_value exports) {
    napi_property_descriptor property = {"run", nullptr, Run, nullptr, nullptr, nullptr,
                                         napi_default, nullptr};
    napi_define_properties(env, exports, 1, &property);
    return exports;
}

napi_module module = {1, 0, nullptr, Init, "mvp02c2_correctness_probe", nullptr, {0}};

}  // namespace

extern "C" __attribute__((constructor)) void RegisterMvp02C2Correctness() {
    napi_module_register(&module);
}
