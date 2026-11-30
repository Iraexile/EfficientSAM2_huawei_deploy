#include <napi/native_api.h>
#include <hilog/log.h>
#include <unistd.h>
#include <fstream>
#include <sstream>
#include <string>
#include "qk_preflight.cpp"

static napi_value Run(napi_env env, napi_callback_info info)
{
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    char path[1024] = {0};
    size_t len = 0;
    napi_get_value_string_utf8(env, argv[0], path, sizeof(path), &len);
    fflush(stdout);
    fflush(stderr);
    int out = dup(1), err = dup(2);
    FILE* file = fopen(path, "w");
    if (!file) { napi_throw_error(env, nullptr, "Cannot open QK Preflight log"); return nullptr; }
    std::string stderr_path = std::string(path) + ".stderr";
    FILE* error_file = fopen(stderr_path.c_str(), "w");
    if (!error_file) { fclose(file); napi_throw_error(env, nullptr, "Cannot open QK Preflight stderr"); return nullptr; }
    dup2(fileno(file), 1);
    dup2(fileno(error_file), 2);
    const std::string file_path(path);
    const std::string base = file_path.substr(0, file_path.find_last_of('/'));
    int rc = 20;
    try { rc = RunQkCf01Preflight(base); }
    catch (const std::exception& e) { printf("QK_CF01_FAILURE %s\n", e.what()); rc = 20; }
    catch (...) { printf("QK_CF01_FAILURE unknown_exception\n"); rc = 21; }
    printf("APP_QK_CF01_PREFLIGHT_EXIT=%d\n", rc);
    fflush(stdout);
    fflush(stderr);
    dup2(out, 1);
    dup2(err, 2);
    close(out);
    close(err);
    fclose(file);
    fclose(error_file);
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    const std::string text = s.str();
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) OH_LOG_Print(LOG_APP, LOG_INFO, 0x1235, "QKCF01", "%{public}s", line.c_str());
    napi_value result;
    napi_create_string_utf8(env, text.c_str(), text.size(), &result);
    return result;
}

static napi_value Init(napi_env env, napi_value exports)
{
    napi_property_descriptor d = {"run", nullptr, Run, nullptr, nullptr, nullptr, napi_default, nullptr};
    napi_define_properties(env, exports, 1, &d);
    return exports;
}

static napi_module module = {1, 0, nullptr, Init, "qk_cf01_preflight_probe", nullptr, {0}};
extern "C" __attribute__((constructor)) void RegisterQkCf01Preflight()
{
    napi_module_register(&module);
}
