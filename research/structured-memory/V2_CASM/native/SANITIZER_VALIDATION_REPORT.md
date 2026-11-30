# CASM Native sanitizer 补充验证

日期：2026-11-29。用户授权安装工具链后，已在现有WSL Ubuntu26.04中从配置的Ubuntu软件源安装g++、CMake、Ninja及依赖的ASan/UBSan运行库，没有执行系统升级。Windows MinGW与原模型/vendor保持不变。

工具：GNU C++15.2，具体软件包版本与运行库链接见`sanitizer_environment.log`。编译参数：`-fsanitize=address,undefined -fno-omit-frame-pointer -g -O1`；保留项目的`-ffp-contract=off`。运行配置：`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`、`UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`。ldd确认可执行文件链接libasan.so.8与libubsan.so.1。

CTest结果：`core_contract`和`mask_edges`两项全部通过，0失败，未报告ASan、UBSan或泄漏错误。覆盖现有主测试的12组参数组合、allocator/引用/回滚/Epoch异常，以及空/全mask边界场景。原始构建/运行输出见`sanitizer_linux.log`，详细测试输出见`build_sanitized_linux/Testing/Temporary/LastTest.log`。

这次验证仅覆盖上述两个Native核心测试，不表示32组真实Trace重放也在sanitizer下运行，不是Vulkan同步或手机内存安全验证。原SM4-A“sanitizer未执行”的记录是安装前状态，此补充结果更新当前状态；旧失败日志保留。

复现：项目根目录运行 `./pc/structured_memory_v2/native/run_sanitizers.ps1`。安装日志见`sanitizer_install.log`，不需重装即可再次测试。本次没有连接手机、修改模型/vendor或推送远程。
