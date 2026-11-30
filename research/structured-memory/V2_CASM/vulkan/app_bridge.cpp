#include <napi/native_api.h>
#include <unistd.h>
#define main CasmStandaloneMain
#include "memory_probe.cpp"
#undef main
#include "lifecycle.cpp"
#include "storage_experiment.cpp"
#include "lifecycle_faults.cpp"
#include "operator_profile.cpp"
static napi_value Run(napi_env env,napi_callback_info info){size_t n=1;napi_value argv[1];napi_get_cb_info(env,info,&n,argv,nullptr,nullptr);char path[2048]{};size_t len=0;napi_get_value_string_utf8(env,argv[0],path,sizeof(path),&len);std::string log=path,base=log.substr(0,log.find_last_of('/')),job;std::ifstream(base+"/job.txt")>>job;
 FILE* out=fopen(path,"w");FILE* err=fopen((log+".stderr").c_str(),"w");if(!out||!err){if(out)fclose(out);if(err)fclose(err);napi_throw_error(env,nullptr,"CASM log open");return nullptr;}fflush(stdout);fflush(stderr);int oldout=dup(1),olderr=dup(2);dup2(fileno(out),1);dup2(fileno(err),2);
 std::vector<std::string> args{"casm"};if(job=="caps")args.push_back("--caps");else if(job=="async")args.push_back("--async-test");else args.insert(args.end(),{"--case",base+"/case.bin",base,base+"/gpu_case.bin"});std::vector<char*> ptr;for(auto& a:args)ptr.push_back(a.data());int rc=1;try{rc=job=="operators"?RunOperatorProfile(base):job=="faults"?RunLifeFaults(base):job=="extra"?RunStorageExperiment(base):job=="life"?RunLifecycle(base):CasmStandaloneMain(int(ptr.size()),ptr.data());}catch(const std::exception& e){std::cerr<<"LIFE_FAILURE "<<e.what()<<std::endl;}std::cout<<"APP_CASM_EXIT="<<rc<<std::endl;std::cout.flush();std::cerr.flush();fflush(stdout);fflush(stderr);dup2(oldout,1);dup2(olderr,2);close(oldout);close(olderr);fclose(out);fclose(err);std::ifstream f(path);std::string text((std::istreambuf_iterator<char>(f)),{});napi_value result;napi_create_string_utf8(env,text.data(),text.size(),&result);return result;}
static napi_value Init(napi_env e,napi_value x){napi_property_descriptor p={"run",nullptr,Run,nullptr,nullptr,nullptr,napi_default,nullptr};napi_define_properties(e,x,1,&p);return x;}
static napi_module module={1,0,nullptr,Init,"casm_memory_probe",nullptr,{0}};
extern "C" __attribute__((constructor)) void RegisterCasm(){napi_module_register(&module);}
