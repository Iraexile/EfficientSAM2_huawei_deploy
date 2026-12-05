#include <napi/native_api.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#define main mvp05_b1_program_main
#include "mvp05_b1.cpp"
#undef main
int RunMemoryManagement(const std::string&dir,const std::string&csvPath,int warmup,int formal);
static std::string S(napi_env env,napi_value v){size_t n=0;napi_get_value_string_utf8(env,v,nullptr,0,&n);std::string s(n,'\0');napi_get_value_string_utf8(env,v,&s[0],n+1,&n);return s;}
static napi_value Done(napi_env env,FILE*f,int old,const std::string&log,int rc,const char*mark){std::printf("%s=%d\n",mark,rc);std::fflush(stdout);dup2(old,1);close(old);fclose(f);std::ifstream in(log);std::stringstream b;b<<in.rdbuf();std::string r=b.str();napi_value v;napi_create_string_utf8(env,r.c_str(),r.size(),&v);return v;}
static napi_value RunB1(napi_env env,napi_callback_info info){size_t argc=5;napi_value a[5];napi_get_cb_info(env,info,&argc,a,nullptr,nullptr);if(argc<5)return nullptr;std::string dir=S(env,a[0]),log=S(env,a[1]);int32_t w=0,f=1,t=4;napi_get_value_int32(env,a[2],&w);napi_get_value_int32(env,a[3],&f);napi_get_value_int32(env,a[4],&t);std::string csv=dir+"/samples.csv",marker="signed_app";FILE*file=fopen(log.c_str(),"w");if(!file)return nullptr;fflush(stdout);int old=dup(1);dup2(fileno(file),1);char ws[32],fs[32],ts[32];snprintf(ws,32,"%d",w);snprintf(fs,32,"%d",f);snprintf(ts,32,"%d",t);char*args[]={const_cast<char*>("mvp05_b1"),&dir[0],&csv[0],ws,fs,ts,&marker[0]};return Done(env,file,old,log,mvp05_b1_program_main(7,args),"MVP05_B1_EXIT");}
static napi_value RunMM(napi_env env,napi_callback_info info){size_t argc=4;napi_value a[4];napi_get_cb_info(env,info,&argc,a,nullptr,nullptr);if(argc<4)return nullptr;std::string dir=S(env,a[0]),log=S(env,a[1]);int32_t w=0,f=1;napi_get_value_int32(env,a[2],&w);napi_get_value_int32(env,a[3],&f);FILE*file=fopen(log.c_str(),"w");if(!file)return nullptr;fflush(stdout);int old=dup(1);dup2(fileno(file),1);return Done(env,file,old,log,RunMemoryManagement(dir,dir+"/samples.csv",w,f),"MVP05_B1_MM_EXIT");}
static napi_value Init(napi_env env,napi_value exports){napi_property_descriptor p[]={{"runB1",nullptr,RunB1,nullptr,nullptr,nullptr,napi_default,nullptr},{"runMM",nullptr,RunMM,nullptr,nullptr,nullptr,napi_default,nullptr}};napi_define_properties(env,exports,2,p);return exports;}
static napi_module module={1,0,nullptr,Init,"mvp05_b1_probe",nullptr,{0}};extern "C" __attribute__((constructor)) void RegisterMvp05B1(){napi_module_register(&module);}
