#include <mindspore/context.h>
#include <mindspore/model.h>
#include <mindspore/tensor.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
double NowMs() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Spec { std::string key, dtype, file; std::vector<int64_t> shape; };
struct Job { std::string pair, model; int round, position; };
size_t DTypeBytes(const std::string& dt) { if (dt=="float32"||dt=="int32") return 4; if (dt=="int64") return 8; return 0; }
size_t Numel(const Spec& s) { size_t n=1; for (auto d:s.shape) n*=size_t(d); return n; }
bool ReadFile(const std::string& p, void* data, size_t bytes) { std::ifstream f(p,std::ios::binary); return f&&f.read((char*)data,bytes).gcount()==std::streamsize(bytes); }
std::vector<Spec> CaseSpecs(const std::string& dir) {
    std::ifstream f(dir+"/case.txt"); std::vector<Spec> out; std::string line;
    while(std::getline(f,line)){std::istringstream s(line);std::string tag;int rank;s>>tag;if(tag!="tensor")continue;Spec x;s>>x.key>>x.dtype>>rank;for(int i=0;i<rank;i++){int64_t d;s>>d;x.shape.push_back(d);}s>>x.file;out.push_back(x);} return out;
}
void ProcessState(const char* stage) {
    std::ifstream f("/proc/self/status");std::string line;long rss=-1,hwm=-1,threads=-1;
    while(std::getline(f,line)){if(line.rfind("VmRSS:",0)==0)rss=strtol(line.c_str()+6,nullptr,10);if(line.rfind("VmHWM:",0)==0)hwm=strtol(line.c_str()+6,nullptr,10);if(line.rfind("Threads:",0)==0)threads=strtol(line.c_str()+8,nullptr,10);}
    std::printf("PID stage=%s pid=%d\n",stage,int(getpid()));
    std::printf("PROCESS stage=%s vmrss_kb=%ld vmhwm_kb=%ld threads=%ld\n",stage,rss,hwm,threads);
    std::ifstream sched("/proc/self/sched");int n=0;std::printf("SCHED stage=%s ",stage);while(n<8&&std::getline(sched,line)){std::printf("%s | ",line.c_str());n++;}std::printf("\n");
    std::ifstream load("/proc/loadavg");if(load){std::getline(load,line);std::printf("LOADAVG stage=%s %s\n",stage,line.c_str());}else std::printf("LOADAVG unavailable errno=%d\n",errno);
    std::ifstream stat("/proc/stat");if(stat){std::getline(stat,line);std::printf("PROC_STAT stage=%s %s\n",stage,line.c_str());}else std::printf("PROC_STAT unavailable errno=%d\n",errno);
    const char* temps[]={"/sys/class/thermal/thermal_zone0/temp","/sys/devices/virtual/thermal/thermal_zone0/temp"};
    for(auto p:temps){std::ifstream t(p);if(t){std::getline(t,line);std::printf("TEMP path=%s value=%s\n",p,line.c_str());break;}else std::printf("TEMP path=%s unavailable errno=%d\n",p,errno);}
    for(int cpu=0;cpu<8;cpu++){char path[128];snprintf(path,128,"/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq",cpu);std::ifstream freq(path);if(freq){std::getline(freq,line);std::printf("CPU_FREQ stage=%s cpu=%d value=%s\n",stage,cpu,line.c_str());}else std::printf("CPU_FREQ stage=%s cpu=%d unavailable errno=%d\n",stage,cpu,errno);}
}
struct Model {
    std::string name,dir; OH_AI_ContextHandle context=nullptr;OH_AI_ModelHandle model=nullptr;
    OH_AI_TensorHandleArray inputs{},outputs{};std::vector<Spec> specs,ins,outs;std::vector<std::vector<unsigned char>> primary;
    ~Model(){if(model)OH_AI_ModelDestroy(&model);if(context)OH_AI_ContextDestroy(&context);}
    bool LoadInputs(const std::string& prefix,bool describe){
        for(size_t i=0;i<inputs.handle_num;i++){auto t=inputs.handle_list[i];std::string n=OH_AI_TensorGetName(t);auto it=std::find_if(ins.begin(),ins.end(),[&](const Spec&s){return s.key=="in_"+n;});if(it==ins.end()){std::printf("ERROR model=%s missing_input=%s\n",name.c_str(),n.c_str());return false;}size_t bytes=OH_AI_TensorGetDataSize(t),nref=Numel(*it);void* dst=OH_AI_TensorGetMutableData(t);auto runtime=OH_AI_TensorGetDataType(t);
            if(describe)std::printf("INPUT model=%s name=%s runtime_dtype=%d source_dtype=%s bytes=%zu elements=%zu\n",name.c_str(),n.c_str(),int(runtime),it->dtype.c_str(),bytes,nref);
            if(it->dtype=="float32"&&runtime==OH_AI_DATATYPE_NUMBERTYPE_FLOAT32&&bytes==nref*4){if(!ReadFile(dir+"/"+prefix+it->file,dst,bytes))return false;}
            else if(it->dtype=="int64"&&(runtime==OH_AI_DATATYPE_NUMBERTYPE_INT64||runtime==OH_AI_DATATYPE_NUMBERTYPE_INT32)){std::vector<int64_t> src(nref);if(!ReadFile(dir+"/"+prefix+it->file,src.data(),nref*8))return false;if(runtime==OH_AI_DATATYPE_NUMBERTYPE_INT64&&bytes==nref*8)memcpy(dst,src.data(),bytes);else if(runtime==OH_AI_DATATYPE_NUMBERTYPE_INT32&&bytes==nref*4){auto*d=(int32_t*)dst;for(size_t j=0;j<nref;j++){if(src[j]<INT32_MIN||src[j]>INT32_MAX)return false;d[j]=int32_t(src[j]);}}else return false;}
            else if(it->dtype=="int32"&&runtime==OH_AI_DATATYPE_NUMBERTYPE_INT32&&bytes==nref*4){if(!ReadFile(dir+"/"+prefix+it->file,dst,bytes))return false;}
            else {std::printf("ERROR model=%s unsupported_input=%s\n",name.c_str(),n.c_str());return false;}
        }return true;
    }
    int Compare(const std::string& prefix,const std::string& phase,bool save){
        int rc=0;if(save)primary.clear();
        for(size_t i=0;i<outputs.handle_num&&i<outs.size();i++){auto t=outputs.handle_list[i];auto&s=outs[i];size_t n=Numel(s),bytes=OH_AI_TensorGetDataSize(t);const void*data=OH_AI_TensorGetData(t);auto type=OH_AI_TensorGetDataType(t);std::string on=OH_AI_TensorGetName(t);if(!data){rc=21;continue;}
            if(s.dtype=="float32"&&type==OH_AI_DATATYPE_NUMBERTYPE_FLOAT32&&bytes==n*4){std::vector<float> ref(n);if(!ReadFile(dir+"/"+prefix+s.file,ref.data(),n*4))return 22;auto*v=(const float*)data;size_t bad=0,nf=0;double mx=0,d2=0,r2=0;for(size_t j=0;j<n;j++){if(!std::isfinite(v[j])||!std::isfinite(ref[j])){nf++;continue;}double d=std::fabs(double(v[j])-ref[j]);mx=std::max(mx,d);d2+=d*d;r2+=double(ref[j])*ref[j];if(d>1e-4+1e-4*std::fabs(double(ref[j])))bad++;}std::printf("COMPARE model=%s phase=%s output=%s max_abs=%.9g relative_l2=%.9g violations=%zu total=%zu nonfinite=%zu atol=1e-4 rtol=1e-4\n",name.c_str(),phase.c_str(),on.c_str(),mx,r2?sqrt(d2/r2):0.0,bad,n,nf);if(bad||nf)rc=23;if(save){auto*p=(const unsigned char*)data;primary.emplace_back(p,p+bytes);}}
            else if((s.dtype=="int64"||s.dtype=="int32")&&(type==OH_AI_DATATYPE_NUMBERTYPE_INT32||type==OH_AI_DATATYPE_NUMBERTYPE_INT64)){std::vector<int64_t> ref(n);if(s.dtype=="int64"){if(!ReadFile(dir+"/"+prefix+s.file,ref.data(),n*8))return 24;}else{std::vector<int32_t> tmp(n);if(!ReadFile(dir+"/"+prefix+s.file,tmp.data(),n*4))return 24;for(size_t j=0;j<n;j++)ref[j]=tmp[j];}size_t bad=0;if(type==OH_AI_DATATYPE_NUMBERTYPE_INT32&&bytes==n*4){auto*v=(const int32_t*)data;for(size_t j=0;j<n;j++)if(int64_t(v[j])!=ref[j])bad++;}else if(type==OH_AI_DATATYPE_NUMBERTYPE_INT64&&bytes==n*8){auto*v=(const int64_t*)data;for(size_t j=0;j<n;j++)if(v[j]!=ref[j])bad++;}else return 25;if(bad){std::printf("INT_DETAIL model=%s ",name.c_str());for(size_t j=0;j<std::min<size_t>(n,16);j++){int64_t got=type==OH_AI_DATATYPE_NUMBERTYPE_INT32?int64_t(((const int32_t*)data)[j]):((const int64_t*)data)[j];std::printf("%lld/%lld ",(long long)got,(long long)ref[j]);}std::printf("\n");}std::printf("COMPARE_INT model=%s phase=%s output=%s different=%zu total=%zu exact=%d\n",name.c_str(),phase.c_str(),on.c_str(),bad,n,bad?0:1);if(bad)rc=26;if(save){auto*p=(const unsigned char*)data;primary.emplace_back(p,p+bytes);}}
            else{std::printf("ERROR model=%s output=%s source_dtype=%s runtime_dtype=%d bytes=%zu expected_elements=%zu\n",name.c_str(),on.c_str(),s.dtype.c_str(),int(type),bytes,n);rc=27;}
        }return rc;
    }
    bool Predict(const char*phase,double*ms=nullptr){double st=NowMs();auto status=OH_AI_ModelPredict(model,inputs,&outputs,nullptr,nullptr);double elapsed=NowMs()-st;if(ms)*ms=elapsed;std::printf("PREDICT model=%s phase=%s status=%d ms=%.3f\n",name.c_str(),phase,int(status),elapsed);return status==OH_AI_STATUS_SUCCESS;}
};
}

int main(int argc,char**argv){
    setvbuf(stdout,nullptr,_IONBF,0);if(argc!=7){std::fprintf(stderr,"usage: mvp05_b1 suite_dir samples.csv warmup formal threads log_marker\n");return 2;}
    std::string root=argv[1],csv_path=argv[2],marker=argv[6];int warmup=atoi(argv[3]),formal=atoi(argv[4]),threads=atoi(argv[5]);if(warmup<0||formal<=0||threads<=0)return 2;
    std::ifstream sf(root+"/suite.txt");if(!sf)return 3;std::string line;std::vector<Model*>models;std::map<std::string,Model*>byname;std::vector<Job>jobs;
    while(std::getline(sf,line)){std::istringstream ss(line);std::string tag;ss>>tag;if(tag=="MODEL"){auto*m=new Model;ss>>m->name>>m->dir;m->dir=root+"/"+m->dir;models.push_back(m);byname[m->name]=m;}else if(tag=="JOB"){Job j;ss>>j.pair>>j.round>>j.position>>j.model;jobs.push_back(j);}}
    std::printf("B1_SUITE models=%zu jobs=%zu warmup=%d formal=%d threads=%d backend=CPU fp16=false marker=%s\n",models.size(),jobs.size(),warmup,formal,threads,marker.c_str());ProcessState("process_start");
    for(auto*m:models){m->specs=CaseSpecs(m->dir);for(auto&s:m->specs){if(s.key.rfind("in_",0)==0)m->ins.push_back(s);else if(s.key.rfind("out_",0)==0)m->outs.push_back(s);}m->context=OH_AI_ContextCreate();OH_AI_ContextSetThreadNum(m->context,threads);auto cpu=OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_CPU);OH_AI_DeviceInfoSetEnableFP16(cpu,false);OH_AI_ContextAddDeviceInfo(m->context,cpu);m->model=OH_AI_ModelCreate();double st=NowMs();auto status=OH_AI_ModelBuildFromFile(m->model,(m->dir+"/model.ms").c_str(),OH_AI_MODELTYPE_MINDIR,m->context);std::printf("BUILD model=%s backend=CPU fp16=false threads=%d status=%d ms=%.3f\n",m->name.c_str(),threads,int(status),NowMs()-st);if(status!=OH_AI_STATUS_SUCCESS)return 4;m->inputs=OH_AI_ModelGetInputs(m->model);m->outputs=OH_AI_ModelGetOutputs(m->model);if(!m->LoadInputs("",true))return 5;}
    ProcessState("all_models_built_inputs_loaded");
    for(auto*m:models){double cold=0;if(!m->Predict("primary",&cold))return 6;int rc=m->Compare("","primary",true);if(rc)return rc;std::printf("COLD model=%s ms=%.3f\n",m->name.c_str(),cold);std::ifstream alt(m->dir+"/alternate_ref_0.bin");if(alt.good()){alt.close();if(!m->LoadInputs("alternate_",false)||!m->Predict("alternate"))return 7;rc=m->Compare("alternate_","alternate",false);if(rc)return rc;if(!m->LoadInputs("",false)||!m->Predict("primary_restored"))return 8;rc=m->Compare("","primary_restored",false);if(rc)return rc;std::printf("DYNAMIC_CHECK model=%s same_build=1 primary_alternate_primary=1\n",m->name.c_str());}else std::printf("DYNAMIC_CHECK model=%s required=0\n",m->name.c_str());}
    ProcessState("after_preflight");std::ofstream csv(csv_path,std::ios::trunc);csv<<"pair,round,position,model,phase,iteration,ms\n";int exit_code=0;
    for(auto&j:jobs){auto*m=byname[j.model];if(!m)return 9;ProcessState(("before_"+j.model).c_str());for(int i=0;i<warmup+formal;i++){bool isformal=i>=warmup;int index=isformal?i-warmup:i;double ms=0;if(!m->Predict(isformal?"formal":"warmup",&ms)){exit_code=10;break;}csv<<j.pair<<','<<j.round<<','<<j.position<<','<<j.model<<','<<(isformal?"formal":"warmup")<<','<<index<<','<<ms<<'\n';csv.flush();std::printf("SAMPLE pair=%s round=%d position=%d model=%s phase=%s iteration=%d ms=%.3f\n",j.pair.c_str(),j.round,j.position,j.model.c_str(),isformal?"formal":"warmup",index,ms);}ProcessState(("after_"+j.model).c_str());if(exit_code)break;}
    csv.close();if(!exit_code){for(auto*m:models)if(m->Compare("","formal_final",false))exit_code=11;}
    // Direct P0/P1 final-output comparison when both are prebuilt in this process.
    auto p0=byname.find("p0"),p1=byname.find("p1");if(p0!=byname.end()&&p1!=byname.end()&&!p0->second->primary.empty()&&p0->second->primary[0].size()==p1->second->primary[0].size()){auto*a=(const float*)p0->second->primary[0].data();auto*b=(const float*)p1->second->primary[0].data();size_t n=p0->second->primary[0].size()/4,bad=0;double mx=0;for(size_t i=0;i<n;i++){double d=std::fabs(double(a[i])-b[i]);mx=std::max(mx,d);if(d>1e-4+1e-4*std::fabs(double(b[i])))bad++;}std::printf("P0_P1_DIRECT max_abs=%.9g violations=%zu total=%zu\n",mx,bad,n);if(bad)exit_code=12;}
    ProcessState("suite_end");std::printf("B1_SUITE_EXIT=%d raw_samples_preserved=1 independent_sum_is_not_combined=1\n",exit_code);for(auto*m:models)delete m;return exit_code;
}
