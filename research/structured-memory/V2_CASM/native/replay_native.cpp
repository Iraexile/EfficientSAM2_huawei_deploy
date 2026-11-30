#include "casm_native.hpp"
#include <fstream>
#include <iostream>
#include <fcntl.h>
#include <io.h>
using namespace casm;
template<class T>void load(std::ifstream& f,T* p,size_t n){require(bool(f.read(reinterpret_cast<char*>(p),n*sizeof(T))),"fixture truncated");}
template<class T>void save(std::ostream& f,const std::vector<T>& x){f.write(reinterpret_cast<const char*>(x.data()),x.size()*sizeof(T));require(bool(f),"write failed");}
int main(int argc,char** argv){try{
    require(argc>=3,"input/output required");std::ifstream in(argv[1],std::ios::binary);_setmode(_fileno(stdout),_O_BINARY);auto& out=std::cout;
    uint32_t layout,fmt,unified,policy;load(in,&layout,1);load(in,&fmt,1);load(in,&unified,1);load(in,&policy,1);
    std::vector<float> spatial(4096*64),temporal(7*64);load(in,spatial.data(),spatial.size());load(in,temporal.data(),temporal.size());
    std::array<std::vector<float>,17> features;std::array<Masks,17> masks;
    for(auto& x:features){x.resize(4096*64);load(in,x.data(),x.size());}for(uint32_t f=1;f<17;++f)for(auto& x:masks[f]){x.resize(4096);load(in,x.data(),x.size());}
    const bool full_history=layout==3;
    ContractPOD contract;contract.smr_policy=policy;
    Epoch e{full_history?Layout::Dense:Layout(layout),Format(fmt),bool(unified),full_history?24*1024*1024:12*1024*1024,full_history?0:12*1024*1024,contract};e.insert(0,features[0]);uint64_t checks=0;
    std::ofstream log(std::string(argv[2])+".csv");log<<"prediction,payload,occupied,capacity,metadata,internal,external,builds,migrations,peak_live_payload,peak_occupied\n";
    for(uint32_t t=1;t<=17;++t){e.begin(t);if(t>=8&&!full_history)e.retire(t-7);for(uint32_t f=1;f<t;++f)if(t>=std::max(7u,f+2)&&t<f+7)e.compact(f);
        std::vector<uint32_t> frames{0};for(uint32_t f=t>6?t-6:1;f<t;++f)frames.push_back(f);
        for(uint32_t l=0;l<4;++l)for(auto f:frames){auto r=e.read(f,t>=7&&f&&f!=t-1?int(l):-1);uint32_t n=uint32_t(r.ids.size());out.write(reinterpret_cast<char*>(&n),4);save(out,r.ids);save(out,r.values);save(out,positions(f,t,r.ids,spatial,temporal));++checks;}
        if(t>=2){e.freeze(t-1,t,e.frame(t-1).handle,masks[t-1]);}
        if(t<17){e.insert(t,features[t]);}
        auto a=e.dense.stats(),b=e.compact_pool.stats();uint64_t meta=0;for(auto f:frames){try{auto& v=e.frame(f);if(v.has_selection)meta+=v.selection.metadata_bytes();}catch(...){}}
        log<<t<<','<<a.payload+b.payload<<','<<a.occupied+b.occupied<<','<<a.capacity+b.capacity<<','<<meta<<','<<a.internal+b.internal<<','<<a.external+b.external<<','<<e.builds<<','<<e.migrations<<','<<e.peak_payload<<','<<e.peak_occupied<<'\n';
    }
    // Export all generated union IDs and strict offsets at construction using deterministic masks.
    for(uint32_t f=1;f<17;++f){auto s=select({1,0,f,1},masks[f],full_history?Layout::Dense:Layout(layout));uint32_t n=uint32_t(s.ids.size());out.write(reinterpret_cast<char*>(&n),4);save(out,s.ids);for(auto& x:s.strict){n=uint32_t(x.size());out.write(reinterpret_cast<char*>(&n),4);save(out,x);}}
    e.close();require(e.dense.empty()&&e.compact_pool.empty(),"leak");std::cerr<<"PASS reads="<<checks<<" builds="<<e.builds<<" migrations="<<e.migrations<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
