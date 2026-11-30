#include "casm_native.hpp"
#include <iostream>
using namespace casm;
int main(){try{for(auto fmt:{Format::FP32,Format::BF16Bits})for(bool full:{false,true}){
    Epoch e(Layout::Union,fmt);std::vector<float> a(4096*64,1.5f);e.insert(0,a);e.begin(1);e.insert(1,a);auto h=e.frame(1).handle;e.begin(2);Masks masks;for(auto& m:masks)m.assign(4096,uint8_t(full));
    auto wrong=h;++wrong.generation;bool rejected=false;try{e.freeze(1,2,wrong,masks);}catch(...){rejected=true;}require(rejected,"wrong mask handle accepted");e.freeze(1,2,h,masks);
    for(uint32_t t=3;t<=7;++t)e.begin(t);e.compact(1);for(int l=0;l<4;++l){auto r=e.read(1,l);require(r.ids.size()==(full?4096:0),"empty/full read");for(float v:r.values)require(v==1.5f,"feature");}
    rejected=false;try{e.read(1);}catch(...){rejected=true;}require(rejected,"implicit dense restore");e.close();require(e.dense.empty()&&e.compact_pool.empty(),"leak");}
    std::cout<<"PASS 4 empty/full storage cases + wrong mask Generation + compact/full-read rejection\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
