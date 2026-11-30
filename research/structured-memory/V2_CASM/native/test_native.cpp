#include "casm_native.hpp"
#include <iostream>
using namespace casm;
template<class F>void rejects(F f){bool failed=false;try{f();}catch(const std::exception&){failed=true;}require(failed,"expected rejection");}
int main(){try{
    Pool p(0,4*4096);auto a=p.allocate(1,1,16,Format::FP32),b=p.allocate(1,2,16,Format::FP32),c=p.allocate(1,3,16,Format::FP32),d=p.allocate(1,4,16,Format::FP32);
    rejects([&]{p.allocate(1,5,1,Format::FP32);});p.retire(a,1);p.retire(c,1);p.collect();require(p.stats().external==4096,"fragmentation");rejects([&]{p.allocate(1,5,32,Format::FP32);});
    auto n=p.allocate(1,6,16,Format::FP32);require(n.generation!=a.generation,"generation");rejects([&]{p.resolve(a,1);});rejects([&]{p.resolve(n,2);});p.pin(n,1);rejects([&]{p.retire(n,1);});p.unpin(n,1);
    auto lease=p.retain(n,1,false);p.retire(n,1);p.collect();p.release(n,1,lease);rejects([&]{p.release(n,1,lease);});p.collect();p.retire(b,1);p.retire(d,1);p.collect();require(p.empty(),"pool leak");
    std::vector<float> feature(4096*64);for(size_t i=0;i<feature.size();++i)feature[i]=float(i%127);Masks masks;for(uint32_t l=0;l<4;++l){masks[l].resize(4096);for(uint32_t i=l;i<4096;i+=20)masks[l][i]=1;}
    uint32_t scenarios=0;
    for(auto fmt:{Format::FP32,Format::BF16Bits})for(bool unified:{false,true})for(auto layout:{Layout::Dense,Layout::Union,Layout::GrayStrict}){
        Epoch e(layout,fmt,unified);e.insert(0,feature);e.begin(1);e.insert(1,feature);auto old=e.frame(1).handle;e.begin(2);e.freeze(1,2,old,masks);rejects([&]{e.compact(1);});for(uint32_t t=3;t<=7;++t)e.begin(t);
        auto full=e.pool(old).retain(old,e.epoch,true);rejects([&]{e.compact(1);});e.pool(old).release(old,e.epoch,full);
        if(layout!=Layout::Dense){for(int fail=1;fail<=4;++fail){rejects([&]{e.compact(1,fail);});require(e.frame(1).handle==old,"rollback");require(e.read(1).values==feature,"rollback data");}}
        auto pending=e.pool(old).retain(old,e.epoch,false);e.compact(1);require(!e.compact(1),"double compaction");
        for(uint32_t l=0;l<4;++l){auto r=e.read(1,l);uint32_t cursor=0;for(uint32_t i=0;i<4096;++i)if(masks[l][i]){require(r.ids.at(cursor)==i,"strict ID");for(uint32_t j=0;j<64;++j)require(r.values[cursor*64+j]==feature[i*64+j],"feature");++cursor;}}
        if(layout!=Layout::Dense){rejects([&]{e.read(1);});rejects([&]{e.read(1,0,&old);});}
        e.pool(old).release(old,e.epoch,pending);e.pool(old).collect();e.begin(8);e.retire(1);rejects([&]{e.read(1,0);});rejects([&]{e.unsupported();});e.close();require(e.dense.empty()&&e.compact_pool.empty(),"epoch leak");e.restart();e.insert(0,feature);rejects([&]{e.pool(old).resolve(old,e.epoch);});e.close();++scenarios;
    }
    for(bool fullmask:{false,true}){Masks m;for(auto& x:m)x.assign(4096,uint8_t(fullmask));auto s=select({1,0,0,1},m,Layout::Union);require(s.ids.size()==(fullmask?4096:0),"empty/full mask");}
    for(uint32_t bad=0;bad<6;++bad){ContractPOD contract;if(bad==0)contract.objects=2;if(bad==1)contract.prompts=2;if(bad==2)contract.stride=2;if(bad==3)contract.reverse=1;if(bad==4)contract.frame_prune=1;if(bad==5)contract.memory_filter=1;rejects([&]{Epoch invalid(Layout::Union,Format::FP32,false,4096,4096,contract);});}
    {Epoch small(Layout::Union,Format::FP32,false,2*1024*1024,4096);small.insert(0,feature);small.begin(1);small.insert(1,feature);auto h=small.frame(1).handle;small.begin(2);small.freeze(1,2,h,masks);for(uint32_t t=3;t<=7;++t)small.begin(t);rejects([&]{small.compact(1);});require(small.read(1).values==feature,"OOM rollback");small.close();}
    Epoch e(Layout::Union,Format::FP32);e.insert(0,feature);auto h=e.frame(0).handle;auto ticket=e.dense.retain(h,1,false);e.close();rejects([&]{e.restart();});e.dense.release(h,1,ticket);e.dense.collect();e.restart();
    PointerStore ptr(1);std::array<float,256> v{};for(uint32_t i=0;i<17;++i)ptr.put(1,i,v);require(ptr.read(1,17).size()==4096,"pointer order count");rejects([&]{ptr.read(2,17);});ptr.close();rejects([&]{ptr.read(1,17);});
    std::cout<<"PASS scenarios="<<scenarios<<" allocator, rollback, empty/full, leases, stale snapshots, pointer epochs\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
