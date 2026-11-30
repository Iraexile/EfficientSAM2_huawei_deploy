#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <vector>
namespace casm {
inline void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
enum class Format:uint32_t{FP32=4,BF16Bits=2};
enum class Layout:uint32_t{Dense=0,Union=1,GrayStrict=2};
struct ContractPOD {uint32_t objects=1,prompts=1,stride=1,frame_prune=0,memory_filter=0,reverse=0,smr_policy=0,drop_ratio_bits=0x3f733333,theta_bits=0x3f000000;};
struct Handle {uint64_t epoch;uint32_t arena,block,generation;};
inline bool operator==(Handle a,Handle b){return a.epoch==b.epoch&&a.arena==b.arena&&a.block==b.block&&a.generation==b.generation;}
struct BlockPOD {Handle handle;uint32_t object_id,frame_id,valid_tokens,pins,reference_count,state;uint64_t byte_offset,capacity_bytes,payload_bytes;};
struct ViewPOD {Handle handle;uint32_t layer,token_count;uint64_t strict_offset_bytes;};
static_assert(std::is_standard_layout<BlockPOD>::value&&std::is_trivially_copyable<BlockPOD>::value,"POD required");
inline uint32_t bits(float x){uint32_t u;std::memcpy(&u,&x,4);return u;}
inline float from_bits(uint32_t u){float x;std::memcpy(&x,&u,4);return x;}
inline uint16_t bf16(float x){auto u=bits(x);if((u&0x7fffffff)>0x7f800000)return 0x7fff;return uint16_t((u+0x7fff+((u>>16)&1))>>16);}
inline float restore(uint16_t x){return from_bits(uint32_t(x)<<16);}
struct Stats {uint64_t payload=0,occupied=0,capacity=0,internal=0,external=0,largest_free=0;};
struct Block {BlockPOD pod{};std::map<uint64_t,bool> leases;};
class Pool {
    std::vector<uint8_t> bytes_;std::vector<bool> used_;std::map<uint32_t,Block> blocks_;std::map<uint32_t,uint32_t> generations_;uint64_t serial_=0;
public:
    uint32_t id;static constexpr uint64_t page=4096;
    Pool(uint32_t arena,uint64_t capacity):bytes_(capacity),used_(capacity/page,false),id(arena){require(capacity%page==0,"capacity alignment");}
    Block& resolve(Handle h,uint64_t epoch,bool retired=false){auto i=blocks_.find(h.block);require(h.epoch==epoch&&h.arena==id&&i!=blocks_.end()&&i->second.pod.handle==h,"stale handle");require(retired||i->second.pod.state==0,"retired block");return i->second;}
    Handle allocate(uint64_t epoch,uint32_t frame,uint32_t tokens,Format fmt){
        uint64_t size=uint64_t(tokens)*64*uint32_t(fmt),pages=std::max<uint64_t>(1,(size+page-1)/page),run=0,start=0;bool found=false;
        for(uint64_t i=0;i<used_.size();++i){run=used_[i]?0:run+1;if(run==pages){start=i+1-pages;found=true;break;}}
        require(found,"capacity exhausted");auto gen=generations_[uint32_t(start)]+1;require(gen!=0,"generation overflow");
        Block b;b.pod={Handle{epoch,id,uint32_t(start),gen},0,frame,tokens,0,0,0,start*page,pages*page,size};
        blocks_.emplace(uint32_t(start),b);generations_[uint32_t(start)]=gen;
        for(uint64_t i=start;i<start+pages;++i){used_[i]=true;}
        return b.pod.handle;
    }
    uint8_t* data(Handle h,uint64_t e){return bytes_.data()+resolve(h,e).pod.byte_offset;}
    uint64_t retain(Handle h,uint64_t e,bool full){auto& b=resolve(h,e);auto ticket=++serial_;b.leases.emplace(ticket,full);b.pod.reference_count=uint32_t(b.leases.size());return ticket;}
    void release(Handle h,uint64_t e,uint64_t ticket){auto& b=resolve(h,e,true);require(b.leases.erase(ticket)==1,"duplicate release");b.pod.reference_count=uint32_t(b.leases.size());}
    void pin(Handle h,uint64_t e){++resolve(h,e).pod.pins;}
    void unpin(Handle h,uint64_t e){auto& b=resolve(h,e,true);require(b.pod.pins>0,"duplicate unpin");--b.pod.pins;}
    void retire(Handle h,uint64_t e){auto& b=resolve(h,e);require(b.pod.pins==0,"pinned");b.pod.state=1;}
    void collect(){for(auto i=blocks_.begin();i!=blocks_.end();){auto& b=i->second;if(b.pod.state&&b.leases.empty()&&!b.pod.pins){std::fill(bytes_.begin()+b.pod.byte_offset,bytes_.begin()+b.pod.byte_offset+b.pod.capacity_bytes,0xdd);for(uint64_t j=b.pod.byte_offset/page;j<(b.pod.byte_offset+b.pod.capacity_bytes)/page;++j)used_[j]=false;i=blocks_.erase(i);}else ++i;}}
    Stats stats()const{Stats s;s.capacity=bytes_.size();for(auto& item:blocks_){s.payload+=item.second.pod.payload_bytes;s.occupied+=item.second.pod.capacity_bytes;}uint64_t run=0;for(bool u:used_){run=u?0:run+page;s.largest_free=std::max(s.largest_free,run);}s.internal=s.occupied-s.payload;s.external=s.capacity-s.occupied-s.largest_free;return s;}
    bool empty()const{return blocks_.empty();}
};
using Masks=std::array<std::vector<uint8_t>,4>;
struct Selection {Handle handle{};std::vector<uint32_t> ids;std::array<std::vector<uint32_t>,4> strict;uint64_t metadata_bytes()const{uint64_t n=ids.size()*4;for(auto& a:strict)n+=a.size()*4;return n;}};
inline Selection select(Handle h,const Masks& masks,Layout layout){
    Selection s;s.handle=h;std::array<std::vector<uint32_t>,16> groups;std::array<uint32_t,4096> inverse{};
    for(auto& m:masks)require(m.size()==4096,"mask shape");
    for(uint32_t i=0;i<4096;++i){uint32_t sig=0;for(uint32_t l=0;l<4;++l){require(masks[l][i]<=1,"mask bool");sig|=uint32_t(masks[l][i])<<l;}if(layout==Layout::Dense||sig)groups[sig].push_back(i);}
    if(layout==Layout::GrayStrict){for(uint32_t j=1;j<16;++j){auto g=j^(j>>1);s.ids.insert(s.ids.end(),groups[g].begin(),groups[g].end());}}
    else {for(uint32_t i=0;i<4096;++i){bool keep=layout==Layout::Dense;for(auto& m:masks)keep=keep||bool(m[i]);if(keep)s.ids.push_back(i);}}
    for(uint32_t i=0;i<s.ids.size();++i)inverse[s.ids[i]]=i;
    for(uint32_t l=0;l<4;++l){for(uint32_t i=0;i<4096;++i){if(masks[l][i])s.strict[l].push_back(inverse[i]);}}
    return s;
}
struct Frame {Handle handle{};bool compact=false,has_selection=false;Selection selection;};
struct Read {std::vector<uint32_t> ids;std::vector<float> values;};
class Epoch {
    std::map<uint32_t,Frame> frames_;std::map<uint32_t,std::pair<Handle,Masks>> masks_;
public:
    Pool dense,compact_pool;Format format;Layout layout;bool unified;uint64_t epoch=1;uint32_t current=0;bool closed=false;uint64_t builds=0,migrations=0,peak_payload=0,peak_occupied=0;
    const ContractPOD contract;
    Epoch(Layout l,Format f,bool shared=false,uint64_t dense_cap=8*1024*1024,uint64_t compact_cap=8*1024*1024,ContractPOD c={}):dense(0,shared?dense_cap+compact_cap:dense_cap),compact_pool(1,shared?0:compact_cap),format(f),layout(l),unified(shared),contract(c){require(c.objects==1&&c.prompts==1&&c.stride==1&&!c.frame_prune&&!c.memory_filter&&!c.reverse&&c.smr_policy<=1&&c.drop_ratio_bits==0x3f733333&&c.theta_bits==0x3f000000,"unsupported epoch contract");require(f==Format::FP32||f==Format::BF16Bits,"storage format");}
    Pool& pool(Handle h){return h.arena==0?dense:compact_pool;}
    void observe(){auto a=dense.stats(),b=compact_pool.stats();peak_payload=std::max(peak_payload,a.payload+b.payload);peak_occupied=std::max(peak_occupied,a.occupied+b.occupied);}
    Frame& frame(uint32_t f){require(!closed,"closed epoch");auto i=frames_.find(f);require(i!=frames_.end(),"retired frame");pool(i->second.handle).resolve(i->second.handle,epoch);return i->second;}
    void begin(uint32_t t){require(!closed&&t==current+1,"forward contiguous epoch only");current=t;}
    void insert(uint32_t f,const std::vector<float>& data){require(!closed&&f==current&&!frames_.count(f)&&data.size()==4096*64,"insert contract");auto h=dense.allocate(epoch,f,4096,format);try{auto* dst=dense.data(h,epoch);for(size_t i=0;i<data.size();++i){if(format==Format::FP32)std::memcpy(dst+i*4,&data[i],4);else{auto b=bf16(data[i]);std::memcpy(dst+i*2,&b,2);}}if(f==0)dense.pin(h,epoch);frames_.emplace(f,Frame{h,false,false,{}});observe();}catch(...){dense.retire(h,epoch);dense.collect();throw;}}
    void freeze(uint32_t f,uint32_t g,Handle origin,const Masks& m){require(g==current&&g==f+1&&f>0&&!masks_.count(f),"mask epoch/frame");auto& v=frame(f);require(v.handle==origin,"mask generation");for(auto& x:m)require(x.size()==4096,"mask shape");masks_.emplace(f,std::make_pair(origin,m));}
    bool compact(uint32_t f,int fail=0){
        auto& old=frame(f);require(f>0&&current>=std::max(7u,f+2)&&current<f+7,"unsafe compact boundary");if(old.has_selection)return false;
        require(masks_.count(f)&&masks_.at(f).first==old.handle,"stale masks");auto& b=pool(old.handle).resolve(old.handle,epoch);require(!b.pod.pins,"pinned");for(auto lease:b.leases)require(!lease.second,"full read pending");
        if(layout==Layout::Dense){old.selection=select(old.handle,masks_.at(f).second,layout);old.has_selection=true;++builds;return true;}
        auto& mm=masks_.at(f).second;uint32_t n=0;for(uint32_t i=0;i<4096;++i)if(mm[0][i]||mm[1][i]||mm[2][i]||mm[3][i])++n;
        Pool& target=unified?dense:compact_pool;auto h=target.allocate(epoch,f,n,format);
        observe();
        try{if(fail==1)throw std::runtime_error("injected allocated");auto s=select(h,mm,layout);if(fail==2)throw std::runtime_error("injected indexed");
            auto* src=pool(old.handle).data(old.handle,epoch);auto* dst=target.data(h,epoch);size_t rowbytes=64*uint32_t(format);
            for(size_t i=0;i<s.ids.size();++i)std::memcpy(dst+i*rowbytes,src+s.ids[i]*rowbytes,rowbytes);
            if(fail==3||fail==4)throw std::runtime_error("injected before publish");
            auto previous=old.handle;Frame next{h,true,true,std::move(s)};old=std::move(next);pool(previous).retire(previous,epoch);pool(previous).collect();++builds;++migrations;return true;
        }catch(...){target.retire(h,epoch);target.collect();throw;}
    }
    Read read(uint32_t f,int layer=-1,const Handle* expected=nullptr){
        auto& v=frame(f);if(expected)require(v.has_selection&&*expected==v.selection.handle,"stale selection snapshot");
        require(layer>=-1&&layer<4,"layer range");Read r;
        if(layer<0){require(!v.compact,"compact is not dense");r.ids.resize(4096);for(uint32_t i=0;i<4096;++i)r.ids[i]=i;}
        else{require(v.has_selection,"missing index");for(auto slot:v.selection.strict[layer])r.ids.push_back(v.selection.ids[slot]);}
        auto* src=pool(v.handle).data(v.handle,epoch);r.values.resize(r.ids.size()*64);
        for(size_t i=0;i<r.ids.size();++i){uint32_t slot=layer<0?uint32_t(i):v.selection.strict[layer][i];for(uint32_t c=0;c<64;++c){size_t off=(size_t(slot)*64+c)*uint32_t(format);if(format==Format::FP32)std::memcpy(&r.values[i*64+c],src+off,4);else{uint16_t b;std::memcpy(&b,src+off,2);r.values[i*64+c]=restore(b);}}}return r;
    }
    void retire(uint32_t f){auto h=frame(f).handle;require(current>=f+7,"premature retire");pool(h).retire(h,epoch);frames_.erase(f);masks_.erase(f);pool(h).collect();}
    void close(){for(auto& item:frames_){auto h=item.second.handle;auto& p=pool(h);auto& b=p.resolve(h,epoch);while(b.pod.pins)p.unpin(h,epoch);p.retire(h,epoch);}frames_.clear();masks_.clear();closed=true;dense.collect();compact_pool.collect();}
    void restart(){require(closed&&dense.empty()&&compact_pool.empty(),"pending old epoch");++epoch;current=0;closed=false;}
    void unsupported()const{throw std::runtime_error("unsupported epoch operation");}
};
struct PointerStore {uint64_t epoch;bool closed=false;std::map<uint32_t,std::array<float,256>> values;explicit PointerStore(uint64_t e):epoch(e){};
    void put(uint64_t e,uint32_t f,const std::array<float,256>& v){require(e==epoch&&!closed&&!values.count(f),"pointer epoch");values.emplace(f,v);for(auto i=values.begin();i!=values.end();)if(i->first&&f>14&&i->first<f-14)i=values.erase(i);else ++i;}
    std::vector<float> read(uint64_t e,uint32_t t){require(e==epoch&&!closed,"pointer stale");std::vector<float> out;auto add=[&](uint32_t f){auto& v=values.at(f);out.insert(out.end(),v.begin(),v.end());};add(0);for(uint32_t d=1;d<=15&&d<t;++d)add(t-d);return out;}
    void close(){values.clear();closed=true;}};
inline std::vector<float> positions(uint32_t frame,uint32_t t,const std::vector<uint32_t>& ids,const std::vector<float>& spatial,const std::vector<float>& temporal){require(spatial.size()==4096*64&&temporal.size()==7*64,"position shape");require(frame==0||(t>frame&&t-frame<=6),"position age");uint32_t age=frame==0?6:t-frame-1;std::vector<float> out(ids.size()*64);for(size_t i=0;i<ids.size();++i){require(ids[i]<4096,"token ID");for(uint32_t c=0;c<64;++c)out[i*64+c]=spatial[ids[i]*64+c]+temporal[age*64+c];}return out;}
}
