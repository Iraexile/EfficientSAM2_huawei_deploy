from pathlib import Path
p=Path(__file__).with_name('lifecycle.cpp');s=p.read_text()
s=s.replace('mode==0?64*1024*1024:4','(mode==0||mode==4)?64*1024*1024:4')
at='else {for(uint32_t b=0;b<3;++b)'
replacement='''else if(mode==4){
 // Supplemental four-way comparison. Same shader branches, output, capacity and lifetime.
 std::array<std::pair<uint32_t,uint32_t>,4> configs{{{1,4},{2,4},{1,2},{2,2}}};
 uint64_t e=1000;for(auto item:configs){storage=item.second;format=casm::Format(storage);sample(item.first,++e,true,99,0,0,false);for(uint32_t w=0;w<2;++w)sample(item.first,++e,false,98,w,0,false);}
 for(uint32_t round=0;round<4;++round)for(uint32_t repeat=0;repeat<3;++repeat)for(uint32_t slot=0;slot<4;++slot){auto item=configs[(slot+round)%4];storage=item.second;format=casm::Format(storage);sample(item.first,++e,false,round,repeat,slot,true);}
 std::cout<<"STORAGE_LIFECYCLE_COMPLETE fresh_samples=48 correctness_lifecycles=4\\n";
 }
 else {for(uint32_t b=0;b<3;++b)'''
assert at in s;s=s.replace(at,replacement);p.write_text(s)
