"""Add independently selected packed storage; preserve FP32 baseline source backup."""
from pathlib import Path
p=Path(__file__).with_name('lifecycle.cpp');s=p.read_text()
s=s.replace('uint32_t base,bool compact){','uint32_t base,bool compact,casm::Format format){').replace('b.valid_tokens,256,b.pins','b.valid_tokens,64*uint32_t(format),b.pins')
s=s.replace('std::ofstream& operators){','std::ofstream& operators,casm::Format format=casm::Format::FP32){')
s=s.replace('4096,casm::Format::FP32','4096,format').replace('uint32_t(selection.ids.size()),casm::Format::FP32','uint32_t(selection.ids.size()),format')
s=s.replace('Buffer staging(c,4096*256,true);staging.host_write(input.feature[frame].data(),4096*256);', 'uint32_t bytes=4096*64*uint32_t(format);Buffer staging(c,bytes,true);std::vector<uint16_t> packed;if(format==casm::Format::FP32)staging.host_write(input.feature[frame].data(),bytes);else{packed.resize(4096*64);for(size_t i=0;i<packed.size();++i)packed[i]=casm::bf16(input.feature[frame][i]);staging.host_write(packed.data(),bytes);}')
s=s.replace('region{0,offset,4096*256}', 'region{0,offset,bytes}')
s=s.replace('uint32_t(meta.size()),false)', 'uint32_t(meta.size()),false,format)').replace('uint32_t(meta.size()),v.compact)', 'uint32_t(meta.size()),v.compact,format)')
s=s.replace('cfg>>mode>>baseline>>depth>>capacity;casm::require', 'uint32_t storage=4;cfg>>mode>>baseline>>depth>>capacity;casm::require')
# Optional fifth config word; do not put the failed optional extraction into bool(cfg).
s=s.replace('"life config");Context c;', '"life config");if(!(cfg>>storage))storage=4;casm::require(storage==2||storage==4,"format");auto format=casm::Format(storage);Context c;')
s=s.replace('depth,events,operators);', 'depth,events,operators,format);')
s=s.replace('feature_allocate_request,checks\\n', 'feature_allocate_request,checks,storage_bytes\\n')
s=s.replace("<<r.checks<<'\\n'", "<<r.checks<<','<<storage<<'\\n'")
p.write_text(s)
# BF16 is uint32-packed, two values/word; no BF16 or FP16 arithmetic.
root=p.parent
for name in ('compact','gather','position'):
 text=(root/f'shaders/life_{name}.comp').read_text()
 if name!='position':text=text.replace('idx[h+13]!=256u','(idx[h+13]!=256u&&idx[h+13]!=128u)')
 if name=='compact':
  text=text.replace('uint i=gl_GlobalInvocationID.x;if(i>=p.count*64u)return;', 'uint width=idx[h+13]/4u;uint i=gl_GlobalInvocationID.x;if(i>=p.count*width)return;')
  text=text.replace('uint r=i/64u,c=i%64u','uint r=i/width,c=i%width').replace('src*64u+c','src*width+c')
 if name=='gather':
  text=text.replace('uint si=p.src_base_words+src*64u+c;', 'bool packed=idx[h+13]==128u;uint si=p.src_base_words+src*(packed?32u:64u)+(packed?c/2u:c);')
  text=text.replace('outdata[p.dst_base_words+i]=a[si];','uint word=a[si];outdata[p.dst_base_words+i]=packed?((word>>((c&1u)*16u))&65535u)<<16u:word;')
 (root/f'shaders/bits_{name}.comp').write_text(text)
print('storage extension prepared')
