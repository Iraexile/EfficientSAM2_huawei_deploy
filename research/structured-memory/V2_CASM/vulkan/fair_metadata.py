"""Use selected original IDs, never force Dense to upload a full identity table."""
from pathlib import Path
H=Path(__file__).resolve().parent;p=H/'lifecycle.cpp';s=p.read_text()
s=s.replace('casm::Selection selection;};','casm::Selection selection;std::array<std::vector<uint32_t>,4> original_ids;};')
s=s.replace('auto selection=casm::select(v.h,input.mask[f],layout);stats.index', 'auto selection=casm::select(v.h,input.mask[f],layout);std::array<std::vector<uint32_t>,4> original;for(uint32_t l=0;l<4;++l)for(auto slot:selection.strict[l])original[l].push_back(selection.ids[slot]);stats.index')
s=s.replace('LifeFrame{target,true,true,std::move(selection)}', 'LifeFrame{target,true,true,std::move(selection),std::move(original)}')
s=s.replace('v.selection=std::move(selection);v.selected=true;', 'v.selection=std::move(selection);v.original_ids=std::move(original);v.selected=true;')
s=s.replace('index=v.selection.strict[l];ids=v.selection.ids;', 'index=v.selection.strict[l];ids=v.original_ids[l];')
s=s.replace('n,uint32_t(ids.size()),4096,f?', 'n,pages.resolve(v.h,epoch).pod.valid_tokens,4096,f?')
p.write_text(s)
for prefix in ('life','bits'):
 for shader in ('compact','gather','position'):
  text=(H/f'shaders/{prefix}_{shader}.comp').read_text()
  if shader=='gather':text=text.replace('p.id_base_words+src','p.id_base_words+r')
  (H/f'shaders/{"fair" if prefix=="life" else "fairbits"}_{shader}.comp').write_text(text)
p=H/'operator_profile.cpp';s=p.read_text()
s=s.replace('auto h=b<2?dense:compact;auto words=', 'std::vector<uint32_t> selected_ids;for(auto offset:index)selected_ids.push_back(ids[offset]);ids=std::move(selected_ids);auto h=b<2?dense:compact;auto words=')
s=s.replace('uint32_t(index.size()),uint32_t(ids.size()),4096,', 'uint32_t(index.size()),pages.resolve(h,1).pod.valid_tokens,4096,')
p.write_text(s)
