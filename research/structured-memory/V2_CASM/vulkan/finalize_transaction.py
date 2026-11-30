from pathlib import Path
p=Path(__file__).with_name('lifecycle.cpp');s=p.read_text()
s=s.replace('std::vector<std::pair<uint32_t,LifeFrame>> migrations;','''std::vector<std::pair<uint32_t,LifeFrame>> migrations;
  OnFailure rollback{[&]{for(auto& change:migrations)if(!(frames.at(change.first).h==change.second.h)){try{pages.retire(change.second.h,epoch);pages.collect();}catch(...){std::terminate();}}}};''')
s=s.replace('migrations.front().second.h;concurrent->retain(held)', 'frames.at(migrations.front().first).h;concurrent->retain(held)')
old='''  for(auto& change:migrations){pages.retire(frames.at(change.first).h,epoch);pages.collect();if(verify)events<<epoch<<','<<change.first<<",RETIRE_WHILE_SUBMITTED,"<<change.second.h.block<<','<<change.second.h.generation<<','<<pages.stats().occupied<<'\\n';}
'''
assert old in s;s=s.replace(old,'')
s=s.replace('batch.wait();if(concurrent)concurrent->wait();stats.wait+=life_ms(a);','batch.wait();stats.wait+=life_ms(a);')
old='''  for(auto& change:migrations){frames[change.first]=std::move(change.second);pages.collect();if(verify)events<<epoch<<','<<change.first<<",PUBLISH_AFTER_FENCE,"<<frames.at(change.first).h.block<<','<<frames.at(change.first).h.generation<<','<<pages.stats().occupied<<'\\n';}
'''
assert old in s;s=s.replace(old,'')
at='''  if(t>=2){frozen.insert'''
publish='''  for(auto& change:migrations){auto previous=frames.at(change.first).h;frames[change.first]=std::move(change.second);pages.retire(previous,epoch);pages.collect();if(verify)events<<epoch<<','<<change.first<<",PUBLISH_AFTER_FENCE,"<<frames.at(change.first).h.block<<','<<frames.at(change.first).h.generation<<','<<pages.stats().occupied<<'\\n';}
  rollback.active=false;if(concurrent){a=LifeClock::now();concurrent->wait();stats.wait+=life_ms(a);pages.collect();if(verify)events<<epoch<<','<<t<<",SECOND_FENCE_DRAIN,0,0,"<<pages.stats().occupied<<'\\n';}
  if(t>=2){frozen.insert'''
assert at in s;s=s.replace(at,publish)
p.write_text(s)
