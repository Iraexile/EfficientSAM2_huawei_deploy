static int RunLifeFaults(const std::string& dir){Context c;casm::Pool p(0,3*4096);Buffer gpu(c,3*4096,false),readback(c,4096,true);std::ofstream out(dir+"/fine_faults.csv");out<<"test,status\n";
 auto reject=[&](const char* name,auto action){bool failed=false;try{action();}catch(const std::exception&){failed=true;}casm::require(failed,"expected rejection missing");out<<name<<",PASS\n";};
 auto old=p.allocate(200,1,16,casm::Format::FP32);Submission init(c,&p);init.retain(old);vkCmdFillBuffer(init.cmd,gpu.buffer,0,4096,0x3f800000);barrier(init.cmd);init.submit();init.wait();
 reject("wrong_epoch",[&]{p.resolve(old,201);});auto pending=p.allocate(200,1,16,casm::Format::FP32);
 {Submission migration(c,&p);migration.retain(old);migration.retain(pending);VkBufferCopy r{0,4096,4096};vkCmdCopyBuffer(migration.cmd,gpu.buffer,gpu.buffer,1,&r);barrier(migration.cmd);migration.submit();
  // Inject failure after submission, before table publication. Old handle remains current.
  p.retire(pending,200);p.collect();p.resolve(old,200);casm::require(p.resolve(pending,200,true).pod.reference_count>0,"pending freed");out<<"migration_rollback_deferred_target,PASS\n";migration.wait();}
 reject("rollback_target_stale",[&]{p.resolve(pending,200);});
 {Submission s(c,&p);s.retain(old);VkBufferCopy r{0,0,4096};vkCmdCopyBuffer(s.cmd,gpu.buffer,readback.buffer,1,&r);barrier(s.cmd);s.submit();s.wait();std::vector<uint32_t> words(1024);readback.host_read(words.data(),4096);for(auto v:words)casm::require(v==0x3f800000,"rollback source damaged");out<<"rollback_old_gpu_data_preserved,PASS\n";}
 reject("oom_does_not_publish",[&]{p.allocate(200,2,64,casm::Format::FP32);});p.resolve(old,200);
 {Submission cancelled(c,&p);cancelled.retain(old);p.retire(old,200);p.collect();casm::require(!p.empty(),"recording lease lost");}casm::require(p.empty(),"cancelled recording leak");out<<"cancel_recorded_reference,PASS\n";
 auto newer=p.allocate(200,3,16,casm::Format::FP32);casm::require(newer.generation!=old.generation,"generation not advanced");reject("stale_generation",[&]{p.resolve(old,200);});
 {Submission a(c,&p),b(c,&p);a.retain(newer);b.retain(newer);vkCmdFillBuffer(a.cmd,gpu.buffer,0,4096,0x12345678);barrier(a.cmd);VkBufferCopy r{0,0,4096};vkCmdCopyBuffer(b.cmd,gpu.buffer,readback.buffer,1,&r);barrier(b.cmd);a.submit();b.submit();p.retire(newer,200);p.collect();casm::require(!p.empty(),"closed epoch prematurely recycled");a.wait();casm::require(!p.empty(),"second submitted lease lost");b.wait();casm::require(p.empty(),"epoch drain leak");out<<"epoch_close_two_submitted_references,PASS\n";}
 std::cout<<"LIFECYCLE_FAULTS_PASS\n";return 0;}
