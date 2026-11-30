// Isolated checkpoint-2 replay. Original graph, shaders and FP32 inputs unchanged.
#include <future>
#include <memory>
struct C2Schedule {
 const ncnn::VulkanDevice* dev; FineAlloc alloc; ncnn::VkStagingAllocator staging; ncnn::Net net;
 std::string dir; int worker; std::vector<ncnn::VkMat> source; std::vector<int> inputs;
 std::map<std::string,std::array<int,5>> shapes;
 std::vector<float> reference; int output=-1;
 std::ofstream timeline,checks;
 C2Schedule(const std::string& path,int w):dev(ncnn::get_gpu_device(0)),alloc(dev),staging(dev),dir(path),worker(w){
  timeline.open(dir+"/fine_schedule_timeline_w"+std::to_string(w)+".csv");
  timeline<<"mode,round,repeat,worker,submission,dispatch,name,begin_tick,end_tick,barrier_begin_tick,gpu_ms,host_encode_begin_ns,host_encode_end_ns,host_submit_begin_ns,host_fence_return_ns\n";
  checks.open(dir+"/fine_schedule_checks_w"+std::to_string(w)+".csv");checks<<"variant,elements,maxabs,maxrel,violations,nonfinite,pass\n";
  auto& o=net.opt;o.use_vulkan_compute=true;o.use_packing_layout=false;o.use_fp16_packed=o.use_fp16_storage=o.use_fp16_arithmetic=o.use_fp16_uniform=false;
  o.use_cooperative_matrix=false;o.use_shader_local_memory=false;o.blob_vkallocator=&alloc;o.workspace_vkallocator=&alloc;o.staging_vkallocator=&staging;net.set_vulkan_device(0);
  if(net.load_param((dir+"/model.param").c_str())||net.load_model((dir+"/model.bin").c_str()))throw std::runtime_error("schedule load");
  for(auto* l:net.layers())if(l->type!="Input"&&l->type!="Split"&&!l->support_vulkan)throw std::runtime_error("schedule CPU path");
  std::ifstream sf(dir+"/shapes.txt");std::string name;std::array<int,5> s;while(sf>>name>>s[0]>>s[1]>>s[2]>>s[3]>>s[4])shapes[name]=s;
  source.resize(net.blobs().size());std::ifstream in(dir+"/inputs.txt");int dims,wid,hei,dep,ch,batch;std::string dtype,file;ncnn::VkCompute up(dev);std::vector<ncnn::Mat> hosts;
  while(in>>name>>dims>>wid>>hei>>dep>>ch>>batch>>dtype>>file){
   if(dtype!="float32"||batch!=1)throw std::runtime_error("schedule dtype");ncnn::Mat m;
   if(dims==1)m.create(wid,(size_t)4u);else if(dims==2)m.create(wid,hei,(size_t)4u);else if(dims==3)m.create(wid,hei,ch,(size_t)4u);else m.create(wid,hei,dep,ch,(size_t)4u);
   std::ifstream f(dir+"/"+file,std::ios::binary);for(int c=0;c<ch;++c)if(!f.read(reinterpret_cast<char*>(m.channel(c).data),size_t(wid)*hei*dep*4))throw std::runtime_error("schedule input");
   hosts.push_back(m);for(size_t i=0;i<net.blobs().size();++i)if(net.blobs()[i].name==name){up.record_clone(hosts.back(),source[i],net.opt);inputs.push_back(int(i));}
  }if(up.submit_and_wait())throw std::runtime_error("schedule upload");
  std::ifstream rf(dir+"/refs.txt");size_t count;std::string r,g;while(rf>>name>>count>>r>>g){for(size_t i=0;i<net.blobs().size();++i)if(net.blobs()[i].name==name){output=int(i);reference.resize(count);std::ifstream f(dir+"/"+r,std::ios::binary);if(!f.read(reinterpret_cast<char*>(reference.data()),count*4))throw std::runtime_error("schedule reference");}}
  if(output<0)throw std::runtime_error("schedule missing reference");
 }
 static int64_t ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(FineClock::now().time_since_epoch()).count();}
 struct Result{double wall=0,gpu=0,encode=0,wait=0;size_t peak=0;int submits=0;bool pass=true;};
 Result run(int mode,int round,int repeat,bool verify){
  Result result;auto start=FineClock::now();std::vector<ncnn::VkMat> blobs(net.blobs().size());ncnn::VkCompute reset(dev);
  for(int i:inputs)reset.record_clone(source[i],blobs[i],net.opt);if(reset.submit_and_wait())throw std::runtime_error("schedule reset");
  std::unique_ptr<ncnn::VkCompute> cmd;int64_t encodeBegin=0;size_t named=0;
  auto begin=[&](){cmd.reset(new ncnn::VkCompute(dev));if(cmd->create_query_pool(512))throw std::runtime_error("schedule queries");cmd->record_write_timestamp(0);p4_capture.target=cmd.get();p4_capture.enabled=true;p4_capture.items.clear();named=0;encodeBegin=ns();};
  auto submit=[&](){p4_capture.target=nullptr;cmd->record_write_timestamp(1);auto encodeEnd=ns(),subBegin=ns();if(cmd->submit_and_wait())throw std::runtime_error("schedule submit");auto fenceReturn=ns();
   std::vector<uint64_t> ticks(2);if(cmd->get_query_pool_results(0,2,ticks))throw std::runtime_error("schedule timestamp");result.gpu+=FineTicksDelta(ticks[0],ticks[1],64)*dev->info.timestamp_period()/1e6;result.encode+=(encodeEnd-encodeBegin)/1e6;result.wait+=(fenceReturn-subBegin)/1e6;
   std::vector<uint64_t> q(4+3*p4_capture.items.size());if(!p4_capture.items.empty()&&cmd->get_query_pool_results(4,uint32_t(3*p4_capture.items.size()),q))throw std::runtime_error("schedule dispatch timestamp");
   for(size_t i=0;i<p4_capture.items.size();++i){auto& d=p4_capture.items[i];timeline<<mode<<','<<round<<','<<repeat<<','<<worker<<','<<result.submits<<','<<i<<','<<d.name<<','<<q[d.q+1]<<','<<q[d.q+2]<<','<<q[d.q]<<','<<FineTicksDelta(q[d.q+1],q[d.q+2],64)*dev->info.timestamp_period()/1e6<<','<<encodeBegin<<','<<encodeEnd<<','<<subBegin<<','<<fenceReturn<<'\n';}++result.submits;cmd.reset();};
  if(mode)begin();
  for(auto* l:net.layers()){
   if(l->type=="Input")continue;
   if(l->type=="Split"){for(int t:l->tops)blobs[t]=blobs[l->bottoms[0]];continue;}
   if(l->type=="Reshape"){auto s=shapes.at(l->name);auto m=blobs[l->bottoms[0]];size_t old=size_t(m.w)*m.h*m.d*m.c,plane=size_t(s[1])*s[2]*s[3];if(m.elempack!=1||old!=plane*s[4]||(s[4]!=1&&plane%4))throw std::runtime_error("schedule reshape");m.dims=s[0];m.w=s[1];m.h=s[2];m.d=s[3];m.c=s[4];m.cstep=(plane+3)/4*4;blobs[l->tops[0]]=m;continue;}
   if(!mode)begin();
   if(l->type=="SDPA"){auto* a=dynamic_cast<ncnn::SDPA_vulkan*>(l);if(!a||a->use_flash_attention||a->use_cooperative_matrix)throw std::runtime_error("schedule path");p4_capture.names[a->pipeline_sdpa_qk_cross]="QK";p4_capture.names[a->pipeline_sdpa_qkv_cross]="PV";auto* sm=dynamic_cast<ncnn::Softmax_vulkan*>(a->qk_softmax);p4_capture.names[sm->pipeline_softmax_reduce_max]="SoftmaxMax";p4_capture.names[sm->pipeline_softmax_exp_sub_max]="SoftmaxExp";p4_capture.names[sm->pipeline_softmax_reduce_sum]="SoftmaxSum";p4_capture.names[sm->pipeline_softmax_div_sum]="SoftmaxDiv";}
   std::vector<ncnn::VkMat> ins,outs(l->tops.size());for(int i:l->bottoms)ins.push_back(blobs[i]);int rc=l->one_blob_only?l->forward(ins[0],outs[0],*cmd,net.opt):l->forward(ins,outs,*cmd,net.opt);if(rc)throw std::runtime_error("schedule forward");
   for(size_t i=named;i<p4_capture.items.size();++i)if(p4_capture.items[i].name=="UNMAPPED")p4_capture.items[i].name=l->name+"/"+l->type;named=p4_capture.items.size();
   for(size_t i=0;i<outs.size();++i){if(outs[i].elempack!=1){ncnn::VkMat plain;dev->convert_packing(outs[i],plain,1,1,*cmd,net.opt);outs[i]=plain;}blobs[l->tops[i]]=outs[i];}if(!mode)submit();
  }
  if(mode)submit();result.wall=FineMs(start);result.peak=alloc.peak;
  if(verify){ncnn::Mat host;ncnn::VkCompute read(dev);read.record_clone(blobs[output],host,net.opt);if(read.submit_and_wait())throw std::runtime_error("schedule read");result.pass=C2Compare(host,reference,"mode"+std::to_string(mode)+"_r"+std::to_string(round),checks);}
  timeline.flush();return result;
 }
};
static int RunScheduling(const std::string& dir){
 ncnn::create_gpu_instance();C2Schedule a(dir,0),b(dir,1);std::ofstream samples(dir+"/fine_schedule_samples.csv");samples<<"mode,round,repeat,pair_wall_ms,sum_gpu_ms,sum_encode_ms,sum_submit_wait_ms,submissions,peak_requested_worker0,peak_requested_worker1,pass\n";
 auto run=[&](int mode,int round,int repeat,bool verify){auto start=FineClock::now();C2Schedule::Result x,y;if(mode==2){auto f=std::async(std::launch::async,[&]{return a.run(2,round,repeat,verify);});y=b.run(2,round,repeat,verify);x=f.get();}else{x=a.run(mode,round,repeat,verify);y=b.run(mode,round,repeat,verify);}samples<<mode<<','<<round<<','<<repeat<<','<<FineMs(start)<<','<<x.gpu+y.gpu<<','<<x.encode+y.encode<<','<<x.wait+y.wait<<','<<x.submits+y.submits<<','<<x.peak<<','<<y.peak<<','<<(x.pass&&y.pass)<<'\n';samples.flush();if(!x.pass||!y.pass)throw std::runtime_error("schedule correctness gate");};
 for(int mode=0;mode<3;++mode){run(mode,-2,0,true);run(mode,-1,0,false);}
 std::array<int,3> order{0,1,2};int round=0;do{for(int mode:order)for(int rep=0;rep<2;++rep)run(mode,round,rep,round==5&&rep==1);++round;}while(std::next_permutation(order.begin(),order.end()));
 std::cout<<"C2_SCHEDULE_COMPLETE queues="<<ncnn::get_gpu_info(0).compute_queue_count()<<" mode0=per-layer mode1=batch mode2=two-independent-batched-workers\n";return 0;
}
