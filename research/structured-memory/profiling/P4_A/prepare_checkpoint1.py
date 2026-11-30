from pathlib import Path
import json,hashlib,shutil,difflib
H=Path(__file__).resolve().parent;ROOT=H.parents[1];S=ROOT/'pc/structured_memory/gpu_fine_profile';N=S/'ncnn_source_20261020/src/src';(H/'native').mkdir(parents=True,exist_ok=True);(H/'snapshots').mkdir(exist_ok=True)
for p in ('entry/src/main/cpp/CMakeLists.txt','entry/src/main/module.json5','entry/src/main/resources/base/profile/main_pages.json'):
 shutil.copy2(ROOT/p,H/'snapshots'/p.replace('/','_'))
sources=['command.cpp','command.h','pipeline.cpp','pipeline.h','layer/vulkan/sdpa_vulkan.cpp','layer/vulkan/sdpa_vulkan.h','layer/vulkan/softmax_vulkan.cpp','layer/vulkan/softmax_vulkan.h','layer/vulkan/shader/sdpa_cross.comp']
sources += ['layer/vulkan/shader/softmax_'+x+'.comp' for x in ('reduce_max','exp_sub_max','reduce_sum','div_sum')]
assets={}
for name in sources:
 p=N/name;dst=H/'snapshots'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst);assets[str(p.relative_to(ROOT))]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
(H/'source_sha256.json').write_text(json.dumps(assets,indent=2))
hook='''#pragma once
#include <command.h>
#include <pipeline.h>
#include <sstream>
#include <map>
struct P4Item {std::string name,bindings,constants;uint32_t q,lx,ly,lz,gx,gy,gz;uint64_t barriers;};
struct P4Capture {ncnn::VkCompute* target=nullptr;bool enabled=false;std::vector<P4Item> items;std::map<const ncnn::Pipeline*,std::string> names;};
extern thread_local P4Capture p4_capture;
'''
(H/'native/p4_hook.h').write_text(hook)
s=(N/'command.cpp').read_text();s='#include "p4_hook.h"\nthread_local P4Capture p4_capture;\n'+s
needle='    diagnostic_dispatch_count++;'
assert s.count(needle)==1
s=s.replace(needle,needle+'''
    bool p4_active=p4_capture.target==this;
    uint32_t p4_q=4+uint32_t(p4_capture.items.size())*3;
    if(p4_active && p4_capture.enabled) record_write_timestamp(p4_q);
    uint64_t p4_barriers=diagnostic_barrier_count;
''')
needle='    // record dispatch\n'
assert s.count(needle)>=1
s=s.replace(needle,'''    if(p4_active){
        std::ostringstream b,k;
        for(const auto& m:buffer_bindings)b<<m.dims<<":"<<m.w<<":"<<m.h<<":"<<m.d<<":"<<m.c<<":"<<m.elempack<<":"<<m.elemsize<<":"<<m.cstep<<":"<<m.buffer_offset()<<":"<<m.buffer_capacity()<<";";
        for(auto c:constants)k<<c.i<<";";
        auto found=p4_capture.names.find(pipeline);
        p4_capture.items.push_back({found==p4_capture.names.end()?"UNMAPPED":found->second,b.str(),k.str(),p4_q,pipeline->local_size_x(),pipeline->local_size_y(),pipeline->local_size_z(),uint32_t((dispatcher.w+pipeline->local_size_x()-1)/pipeline->local_size_x()),uint32_t((dispatcher.h*(dispatcher.d?dispatcher.d:1)+pipeline->local_size_y()-1)/pipeline->local_size_y()),uint32_t((dispatcher.c+pipeline->local_size_z()-1)/pipeline->local_size_z()),diagnostic_barrier_count-p4_barriers});
        if(p4_capture.enabled)record_write_timestamp(p4_q+1);
    }
'''+needle,1)
end='''        d->pending_dispatch_total += group_count_x * group_count_y * group_count_z;
    }
}'''
assert s.count(end)==1;s=s.replace(end,end[:-1]+'''    if(p4_active && p4_capture.enabled)record_write_timestamp(p4_q+2);
}''')
(H/'native/command_p4.cpp').write_text(s)
(H/'native/command_p4.diff').write_text(''.join(difflib.unified_diff((N/'command.cpp').read_text().splitlines(True),s.splitlines(True),fromfile='original_command.cpp',tofile='isolated_command_p4.cpp')))
s=(S/'native/gpu_fine_graph.cpp').read_text();s='#include "p4_hook.h"\n#include <softmax_vulkan.h>\n'+s
a=s.index('static const char *FinePhase(');b=s.index('class FineAlloc',a)
s=s[:a]+'''static const char *FinePhase(int i){return i<2?"correctness":i<6?"warmup":"measured";}
'''+s[b:]
s=s.replace('int result = 0;','''int result = 0;
  std::ofstream dispatch(base+"/fine_dispatch.csv");dispatch<<"graph,iteration,phase,layer,index,name,timestamp_begin,timestamp_after_barrier,timestamp_end,gpu_dispatch_ms,gpu_preparation_ms,lx,ly,lz,gx,gy,gz,barriers,bindings,constants\\n";
  std::ofstream modeout(base+"/fine_modes.csv");modeout<<"graph,iteration,phase,instrumented\\n";''',1)
needle='      auto *qkv = s->pipeline_sdpa_qkv_cross;'
s=s.replace(needle,needle+'''
      if(s->use_flash_attention||s->use_cooperative_matrix)throw std::runtime_error("not_original_FP32_path");
      p4_capture.names[qk]="sdpa_cross_QK";p4_capture.names[qkv]="sdpa_cross_PV";
      auto* soft=dynamic_cast<ncnn::Softmax_vulkan*>(s->qk_softmax);if(!soft)throw std::runtime_error("softmax_type");
      p4_capture.names[soft->pipeline_softmax_reduce_max]="softmax_reduce_max";
      p4_capture.names[soft->pipeline_softmax_exp_sub_max]="softmax_exp_sub_max";
      p4_capture.names[soft->pipeline_softmax_reduce_sum]="softmax_reduce_sum";
      p4_capture.names[soft->pipeline_softmax_div_sum]="softmax_div_sum";
''')
s=s.replace('for (int iteration = 0; iteration < 14; iteration++) {','''for (int iteration = 0; iteration < 26; iteration++) {
      bool instrumented=(iteration%4==1||iteration%4==2);modeout<<graph<<','<<iteration<<','<<FinePhase(iteration)<<','<<instrumented<<'\\n';''')
s=s.replace('if (cmd.create_query_pool(2)) throw std::runtime_error("query_pool " + l->name);','if (cmd.create_query_pool(128)) throw std::runtime_error("query_pool " + l->name);')
s=s.replace('          int rc;','''          p4_capture.target=l->type=="SDPA"?&cmd:nullptr;p4_capture.enabled=instrumented;p4_capture.items.clear();
          int rc;''')
s=s.replace('          cmd.record_write_timestamp(1);','''          p4_capture.target=nullptr;
          cmd.record_write_timestamp(1);''')
needle='          double queryMs = FineMs(qr);'
s=s.replace(needle,needle+'''
          if(l->type=="SDPA"){
            if(p4_capture.items.size()!=6)throw std::runtime_error("unexpected_SDPA_dispatch_count");
            if(instrumented){std::vector<uint64_t> q;if(cmd.get_query_pool_results(4,18,q))throw std::runtime_error("dispatch_queries");
              for(size_t j=0;j<p4_capture.items.size();++j){auto& d=p4_capture.items[j];if(d.name=="UNMAPPED")throw std::runtime_error("unmapped_pipeline");auto v=j*3;dispatch<<graph<<','<<iteration<<','<<FinePhase(iteration)<<','<<l->name<<','<<j<<','<<d.name<<','<<q[v]<<','<<q[v+1]<<','<<q[v+2]<<','<<FineTicksDelta(q[v+1],q[v+2],validBits)*period/1e6<<','<<FineTicksDelta(q[v],q[v+1],validBits)*period/1e6<<','<<d.lx<<','<<d.ly<<','<<d.lz<<','<<d.gx<<','<<d.gy<<','<<d.gz<<','<<d.barriers<<','<<d.bindings<<','<<d.constants<<'\\n';}
            }
          }
''')
s=s.replace('for (int top : l->tops) {','for (int top : l->tops) {\n          if(iteration>=2)continue;')
s=s.replace('if (iteration == 13)', 'if (iteration == 1)')
s=s.replace('if (checkpoints != refs.size())','if (iteration<2 && checkpoints != refs.size())')
(H/'native/p4_graph.cpp').write_text(s)
s=(ROOT/'entry/src/main/cpp/gpu_fine_bridge.cpp').read_text().replace('#include "../../../../pc/structured_memory/gpu_fine_profile/native/gpu_fine_graph.cpp"','#include "p4_graph.cpp"').replace('gpu_fine_probe','p4_probe')
(H/'native/p4_bridge.cpp').write_text(s)
s=(ROOT/'entry/src/main/ets/pages/GpuFine.ets').read_text().replace('libgpu_fine_probe','libp4_probe').replace('8714','8719').replace('struct GpuFine','struct P4Profile').replace("'/gpu-fine-profile'","'/p4-profile'")
(ROOT/'entry/src/main/ets/pages/P4Profile.ets').write_text(s)
s=(ROOT/'entry/src/main/ets/gpuprobe/GpuFineAbility.ets').read_text().replace('GpuFine','P4Profile')
(ROOT/'entry/src/main/ets/gpuprobe/P4ProfileAbility.ets').write_text(s)
types=ROOT/'entry/src/main/cpp/types/libp4_probe';types.mkdir(exist_ok=True)
for f in (ROOT/'entry/src/main/cpp/types/libgpu_fine_probe').iterdir():
 if f.is_file(): (types/f.name).write_text(f.read_text().replace('gpu_fine_probe','p4_probe'))
p=ROOT/'entry/src/main/module.json5';s=p.read_text();at=s.index('"abilities": [')+len('"abilities": [');s=s[:at]+'''\n      {"name":"P4ProfileAbility","srcEntry":"./ets/gpuprobe/P4ProfileAbility.ets","exported":true},'''+s[at:];p.write_text(s)
p=ROOT/'entry/src/main/resources/base/profile/main_pages.json';x=json.loads(p.read_text());x['src'].append('pages/P4Profile');p.write_text(json.dumps(x,indent=2))
p=ROOT/'entry/src/main/cpp/CMakeLists.txt';s=p.read_text();s+='''
# P4 isolated command instrumentation; original ncnn source/library remain read-only.
add_library(p4_probe SHARED "${SAM2_ROOT}/pc/p4/native/p4_bridge.cpp" "${SAM2_ROOT}/pc/p4/native/command_p4.cpp")
target_include_directories(p4_probe PRIVATE "${SAM2_ROOT}/pc/p4/native" "${FINE_NCNN_ROOT}/src/src" "${FINE_NCNN_ROOT}/src/src/layer" "${FINE_NCNN_ROOT}/src/src/layer/vulkan" "${FINE_NCNN_BUILD}/src" "${SAM2_ROOT}/experiments/native")
target_compile_options(p4_probe PRIVATE -O2)
target_link_libraries(p4_probe PRIVATE "${FINE_NCNN_BUILD}/src/libncnn.a" "${SAM2_ROOT}/entry/libs/${OHOS_ARCH}/libomp.so" "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libSPIRV.a" "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libglslang.a" vulkan dl pthread libace_napi.z.so libhilog_ndk.z.so)
set_target_properties(p4_probe PROPERTIES CXX_STANDARD 17 CXX_VISIBILITY_PRESET hidden)
target_link_options(p4_probe PRIVATE "-Wl,--exclude-libs,ALL" "-Wl,-Bsymbolic")
''';p.write_text(s)
print('P4 isolated source prepared; no shader math changes')
