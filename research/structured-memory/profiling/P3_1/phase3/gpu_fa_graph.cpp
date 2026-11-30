#include <net.h>
#include <gpu.h>
#include <command.h>
#include <pipeline.h>
#include <sdpa_vulkan.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "suite_rope_layout.h"

using FineClock = std::chrono::steady_clock;
static double FineMs(FineClock::time_point t) {
  return std::chrono::duration<double, std::milli>(FineClock::now() - t).count();
}
static const char *FinePhase(int iteration) {
  if (iteration == 0) return "cold";
  if (iteration <= 3) return "warmup";
  return "measured";
}
class FineAlloc : public ncnn::VkBlobAllocator {
public:
  FineAlloc(const ncnn::VulkanDevice *d) : VkBlobAllocator(d) {}
  std::map<ncnn::VkBufferMemory *, size_t> sizes;
  size_t live = 0, peak = 0;
  ncnn::VkBufferMemory *fastMalloc(size_t n) override {
    auto *p = VkBlobAllocator::fastMalloc(n);
    if (p) {
      sizes[p] = n; live += n; peak = std::max(peak, live);
      printf("FA_ALLOC event=malloc ptr=%p requested_bytes=%zu live_bytes=%zu peak_bytes=%zu\n", (void*)p, n, live, peak);
    }
    return p;
  }
  void fastFree(ncnn::VkBufferMemory *p) override {
    auto it = sizes.find(p);
    if (it != sizes.end()) {
      const size_t n = it->second; live -= n; sizes.erase(it);
      printf("FA_ALLOC event=free ptr=%p requested_bytes=%zu live_bytes=%zu peak_bytes=%zu\n", (void*)p, n, live, peak);
    }
    VkBlobAllocator::fastFree(p);
  }
};
struct FineRef { size_t n; std::string pc, onnx; };
struct FineCompare {
  double maxabs = 0, maxrel = 0, rel_l2 = 0, rms = 0;
  size_t bad = 0, nonfinite = 0, total = 0;
  bool pass = false;
};
static FineCompare FineCheck(const std::vector<float> &a, const std::string &path,
                             const std::string &graph, int iteration,
                             const std::string &label, std::ofstream &csv) {
  std::ifstream f(path, std::ios::binary);
  std::vector<float> b(a.size());
  if (!f.read(reinterpret_cast<char *>(b.data()), b.size() * 4))
    throw std::runtime_error("ref_read " + path);
  FineCompare s; s.total = a.size();
  double ss = 0, refss = 0;
  for (size_t i = 0; i < a.size(); i++) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { s.nonfinite++; continue; }
    double av = a[i], bv = b[i];
    double d = std::abs(av - bv);
    s.maxabs = std::max(s.maxabs, d);
    s.maxrel = std::max(s.maxrel, d / std::max(std::abs(bv), 1e-12));
    ss += d * d; refss += bv * bv;
    if (d > 1e-4 + 1e-4 * std::abs(bv)) s.bad++;
  }
  s.rms = std::sqrt(ss / std::max<size_t>(a.size(), 1));
  s.rel_l2 = std::sqrt(ss / std::max(refss, 1e-30));
  s.pass = s.bad == 0 && s.nonfinite == 0;
  printf("FINE_COMPARE graph=%s iteration=%d phase=%s label=%s maxabs=%.9g "
         "maxrel=%.9g rel_l2=%.9g rms=%.9g violations=%zu total=%zu "
         "nonfinite=%zu pass=%d\n", graph.c_str(), iteration, FinePhase(iteration),
         label.c_str(), s.maxabs, s.maxrel, s.rel_l2, s.rms, s.bad, s.total,
         s.nonfinite, int(s.pass));
  csv << graph << ',' << iteration << ',' << FinePhase(iteration) << ','
      << label << ',' << a.size() << ",float32," << std::setprecision(12)
      << s.maxabs << ',' << s.maxrel << ',' << s.rel_l2 << ',' << s.rms << ','
      << s.nonfinite << ',' << s.bad << ',' << s.bad / double(std::max<size_t>(a.size(), 1))
      << ',' << int(s.pass) << ',' << path << '\n';
  csv.flush();
  return s;
}
static uint64_t FineTicksDelta(uint64_t a, uint64_t b, uint32_t validBits) {
  if (b >= a) return b - a;
  if (validBits > 0 && validBits < 64) {
    const uint64_t modulus = uint64_t(1) << validBits;
    return (b + modulus) - a;
  }
  throw std::runtime_error("timestamp_wraparound_64bit");
}
int RunGpuFineGraph(const char *directory) {
  const std::string base(directory);
  const std::string graph = base.substr(base.find_last_of("/\\") + 1);
  int result = 0;
  std::ofstream samples(base + "/fine_samples.csv");
  samples << "graph,layer_index,layer_name,layer_type,iteration,phase,gpu_ms,"
             "host_encode_ms,host_submit_wait_ms,query_read_ms,timestamp0,timestamp1,"
             "timestamp_period_ns,timestamp_valid_bits,workgroups,dispatch_count,"
             "barrier_count,command_buffer_count,queue_submit_count,fence_wait_count,"
             "alloc_live_bytes,alloc_peak_bytes,scope\n";
  std::ofstream iterations(base + "/fine_iterations.csv");
  iterations << "graph,iteration,phase,input_prepare_ms,sum_layer_gpu_ms,host_encode_ms,"
                "host_submit_wait_ms,readback_ms,compare_save_ms,diagnostic_wall_ms,"
                "peak_requested_bytes,checkpoints,iteration_result\n";
  std::ofstream correctness(base + "/fine_correctness.csv");
  correctness << "graph,iteration,phase,label,elements,dtype,maxabs,maxrel,relative_l2,"
                 "rms,nonfinite,violations,violation_ratio,pass,reference\n";
  std::ofstream runtime(base + "/fine_runtime.csv");
  runtime << "graph,layer_index,layer_name,layer_type,use_flash_attention,"
             "use_cooperative_matrix,qk_local_x,qk_local_y,qk_local_z,"
             "qkv_local_x,qkv_local_y,qkv_local_z,softmax_type,path\n";
  std::ofstream emptyLog(base + "/fine_empty.csv");
  emptyLog << "graph,iteration,phase,gpu_ms,host_encode_ms,host_submit_wait_ms,"
              "query_read_ms,timestamp0,timestamp1,dispatch_count\n";
  ncnn::create_gpu_instance();
  if (ncnn::get_gpu_count() < 1) return 2;
  auto *dev = ncnn::get_gpu_device(0);
  auto &gpu = ncnn::get_gpu_info(0);
  uint32_t queueCount = 0;
  ncnn::vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical_device(), &queueCount, nullptr);
  std::vector<VkQueueFamilyProperties> queues(queueCount);
  ncnn::vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical_device(), &queueCount, queues.data());
  const uint32_t validBits = queues.at(gpu.compute_queue_family_index()).timestampValidBits;
  const float period = gpu.timestamp_period();
  printf("FINE_BASE=%s\nFINE_DEVICE name=%s driver=%u api=%u vendor=%u device=%u\n"
         "FINE_TIMESTAMP period_ns=%.9g valid_bits=%u compute_queue_family=%u "
         "compute_queue_count=%u iterations=2 cold=1 warmup=1 measured=0 scope=correctness_smoke\n",
         base.c_str(), gpu.device_name(), gpu.driver_version(), gpu.api_version(),
         gpu.vendor_id(), gpu.device_id(), period, validBits,
         gpu.compute_queue_family_index(), gpu.compute_queue_count());
  const VkPhysicalDeviceLimits &limits = gpu.physicalDeviceProperties().limits;
  printf("FA_VULKAN_LIMITS maxComputeSharedMemorySize=%u maxComputeWorkGroupInvocations=%u "
         "maxComputeWorkGroupSize=%u,%u,%u maxComputeWorkGroupCount=%u,%u,%u "
         "maxPushConstantsSize=%u maxStorageBufferRange=%u minStorageBufferOffsetAlignment=%llu "
         "maxPerStageDescriptorStorageBuffers=%u maxBoundDescriptorSets=%u\n",
         limits.maxComputeSharedMemorySize, limits.maxComputeWorkGroupInvocations,
         limits.maxComputeWorkGroupSize[0], limits.maxComputeWorkGroupSize[1], limits.maxComputeWorkGroupSize[2],
         limits.maxComputeWorkGroupCount[0], limits.maxComputeWorkGroupCount[1], limits.maxComputeWorkGroupCount[2],
         limits.maxPushConstantsSize, limits.maxStorageBufferRange,
         (unsigned long long)limits.minStorageBufferOffsetAlignment,
         limits.maxPerStageDescriptorStorageBuffers, limits.maxBoundDescriptorSets);
  printf("FA_SUBGROUP size=%u min=%u max=%u maxComputeWorkGroupSubgroups=%u "
         "supportedOperations=0x%x basic=%d vote=%d arithmetic=%d ballot=%d shuffle=%d "
         "shuffleRelative=%d clustered=%d quad=%d sizeControl=%d fullSubgroups=%d\n",
         gpu.subgroup_size(), gpu.min_subgroup_size(), gpu.max_subgroup_size(),
         gpu.max_compute_workgroup_subgroups(), gpu.support_subgroup_ops(),
         int(gpu.support_subgroup_ops() & VK_SUBGROUP_FEATURE_BASIC_BIT),
         int(gpu.support_subgroup_ops() & VK_SUBGROUP_FEATURE_VOTE_BIT),
         int(gpu.support_subgroup_ops() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT),
         int(gpu.support_subgroup_ops() & VK_SUBGROUP_FEATURE_BALLOT_BIT),
         int(gpu.support_subgroup_ops() & VK_SUBGROUP_FEATURE_SHUFFLE_BIT),
         int(gpu.support_subgroup_ops() & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT),
         int(gpu.support_subgroup_ops() & VK_SUBGROUP_FEATURE_CLUSTERED_BIT),
         int(gpu.support_subgroup_ops() & VK_SUBGROUP_FEATURE_QUAD_BIT),
         int(gpu.support_subgroup_size_control()), int(gpu.support_compute_full_subgroups()));
  printf("FA_FP32_OPTIONS fp16_packed=%d fp16_storage=%d fp16_arithmetic=%d "
         "cooperative_matrix=disabled_for_C0 input_compute_output=float32 scale_default=0.0625 "
         "actual_register_count=N/A spill_count=N/A reason=core_vulkan_has_no_generic_query\n",
         0, 0, 0);
  if (validBits == 0 || period <= 0) {
    printf("FINE_FAILURE reason=timestamp_not_supported\nFINE_EXIT=30\n");
    return 30;
  }
  FineAlloc alloc(dev);
  ncnn::VkStagingAllocator staging(dev);
  try {
    auto load = FineClock::now();
    ncnn::Net net;
    net.opt.use_vulkan_compute = true;
    net.opt.use_packing_layout = false;
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = net.opt.use_fp16_uniform = false;
    net.opt.blob_vkallocator = &alloc;
    net.opt.workspace_vkallocator = &alloc;
    net.opt.staging_vkallocator = &staging;
    net.set_vulkan_device(0);
    if (net.load_param((base + "/model.param").c_str()))
      throw std::runtime_error("load_param");
    int unsupported = 0;
    for (size_t i = 0; i < net.layers().size(); i++) {
      auto *l = net.layers()[i];
      bool meta = l->type == "Input" || l->type == "Split";
      printf("FINE_MAP index=%zu type=%s name=%s vulkan=%d metadata=%d\n", i,
             l->type.c_str(), l->name.c_str(), int(l->support_vulkan), int(meta));
      if (!meta && !l->support_vulkan) unsupported++;
    }
    if (unsupported) throw std::runtime_error("GPU_UNSUPPORTED_COUNT " + std::to_string(unsupported));
    if (net.load_model((base + "/model.bin").c_str()))
      throw std::runtime_error("load_model");
    printf("FINE_LOAD ms=%.6f\n", FineMs(load));
    for (size_t i = 0; i < net.layers().size(); i++) {
      auto *l = net.layers()[i];
      if (l->type != "SDPA") continue;
      auto *s = dynamic_cast<ncnn::SDPA_vulkan *>(l);
      if (!s) throw std::runtime_error("SDPA_runtime_not_vulkan");
      auto *qk = s->pipeline_sdpa_qk_cross;
      auto *qkv = s->pipeline_sdpa_qkv_cross;
      const bool experimental = s->experimental_fp32_flash != 0;
      auto *fa = s->pipeline_sdpa_fa[7];
      const char *path = experimental ? "C0_FP32_ONLINE_SOFTMAX_Bq4_Bkv32_Bd32" : "FP32_NONFUSED_QK_SOFTMAX_QKV";
      if (experimental && (!s->use_flash_attention || s->use_cooperative_matrix || !fa))
        throw std::runtime_error("C0_PIPELINE_CREATION_OR_FALLBACK_FAILURE");
      printf("FINE_RUNTIME_SDPA layer=%s flash=%d experimental_fp32=%d coopmat=%d "
             "qk_local=%u,%u,%u qkv_local=%u,%u,%u fa_local=%u,%u,%u softmax=%s path=%s "
             "c0_static_shared_bytes=%zu full_score_buffer_in_flash=0\n", l->name.c_str(),
             int(s->use_flash_attention), int(experimental), int(s->use_cooperative_matrix),
             qk->local_size_x(), qk->local_size_y(), qk->local_size_z(),
             qkv->local_size_x(), qkv->local_size_y(), qkv->local_size_z(),
             fa ? fa->local_size_x() : 0, fa ? fa->local_size_y() : 0, fa ? fa->local_size_z() : 0,
             s->qk_softmax ? s->qk_softmax->type.c_str() : "NULL", path,
             experimental ? (size_t)(4 * (4 * 33 + 32 * 33 + 4 * 33 + 3) + 4 * fa->local_size_x()) : 0);
      runtime << graph << ',' << i << ',' << l->name << ',' << l->type << ','
              << int(s->use_flash_attention) << ',' << int(s->use_cooperative_matrix)
              << ',' << qk->local_size_x() << ',' << qk->local_size_y() << ',' << qk->local_size_z()
              << ',' << qkv->local_size_x() << ',' << qkv->local_size_y() << ',' << qkv->local_size_z()
              << ',' << (s->qk_softmax ? s->qk_softmax->type : "NULL")
              << ',' << path << '\n';
    }
    runtime.flush();
    // Empty timestamp pairs estimate query overhead without any compute dispatch.
    for (int it = 0; it < 2; it++) {
      auto begin = FineClock::now();
      ncnn::VkCompute cmd(dev);
      if (cmd.create_query_pool(2)) throw std::runtime_error("empty_query_pool");
      cmd.record_write_timestamp(0); cmd.record_write_timestamp(1);
      double enc = FineMs(begin);
      auto sub = FineClock::now();
      if (cmd.submit_and_wait()) throw std::runtime_error("empty_submit");
      double wait = FineMs(sub);
      auto qr = FineClock::now(); std::vector<uint64_t> ticks(2);
      if (cmd.get_query_pool_results(0, 2, ticks)) throw std::runtime_error("empty_query_read");
      double qms = FineMs(qr);
      double gpuMs = FineTicksDelta(ticks[0], ticks[1], validBits) * period / 1e6;
      printf("FINE_EMPTY iteration=%d phase=%s gpu_ms=%.9g encode_ms=%.6f submit_wait_ms=%.6f\n",
             it, FinePhase(it), gpuMs, enc, wait);
      emptyLog << graph << ',' << it << ',' << FinePhase(it) << ',' << std::setprecision(12)
               << gpuMs << ',' << enc << ',' << wait << ',' << qms << ',' << ticks[0] << ','
               << ticks[1] << ",0\n";
    }
    emptyLog.flush();
    SuiteRoPELayout rope(dev, net.opt);
    std::map<std::string, FineRef> refs;
    std::ifstream mf(base + "/refs.txt");
    std::string key, p, o; size_t n;
    while (mf >> key >> n >> p >> o) refs[key] = {n, p, o};
    if (refs.empty()) throw std::runtime_error("refs_count");
    std::map<std::string, std::vector<int>> shapes;
    std::ifstream shapeFile(base + "/shapes.txt");
    std::string sn; int sd, sw, sh, sz, sc;
    while (shapeFile >> sn >> sd >> sw >> sh >> sz >> sc) shapes[sn] = {sd, sw, sh, sz, sc};
    std::vector<ncnn::VkMat> source(net.blobs().size());
    std::vector<int> inputBlobIds;
    auto up = FineClock::now(); ncnn::VkCompute upload(dev); size_t uploaded = 0;
    std::ifstream inputs(base + "/inputs.txt");
    std::string inputName, dtype, file; int dims, w, h, d, c, batch;
    std::vector<ncnn::Mat> host;
    while (inputs >> inputName >> dims >> w >> h >> d >> c >> batch >> dtype >> file) {
      printf("FINE_INPUT name=%s dims=%d w=%d h=%d d=%d c=%d batch=%d dtype=%s\n",
             inputName.c_str(), dims, w, h, d, c, batch, dtype.c_str());
      if (dtype != "float32" || batch != 1) throw std::runtime_error("UNSUPPORTED_INPUT_DTYPE_OR_BATCH");
      ncnn::Mat m;
      if (dims == 1) m.create(w, (size_t)4u);
      else if (dims == 2) m.create(w, h, (size_t)4u);
      else if (dims == 3) m.create(w, h, c, (size_t)4u);
      else if (dims == 4) m.create(w, h, d, c, (size_t)4u);
      else throw std::runtime_error("input_rank");
      std::ifstream f(base + "/" + file, std::ios::binary);
      size_t plane = size_t(w) * h * d;
      for (int ch = 0; ch < c; ch++)
        if (!f.read(static_cast<char *>(m.channel(ch).data), plane * 4))
          throw std::runtime_error("input_read " + inputName);
      host.push_back(m); uploaded += plane * c * 4; bool found = false;
      for (size_t j = 0; j < net.blobs().size(); j++) if (net.blobs()[j].name == inputName) {
        upload.record_upload(host.back(), source[j], net.opt); inputBlobIds.push_back(j); found = true;
      }
      if (!found) throw std::runtime_error("input_name " + inputName);
    }
    if (host.empty()) throw std::runtime_error("input_manifest_empty");
    for (auto &b : source) if (!b.empty() && b.elempack != 1) {
      ncnn::VkMat plain; dev->convert_packing(b, plain, 1, 1, upload, net.opt); b = plain;
    }
    if (upload.submit_and_wait()) throw std::runtime_error("upload_submit");
    printf("FINE_UPLOAD ms=%.6f bytes=%zu includes_file_read=1\n", FineMs(up), uploaded);
    host.clear();
    std::vector<int> initialUses(net.blobs().size());
    for (auto *l : net.layers()) for (int b : l->bottoms) initialUses[b]++;
    for (int iteration = 0; iteration < 2; iteration++) {
      printf("FINE_ITERATION_BEGIN graph=%s iteration=%d phase=%s\n", graph.c_str(), iteration, FinePhase(iteration));
      auto graphBegin = FineClock::now();
      std::vector<ncnn::VkMat> blobs(net.blobs().size());
      std::vector<int> uses = initialUses;
      auto prep = FineClock::now(); ncnn::VkCompute reset(dev);
      for (int b : inputBlobIds) reset.record_clone(source[b], blobs[b], net.opt);
      if (reset.submit_and_wait()) throw std::runtime_error("input_reset_submit");
      double prepMs = FineMs(prep);
      double encTotal = 0, waitTotal = 0, readTotal = 0, compareTotal = 0, gpuTotal = 0;
      size_t checkpoints = 0; int iterationResult = 0;
      for (size_t i = 0; i < net.layers().size(); i++) {
        auto *l = net.layers()[i];
        if (l->type == "Input") continue;
        auto start = FineClock::now();
        if (l->type == "Split") {
          for (int t : l->tops) blobs[t] = blobs[l->bottoms[0]];
          samples << graph << ',' << i << ',' << l->name << ',' << l->type << ',' << iteration
                  << ',' << FinePhase(iteration) << ",0," << FineMs(start)
                  << ",0,0,,," << period << ',' << validBits
                  << ",0,0,0,0,0,0," << alloc.live << ',' << alloc.peak
                  << ",GPU_BUFFER_METADATA_ALIAS\n";
        } else if (l->type == "Reshape") {
          auto it = shapes.find(l->name);
          if (it == shapes.end()) throw std::runtime_error("missing_static_shape");
          auto shape = it->second; auto m = blobs[l->bottoms[0]];
          size_t oldplane = size_t(m.w) * m.h * m.d;
          size_t newplane = size_t(shape[1]) * shape[2] * shape[3];
          if (m.elempack != 1 || m.elemsize != 4 || (m.c != 1 && oldplane != m.cstep) ||
              oldplane * m.c != newplane * shape[4] || (shape[4] != 1 && newplane % 4))
            throw std::runtime_error("reshape_noncontiguous " + l->name);
          m.dims = shape[0]; m.w = shape[1]; m.h = shape[2]; m.d = shape[3]; m.c = shape[4];
          m.cstep = (newplane + 3) / 4 * 4; blobs[l->tops[0]] = m;
          samples << graph << ',' << i << ',' << l->name << ',' << l->type << ',' << iteration
                  << ',' << FinePhase(iteration) << ",0," << FineMs(start)
                  << ",0,0,,," << period << ',' << validBits
                  << ",0,0,0,0,0,0," << alloc.live << ',' << alloc.peak
                  << ",GPU_BUFFER_METADATA_ALIAS\n";
        } else {
          ncnn::VkCompute cmd(dev);
          if (cmd.create_query_pool(2)) throw std::runtime_error("query_pool " + l->name);
          cmd.record_write_timestamp(0);
          std::vector<ncnn::VkMat> ins, outs(l->tops.size());
          for (int b : l->bottoms) {
            if (blobs[b].empty()) throw std::runtime_error("missing " + l->name);
            ins.push_back(blobs[b]);
          }
          int rc;
          if (l->type == "Slice" && l->name.rfind("unbind_", 0) == 0)
            rc = rope.split(ins[0], outs, cmd, net.opt);
          else if (l->type == "Concat" && ins.size() == 2 && ins[0].dims == 4 && ins[0].w == 1)
            rc = rope.join(ins, outs[0], cmd, net.opt);
          else if (l->one_blob_only) {
            ncnn::VkMat empty;
            rc = l->forward(ins.empty() ? empty : ins[0], outs[0], cmd, net.opt);
          } else rc = l->forward(ins, outs, cmd, net.opt);
          if (rc) throw std::runtime_error("vk_forward " + l->name + " rc=" + std::to_string(rc));
          for (size_t oi = 0; oi < outs.size(); oi++) if (outs[oi].elempack != 1) {
            ncnn::VkMat plain; dev->convert_packing(outs[oi], plain, 1, 1, cmd, net.opt); outs[oi] = plain;
          }
          cmd.record_write_timestamp(1);
          double enc = FineMs(start);
          auto sub = FineClock::now(); rc = cmd.submit_and_wait(); double wait = FineMs(sub);
          if (rc) throw std::runtime_error("vk_submit " + l->name + " rc=" + std::to_string(rc));
          auto qr = FineClock::now(); std::vector<uint64_t> ticks(2);
          if (cmd.get_query_pool_results(0, 2, ticks)) throw std::runtime_error("query_read " + l->name);
          double queryMs = FineMs(qr);
          uint64_t delta = FineTicksDelta(ticks[0], ticks[1], validBits);
          double gpuMs = delta * period / 1e6;
          encTotal += enc; waitTotal += wait; gpuTotal += gpuMs;
          printf("FINE_OP graph=%s iteration=%d phase=%s index=%zu name=%s type=%s "
                 "gpu_ms=%.9g encode_ms=%.6f submit_wait_ms=%.6f query_read_ms=%.6f "
                 "workgroups=%llu dispatches=%llu barriers=%llu live=%zu peak=%zu\n",
                 graph.c_str(), iteration, FinePhase(iteration), i, l->name.c_str(), l->type.c_str(),
                 gpuMs, enc, wait, queryMs,
                 (unsigned long long)cmd.pending_dispatch_total(),
                 (unsigned long long)cmd.diagnostic_dispatch_count,
                 (unsigned long long)cmd.diagnostic_barrier_count, alloc.live, alloc.peak);
          samples << graph << ',' << i << ',' << l->name << ',' << l->type << ',' << iteration
                  << ',' << FinePhase(iteration) << ',' << std::setprecision(12) << gpuMs << ',' << enc
                  << ',' << wait << ',' << queryMs << ',' << ticks[0] << ',' << ticks[1] << ',' << period
                  << ',' << validBits << ',' << cmd.pending_dispatch_total() << ','
                  << cmd.diagnostic_dispatch_count << ',' << cmd.diagnostic_barrier_count
                  << ",1,1,1," << alloc.live << ',' << alloc.peak
                  << ",VULKAN_FORWARD_PLUS_UNPACK\n";
          samples.flush();
          for (size_t j = 0; j < outs.size(); j++) {
            if (outs[j].empty()) throw std::runtime_error("empty " + l->name);
            blobs[l->tops[j]] = outs[j];
          }
        }
        for (int top : l->tops) {
          const auto &blob = net.blobs()[top].name;
          auto r = refs.find(blob); if (r == refs.end()) continue;
          ncnn::Mat m; auto t = FineClock::now(); ncnn::VkCompute read(dev);
          read.record_download(blobs[top], m, net.opt);
          if (read.submit_and_wait()) throw std::runtime_error("read_submit " + blob);
          double readms = FineMs(t); readTotal += readms; t = FineClock::now();
          if (m.elempack != 1) { ncnn::Mat plain; ncnn::convert_packing(m, plain, 1, net.opt); m = plain; }
          if (m.elempack != 1 || m.elemsize != 4) throw std::runtime_error("read_type " + blob);
          std::vector<float> a; size_t plane = size_t(m.w) * m.h * m.d;
          for (int ch = 0; ch < m.c; ch++) {
            const float *v = m.channel(ch); a.insert(a.end(), v, v + plane);
          }
          if (a.size() != r->second.n) throw std::runtime_error("read_shape " + blob);
          auto check = FineCheck(a, base + "/" + r->second.pc, graph, iteration,
                                 l->name + "/ONNX_REFERENCE", correctness);
          if (!check.pass) { result = 10; iterationResult = 10; }
          if (r->second.pc != r->second.onnx) {
            auto check2 = FineCheck(a, base + "/" + r->second.onnx, graph, iteration,
                                    l->name + "/PC_GOLDEN", correctness);
            if (!check2.pass) { result = 10; iterationResult = 10; }
          }
          if (iteration == 1) {
            std::ofstream f(base + "/gpu_" + blob + ".bin", std::ios::binary);
            f.write(reinterpret_cast<const char *>(a.data()), a.size() * 4);
          }
          compareTotal += FineMs(t); checkpoints++;
          printf("FINE_READBACK graph=%s iteration=%d blob=%s bytes=%zu ms=%.6f\n",
                 graph.c_str(), iteration, blob.c_str(), a.size() * 4, readms);
        }
        for (int b : l->bottoms) if (--uses[b] == 0) blobs[b].release();
      }
      double wall = FineMs(graphBegin);
      printf("FINE_ITERATION_SUMMARY graph=%s iteration=%d phase=%s input_prepare_ms=%.6f "
             "sum_layer_gpu_ms=%.9g encode_ms=%.6f submit_wait_ms=%.6f readback_ms=%.6f "
             "compare_save_ms=%.6f wall_ms=%.6f peak=%zu checkpoints=%zu result=%d\n",
             graph.c_str(), iteration, FinePhase(iteration), prepMs, gpuTotal, encTotal, waitTotal,
             readTotal, compareTotal, wall, alloc.peak, checkpoints, iterationResult);
      iterations << graph << ',' << iteration << ',' << FinePhase(iteration) << ',' << std::setprecision(12)
                 << prepMs << ',' << gpuTotal << ',' << encTotal << ',' << waitTotal << ',' << readTotal
                 << ',' << compareTotal << ',' << wall << ',' << alloc.peak << ',' << checkpoints
                 << ',' << iterationResult << '\n';
      iterations.flush();
      if (checkpoints != refs.size()) throw std::runtime_error("incomplete");
    }
    std::ifstream proc("/proc/self/status"); std::string line;
    while (std::getline(proc, line)) if (line.rfind("VmRSS:", 0) == 0 || line.rfind("VmHWM:", 0) == 0)
      printf("FINE_PROCESS %s\n", line.c_str());
  } catch (const std::exception &e) {
    printf("FINE_FAILURE graph=%s reason=%s\n", graph.c_str(), e.what()); result = 20;
  }
  printf("FINE_EXIT=%d\n", result);
  return result;
}
