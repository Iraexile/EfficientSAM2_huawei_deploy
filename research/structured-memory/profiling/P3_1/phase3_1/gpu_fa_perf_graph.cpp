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

using PerfClock = std::chrono::steady_clock;
static double PerfMs(PerfClock::time_point t) { return std::chrono::duration<double, std::milli>(PerfClock::now() - t).count(); }
static const char *PerfPhase(int it) { return it < 3 ? "warmup" : it < 13 ? "measured" : "correctness"; }
class PerfAlloc : public ncnn::VkBlobAllocator {
public:
  PerfAlloc(const ncnn::VulkanDevice *d) : VkBlobAllocator(d) {}
  std::map<ncnn::VkBufferMemory *, size_t> sizes; size_t live = 0, peak = 0;
  ncnn::VkBufferMemory *fastMalloc(size_t n) override {
    auto *p = VkBlobAllocator::fastMalloc(n);
    if (p) { sizes[p] = n; live += n; peak = std::max(peak, live); }
    return p;
  }
  void fastFree(ncnn::VkBufferMemory *p) override {
    auto it = sizes.find(p); if (it != sizes.end()) { live -= it->second; sizes.erase(it); }
    VkBlobAllocator::fastFree(p);
  }
};
struct PerfRef { size_t n; std::string pc, onnx; };
static uint64_t PerfTicks(uint64_t a, uint64_t b, uint32_t bits) {
  if (b >= a) return b - a;
  if (bits > 0 && bits < 64) return b + (uint64_t(1) << bits) - a;
  throw std::runtime_error("timestamp_wraparound_64bit");
}
static std::string Csv(const std::string &s) {
  std::string r = "\""; for (char c : s) { if (c == '"') r += "\"\""; else r += c; } return r + "\"";
}
static void Check(const std::vector<float> &a, const std::string &path, const std::string &label,
                  const std::string &meta, std::ofstream &csv, int &result) {
  std::ifstream f(path, std::ios::binary); std::vector<float> b(a.size());
  if (!f.read(reinterpret_cast<char *>(b.data()), b.size() * 4)) throw std::runtime_error("ref_read " + path);
  double maxabs = 0, maxrel = 0, ss = 0, refss = 0; size_t bad = 0, nonfinite = 0;
  for (size_t i = 0; i < a.size(); i++) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { nonfinite++; continue; }
    double av = a[i], bv = b[i], d = std::abs(av - bv);
    maxabs = std::max(maxabs, d); maxrel = std::max(maxrel, d / std::max(std::abs(bv), 1e-12));
    ss += d * d; refss += bv * bv; if (d > 1e-4 + 1e-4 * std::abs(bv)) bad++;
  }
  bool pass = bad == 0 && nonfinite == 0; if (!pass) result = 10;
  printf("P31_COMPARE %s label=%s maxabs=%.9g maxrel=%.9g rel_l2=%.9g rms=%.9g violations=%zu nonfinite=%zu pass=%d\n",
         meta.c_str(), label.c_str(), maxabs, maxrel, std::sqrt(ss / std::max(refss, 1e-30)),
         std::sqrt(ss / std::max<size_t>(a.size(), 1)), bad, nonfinite, int(pass));
  csv << meta << ',' << Csv(label) << ',' << a.size() << ",float32," << std::setprecision(12) << maxabs << ','
      << maxrel << ',' << std::sqrt(ss / std::max(refss, 1e-30)) << ',' << std::sqrt(ss / std::max<size_t>(a.size(), 1))
      << ',' << nonfinite << ',' << bad << ',' << int(pass) << ',' << Csv(path) << '\n'; csv.flush();
}
int RunGpuFaPerfGraph(const char *directory, const char *caseName, const char *variant, int round, int position, int run) {
  const std::string base(directory), graph = base.substr(base.find_last_of("/\\") + 1);
  const std::string metaPrefix = std::string(caseName) + "," + variant + "," + std::to_string(round) + "," +
                                 std::to_string(position) + "," + std::to_string(run);
  int result = 0;
  std::ofstream samples(base + "/p31_samples.csv");
  samples << "case,variant,round,abba_position,run,iteration,phase,layer_index,layer_name,layer_type,gpu_ms,"
             "host_encode_ms,host_submit_wait_ms,query_read_ms,timestamp0,timestamp1,timestamp_period_ns,timestamp_valid_bits,"
             "workgroups,dispatch_count,barrier_count,command_buffer_count,queue_submit_count,fence_wait_count,"
             "alloc_live_bytes,alloc_peak_bytes,scope\n";
  std::ofstream correctness(base + "/p31_correctness.csv");
  correctness << "case,variant,round,abba_position,run,label,elements,dtype,maxabs,maxrel,relative_l2,rms,nonfinite,violations,pass,reference\n";
  std::ofstream runtime(base + "/p31_runtime.csv");
  runtime << "case,variant,round,abba_position,run,key,value\n";
  ncnn::create_gpu_instance(); if (ncnn::get_gpu_count() < 1) return 2;
  auto *dev = ncnn::get_gpu_device(0); auto &gpu = ncnn::get_gpu_info(0); uint32_t qc = 0;
  ncnn::vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical_device(), &qc, nullptr);
  std::vector<VkQueueFamilyProperties> queues(qc);
  ncnn::vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical_device(), &qc, queues.data());
  const uint32_t bits = queues.at(gpu.compute_queue_family_index()).timestampValidBits; const float period = gpu.timestamp_period();
  if (!bits || period <= 0) return 30;
  printf("P31_DEVICE %s device=%s driver=%u api=%u period_ns=%.9g valid_bits=%u warmups=3 measured=10 correctness=1 readback_in_timed=0\n",
         metaPrefix.c_str(), gpu.device_name(), gpu.driver_version(), gpu.api_version(), period, bits);
  runtime << metaPrefix << ",device," << Csv(gpu.device_name()) << '\n' << metaPrefix << ",timestamp_period_ns," << period << '\n'
          << metaPrefix << ",timestamp_valid_bits," << bits << '\n';
  PerfAlloc alloc(dev); ncnn::VkStagingAllocator staging(dev);
  try {
    auto loadBegin = PerfClock::now(); ncnn::Net net;
    net.opt.use_vulkan_compute = true; net.opt.use_packing_layout = false;
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = false; net.opt.use_fp16_arithmetic = net.opt.use_fp16_uniform = false;
    net.opt.blob_vkallocator = &alloc; net.opt.workspace_vkallocator = &alloc; net.opt.staging_vkallocator = &staging;
    net.set_vulkan_device(0);
    if (net.load_param((base + "/model.param").c_str())) throw std::runtime_error("load_param");
    if (net.load_model((base + "/model.bin").c_str())) throw std::runtime_error("load_model");
    for (size_t i = 0; i < net.layers().size(); i++) {
      auto *l = net.layers()[i]; bool meta = l->type == "Input" || l->type == "Split";
      if (!meta && !l->support_vulkan) throw std::runtime_error("unsupported_layer " + l->name);
      if (l->type == "SDPA") {
        auto *s = dynamic_cast<ncnn::SDPA_vulkan *>(l); if (!s) throw std::runtime_error("SDPA_not_vulkan");
        bool experimental = s->experimental_fp32_flash != 0; auto *fa = s->pipeline_sdpa_fa[7];
        if ((std::string(variant) == "flash") != experimental) throw std::runtime_error("variant_pipeline_mismatch");
        if (experimental && (!s->use_flash_attention || s->use_cooperative_matrix || !fa || fa->local_size_x() != 256))
          throw std::runtime_error("C0_pipeline_creation_or_fallback_failure");
        if (!experimental && (s->use_flash_attention || s->use_cooperative_matrix)) throw std::runtime_error("baseline_not_nonfused_fp32");
        printf("P31_RUNTIME %s sdpa_path=%s fa_local=%u shared_bytes=%zu\n", metaPrefix.c_str(),
               experimental ? "C0_Bq4_Bkv32_Bd32_FP32" : "FP32_NONFUSED_QK_SOFTMAX_QKV",
               fa ? fa->local_size_x() : 0, experimental ? size_t(6352) : size_t(0));
        runtime << metaPrefix << ",sdpa_path," << (experimental ? "C0_Bq4_Bkv32_Bd32_FP32" : "FP32_NONFUSED_QK_SOFTMAX_QKV") << '\n'
                << metaPrefix << ",c0_static_shared_bytes," << (experimental ? "6352" : "0") << '\n';
      }
    }
    runtime << metaPrefix << ",net_load_ms," << PerfMs(loadBegin) << '\n';
    std::map<std::string, PerfRef> refs; std::ifstream mf(base + "/refs.txt"); std::string key, p, o; size_t n;
    while (mf >> key >> n >> p >> o) refs[key] = {n, p, o};
    if (refs.size() != 2) throw std::runtime_error("expected_raw_and_final_refs");
    std::map<std::string, std::vector<int>> shapes; std::ifstream sf(base + "/shapes.txt");
    std::string sn; int sd, sw, sh, sz, sc; while (sf >> sn >> sd >> sw >> sh >> sz >> sc) shapes[sn] = {sd, sw, sh, sz, sc};
    std::vector<ncnn::VkMat> source(net.blobs().size()); std::vector<int> inputIds;
    ncnn::VkCompute upload(dev); std::ifstream inputs(base + "/inputs.txt");
    std::string inputName, dtype, file; int dims, w, h, d, c, batch; std::vector<ncnn::Mat> host;
    while (inputs >> inputName >> dims >> w >> h >> d >> c >> batch >> dtype >> file) {
      if (dtype != "float32" || batch != 1) throw std::runtime_error("input_dtype_batch"); ncnn::Mat m;
      if (dims == 1) m.create(w, (size_t)4u); else if (dims == 2) m.create(w, h, (size_t)4u);
      else if (dims == 3) m.create(w, h, c, (size_t)4u); else if (dims == 4) m.create(w, h, d, c, (size_t)4u);
      else throw std::runtime_error("input_rank");
      std::ifstream f(base + "/" + file, std::ios::binary); size_t plane = size_t(w) * h * d;
      for (int ch = 0; ch < c; ch++) if (!f.read(static_cast<char *>(m.channel(ch).data), plane * 4)) throw std::runtime_error("input_read");
      host.push_back(m); bool found = false;
      for (size_t j = 0; j < net.blobs().size(); j++) if (net.blobs()[j].name == inputName) {
        upload.record_upload(host.back(), source[j], net.opt); inputIds.push_back(j); found = true;
      }
      if (!found) throw std::runtime_error("input_name");
    }
    if (host.empty()) throw std::runtime_error("input_manifest_empty");
    for (auto &b : source) if (!b.empty() && b.elempack != 1) { ncnn::VkMat plain; dev->convert_packing(b, plain, 1, 1, upload, net.opt); b = plain; }
    if (upload.submit_and_wait()) throw std::runtime_error("upload_submit"); host.clear();
    std::vector<int> initialUses(net.blobs().size()); for (auto *l : net.layers()) for (int b : l->bottoms) initialUses[b]++;
    for (int it = 0; it < 14; it++) {
      const bool checkIteration = it == 13;
      std::vector<ncnn::VkMat> blobs(net.blobs().size()); std::vector<int> uses = initialUses; ncnn::VkCompute reset(dev);
      for (int b : inputIds) reset.record_clone(source[b], blobs[b], net.opt);
      if (reset.submit_and_wait()) throw std::runtime_error("input_reset_submit");
      for (size_t i = 0; i < net.layers().size(); i++) {
        auto *l = net.layers()[i]; if (l->type == "Input") continue;
        if (l->type == "Split") { for (int t : l->tops) blobs[t] = blobs[l->bottoms[0]]; }
        else if (l->type == "Reshape") {
          auto sit = shapes.find(l->name); if (sit == shapes.end()) throw std::runtime_error("missing_shape");
          auto shape = sit->second; auto m = blobs[l->bottoms[0]]; size_t oldplane = size_t(m.w) * m.h * m.d;
          size_t newplane = size_t(shape[1]) * shape[2] * shape[3];
          if (m.elempack != 1 || m.elemsize != 4 || (m.c != 1 && oldplane != m.cstep) || oldplane * m.c != newplane * shape[4] || (shape[4] != 1 && newplane % 4)) throw std::runtime_error("reshape_noncontiguous");
          m.dims = shape[0]; m.w = shape[1]; m.h = shape[2]; m.d = shape[3]; m.c = shape[4]; m.cstep = (newplane + 3) / 4 * 4; blobs[l->tops[0]] = m;
        } else {
          auto begin = PerfClock::now(); ncnn::VkCompute cmd(dev); if (cmd.create_query_pool(2)) throw std::runtime_error("query_pool");
          cmd.record_write_timestamp(0); std::vector<ncnn::VkMat> ins, outs(l->tops.size());
          for (int b : l->bottoms) { if (blobs[b].empty()) throw std::runtime_error("missing_blob"); ins.push_back(blobs[b]); }
          int rc = l->one_blob_only ? l->forward(ins.empty() ? ncnn::VkMat() : ins[0], outs[0], cmd, net.opt) : l->forward(ins, outs, cmd, net.opt);
          if (rc) throw std::runtime_error("vk_forward " + l->name);
          for (auto &out : outs) if (out.elempack != 1) { ncnn::VkMat plain; dev->convert_packing(out, plain, 1, 1, cmd, net.opt); out = plain; }
          cmd.record_write_timestamp(1); double enc = PerfMs(begin); auto sub = PerfClock::now(); rc = cmd.submit_and_wait(); double wait = PerfMs(sub);
          if (rc) throw std::runtime_error("vk_submit"); auto qr = PerfClock::now(); std::vector<uint64_t> ticks(2);
          if (cmd.get_query_pool_results(0, 2, ticks)) throw std::runtime_error("query_read"); double qms = PerfMs(qr);
          double gpuMs = PerfTicks(ticks[0], ticks[1], bits) * period / 1e6;
          samples << metaPrefix << ',' << it << ',' << PerfPhase(it) << ',' << i << ',' << l->name << ',' << l->type << ','
                  << std::setprecision(12) << gpuMs << ',' << enc << ',' << wait << ',' << qms << ',' << ticks[0] << ',' << ticks[1] << ','
                  << period << ',' << bits << ',' << cmd.pending_dispatch_total() << ',' << cmd.diagnostic_dispatch_count << ','
                  << cmd.diagnostic_barrier_count << ",1,1,1," << alloc.live << ',' << alloc.peak << ",VULKAN_FORWARD_PLUS_UNPACK\n";
          samples.flush();
          printf("P31_SAMPLE %s it=%d phase=%s layer=%s gpu_ms=%.9g encode_ms=%.6f submit_wait_ms=%.6f dispatch=%llu barrier=%llu live=%zu peak=%zu\n",
                 metaPrefix.c_str(), it, PerfPhase(it), l->name.c_str(), gpuMs, enc, wait,
                 (unsigned long long)cmd.diagnostic_dispatch_count, (unsigned long long)cmd.diagnostic_barrier_count, alloc.live, alloc.peak);
          for (size_t j = 0; j < outs.size(); j++) { if (outs[j].empty()) throw std::runtime_error("empty_output"); blobs[l->tops[j]] = outs[j]; }
        }
        if (checkIteration) for (int top : l->tops) {
          auto r = refs.find(net.blobs()[top].name); if (r == refs.end()) continue;
          ncnn::Mat m; ncnn::VkCompute read(dev); read.record_download(blobs[top], m, net.opt); if (read.submit_and_wait()) throw std::runtime_error("read_submit");
          if (m.elempack != 1) { ncnn::Mat plain; ncnn::convert_packing(m, plain, 1, net.opt); m = plain; }
          size_t plane = size_t(m.w) * m.h * m.d; std::vector<float> a;
          for (int ch = 0; ch < m.c; ch++) { const float *v = m.channel(ch); a.insert(a.end(), v, v + plane); }
          if (a.size() != r->second.n) throw std::runtime_error("read_shape");
          std::string blob = net.blobs()[top].name;
          Check(a, base + "/" + r->second.pc, blob + "/PRIMARY", metaPrefix, correctness, result);
          if (r->second.pc != r->second.onnx) Check(a, base + "/" + r->second.onnx, blob + "/SECONDARY", metaPrefix, correctness, result);
          std::ofstream out(base + "/gpu_" + blob + ".bin", std::ios::binary); out.write(reinterpret_cast<const char *>(a.data()), a.size() * 4);
        }
        for (int b : l->bottoms) if (--uses[b] == 0) blobs[b].release();
      }
    }
    runtime << metaPrefix << ",final_live_bytes," << alloc.live << '\n' << metaPrefix << ",final_peak_bytes," << alloc.peak << '\n'; runtime.flush();
  } catch (const std::exception &e) { printf("P31_FAILURE %s reason=%s\n", metaPrefix.c_str(), e.what()); result = 20; }
  printf("P31_EXIT=%d\n", result); return result;
}
