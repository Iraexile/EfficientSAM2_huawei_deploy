from pathlib import Path
import csv, hashlib, json, shutil

ROOT=Path(r'C:\Users\hp\EfficientSAM2')
A=ROOT/'.archive_worktree'/'research'/'structured-memory'
M=A/'manifests'
fields=['experiment_id','version','device','gpu_backend','replay_case','purpose','input_scale','metrics','sample_count','raw_result_location','acceptance_status']
rows=[
['V1-P0','V1','PC RTX 5070 Ti Laptop','PyTorch CUDA','Full / Top-K / MTP, frames 0–17, four layers','Capture dynamic SMR traces and validate replay','4096 spatial tokens; Top-K 204 tokens/layer; consumed N_k_p=9240','Masks, token IDs, RoPE mapping, replay correctness','3 groups × 18 frames × 4 layers','V1/p0/','PASS'],
['V1-P1-A','V1','PC RTX 5070 Ti Laptop','PyTorch CUDA','8×8 Any-hit, frame 7 then 7–17','Validate Window/token/RoPE mapping and same-kernel replay','Four layers; Top-K and MTP traces','27 mapping checks; attention differences','27/27 checks; 88 replay samples','V1/p1/','PASS'],
['V1-P1-B','V1','PC RTX 5070 Ti Laptop','PyTorch CUDA','54 configurations × 2 mask sources','Staged Window and Selection search','4/8/16 windows; Any-hit/Threshold/Top-K/Hybrid','Token recall, redundancy, theoretical bytes, attention delta','Representative configurations: 88 replay samples each','V1/p1/','PASS; search completed, not all candidates full inference'],
['V1-P1-C','V1','PC RTX 5070 Ti Laptop','PyTorch CUDA','3 candidates × Top-K/MTP','Closed-loop segmentation quality comparison','18 frames per configuration','IoU, per-frame output, retention, bytes, runtime','6 groups × 18 frames','V1/p1/','PASS for experiment completion; quality varies by candidate'],
['V1-P2-A','V1','Huawei Mate 80 / Maleoon 920','Vulkan','3 candidates × F7/F12/F17 × 4 layers','Natural and size-matched Gather/Window Pack microbenchmarks','36 cases','GPU kernel time, logical bytes, dispatch overhead, correctness','Warmup 5 + measured 50 per case; 72/72 byte-exact output checks','V1/p2a/','PASS for measurement; Window Pack natural-load net loss'],
['V1-P2-B','V1','PC path review','N/A','w4-threshold-0.1 + Top-K','Review data layout and full SDPA FLOPs impact','One candidate; real N_k_p semantics','Path equivalence and theoretical FLOPs','No new performance samples','V1/','REVIEW COMPLETE; insufficient evidence for system benefit'],
['SM3-A','V2 CASM','PC','NumPy','2 policies × 16 memory frames × 4 layers','Lifecycle and data-structure validation','Dynamic Logical Memory and selections','Strict recovery and replay checks','1024 strict recovery; 16 representative replays; 224 checks','V2_CASM/','PASS'],
['SM3-B','V2 CASM','PC','NumPy','10 configurations × 17 prediction times','Variable storage, Allocator, Strict Index, Gray','CASM compact storage and mappings','Recovery, attention, unit and exception tests','6120 recovery; 960 attention and related; 15 unit/exception','V2_CASM/','PASS'],
['SM3-C','V2 CASM','PC RTX 5070 Ti Laptop','PyTorch CUDA','18 main configurations × 18 frames','Online feedback closed loop','Dynamic四层 CA and Mask Decoder','Strict equivalence, masks, segmentation','18 configurations × 18 frames','V2_CASM/sm3c_results/','PARTIAL: 14 strict-equivalent; 4 D/E Segment numeric failures; 2 MTP mask divergences'],
['SM4-A','V2 CASM','PC Native','C++ CPU','32 configurations','Native core implementation and validation','12544 real reads; 2560 array comparisons','Correctness, sanitizer, lifecycle','32 configurations; later ASan/UBSan PASS','V2_CASM/native/','PASS with later sanitizer supplement; retain early unexecuted record'],
['SM4-B','V2 CASM','Huawei Mate 80 / Maleoon 920','Vulkan','16 groups','Device correctness, lifecycle, migration, performance','6272 reads; 8 fault injections','Correctness, capacity, GPU/CPU indices, full lifecycle','360 performance; 4320 single-op; 3840 GPU/CPU index; 96 format; 48 capacity trials','V2_CASM/vulkan/','CORRECTNESS PASS; no stable full-lifecycle net speedup'],
['P3.1-C0','FlashAttention archive','Huawei Mate 80 / Maleoon 920','Vulkan','Top-K F7 L0; MTP F7 L1','FP32 online-softmax C0 versus SDPA','Two fixed real dynamic Cross Replays','Correctness, score elimination, GPU time','60 measured per variant per case; 240 total; 72/72 correctness','profiling/P3_1/phase3_1/','CORRECTNESS PASS; PERFORMANCE NEGATIVE: +54.115% / +49.639%; branch stopped'],
['P4-A','P4 checkpoint 1','Huawei Mate 80 / Maleoon 920','Vulkan ncnn','24 dynamic replay + K01; K07/steady diagnostic','FP32 non-fused SDPA controlled A/B','Per-case components','GPU timestamps and strict numerical status','N=10 per case/component','profiling/P4_A/','24+K01 PASS; K07/steady strict FAIL diagnostic only'],
['P4-Deep','P4 checkpoint 2','Huawei Mate 80 / Maleoon 920','Vulkan ncnn','QK/PV, SLM, shape, scheduling','Fine-grained kernel and dispatch profiling','Real and equal-FLOPs shapes separated','GPU Timestamp, Submit/Wait, Pair Wall, speedup','Usually 12 measured per configuration','profiling/P4_B/','REPORTED; failed c2-20261129-230801-schedule has zero samples and excluded from statistics'],
['QK-CF-01-Preflight','QK confirmatory preflight','Huawei Mate 80 / Maleoon 920','Vulkan ncnn','Top-K F7 L0; MTP F7 L1','Identity, hash, capability and correctness smoke','Two real QK workloads','Input readback, correctness, hashes, timestamps','No measured performance samples','profiling/deep_profiling/edgescope_alignment/qk_cf01_preflight/','FAIL: unknown_exception after input readback, exit 21, no outputs'],
]
with (M/'EXPERIMENT_INDEX.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(fields);w.writerows(rows)
# Preserve the reproducible archive-management scripts as generated tooling, not historical evidence.
tools=M/'archive_tools';tools.mkdir(exist_ok=True)
for name in ['phase_a_inventory.py','build_phase_a_archive.py','finalize_phase_a_archive.py']:
    shutil.copy2(ROOT/'research_progress'/name,tools/name)
shutil.copy2(ROOT/'research_progress'/'phase_a_inventory.json',M/'SOURCE_INVENTORY.json')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
files=sorted(p for p in A.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt')
with (M/'SHA256SUMS.txt').open('w',encoding='utf-8',newline='\n') as f:
    for p in files:f.write(f'{sha(p)}  {p.relative_to(A).as_posix()}\n')
# Full relative-path tree, one entry per line; no external tree utility required.
with (M/'DIRECTORY_TREE.txt').open('w',encoding='utf-8',newline='\n') as f:
    f.write('research/structured-memory/\n')
    for p in sorted(A.rglob('*')):
        f.write(('DIR  ' if p.is_dir() else 'FILE ')+p.relative_to(A).as_posix()+'\n')
print(f'experiments={len(rows)} hashed_files={len(files)}')
