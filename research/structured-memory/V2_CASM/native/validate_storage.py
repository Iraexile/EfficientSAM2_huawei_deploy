"""FP32->BF16 scalar RNE vs actual PyTorch CPU/CUDA including edge bit patterns."""
import subprocess,json
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OUT.mkdir(exist_ok=True)
def main():
    rng=np.random.default_rng(42);u=rng.integers(0,2**32,size=200000,dtype=np.uint32)
    edge=np.array([0,0x80000000,1,0x80000001,0x7fffff,0x800000,0x3f808000,0x3f818000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00001,0xff800001],np.uint32)
    u=np.r_[edge,u];u.tofile(OUT/'bf16_input.bin');subprocess.run([str(HERE/'build/bf16_native.exe'),str(OUT/'bf16_input.bin'),str(OUT/'bf16_native.bin')],check=True)
    actual=np.fromfile(OUT/'bf16_native.bin',np.uint16);x=torch.from_numpy(u.view(np.float32).copy());cpu=x.bfloat16().view(torch.uint16).numpy();gpu=x.cuda().bfloat16().view(torch.uint16).cpu().numpy()
    nan=((u&0x7fffffff)>0x7f800000);finite=~nan
    result=dict(values=len(u),native_vs_cpu_non_nan_mismatches=int((actual[finite]!=cpu[finite]).sum()),native_vs_cuda_non_nan_mismatches=int((actual[finite]!=gpu[finite]).sum()),native_vs_cpu_nan_mismatches=int((actual[nan]!=cpu[nan]).sum()),native_vs_cuda_nan_mismatches=int((actual[nan]!=gpu[nan]).sum()),native_nan='0x7fff',cpu_nan=[hex(int(x)) for x in np.unique(cpu[nan])],cuda_nan=[hex(int(x)) for x in np.unique(gpu[nan])])
    np.savez(OUT/'bf16_oracle.npz',input_bits=u,native=actual,cpu=cpu,cuda=gpu)
    # Exhaustive 16-bit unpack is exactly an integer shift, including NaN payloads.
    codes=np.arange(65536,dtype=np.uint16);restored=(codes.astype(np.uint32)<<16).view(np.float32)
    assert np.array_equal(restored.view(np.uint32),codes.astype(np.uint32)<<16)
    codes.tofile(OUT/'bf16_all_codes.bin');subprocess.run([str(HERE/'build/bf16_native.exe'),str(OUT/'bf16_all_codes.bin'),str(OUT/'bf16_unpacked.bin'),'unpack'],check=True)
    assert np.array_equal(np.fromfile(OUT/'bf16_unpacked.bin',np.uint32),codes.astype(np.uint32)<<16)
    result['exhaustive_unpack_patterns']=65536
    (OUT/'storage_precision.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
