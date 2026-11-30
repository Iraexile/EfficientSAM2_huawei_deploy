import json
# Real trace constants (P0): N_k=28700 = 7*4096+28; TopK N_k_p=9240 = 4096+1020+4096+28
NQ = 4096
D = 256       # internal dim (after projection), all heads combined
KV_IN = 64    # memory feature channels (k_proj/v_proj input)
FIXED = 4096 + 4096 + 28  # cond frame + latest frame + obj ptr
n_orig = 1020
# P2-A natural load, w4thr01_topk frame 7, structured pruned-region token counts per layer
n_struct = {'L0': 2384, 'L1': 3984, 'L2': 2080, 'L3': 1984}

def sdpa_gflop(n):
    return 4 * NQ * D * n / 1e9

def proj_gflop(n):
    return 2 * 2 * KV_IN * D * n / 1e9  # k_proj + v_proj

e0_n = FIXED + n_orig
print(f'E0 N_k_p={e0_n}  SDPA={sdpa_gflop(e0_n):.2f} GFLOP/layer  proj={proj_gflop(e0_n):.3f}')
tot0 = 4 * sdpa_gflop(e0_n)
tot1 = 0
for l, ns in n_struct.items():
    n1 = FIXED + ns
    r = n1 / e0_n
    tot1 += sdpa_gflop(n1)
    print(f'E1 {l} N_k_p={n1}  SDPA={sdpa_gflop(n1):.2f} GFLOP  ratio={r:.3f} (+{(r-1)*100:.1f}%)')
print(f'frame SDPA: E0={tot0:.1f}  E1={tot1:.1f} GFLOP  ratio={tot1/tot0:.3f} (+{(tot1/tot0-1)*100:.1f}%)')
print(f'frame k/v proj: E0={4*proj_gflop(e0_n):.2f}  E1={sum(proj_gflop(FIXED+ns) for ns in n_struct.values()):.2f} GFLOP')
print(f'per-token SDPA share: {4*NQ*D/(4*NQ*D+2*2*KV_IN*D)*100:.1f}%')
