# P1 Structured Window selection core library.
#
# Memory layout in the pruned region (per consumed mask, length 5*4096):
#   5 memory frames x 4096 spatial tokens, tokens in raster order over a 64x64 grid.
# A window of size w groups w x w spatially adjacent tokens; the 64x64 grid becomes
# (64/w) x (64/w) windows. Selection maps the original token-level bool mask to a
# window-level bool mask, then expands back to explicit token ids in ORIGINAL memory
# order (ascending token index = original position, so RoPE index mapping is the
# identity over the kept subset).
import numpy as np

GRID = 64          # 64x64 = 4096 tokens per memory frame
NFRAMES = 5        # consumed mask covers 5 memory frames
TOKENS_PER_FRAME = GRID * GRID


def token_window_ids(w):
    """token index (0..4095) -> window id for a frame, for window size w."""
    side = GRID // w
    r = np.arange(TOKENS_PER_FRAME) // GRID
    c = np.arange(TOKENS_PER_FRAME) % GRID
    return (r // w) * side + (c // w)


def window_token_ids(w):
    """window id -> sorted token ids within the window (ascending = raster order)."""
    side = GRID // w
    ids = token_window_ids(w)
    order = np.argsort(ids, kind="stable")
    counts = np.bincount(ids, minlength=side * side)
    out, off = [], 0
    for n in counts:
        out.append(order[off:off + n])
        off += n
    return out  # list of np arrays, each w*w


def mask_to_window_counts(mask4096, w):
    """bool [4096] -> selected-token count per window [nwin]."""
    side = GRID // w
    m = mask4096.reshape(side, w, side, w)
    return m.sum(axis=(1, 3)).reshape(-1)


def select_windows(counts, mode, param=None):
    """counts [nwin] -> bool window mask."""
    if mode == "anyhit":
        return counts > 0
    if mode == "threshold":
        # window selected iff (selected tokens in window)/(window capacity) >= t;
        # capacity inferred: nwin = (GRID/w)^2  ->  w*w = GRID^2/nwin
        capacity = TOKENS_PER_FRAME / counts.size
        return (counts / capacity) >= param
    if mode == "topk":
        k = int(param)
        n = counts.size
        k = min(k, n)
        order = np.argsort(-counts, kind="stable")
        sel = np.zeros(n, dtype=bool)
        sel[order[:k]] = True
        sel &= counts > 0  # never select empty windows even if k exceeds non-empty count
        return sel
    if mode == "hybrid":
        # param = (threshold_t, topk_k): union of both selections
        t, k = param
        return select_windows(counts, "threshold", t) | select_windows(counts, "topk", k)
    raise ValueError(mode)


def select_windows_threshold_frac(counts, w, t):
    """threshold: window selected iff (selected tokens in window)/(w*w) >= t."""
    return (counts / float(w * w)) >= t


def expand_windows(win_mask, w):
    """bool [nwin] -> sorted token ids (ascending, original memory order)."""
    wti = window_token_ids(w)
    ids = [wti[i] for i in np.nonzero(win_mask)[0]]
    if not ids:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate(ids)


def structured_token_mask(mask5x4096, w, mode, param=None):
    """Full pipeline on a consumed mask [5*4096] bool.
    Returns (new_mask [5*4096] bool, stats dict).
    Selection is per memory frame; frame order and token order preserved.
    """
    assert mask5x4096.size == NFRAMES * TOKENS_PER_FRAME
    new_mask = np.zeros_like(mask5x4096)
    orig_tokens, read_tokens, sel_windows, covered = 0, 0, 0, 0
    for f in range(NFRAMES):
        seg = mask5x4096[f * TOKENS_PER_FRAME:(f + 1) * TOKENS_PER_FRAME]
        counts = mask_to_window_counts(seg, w)
        win = select_windows(counts, mode, param)
        ids = expand_windows(win, w)
        new_seg = np.zeros(TOKENS_PER_FRAME, dtype=bool)
        new_seg[ids] = True
        new_mask[f * TOKENS_PER_FRAME:(f + 1) * TOKENS_PER_FRAME] = new_seg
        orig_tokens += int(seg.sum())
        read_tokens += int(ids.size)
        sel_windows += int(win.sum())
        covered += int((seg & new_seg).sum())
    stats = {
        "orig_tokens": orig_tokens,
        "read_tokens": read_tokens,
        "sel_windows": sel_windows,
        "recall": covered / orig_tokens if orig_tokens else 1.0,
        "redundancy": read_tokens / orig_tokens if orig_tokens else 1.0,
    }
    return new_mask, stats


# bytes per K+V token at the cross-attention input (C=256, fp32, K and V)
BYTES_PER_TOKEN_KV = 2 * 256 * 4


def theory_bytes(n_tokens):
    return n_tokens * BYTES_PER_TOKEN_KV
