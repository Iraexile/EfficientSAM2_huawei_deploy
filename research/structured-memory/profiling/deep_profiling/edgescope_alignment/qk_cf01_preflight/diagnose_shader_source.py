from pathlib import Path
import hashlib
import re
import difflib
H = Path(__file__).resolve().parent
R = H.parents[2]
s = R / 'pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/src/src/layer/vulkan/shader/sdpa_cross.comp'
h = R / 'pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/build-ohos-arm64/src/layer/vulkan/shader/sdpa_cross.comp.hex.h'
t = h.read_text()
e = bytes(int(x, 16) for x in re.findall(r'0x([0-9a-fA-Fa-f]{2})', t[t.index('{') + 1:t.rindex('}')]))
b = s.read_bytes()
out = H / 'hash_precheck'
out.mkdir(exist_ok=True)
(out / 'embedded_sdpa_cross.comp').write_bytes(e)
print('source', len(b), hashlib.sha256(b).hexdigest())
print('embedded', len(e), hashlib.sha256(e).hexdigest())
print('normalized_lf_equal', b.replace(b'\r\n', b'\n') == e.replace(b'\r\n', b'\n'))
a = b.decode('utf-8').splitlines()
c = e.decode('utf-8').splitlines()
diff = '\n'.join(difflib.unified_diff(a, c, fromfile='source', tofile='embedded', n=3))
(out / 'source_vs_embedded.diff').write_text(diff, encoding='utf-8')
print(diff[:8000] if diff else 'Only line-ending differences')
