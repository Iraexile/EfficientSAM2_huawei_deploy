from pathlib import Path
import csv
import hashlib
import json
import re

H = Path(__file__).resolve().parent
R = H.parents[2]
ASSETS = R / 'pc/p4/checkpoint2/assets'
OUT = H / 'hash_precheck'
OUT.mkdir(parents=True, exist_ok=True)
CASES = ('dynamic_topk_f007_l0_qk', 'dynamic_mtp_f007_l1_qk')

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def members(root, names):
    return [{'name': n, 'bytes': (root / n).stat().st_size, 'sha256': sha256(root / n)} for n in names]

def composite(kind, case, entries):
    canonical = json.dumps({'kind': kind, 'case': case, 'members': entries}, ensure_ascii=False,
                           sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(canonical).hexdigest(), canonical

summary = {'composite_definition': 'SHA-256 of canonical UTF-8 JSON: kind, case, and ordered members with name, bytes, sha256', 'cases': {}}
for case in CASES:
    root = ASSETS / case
    meta = json.loads((root / 'meta.json').read_text())
    refs = sorted((n for n in meta['files'] if re.fullmatch(r'ref_\d+\.bin', n)), key=lambda n: int(n.split('_')[1].split('.')[0]))
    inputs = ['calibration.txt', 'a_0.bin', 'b_0.bin']
    im = members(root, inputs)
    rm = members(root, refs)
    input_hash, input_canonical = composite('QK_CF01_INPUT', case, im)
    reference_hash, reference_canonical = composite('QK_CF01_REFERENCE', case, rm)
    case_out = OUT / case
    case_out.mkdir(exist_ok=True)
    (case_out / 'input_manifest.json').write_bytes(input_canonical)
    (case_out / 'reference_manifest.json').write_bytes(reference_canonical)
    expected_ref_bytes = meta['M'] * meta['N'] * 4
    actual_ref_bytes = sum(x['bytes'] for x in rm)
    expected_a = meta['M'] * meta['K'] * 4
    expected_b = meta['N'] * meta['K'] * 4
    shape_pass = (actual_ref_bytes == expected_ref_bytes and (root / 'a_0.bin').stat().st_size == expected_a
                  and (root / 'b_0.bin').stat().st_size == expected_b)
    summary['cases'][case] = {
        'shape': {'M': meta['M'], 'N': meta['N'], 'K': meta['K'], 'transB': meta['transB'], 'scale': meta['scale']},
        'reference_device': meta['reference_device'], 'TF32': meta['TF32'],
        'input_sha256': input_hash, 'reference_sha256': reference_hash,
        'input_members': im, 'reference_members': rm,
        'expected_reference_bytes': expected_ref_bytes, 'actual_reference_bytes': actual_ref_bytes,
        'shape_and_element_count_pass': shape_pass,
        'reference_mapping': 'ref chunks concatenated in numeric order; float32 row-major MxN; linear index=m*N+n'
    }
    if not shape_pass:
        raise RuntimeError('Input/reference shape audit failed: ' + case)

source = R / 'pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/src/src/layer/vulkan/shader/sdpa_cross.comp'
hex_header = R / 'pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/build-ohos-arm64/src/layer/vulkan/shader/sdpa_cross.comp.hex.h'
raw = hex_header.read_text()
body = raw[raw.index('{') + 1:raw.rindex('}')]
embedded = bytes(int(x, 16) for x in re.findall(r'0x([0-9a-fA-Fa-f]{2})', body))
source_bytes = source.read_bytes()
# ncnn's shader-header generator strips comments and formatting. The linked registry bytes,
# not the prettier repository .comp file, are authoritative for shader_source_sha256.
def semantic_tokens(data):
    return re.sub(rb'\s+', b'', re.sub(rb'//[^\r\n]*', b'', data))
embedded_hash = hashlib.sha256(embedded).hexdigest()
source_file_hash = hashlib.sha256(source_bytes).hexdigest()
(OUT / 'embedded_sdpa_cross.comp').write_bytes(embedded)
identity = {
    'repository_shader_source_path': str(source), 'repository_shader_source_bytes': len(source_bytes), 'repository_shader_source_sha256': source_file_hash,
    'embedded_header_path': str(hex_header), 'embedded_source_bytes': len(embedded), 'embedded_source_sha256': embedded_hash,
    'shader_source_sha256': embedded_hash,
    'source_matches_embedded_registry_bytes': embedded == source_bytes,
    'source_tokens_ignore_comments_whitespace_match': semantic_tokens(embedded) == semantic_tokens(source_bytes),
    'implementation': 'QK_CURRENT', 'shader_type': 'sdpa_cross', 'shader_type_index': 301,
    'precision': 'FP32', 'transB': 1, 'scale': 0.0625, 'local_size_requested': [8, 8, 1],
    'options': {'use_shader_local_memory': False, 'use_packing_layout': False, 'use_fp16_packed': False,
                'use_fp16_storage': False, 'use_fp16_arithmetic': False, 'use_fp16_uniform': False,
                'use_cooperative_matrix': False},
    'original_slm0_deduplication': 'Original and SLM0 are the same sdpa_cross implementation with use_shader_local_memory=false; not separate variants.',
    'model_path_evidence': ['pc/p4/native/p4_graph.cpp', 'pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/src/src/layer/vulkan/sdpa_vulkan.cpp'],
    'dispatch': 'groups=((N+3)/4,(M+3)/4,1); one QK dispatch per case'
}
if not identity['source_tokens_ignore_comments_whitespace_match']:
    raise RuntimeError('GLSL and embedded registry differ beyond comments/whitespace')
(OUT / 'identity_precheck.json').write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding='utf-8')
summary['identity_precheck'] = identity
(OUT / 'input_reference_hashes.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
with (H / 'QK_CF01_HASH_AUDIT.csv').open('w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['scope', 'case', 'member', 'bytes', 'sha256', 'status', 'definition'])
    for case, data in summary['cases'].items():
        for kind, key in (('input', 'input_members'), ('reference', 'reference_members')):
            for entry in data[key]:
                w.writerow([kind, case, entry['name'], entry['bytes'], entry['sha256'], 'COMPUTED_THIS_RUN', 'individual file SHA-256'])
        w.writerow(['input_composite', case, 'input_manifest.json', (OUT / case / 'input_manifest.json').stat().st_size,
                    data['input_sha256'], 'COMPUTED_THIS_RUN', summary['composite_definition']])
        w.writerow(['reference_composite', case, 'reference_manifest.json', (OUT / case / 'reference_manifest.json').stat().st_size,
                    data['reference_sha256'], 'COMPUTED_THIS_RUN', summary['composite_definition']])
    w.writerow(['shader_source', 'QK_CURRENT', 'embedded_sdpa_cross.comp', len(embedded), embedded_hash,
                'COMPUTED_THIS_RUN', 'Actual linked embedded registry source bytes; comments/formatting stripped by ncnn generator'])
    w.writerow(['repository_shader_source', 'QK_CURRENT', str(source), len(source_bytes), source_file_hash,
                'COMPUTED_THIS_RUN', 'Repository GLSL; token stream matches embedded source after removing comments/whitespace'])
print(json.dumps({case: {'input_sha256': x['input_sha256'], 'reference_sha256': x['reference_sha256']} for case, x in summary['cases'].items()}, indent=2))
print(identity['shader_source_sha256'])
