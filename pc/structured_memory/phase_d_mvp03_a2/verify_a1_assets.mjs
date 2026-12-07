// Verify fixed A.1 capture bytes against an independent, explicit 122-file contract.
// Usage: node verify_a1_assets.mjs <private-capture-directory>
import { createHash } from 'node:crypto';
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const root = process.argv[2];
if (!root) throw new Error('capture directory required');
const runId = 'MVP03A1_20261207T0900Z';
const suite = 'mvp03a1_20261207t0900z';
const parse = path => JSON.parse(readFileSync(path, 'utf8'));
const manifest = parse(join(root, 'results/asset_manifest.json'));
const run = parse(join(root, '.build/run.json'));
const provenance = parse(join(root, 'results/input_provenance.json'));
const validation = parse(join(root, 'results/validation.json'));
const index = parse(join(root, 'results/evidence_index.json'));
const raw = join(root, 'results/local', suite);
const report = readFileSync(join(raw, 'video_report.txt'), 'utf8');
const probe = readFileSync(join(raw, 'probe.txt'), 'utf8');
const checks = [manifest, run, provenance, validation, index].every(x => x.run_id === runId) &&
  manifest.suite === suite && run.suite === suite && provenance.suite === suite &&
  manifest.all_tensor_assets_from_single_new_native_run === true &&
  manifest.old_m2_or_r2_assets_used_as_new_outputs === false &&
  manifest.reference_injection === false && manifest.b2_enabled === false &&
  /PHASE_C2_VIDEO_PASS frames=8 diagnostic_failures=58.*reference_injection=0 capture_a1=1 b2_enabled=0/.test(report) &&
  probe.includes('MVP03_A1_CAPTURE_EXIT=0') &&
  validation.diagnostic_failures_preserved === 58;

const expected = new Map();
function add(name, shape, dtype, category) {
  if (expected.has(name)) throw new Error('duplicate contract name');
  expected.set(name, { shape, dtype, category,
    bytes: shape.reduce((a, b) => a * b, 1) * (dtype === 'int64' ? 8 : 4) });
}
for (let f = 0; f <= 7; ++f) {
  const fn = `F${String(f).padStart(2, '0')}`;
  add(`diag_${fn}_memory_bank.bin`, [1,64,64,64], 'float32', 'actual_memory_bank');
  add(`diag_${fn}_raw_obj_ptr.bin`, [1,256], 'float32', 'raw_object_pointer');
  add(`diag_${fn}_object_score.bin`, [1], 'float32', 'object_score');
  add(`diag_${fn}_bank_entry_ptr.bin`, [1,256], 'float32', 'effective_bank_entry_pointer');
}
for (let f = 2; f <= 7; ++f)
  for (let l = 0; l < 4; ++l)
    add(`diag_F${String(f).padStart(2, '0')}_smr_token_ids${l}.bin`, [204], 'int64', 'smr_ids');
for (let l = 0; l < 4; ++l)
  add(`diag_F07_block_ids${l}.bin`, [128], 'int64', 'online_block_ids');
const tokens = {1:4100, 2:8200, 3:12300, 4:16400, 5:20500, 6:24600, 7:9240};
for (let f = 1; f <= 7; ++f)
  for (let l = 0; l < 4; ++l) {
    add(`diag_F0${f}_build_memory${l}.bin`, [tokens[f],1,64], 'float32', 'build_video_memory');
    add(`diag_F0${f}_build_memory_pos${l}.bin`, [tokens[f],1,64], 'float32', 'build_video_memory_position');
  }
for (const [name, shape, category] of [
  ['diag_const_no_obj_ptr.bin', [256], 'no_object_pointer'],
  ['diag_const_maskmem_tpos_enc.bin', [7,64], 'temporal_position'],
  ['diag_const_obj_ptr_tpos_proj_w.bin', [64,256], 'object_pointer_projection_weight'],
  ['diag_const_obj_ptr_tpos_proj_b.bin', [64], 'object_pointer_projection_bias'],
  ['diag_const_maskmem_pos_nchw.bin', [64,4096], 'spatial_position_nchw'],
  ['diag_const_maskmem_pos_token.bin', [4096,64], 'spatial_position_token_major'],
]) add(name, shape, 'float32', category);
if (expected.size !== 122 || manifest.assets.length !== 122 || manifest.asset_count !== 122)
  throw new Error('asset cardinality contract');
const observed = readdirSync(raw).filter(x => x.startsWith('diag_') && x.endsWith('.bin'));
if (observed.length !== 122 || observed.some(x => !expected.has(x)))
  throw new Error('private raw directory has missing or extra diagnostic bin');
const rows = [];
let totalBytes = 0, allPass = checks;
const buffers = new Map();
for (const entry of manifest.assets) {
  const name = entry.path.replace(/^raw_assets\//, '');
  const spec = expected.get(name);
  if (!spec || entry.path !== `raw_assets/${name}`) throw new Error('unexpected manifest path');
  const data = readFileSync(join(raw, name));
  buffers.set(name, data);
  const hash = createHash('sha256').update(data).digest('hex');
  let finite = true, ordered = true;
  if (spec.dtype === 'float32') {
    for (let i = 0; i < data.length; i += 4) if (!Number.isFinite(data.readFloatLE(i))) { finite = false; break; }
  } else if (spec.category === 'smr_ids' || spec.category === 'online_block_ids') {
    const max = spec.category === 'smr_ids' ? 4095n : 255n;
    let prev = -1n;
    for (let i = 0; i < data.length; i += 8) {
      const id = data.readBigInt64LE(i);
      if (id < 0n || id > max || id <= prev) { ordered = false; break; }
      prev = id;
    }
  }
  const metadata = entry.run_id === runId && entry.category === spec.category &&
    entry.dtype === spec.dtype && JSON.stringify(entry.shape) === JSON.stringify(spec.shape) &&
    entry.bytes === spec.bytes;
  const pass = metadata && data.length === spec.bytes && hash === entry.sha256 && finite && ordered;
  allPass &&= pass;
  totalBytes += data.length;
  rows.push({ path: entry.path, run_id_match: entry.run_id === runId,
    shape: spec.shape, dtype: spec.dtype, bytes: data.length, sha256: hash,
    manifest_match: pass, finite, id_contract: ordered });
}
const pointer = [];
for (let f = 0; f <= 7; ++f) {
  const fn = `F0${f}`;
  const score = buffers.get(`diag_${fn}_object_score.bin`).readFloatLE(0);
  const selected = score > 0 ? buffers.get(`diag_${fn}_raw_obj_ptr.bin`)
                             : buffers.get('diag_const_no_obj_ptr.bin');
  const effective = buffers.get(`diag_${fn}_bank_entry_ptr.bin`);
  const pass = selected.equals(effective);
  allPass &&= pass;
  pointer.push({ frame: f, selected_source: score > 0 ? 'raw_obj_ptr' : 'no_obj_ptr',
    score_positive: score > 0, effective_byte_equal: pass });
}
const nchw = buffers.get('diag_const_maskmem_pos_nchw.bin');
const token = buffers.get('diag_const_maskmem_pos_token.bin');
let spatialTranspose = true;
for (let t = 0; t < 4096 && spatialTranspose; ++t)
  for (let c = 0; c < 64; ++c)
    if (!nchw.subarray((c * 4096 + t) * 4, (c * 4096 + t + 1) * 4)
             .equals(token.subarray((t * 64 + c) * 4, (t * 64 + c + 1) * 4))) {
      spatialTranspose = false; break;
    }
allPass &&= spatialTranspose && totalBytes === 205870368;
const result = { schema: 'mvp03-a2-independent-asset-verification/v1',
  status: allPass ? 'PASS' : 'FAIL', run_id: runId, capture_commit: '6ac9ad69c63f0455bc074363cfa157c6c3dff545',
  run_context_match: checks, asset_count: rows.length, total_bytes: totalBytes,
  spatial_transpose_byte_equal: spatialTranspose, pointer_selection: pointer,
  historical_diagnostic_failures_preserved: 58, all_assets: rows,
  raw_tensor_payload_published: false };
writeFileSync(join(here, 'asset_verification.json'), JSON.stringify(result, null, 2) + '\n');
console.log(JSON.stringify({ status: result.status, run_context_match: checks,
  asset_count: rows.length, total_bytes: totalBytes,
  pointer_checks: pointer.filter(x => x.effective_byte_equal).length }));
if (!allPass) process.exitCode = 1;
