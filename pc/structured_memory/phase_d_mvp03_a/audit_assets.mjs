// Read-only inventory. Output contains labels and hashes, never tensor payloads or local paths.
import { readFileSync, statSync, writeFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const [raw, bundle] = process.argv.slice(2);
if (!raw || !bundle) throw new Error('usage: node audit_assets.mjs RAW_DIR BUNDLE_DIR');
const prior = JSON.parse(readFileSync(join(here, '../phase_d_mvp02_b_smr_runner/results/input_manifest.json')));
function inspect(path, label, expectedBytes, expectedHash) {
  if (!existsSync(path)) return { label, present: false };
  const bytes = statSync(path).size;
  const sha256 = createHash('sha256').update(readFileSync(path)).digest('hex');
  return { label, present: true, bytes, sha256,
    size_ok: expectedBytes === undefined || bytes === expectedBytes,
    prior_match: expectedHash === undefined || (bytes === expectedBytes && sha256 === expectedHash) };
}
const prior29 = prior.files.map(f => inspect(
  f.path.startsWith('raw/') ? join(raw, f.path.slice(4)) : join(bundle, f.path),
  f.path, f.bytes, f.sha256));
const extra = [];
for (let f = 0; f <= 6; f++) {
  const frame = `F${String(f).padStart(2, '0')}`;
  const pointer = f === 0 ? join(bundle, `inputs/${frame}/obj_ptr.bin`)
                          : join(raw, `diag_${frame}_obj_ptr.bin`);
  extra.push(inspect(pointer, f === 0 ? `${frame}/bundle_obj_ptr.float32[256]`
                                      : `${frame}/causal_obj_ptr.float32[256]`, 1024));
  extra.push(inspect(join(raw, `diag_${frame}_object_score.bin`),
    `${frame}/causal_score.float32[1]`, 4));
}
for (const [name, bytes, shape] of [
  ['no_obj_ptr.bin', 1024, '[256]'],
  ['const_obj_ptr_tpos_proj_w.bin', 65536, '[64,256]'],
  ['const_obj_ptr_tpos_proj_b.bin', 256, '[64]'],
]) extra.push(inspect(join(bundle, 'models', name), `models/${name}.float32${shape}`, bytes));
const missing = extra.filter(x => x.label.includes('/causal_obj_ptr') && !x.present)
  .map(x => x.label.slice(0, 3));
const result = { schema: 'mvp03-a-asset-audit/v1', case: 'dog-agility M2 F7',
  status: missing.length ? 'BLOCKED' : 'READY',
  prior_29_match: prior29.every(x => x.prior_match), prior_29: prior29,
  additional_inputs: extra, missing_causal_pointer_frames: missing,
  tensor_payload_published: false };
writeFileSync(join(here, 'asset_audit.json'), JSON.stringify(result, null, 2) + '\n');
console.log(JSON.stringify({ status: result.status, prior_29_match: result.prior_29_match,
  missing_causal_pointer_frames: missing }));
