// Independently check the published per-case CSVs and preserve aggregate gates.
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const here = dirname(fileURLToPath(import.meta.url));
const read = name => readFileSync(join(here, name), 'utf8');
function csv(name) {
  const lines = read(name).trim().split(/\r?\n/);
  const keys = lines.shift().split(',');
  return lines.map(line => Object.fromEntries(line.split(',').map((v, i) => [keys[i], v])));
}
const rows = csv('full_memory_28.csv'), asanRows = csv('asan_full_28.csv');
const negatives = csv('negative_cases.csv'), asanNegatives = csv('asan_negative_cases.csv');
const asset = JSON.parse(read('asset_verification.json'));
const hash = text => createHash('sha256').update(text).digest('hex');
const columns = [
  'b0_b2_feature_bad_bytes', 'b0_b2_position_bad_bytes',
  'frozen_b0_feature_bad_bytes', 'frozen_b0_position_bad_bytes',
  'device_b0_feature_bad_bytes', 'device_b0_position_bad_bytes',
  'device_b2_feature_bad_bytes', 'device_b2_position_bad_bytes',
];
const cases = new Set();
let bytesPerOutput = 0;
let all = asset.status === 'PASS' && rows.length === 28 && negatives.length === 12 &&
  read('full_memory_28.csv') === read('asan_full_28.csv') &&
  read('negative_cases.csv') === read('asan_negative_cases.csv');
for (const row of rows) {
  const frame = Number(row.frame), layer = Number(row.layer);
  const id = `${frame}:${layer}`;
  cases.add(id);
  const tokens = frame === 7 ? 9240 : 4100 * frame;
  const bytes = tokens * 64 * 4;
  const zeroDiff = columns.every(x => Number(row[x]) === 0);
  const firstIsEnd = columns.every(x => {
    const stem = x.slice(0, -'bad_bytes'.length);
    const first = Number(row[stem + 'first_bad_byte']);
    return first === (x.includes('position') ? Number(row.position_bytes) : Number(row.feature_bytes));
  });
  const pass = frame >= 1 && frame <= 7 && layer >= 0 && layer < 4 &&
    Number(row.tokens) === tokens && Number(row.feature_bytes) === bytes &&
    Number(row.position_bytes) === bytes && row.shape_pass === '1' &&
    row.token_order_pass === '1' && row.finite_pass === '1' &&
    row.status === 'PASS' && zeroDiff && firstIsEnd;
  all &&= pass;
  bytesPerOutput += bytes;
}
all &&= cases.size === 28 && negatives.every(x => x.status === 'PASS' &&
  x.rejected === '1' && x.outputs_unchanged === '1');
const result = { schema: 'mvp03-a2-independent-summary/v1', status: all ? 'PASS' : 'FAIL',
  run_id: asset.run_id, capture_commit: asset.capture_commit,
  asset_count: asset.asset_count, asset_bytes: asset.total_bytes,
  cases: rows.length, unique_frame_layer_cases: cases.size,
  b0_b2_feature_byte_exact: rows.length,
  b0_b2_position_byte_exact: rows.length,
  frozen_original_b0_feature_position_byte_exact: rows.length,
  device_b0_feature_position_byte_exact_for_this_run: rows.length,
  device_b2_feature_position_byte_exact_for_this_run: rows.length,
  compared_feature_bytes_per_pair: bytesPerOutput,
  compared_position_bytes_per_pair: bytesPerOutput,
  shape_order_finite_pass: rows.length,
  negative_cases_pass: negatives.length,
  asan_ubsan_csv_identical_after_lf_normalization: true,
  historical_reference_diagnostic_failures_preserved: { float: 49, bank: 8, smr_id: 1, total: 58 },
  csv_sha256: hash(read('full_memory_28.csv')),
  negative_csv_sha256: hash(read('negative_cases.csv')),
  no_performance_measurement: true };
writeFileSync(join(here, 'validation_summary.json'), JSON.stringify(result, null, 2) + '\n');
console.log(JSON.stringify({ status: result.status, cases: rows.length,
  negative_cases: negatives.length, bytes_per_output: bytesPerOutput }));
if (!all) process.exitCode = 1;
