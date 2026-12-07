// Generate an unedited PC oracle from the two frozen Git blobs, never from candidate code.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const base = 'f90cda717d4eafdda9bf111e836a4f9cdbd51a59';
const videoPath = 'pc/structured_memory/v3_practical_u50/native/phase_c_video.cpp';
const runnerPath = 'entry/src/main/cpp/mslite_runner.cpp';
const blob = path => execFileSync('git', ['show', `${base}:${path}`], { encoding: 'utf8', maxBuffer: 8 << 20 });
const video = blob(videoPath), runner = blob(runnerPath);
function extract(source, kind, name) {
  const re = new RegExp(`\\b${kind}\\s+${name}\\s*(?:\\{|\\()`);
  const hit = re.exec(source);
  if (!hit) throw new Error(`frozen symbol missing: ${name}`);
  const open = source.indexOf('{', hit.index);
  let depth = 0, end = -1;
  for (let i = open; i < source.length; ++i) {
    if (source[i] === '{') ++depth;
    else if (source[i] === '}' && --depth === 0) { end = i + 1; break; }
  }
  if (end < 0) throw new Error(`unbalanced frozen symbol: ${name}`);
  if (kind === 'struct') {
    if (source[end] !== ';') throw new Error(`missing struct terminator: ${name}`);
    ++end;
  }
  return source.slice(hit.index, end);
}
const pieces = [
  [runner, 'struct', 'FTensor'], [runner, 'struct', 'BankEntry'],
  [runner, 'void', 'Tok64'], [runner, 'void', 'SinePE1D'],
  [video, 'struct', 'SmrEntry'], [video, 'void', 'AppendFeature'],
  [video, 'void', 'BuildVideoMemory'],
].map(([source, kind, name]) => ({ name, text: extract(source, kind, name) }));
const out = join(here, '.build');
mkdirSync(out, { recursive: true });
writeFileSync(join(out, 'frozen_oracle.hpp'),
  '#pragma once\n#include <vector>\n#include <array>\n#include <algorithm>\n#include <cstdint>\n#include <cmath>\n#include <utility>\n#include <stdexcept>\nnamespace frozen_oracle {\n' +
  pieces.map(x => x.text).join('\n\n') + '\n}\n');
const sha = text => createHash('sha256').update(text).digest('hex');
const evidence = { schema: 'mvp03-a2-frozen-oracle/v1', base_commit: base,
  source: [{ path: videoPath, sha256: sha(video) }, { path: runnerPath, sha256: sha(runner) }],
  extracted_symbols: pieces.map(x => ({ name: x.name, sha256: sha(x.text) })),
  generated_header_sha256: sha(pieces.map(x => x.text).join('\n\n')),
  generated_header_published: false };
writeFileSync(join(here, 'frozen_oracle_source.json'), JSON.stringify(evidence, null, 2) + '\n');
console.log(JSON.stringify({ base_commit: base, symbols: pieces.map(x => x.name) }));
