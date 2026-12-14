import probe from 'libkvr02_probe.so';
import { common } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { taskpool } from '@kit.ArkTS';
import { http } from '@kit.NetworkKit';
import { hilog } from '@kit.PerformanceAnalysisKit';

interface FileJob { path: string; bytes: number; }
interface SuiteJob {
  suite: string;
  kind: string;
  files: FileJob[];
  threads: number;
  cache_tag: string;
  kvr_mode: string;
  kvr_kind: string;
  frames: number;
  write_diagnostics: boolean;
  shared_cache: boolean;
}

@Concurrent
function runVideo(dir: string, log: string, mode: string, kind: string,
                  threads: number, frames: number, diagnostics: boolean): string {
  return probe.runVideo(dir, log, mode, kind, threads, frames, diagnostics);
}

@Entry
@Component
struct Kvr02 {
  @State result: string = 'Preparing KVR-02...';

  async transfer(path: string, method: http.RequestMethod, data?: ArrayBuffer): Promise<ArrayBuffer> {
    const req = http.createHttp();
    try {
      const response = await req.request('http://127.0.0.1:8720/' + path, {
        method: method, extraData: data, expectDataType: http.HttpDataType.ARRAY_BUFFER,
        maxLimit: 8 * 1024 * 1024, connectTimeout: 30000, readTimeout: 120000,
      });
      if (response.responseCode !== 200) throw new Error('HTTP ' + response.responseCode + ' ' + path);
      return response.result as ArrayBuffer;
    } finally { req.destroy(); }
  }

  ensureDir(path: string): void {
    if (fs.accessSync(path)) return;
    const parent = path.substring(0, path.lastIndexOf('/'));
    if (parent.length > 0 && !fs.accessSync(parent)) this.ensureDir(parent);
    fs.mkdirSync(path);
  }

  async upload(suite: string, name: string, bytes: ArrayBuffer): Promise<void> {
    await this.transfer('upload/' + suite + '/' + name, http.RequestMethod.PUT, bytes);
  }

  async execute(): Promise<void> {
    const ctx = getContext(this) as common.UIAbilityContext;
    const base = ctx.filesDir + '/kvr02-v1';
    this.ensureDir(base);
    const raw = await this.transfer('suites.json', http.RequestMethod.GET);
    const rawBytes = new Uint8Array(raw);
    let manifestText = '';
    // Avoid spreading the complete multi-hundred-KiB manifest onto the ArkTS stack.
    for (let offset = 0; offset < rawBytes.length; offset += 4096) {
      manifestText += String.fromCharCode(...rawBytes.subarray(offset, Math.min(offset + 4096, rawBytes.length)));
    }
    const jobs = JSON.parse(manifestText) as SuiteJob[];
    for (const job of jobs) {
      if (job.kind !== 'kvr02_video') throw new Error('KVR-02 received ' + job.kind);
      const dir = base + '/' + job.cache_tag + (job.shared_cache ? '' : '/' + job.suite);
      this.ensureDir(dir);
      try {
        for (const file of job.files) {
          const path = dir + '/' + file.path;
          this.ensureDir(path.substring(0, path.lastIndexOf('/')));
          if (fs.accessSync(path) && fs.statSync(path).size === file.bytes) continue;
          const dest = fs.openSync(path, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.TRUNC);
          let offset = 0;
          while (offset < file.bytes) {
            const size = Math.min(4 * 1024 * 1024, file.bytes - offset);
            this.result = job.suite + ' ' + file.path + ' ' + offset + '/' + file.bytes;
            const bytes = await this.transfer('file/' + job.suite + '/' + file.path + '?offset=' + offset + '&size=' + size, http.RequestMethod.GET);
            if (bytes.byteLength !== size) throw new Error('transfer length mismatch');
            fs.writeSync(dest.fd, bytes);
            offset += size;
          }
          fs.closeSync(dest);
        }
        this.result = job.suite + ' native causal execution ' + job.kvr_mode + '/' + job.kvr_kind;
        const log = dir + '/probe.txt';
        const result = await taskpool.execute(runVideo, dir, log, job.kvr_mode, job.kvr_kind,
          job.threads, job.frames, job.write_diagnostics) as string;
        hilog.info(0x1234, 'KVR02', '%{public}s', job.suite + '\n' + result);
        const names = ['probe.txt', 'samples.csv', 'video_report.txt', 'diag_F07_curr.bin', 'diag_F07_curr_pos.bin'];
        for (let layer = 0; layer < 4; layer++) names.push('diag_cond_k' + layer.toString() + '.bin');
        for (let frame = 0; frame < job.frames; frame++) {
          const fn = 'F' + frame.toString().padStart(2, '0');
          for (const kind of ['memory_encoder', 'memory_bank', 'mask_logits', 'object_score',
                              'raw_obj_ptr', 'bank_entry_ptr']) {
            names.push('diag_' + fn + '_' + kind + '.bin');
          }
          names.push('diag_' + fn + '_obj_ptr.bin');
          names.push('diag_' + fn + '_ma_output.bin');
          for (let layer = 0; layer < 4; layer++) {
            for (const kind of ['smr_mass', 'smr_token_ids', 'block_ids', 'block_scores',
                                'smr_boundary_gap', 'tail_raw', 'tail_pos', 'tail_pos_ids',
                                'v_miss_flags', 'v_miss_values']) {
              names.push('diag_' + fn + '_' + kind + layer.toString() + '.bin');
            }
          }
        }
        for (let layer = 0; layer < 4; layer++) {
          names.push('diag_F07_compact_update_l' + layer.toString() + '.bin');
          names.push('diag_F07_restored_update_l' + layer.toString() + '.bin');
        }
        names.push('diag_F07_cond_raw.bin');
        names.push('diag_F07_cond_pos.bin');
        for (let frame = 7; frame <= 16; frame++) {
          const fn = 'F' + frame.toString().padStart(2, '0');
          names.push('diag_' + fn + '_cond_raw.bin');
          names.push('diag_' + fn + '_cond_pos.bin');
        }
        for (const name of names) {
          if (!job.write_diagnostics && name.endsWith('.bin') && !name.endsWith('_mask_logits.bin')) continue;
          if (!fs.accessSync(dir + '/' + name)) continue;
          const f = fs.openSync(dir + '/' + name, fs.OpenMode.READ_ONLY);
          const bytes = new ArrayBuffer(fs.statSync(f.fd).size);
          fs.readSync(f.fd, bytes);
          fs.closeSync(f);
          await this.upload(job.suite, name, bytes);
        }
        this.result = job.suite + ' finished';
      } catch (error) {
        const message = job.suite + ' APP_ERROR ' + JSON.stringify(error);
        hilog.error(0x1234, 'KVR02', '%{public}s', message);
        const text = new Uint8Array(message.length);
        for (let i = 0; i < message.length; ++i) { text[i] = message.charCodeAt(i); }
        await this.upload(job.suite, 'app_error.txt', text.buffer as ArrayBuffer);
      }
    }
    this.result = 'KVR-02 suite complete';
  }

  aboutToAppear(): void { this.execute().catch((error: Error) => { this.result = 'SUITE_ERROR ' + error.message; }); }
  build() { Scroll() { Text(this.result).fontSize(12).padding(12) } }
}
