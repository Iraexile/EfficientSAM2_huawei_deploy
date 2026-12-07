import probe from 'libphase_d_mvp03_b_probe.so';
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
  b2_enabled: boolean;
  write_diagnostics: boolean;
  reference_checks: boolean;
  shared_cache: boolean;
}

@Concurrent
function runVideo(dir: string, log: string, threads: number, b2: boolean,
                  diagnostics: boolean, references: boolean): string {
  return probe.runVideo(dir, log, threads, b2, diagnostics, references);
}

@Entry
@Component
struct Mvp03B {
  @State result: string = 'Preparing MVP-03-B...';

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
    const base = ctx.filesDir + '/phase-d-mvp03-b-v1';
    this.ensureDir(base);
    const raw = await this.transfer('suites.json', http.RequestMethod.GET);
    const jobs = JSON.parse(String.fromCharCode(...new Uint8Array(raw))) as SuiteJob[];
    for (const job of jobs) {
      if (job.kind !== 'video') throw new Error('MVP-03-B received ' + job.kind);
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
        this.result = job.suite + ' native causal execution b2=' + job.b2_enabled;
        const log = dir + '/probe.txt';
        const result = await taskpool.execute(runVideo, dir, log, job.threads,
          job.b2_enabled, job.write_diagnostics, job.reference_checks) as string;
        hilog.info(0x1234, 'MVP03B', '%{public}s', job.suite + '\n' + result);
        const names = ['probe.txt', 'samples.csv', 'video_report.txt'];
        for (let frame = 0; frame < 18; frame++) {
          const fn = 'F' + frame.toString().padStart(2, '0');
          for (const kind of ['memory_encoder', 'memory_bank', 'mask_logits', 'object_score', 'raw_obj_ptr', 'bank_entry_ptr']) {
            names.push('diag_' + fn + '_' + kind + '.bin');
          }
          for (let layer = 0; layer < 4; layer++) {
            for (const kind of ['smr_mass', 'smr_token_ids', 'block_ids', 'block_scores', 'build_memory', 'memory_pos']) {
              names.push('diag_' + fn + '_' + kind + layer.toString() + '.bin');
            }
          }
        }
        for (const name of names) {
          if (!fs.accessSync(dir + '/' + name)) continue;
          const file = fs.openSync(dir + '/' + name, fs.OpenMode.READ_ONLY);
          const bytes = new ArrayBuffer(fs.statSync(file.fd).size);
          fs.readSync(file.fd, bytes);
          fs.closeSync(file);
          await this.upload(job.suite, name, bytes);
        }
      } catch (error) {
        const message = job.suite + ' APP_ERROR ' + JSON.stringify(error);
        hilog.error(0x1234, 'MVP03B', '%{public}s', message);
        const text = new Uint8Array(message.length);
        for (let i = 0; i < message.length; i++) text[i] = message.charCodeAt(i);
        await this.upload(job.suite, 'app_error.txt', text.buffer as ArrayBuffer);
      }
    }
    this.result = 'MVP-03-B suites complete';
  }

  aboutToAppear(): void {
    this.execute().catch((error: Error) => { this.result = 'SUITE_ERROR ' + error.message; });
  }

  build() { Scroll() { Text(this.result).fontSize(12).padding(12) } }
}
