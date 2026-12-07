import probe from 'libmvp03_a1_capture_probe.so';
import { common } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { taskpool } from '@kit.ArkTS';
import { http } from '@kit.NetworkKit';
import { hilog } from '@kit.PerformanceAnalysisKit';

interface FileJob { path: string; bytes: number; }
interface SuiteJob { suite: string; kind: string; files: FileJob[]; threads: number; cache_tag: string; }

@Concurrent
function runVideo(dir: string, log: string, threads: number): string {
  return probe.runVideo(dir, log, threads);
}

@Entry
@Component
struct Mvp03A1Capture {
  @State result: string = 'Preparing MVP-03-A.1 causal capture...';

  async transfer(path: string, method: http.RequestMethod, data?: ArrayBuffer): Promise<ArrayBuffer> {
    const req = http.createHttp();
    try {
      const response = await req.request('http://127.0.0.1:8724/' + path, {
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
    const base = ctx.filesDir + '/phase-d-mvp03-a1-capture-v1';
    this.ensureDir(base);
    const raw = await this.transfer('suites.json', http.RequestMethod.GET);
    const jobs = JSON.parse(String.fromCharCode(...new Uint8Array(raw))) as SuiteJob[];
    for (const job of jobs) {
      if (job.kind !== 'mvp03_a1_capture') throw new Error('Unexpected job kind ' + job.kind);
      const dir = base + '/' + job.cache_tag + '/' + job.suite;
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
            const bytes = await this.transfer('file/' + job.suite + '/' + file.path + '?offset=' + offset + '&size=' + size,
              http.RequestMethod.GET);
            if (bytes.byteLength !== size) throw new Error('transfer length mismatch');
            fs.writeSync(dest.fd, bytes);
            offset += size;
          }
          fs.closeSync(dest);
        }
        this.result = job.suite + ' native F0-F7 causal capture';
        const log = dir + '/probe.txt';
        const result = await taskpool.execute(runVideo, dir, log, job.threads) as string;
        hilog.info(0x1234, 'MVP03A1CAPTURE', '%{public}s', job.suite + '\n' + result);
        const names = ['probe.txt', 'samples.csv', 'video_report.txt',
          'diag_const_no_obj_ptr.bin', 'diag_const_maskmem_tpos_enc.bin',
          'diag_const_obj_ptr_tpos_proj_w.bin', 'diag_const_obj_ptr_tpos_proj_b.bin',
          'diag_const_maskmem_pos_nchw.bin', 'diag_const_maskmem_pos_token.bin'];
        for (let frame = 0; frame < 8; frame++) {
          const fn = 'F' + frame.toString().padStart(2, '0');
          names.push('diag_' + fn + '_memory_bank.bin');
          names.push('diag_' + fn + '_raw_obj_ptr.bin');
          names.push('diag_' + fn + '_object_score.bin');
          names.push('diag_' + fn + '_bank_entry_ptr.bin');
          for (let layer = 0; layer < 4; layer++) {
            names.push('diag_' + fn + '_build_memory' + layer.toString() + '.bin');
            names.push('diag_' + fn + '_build_memory_pos' + layer.toString() + '.bin');
            names.push('diag_' + fn + '_smr_token_ids' + layer.toString() + '.bin');
            names.push('diag_' + fn + '_block_ids' + layer.toString() + '.bin');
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
        if (result.indexOf('MVP03_A1_CAPTURE_EXIT=0') < 0) throw new Error('Native capture failed');
      } catch (error) {
        const message = job.suite + ' APP_ERROR ' + JSON.stringify(error);
        hilog.error(0x1234, 'MVP03A1CAPTURE', '%{public}s', message);
        const text = new Uint8Array(message.length);
        for (let i = 0; i < message.length; i++) text[i] = message.charCodeAt(i);
        await this.upload(job.suite, 'app_error.txt', text.buffer as ArrayBuffer);
      }
    }
    this.result = 'MVP-03-A.1 capture complete';
  }

  aboutToAppear(): void {
    this.execute().catch((error: Error) => { this.result = 'SUITE_ERROR ' + error.message; });
  }

  build() { Scroll() { Text(this.result).fontSize(12).padding(12) } }
}
