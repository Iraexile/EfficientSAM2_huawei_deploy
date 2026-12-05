import probe from 'libtrack_b_cpu_probe.so';
import { common } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { taskpool } from '@kit.ArkTS';
import { http } from '@kit.NetworkKit';
import { hilog } from '@kit.PerformanceAnalysisKit';

interface FileJob { name: string; bytes: number; }
interface GraphJob { graph: string; case_id: string; files: FileJob[]; warmup: number; samples: number; threads: number; }
@Concurrent
function runCpuGraph(dir: string, log: string, warmup: number, samples: number, threads: number): string {
  return probe.run(dir, log, warmup, samples, threads);
}

@Entry
@Component
struct TrackBCpu {
  @State result: string = 'Preparing Track B CPU suite...';
  async transfer(path: string, method: http.RequestMethod, data?: ArrayBuffer): Promise<ArrayBuffer> {
    const req = http.createHttp();
    try {
      const response = await req.request('http://127.0.0.1:8718/' + path, {
        method: method, extraData: data, expectDataType: http.HttpDataType.ARRAY_BUFFER,
        maxLimit: 8 * 1024 * 1024, connectTimeout: 30000, readTimeout: 120000
      });
      if (response.responseCode !== 200) { throw new Error('HTTP ' + response.responseCode + ' ' + path); }
      return response.result as ArrayBuffer;
    } finally { req.destroy(); }
  }
  async upload(graph: string, name: string, bytes: ArrayBuffer): Promise<void> {
    await this.transfer('upload/' + graph + '/' + name, http.RequestMethod.PUT, bytes);
  }
  async execute(): Promise<void> {
    const ctx = getContext(this) as common.UIAbilityContext;
    const base = ctx.filesDir + '/v3-track-b-cpu';
    if (!fs.accessSync(base)) { fs.mkdirSync(base); }
    const raw = await this.transfer('suite.json', http.RequestMethod.GET);
    const jobs = JSON.parse(String.fromCharCode(...new Uint8Array(raw))) as GraphJob[];
    for (const job of jobs) {
      // Assets are immutable per case. Reuse them across job IDs, but rebuild and
      // retime every job; only the USB transfer is cached, never ModelPredict.
      const dir = base + '/' + job.case_id;
      if (!fs.accessSync(dir)) { fs.mkdirSync(dir); }
      try {
        for (const file of job.files) {
          const path = dir + '/' + file.name;
          if (fs.accessSync(path) && fs.statSync(path).size === file.bytes) { continue; }
          const dest = fs.openSync(path, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.TRUNC);
          let offset = 0;
          while (offset < file.bytes) {
            const size = Math.min(4 * 1024 * 1024, file.bytes - offset);
            this.result = job.graph + ' transfer ' + file.name + ' ' + offset + '/' + file.bytes;
            const bytes = await this.transfer('file/' + job.graph + '/' + file.name + '?offset=' + offset + '&size=' + size, http.RequestMethod.GET);
            if (bytes.byteLength !== size) { throw new Error('Transfer length mismatch'); }
            fs.writeSync(dest.fd, bytes); offset += size;
          }
          fs.closeSync(dest);
        }
        this.result = job.graph + ' CPU execution';
        const log = dir + '/probe.txt';
        const result = await taskpool.execute(runCpuGraph, dir, log, job.warmup, job.samples, job.threads) as string;
        hilog.info(0x1234, 'SAM2TRACKBCPU', '%{public}s', job.graph + '\n' + result);
        for (const name of ['probe.txt', 'samples.csv', 'output_0.bin']) {
          if (!fs.accessSync(dir + '/' + name)) { continue; }
          const f = fs.openSync(dir + '/' + name, fs.OpenMode.READ_ONLY);
          const bytes = new ArrayBuffer(fs.statSync(f.fd).size);
          fs.readSync(f.fd, bytes); fs.closeSync(f); await this.upload(job.graph, name, bytes);
        }
        this.result = job.graph + ' finished';
      } catch (error) {
        const message = job.graph + ' APP_ERROR ' + JSON.stringify(error);
        hilog.error(0x1234, 'SAM2TRACKBCPU', '%{public}s', message);
        const text = new Uint8Array(message.length);
        for (let i = 0; i < message.length; ++i) { text[i] = message.charCodeAt(i); }
        await this.upload(job.graph, 'app_error.txt', text.buffer as ArrayBuffer);
      }
    }
    this.result = 'Track B CPU suite complete';
  }
  aboutToAppear(): void { this.execute().catch((error: Error) => { this.result = 'SUITE_ERROR ' + error.message; }); }
  build() { Scroll() { Text(this.result).fontSize(12).padding(12) } }
}
