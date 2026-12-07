import probe from 'libmvp02c_serial_probe.so';
import { common } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { taskpool } from '@kit.ArkTS';
import { http } from '@kit.NetworkKit';
import { hilog } from '@kit.PerformanceAnalysisKit';

interface FileJob { name: string; bytes: number; }
@Concurrent
function runSerial(root: string, output: string, mode: string): string {
  return probe.run(root, output, mode);
}

@Entry
@Component
struct Mvp02CSerial {
  @State result: string = 'Preparing MVP02C serial suite...';
  async transfer(path: string, method: http.RequestMethod, data?: ArrayBuffer): Promise<ArrayBuffer> {
    const req = http.createHttp();
    try {
      const response = await req.request('http://127.0.0.1:8723/' + path, {
        method: method, extraData: data, expectDataType: http.HttpDataType.ARRAY_BUFFER,
        maxLimit: 8 * 1024 * 1024, connectTimeout: 30000, readTimeout: 120000
      });
      if (response.responseCode !== 200) { throw new Error('HTTP ' + response.responseCode + ' ' + path); }
      return response.result as ArrayBuffer;
    } finally { req.destroy(); }
  }
  async upload(name: string, bytes: ArrayBuffer): Promise<void> {
    await this.transfer('upload/' + name, http.RequestMethod.PUT, bytes);
  }
  async uploadFile(path: string, name: string): Promise<void> {
    if (!fs.accessSync(path)) { return; }
    const file = fs.openSync(path, fs.OpenMode.READ_ONLY);
    const bytes = new ArrayBuffer(fs.statSync(file.fd).size);
    fs.readSync(file.fd, bytes);
    fs.closeSync(file);
    await this.upload(name, bytes);
  }
  async execute(): Promise<void> {
    const ctx = getContext(this) as common.UIAbilityContext;
    const root = ctx.filesDir + '/phase-d-mvp02-c-serial-v1';
    const output = root + '/results';
    if (!fs.accessSync(root)) { fs.mkdirSync(root); }
    if (!fs.accessSync(output)) { fs.mkdirSync(output); }
    try {
      const raw = await this.transfer('suite.json', http.RequestMethod.GET);
      const jobs = JSON.parse(String.fromCharCode(...new Uint8Array(raw))) as FileJob[];
      for (const job of jobs) {
        const path = root + '/' + job.name;
        const parent = path.substring(0, path.lastIndexOf('/'));
        if (!fs.accessSync(parent)) { fs.mkdirSync(parent, true); }
        if (fs.accessSync(path) && fs.statSync(path).size === job.bytes) { continue; }
        const dest = fs.openSync(path, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.TRUNC);
        let offset = 0;
        while (offset < job.bytes) {
          const size = Math.min(4 * 1024 * 1024, job.bytes - offset);
          this.result = 'transfer ' + job.name + ' ' + offset + '/' + job.bytes;
          const bytes = await this.transfer('file/' + job.name + '?offset=' + offset + '&size=' + size,
            http.RequestMethod.GET);
          if (bytes.byteLength !== size) { throw new Error('Transfer length mismatch'); }
          fs.writeSync(dest.fd, bytes);
          offset += size;
        }
        fs.closeSync(dest);
      }
      this.result = 'MVP02C native precheck and serial execution';
      const result = await taskpool.execute(runSerial, root, output, 'auto') as string;
      hilog.info(0x1234, 'MVP02CSERIAL', '%{public}s', result);
      await this.uploadFile(output + '/native.log', 'native.log');
      await this.uploadFile(output + '/correctness.json', 'correctness.json');
      await this.uploadFile(output + '/run_summary.json', 'run_summary.json');
      for (const pair of ['A0_A1', 'A0_A2', 'B0_B1', 'B0_B2']) {
        await this.uploadFile(output + '/' + pair + '_pilot.csv', pair + '_pilot.csv');
        await this.uploadFile(output + '/' + pair + '_raw.csv', pair + '_raw.csv');
        await this.uploadFile(output + '/' + pair + '_run.json', pair + '_run.json');
      }
      if (result.indexOf('MVP02C_RUN_PASS') < 0) { throw new Error('Native run did not pass'); }
      this.result = 'MVP02C serial suite complete';
    } catch (error) {
      const message = 'MVP02C_APP_ERROR ' + JSON.stringify(error);
      hilog.error(0x1234, 'MVP02CSERIAL', '%{public}s', message);
      const text = new Uint8Array(message.length);
      for (let i = 0; i < message.length; ++i) { text[i] = message.charCodeAt(i); }
      await this.upload('app_error.txt', text.buffer as ArrayBuffer);
      this.result = message;
    }
  }
  aboutToAppear(): void {
    this.execute().catch((error: Error) => { this.result = 'SUITE_ERROR ' + error.message; });
  }
  build() { Scroll() { Text(this.result).fontSize(12).padding(12) } }
}
