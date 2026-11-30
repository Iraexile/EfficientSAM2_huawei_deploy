from pathlib import Path
import json
import time
H = Path(__file__).resolve().parent
cfg = json.loads((H / 'jobs.json').read_text())
out = H / 'device_results' / cfg['run']
start = time.time()
last = ''
while time.time() - start < 1200:
    complete = (out / 'SUITE_COMPLETE.txt').exists()
    errors = list(out.glob('*/app-error.txt')) if out.exists() else []
    statuses = []
    for case in ('dynamic_topk_f007_l0_qk', 'dynamic_mtp_f007_l1_qk'):
        p = out / case / 'qk_smoke_status.txt'
        statuses.append(case + '=' + ('done' if p.exists() else 'pending'))
    message = ' | '.join(statuses) + f' | suite_complete={complete} | errors={len(errors)}'
    if message != last:
        print(message, flush=True)
        last = message
    if errors:
        for p in errors:
            print(p.read_text(errors='replace'), flush=True)
        raise SystemExit(2)
    if complete:
        print(out, flush=True)
        raise SystemExit(0)
    time.sleep(5)
raise SystemExit('Preflight Smoke timed out; inspect device and server logs')
