from pathlib import Path
from datetime import datetime, timezone
import json
import subprocess

H = Path(__file__).resolve().parent
OUT = H / 'device_probe'
OUT.mkdir(parents=True, exist_ok=True)
HDC = r'D:\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
commands = [
    ('targets', ['list', 'targets']),
    ('product_model', ['shell', 'param get const.product.model']),
    ('product_name', ['shell', 'param get const.product.name']),
    ('product_brand', ['shell', 'param get const.product.brand']),
    ('product_hardware', ['shell', 'param get const.product.hardware']),
    ('ohos_fullname', ['shell', 'param get const.ohos.fullname']),
    ('ohos_version', ['shell', 'param get const.ohos.version']),
    ('build_characteristics', ['shell', 'param get const.build.characteristics']),
    ('build_sdk', ['shell', 'param get ro.build.version.sdk']),
    ('build_release', ['shell', 'param get ro.build.version.release']),
    ('uname', ['shell', 'uname -a']),
    ('proc_version', ['shell', 'cat /proc/version']),
    ('thermal_list', ['shell', 'ls /sys/class/thermal']),
    ('thermal_values', ['shell', 'for p in /sys/class/thermal/thermal_zone*/temp; do echo NODE:$p; cat $p 2>&1; done']),
    ('devfreq_list', ['shell', 'ls /sys/class/devfreq']),
    ('gpu_frequency_values', ['shell', 'for d in /sys/class/devfreq/*; do case "$d" in *gpu*|*GPU*|*mali*|*maleoon*) echo DEVICE:$d; for f in cur_freq min_freq max_freq available_frequencies governor; do echo NODE:$d/$f; cat $d/$f 2>&1; done;; esac; done']),
    ('package_info', ['shell', 'bm dump -n com.example.efficientsam2']),
]
records = []
for name, args in commands:
    started = datetime.now(timezone.utc).isoformat()
    try:
        p = subprocess.run([HDC] + args, capture_output=True, timeout=45)
        rec = {'name': name, 'argv': [HDC] + args, 'started_utc': started,
               'exit_code': p.returncode, 'stdout': p.stdout.decode('utf-8', 'replace'),
               'stderr': p.stderr.decode('utf-8', 'replace')}
    except Exception as e:
        rec = {'name': name, 'argv': [HDC] + args, 'started_utc': started,
               'exit_code': None, 'stdout': '', 'stderr': repr(e)}
    records.append(rec)
    (OUT / (name + '.json')).write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding='utf-8')
    print(name, rec['exit_code'], rec['stdout'].strip()[:160], rec['stderr'].strip()[:160])
(HDC and (OUT / 'device_probe_raw.json')).write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
print(OUT / 'device_probe_raw.json')
