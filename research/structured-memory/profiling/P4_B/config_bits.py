from pathlib import Path
import struct,json
H=Path(__file__).resolve().parent;old={}
for row in json.loads((H/'asset_index.json').read_text()):
 p=H/'assets'/row['name']/'calibration.txt';s=p.read_text();old[row['name']]=s;lines=s.splitlines();head=lines[0].split();head[4]=str(struct.unpack('<I',struct.pack('<f',row['scale']))[0]);lines[0]=' '.join(head);p.write_text('\n'.join(lines)+'\n')
(H/'snapshots/decimal_configs.json').write_text(json.dumps(old,indent=2));print('Exact FP32 bit-pattern config written')
