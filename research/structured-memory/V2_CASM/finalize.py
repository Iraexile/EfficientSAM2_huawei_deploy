"""Hash the delivery without modifying any source experiment assets."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
rows={}
for p in sorted(root.iterdir()):
    if p.is_file() and p.name!='delivery_sha256.json':
        rows[p.name]={'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),'bytes':p.stat().st_size}
(root/'delivery_sha256.json').write_text(json.dumps(rows,indent=2))
print('delivery files hashed:',len(rows))
