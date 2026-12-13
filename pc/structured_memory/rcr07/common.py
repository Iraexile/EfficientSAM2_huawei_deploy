"""RCR-07 only adds evidence scope; frozen RCR-06 algorithms are imported."""
from pathlib import Path
import hashlib,importlib.util,json,sys
HERE=Path(__file__).resolve().parent
SM=HERE.parent
VIDEOS=('dog','bike-packing','drift-straight','kite-surf','goat','soapbox')
COUNTS=(60,69,50,50,90,99)
NEW_R1=('dog','bike-packing','kite-surf','goat')
COMMITS={'rcr02':'7ec040c59785d986908e8a875473b65256e7f497','rcr03':'b84e45fac247d0ebbd5c271454320e222c4a3612','rcr06':'8e9afb1f4b9d254329d4ded96454a404d7f94328'}
def load(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def emit(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def source(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def historic(movie,root2,root3):
 return (SM/'rcr03/evidence',root3) if movie in ('bike-packing','kite-surf','goat') else (SM/'rcr02/evidence',root2)
sys.path.insert(0,str(SM/'rcr06'));sys.path.insert(0,str(SM/'rcr05'))
