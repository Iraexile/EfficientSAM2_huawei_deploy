import ctypes as ct,os,shutil
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
_compiler=shutil.which('g++')
_dlls=os.add_dll_directory(str(Path(_compiler).parent)) if os.name=='nt' and _compiler else None
lib=ct.CDLL(str(HERE/'planner.dll'))
lib.plan.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
def native_make(blocks,mode,cap=32):
    from plans import make
    codes=dict(flat=0,geometry=1,direct=2,component=3,single=4)
    if mode not in codes:return make(blocks,mode,cap)
    b=np.array(blocks,np.int32);ids=np.empty(7228,np.int32);st=np.empty(400,np.int32);ln=np.empty(400,np.int32)
    n=lib.plan(b.ctypes.data,codes[mode],cap,ids.ctypes.data,st.ctypes.data,ln.ctypes.data)
    st=st[:n];ln=ln[:n]
    groups=[]
    for s,l in zip(st,ln):
        if ids[s]>=4096:break
        groups.append(sorted(set((int(t)//64//4)*16+int(t)%64//4 for t in ids[s:s+l])))
    return ids,st,ln,groups


lib.frontier.argtypes=[ct.c_void_p,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ct.c_void_p,ct.c_void_p,ct.c_void_p]
def frontier_make(blocks,splits,alpha,beta,overhead):
    b=np.array(blocks,np.int32);ids=np.empty(7228,np.int32);st=np.empty(400,np.int32);ln=np.empty(400,np.int32)
    n=lib.frontier(b.ctypes.data,splits,alpha,beta,overhead,ids.ctypes.data,st.ctypes.data,ln.ctypes.data)
    return ids,st[:n],ln[:n]
