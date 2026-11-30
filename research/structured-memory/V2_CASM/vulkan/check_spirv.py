import json,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parent
rows=[]
for name,expected in [('compact',{0,1}),('gather',{0,1,2}),('position',{2,3,4})]:
    data=(ROOT/f'spv/{name}.spv').read_bytes();words=struct.unpack('<'+'I'*(len(data)//4),data);assert words[0]==0x07230203
    bindings=set();offsets={};strides=[];sets=[];local=[];push=[];ptr={};i=5;variables=[]
    while i<len(words):
        count,op=words[i]>>16,words[i]&65535;assert count>0;a=words[i+1:i+count]
        if op==71 and len(a)>=3:
            if a[1]==33:bindings.add(a[2])
            if a[1]==6:strides.append(a[2])
            if a[1]==34:sets.append(a[2])
        if op==16 and a[1]==17:local=list(a[2:5])
        if op==72 and len(a)>=4 and a[2]==35:offsets.setdefault(a[0],{})[a[1]]=a[3]
        if op==32:ptr[a[0]]=(a[1],a[2])
        if op==59 and a[2]==9:variables.append(a[0])
        i+=count
    assert bindings==expected,(name,bindings)
    assert sets and all(x==0 for x in sets) and local==[64,1,1]
    for typ in variables:
        assert ptr[typ][0]==9;push=offsets[ptr[typ][1]];assert [push[x] for x in range(8)]==list(range(0,32,4))
    assert push and all(x==4 for x in strides)
    rows.append(dict(shader=name,bindings=sorted(bindings),push_offsets=[push[x] for x in range(8)],array_stride=4,status='PASS'))
(ROOT/'spirv_abi.json').write_text(json.dumps(rows,indent=2));print(rows)
