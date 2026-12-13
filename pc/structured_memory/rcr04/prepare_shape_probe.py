"""Expose existing compact update tensors for a one-graph native shape control."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper,TensorProto

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--private",type=Path,required=True)
    p.add_argument("--server-source",type=Path,required=True)
    a=p.parse_args()
    target=a.private/"artifacts/cpu_queue/rcr04_q75_shape"

    target.mkdir(parents=True,exist_ok=True)
    graph=onnx.load(a.private/"export/q75/S07/model.onnx")
    restores=[n for n in graph.graph.node if n.op_type=="Gather" and n.input[1]=="q75_wrappers.0.inverse"]
    assert len(restores)==4
    full=onnx.ValueInfoProto()
    full.CopyFrom(graph.graph.output[0])
    del graph.graph.output[:]
    graph.graph.output.append(full)
    for index,node in enumerate(restores):
        name=f"compact_update_l{index}"
        graph.graph.node.append(helper.make_node("Identity",[node.input[0]],[name]))
        graph.graph.output.append(helper.make_tensor_value_info(name,TensorProto.FLOAT,[1,3072,256]))
    onnx.checker.check_model(graph)
    onnx.save(graph,target/"model.onnx")
    device=a.private/"results/raw/control_Q75_recovery_no_callback_f07"
    feeds={}
    for item in graph.graph.input:
        name=item.name
        if name in ("curr","curr_pos"):file=f"diag_F07_{name}.bin";channels=256
        elif name.startswith(("cond_raw","cond_pos")):file=f"diag_F07_{name[:-1]}.bin";channels=64
        else:file=f"diag_F07_{name}.bin";channels=64
        if name.startswith("tail_pos_ids"):
            array=np.fromfile(device/file,dtype=np.int64)
        else:array=np.fromfile(device/file,dtype=np.float32).reshape(-1,1,channels)
        feeds[name]=array
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    session=ort.InferenceSession(str(target/"model.onnx"),options,providers=["CPUExecutionProvider"])
    values=session.run(None,feeds)
    lines=[]
    for name,x in feeds.items():
        stored=x.astype(np.int32) if x.dtype==np.int64 else x
        file=f"input_{name}.bin";stored.tofile(target/file)
        lines.append("tensor in_"+name+" "+str(stored.dtype)+" "+str(stored.ndim)+" "+" ".join(map(str,stored.shape))+" "+file)
    for i,array in enumerate(values):
        if i: assert array.shape==(1,3072,256)
        file=f"input_ref_{i}.bin";array.tofile(target/file)
        name=session.get_outputs()[i].name
        lines.append("tensor out_"+name+" float32 "+str(array.ndim)+" "+" ".join(map(str,array.shape))+" "+file)
    (target/"case.txt").write_text("\n".join(lines)+"\n")
    (target/"job.json").write_text(json.dumps(dict(case_id="rcr04-q75-shape-v1",warmup=0,samples=1,threads=4)))
    (a.private/"src/shape_server.py").write_text(a.server_source.read_text(encoding="utf-8"),encoding="utf-8")
    print("SHAPE PROBE PREPARED")
if __name__=="__main__":main()
