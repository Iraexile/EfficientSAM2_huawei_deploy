"""Expose existing compact/restored outputs without cutting any downstream graph."""
from pathlib import Path
import argparse,hashlib,json
import onnx
from onnx import helper,TensorProto
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not (a.out/'model.onnx').exists()
 graph=onnx.shape_inference.infer_shapes(onnx.load(a.source))
 shapes={v.name:[d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*graph.graph.value_info,*graph.graph.output,*graph.graph.input]}
 compact=[n.output[0] for n in graph.graph.node if n.op_type=='Add' and shapes.get(n.output[0])==[1,2048,256]]
 permutations=[n for n in graph.graph.node if n.op_type=='Transpose' and any(at.name=='perm' and list(at.ints)==[0,1,3,2,4,5] for at in n.attribute)]
 restored=[next(n.output[0] for n in graph.graph.node if n.op_type=='Reshape' and n.input[0]==t.output[0] and shapes.get(n.output[0])==[1,4096,256]) for t in permutations]
 assert len(compact)==len(restored)==4,(compact,restored)
 for prefix,tensors,rows in [('compact_update_l',compact,2048),('restored_update_l',restored,4096)]:
  for i,source in enumerate(tensors):
   name=prefix+str(i);graph.graph.node.append(helper.make_node('Identity',[source],[name]));graph.graph.output.append(helper.make_tensor_value_info(name,TensorProto.FLOAT,[1,rows,256]))
 onnx.checker.check_model(graph);a.out.mkdir(parents=True,exist_ok=True);onnx.save(graph,a.out/'model.onnx')
 (a.out/'probe.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),outputs_preserved=13,compact_sources=compact,restored_sources=restored,shape=[1,2048,256],no_node_pruning=True),indent=2)+'\n',encoding='utf8',newline='\n')
 print('PROBE_READY',len(compact),len(restored),flush=True)
if __name__=='__main__':main()
