"""Minimal R/E export on frozen RCR04 KVR source; no Q/S re-export."""
from pathlib import Path
import argparse,copy,hashlib,json,sys
import numpy as np
import onnx
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser()
 for name in ('workspace','kvr','out'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--arm',choices=('R','E'),required=True);p.add_argument('--frame',type=int,default=7);p.add_argument('--probe',action='store_true');a=p.parse_args()
 assert not (a.out/'export.json').exists(),'do not repeat a completed export'
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 for d in (a.workspace/'pc/structured_memory',HERE.parent/'v3_practical_u50/src',a.workspace/'pc/vendor/Efficient-SAM2',a.kvr/'src',HERE.parent/'rcr01',HERE.parent/'rcr06',HERE):sys.path.insert(0,str(d))
 import export_graphs as existing
 import p0_smr_trace as p0
 from kvr_graph import KvrOnlineGraph,kvr_input_names,kvr_output_names
 from self_r1 import R1Self
 from original_e import OriginalE
 from reconstruction import fixed,restore
 ma=copy.deepcopy(p0.build_predictor('topk').memory_attention).cpu().eval()
 raw=existing.frame_inputs(a.frame);inputs=existing.build_inputs('R0',raw,[],[],[])
 graph=(KvrOnlineGraph if a.arm=='R' else OriginalE)(copy.deepcopy(ma),'R0',raw['num_ptr'],diagnostic=a.probe).eval()
 checks=[];wrappers=None
 if a.arm=='R':
  plan=fixed('cpu','R1')
  wrappers=torch.nn.ModuleList([R1Self(b,graph.self_query_cos,graph.self_query_sin,plan.keep,plan.inverse,plan.missing,plan.neighbors[:,0]//2) for b in graph.ma.layers])
  graph.add_module('r1_wrappers',wrappers)
  def self_forward(base,state,pos):
   i=list(graph.ma.layers).index(base);actual=wrappers[i](state,pos)
   # Independent frozen production-SDPA reference on this layer's real state.
   att=base.self_attn;norm=base.norm1(state);qk=norm+pos if base.pos_enc_at_attn else norm
   original_sdpa=F.scaled_dot_product_attention;original_projection=att.out_proj.forward
   def rectangular(q,k,v,**kw):return original_sdpa(q.index_select(2,plan.keep),k,v,**kw)
   F.scaled_dot_product_attention=rectangular
   att.out_proj.forward=lambda x:restore(original_projection(x),plan,'R1')
   try:update,_=att(qk,qk,v=norm)
   finally:F.scaled_dot_product_attention=original_sdpa;att.out_proj.forward=original_projection
   expected=state+base.dropout1(update);delta=(actual-expected).abs()
   checks.append(dict(layer=i,max_abs=float(delta.max()),passed=bool(torch.allclose(actual,expected,atol=1e-4,rtol=1e-4))))
   assert checks[-1]['passed'],checks[-1]
   return actual
  graph.self_attention=self_forward
 names=kvr_input_names('R0');values=[torch.from_numpy(inputs[n]) for n in names]
 with torch.inference_mode():actual=graph(*values)
 if a.arm=='R':
  # Export only the candidate computation; reference hooks never enter the graph.
  graph.self_attention=lambda b,state,pos:wrappers[list(graph.ma.layers).index(b)](state,pos)
 else:
  from phase_c_video_graph import PhaseCVideoGraph
  reference=PhaseCVideoGraph(copy.deepcopy(ma),'C0',raw['masks'],raw['num_ptr'],smr_fifo_update=True).eval()
  reference_inputs=[values[0],values[1]]
  for i in range(4):
   reference_inputs += [torch.cat((torch.from_numpy(inputs[f'cond_raw{i}']),torch.from_numpy(inputs[f'tail_raw{i}'])),dim=0),torch.cat((torch.from_numpy(inputs[f'cond_pos{i}']),torch.from_numpy(inputs[f'tail_pos{i}'])),dim=0)]
  with torch.inference_mode():expected=reference(*reference_inputs)
  checks=[dict(kind='original_C0_complete_MA',max_abs=float((actual[0]-expected[0]).abs().max()),passed=bool(torch.allclose(actual[0],expected[0],atol=1e-4,rtol=1e-4)))]
  checks += [dict(kind='original_SMR',layer=i,passed=bool(torch.equal(actual[5+i],expected[1+i]))) for i in range(4)]
  assert all(x['passed'] for x in checks),checks
 output_names=kvr_output_names('R0',a.probe)
 if a.probe and a.arm=='R':
  original_forward=graph.forward
  def probe_forward(*args):
   out=original_forward(*args)
   return (*out,*[w.compact_update for w in wrappers],*[w.restored_update for w in wrappers])
  graph.forward=probe_forward
  output_names += [f'compact_update_l{i}' for i in range(4)]+[f'restored_update_l{i}' for i in range(4)]
 a.out.mkdir(parents=True,exist_ok=True)
 with torch.inference_mode():actual=graph(*values)
 assert all(torch.isfinite(t).all() for t in actual)
 torch.onnx.export(graph,tuple(values),str(a.out/'model.onnx'),input_names=names,output_names=output_names,opset_version=17,dynamo=False)
 import onnxruntime as ort
 options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
 session=ort.InferenceSession(str(a.out/'model.onnx'),options,providers=['CPUExecutionProvider'])
 outputs=session.run(None,{i.name:inputs[i.name] for i in session.get_inputs()});ort_checks=[]
 for name,x,y in zip(output_names,outputs,actual):
  y=y.numpy();integer=y.dtype.kind in 'iu';passed=np.array_equal(x,y) if integer else np.allclose(x,y,atol=1e-4,rtol=1e-4)
  ort_checks.append(dict(name=name,shape=list(x.shape),dtype=str(x.dtype),max_abs=float(np.max(np.abs(x-y))),passed=bool(passed)))
  assert passed,ort_checks[-1]
 model=onnx.shape_inference.infer_shapes(onnx.load(a.out/'model.onnx'))
 shapes={v.name:[d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*model.graph.value_info,*model.graph.input,*model.graph.output]}
 matmuls=[dict(name=n.name,inputs=[shapes.get(i) for i in n.input],output=shapes.get(n.output[0])) for n in model.graph.node if n.op_type=='MatMul']
 sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
 payload=dict(arm=a.arm,frame=a.frame,probe=a.probe,semantic_checks=checks,ort=ort_checks,matmuls=matmuls,onnx_sha256=sha(a.out/'model.onnx'),onnx_bytes=(a.out/'model.onnx').stat().st_size)
 (a.out/'export.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf8',newline='\n')
 print('EXPORT_PASS',a.arm,a.frame,a.probe,flush=True)
if __name__=='__main__':main()
