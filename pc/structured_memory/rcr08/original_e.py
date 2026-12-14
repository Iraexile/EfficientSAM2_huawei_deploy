"""Existing EfficientSAM2 E0 full-condition/SMR baseline with KVR split-input ABI.

No SCMA/S64 selection. Original weights, full Self and full condition Cross;
dynamic tail-position inputs replace frozen per-case replay position constants.
"""
import math
import torch
from kvr_graph import KvrOnlineGraph
from replay_graph import rotate_real

class OriginalE(KvrOnlineGraph):
 def online_cross_attention(self,base,layer,tgt,query_pos,inputs):
  module=base.cross_attn_image;norm=base.norm2(tgt)
  q=norm+query_pos if base.pos_enc_at_cross_attn_queries else norm
  q=rotate_real(module._separate_heads(module.q_proj(q),module.num_heads),self.query_cos,self.query_sin)
  raw=torch.cat((inputs[f'cond_raw{layer}'],inputs[f'tail_raw{layer}']),dim=0).transpose(0,1)
  pos=torch.cat((inputs[f'cond_pos{layer}'],inputs[f'tail_pos{layer}']),dim=0).transpose(0,1)
  kpre=raw+pos if base.pos_enc_at_cross_attn_keys else raw
  ids=torch.cat((self.full_condition_positions,inputs[f'tail_pos_ids{layer}']))
  k=self.project_rope_part(module,kpre,ids,self.num_ptr)
  v=module._separate_heads(module.v_proj(raw),module.num_heads)
  scores=q@k.transpose(-2,-1)/math.sqrt(q.shape[-1]);p=torch.softmax(scores,dim=-1)
  ca=module.out_proj(module._recombine_heads(p@v))
  end=k.shape[-2]-self.num_ptr;recent=scores[0,0,:,end-4096:end];recent_v=v[:,:,end-4096:end]
  # Complete condition set, explicitly not an S64 selection; native E ignores
  # this ABI metadata instead of pretending it is a 128-block selection.
  self.last_details[f'layer{layer}']=dict(block_ids=torch.arange(256,device=q.device),block_scores=q.new_zeros(256),recent_scores=recent,recent_v=recent_v)
  return ca,recent,recent_v
