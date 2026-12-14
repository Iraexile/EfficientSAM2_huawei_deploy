"""Frozen RCR06 A/D R1 recovery, expressed with existing exportable operators."""
import math
import torch
from torch import nn

class R1Self(nn.Module):
 def __init__(self,base,cos,sin,keep,inverse,missing,mean_slots):
  super().__init__();self.base=base
  for name,value in dict(cos=cos,sin=sin,keep=keep,inverse=inverse,missing=missing,mean_slots=mean_slots).items():self.register_buffer(name,value)
 def forward(self,state,position):
  from replay_graph import rotate_real
  base=self.base;att=base.self_attn;norm=base.norm1(state)
  qk=norm+position if base.pos_enc_at_attn else norm
  q=rotate_real(att._separate_heads(att.q_proj(qk),att.num_heads),self.cos,self.sin)
  k=rotate_real(att._separate_heads(att.k_proj(qk),att.num_heads),self.cos,self.sin)
  v=att._separate_heads(att.v_proj(norm),att.num_heads)
  q=q.index_select(2,self.keep)
  p=torch.softmax(q@k.transpose(-2,-1)/math.sqrt(256),dim=-1)
  update=att.out_proj(att._recombine_heads(p@v));self.compact_update=update
  means=(update[:,0::2]+update[:,1::2])*.5
  # Interleave A,mean,mean,D in each 2x2, then spatial row-major.
  blocks=torch.stack((update[:,0::2],means,means,update[:,1::2]),dim=2)
  restored=blocks.reshape(1,32,32,2,2,256).permute(0,1,3,2,4,5).reshape(1,4096,256)
  self.restored_update=restored
  return state+base.dropout1(restored)
