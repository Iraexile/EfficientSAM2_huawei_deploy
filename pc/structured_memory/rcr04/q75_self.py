"""Minimal existing Q75 Self update for the frozen native serial graph."""
import math
import torch
from torch import nn

class Q75Self(nn.Module):
    def __init__(self, base, cos, sin, keep, inverse):
        super().__init__()
        self.base=base
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self.register_buffer("keep", keep)
        self.register_buffer("inverse", inverse)

    def forward(self, state, position):
        from replay_graph import rotate_real
        base=self.base
        att=base.self_attn
        norm=base.norm1(state)
        qk=norm+position if base.pos_enc_at_attn else norm
        q=rotate_real(att._separate_heads(att.q_proj(qk),att.num_heads),self.cos,self.sin)
        k=rotate_real(att._separate_heads(att.k_proj(qk),att.num_heads),self.cos,self.sin)
        v=att._separate_heads(att.v_proj(norm),att.num_heads)
        q=q.index_select(2,self.keep)
        probabilities=torch.softmax(q@k.transpose(-2,-1)/math.sqrt(256),dim=-1)
        update=att.out_proj(att._recombine_heads(probabilities@v))
        restored=update.index_select(1,self.inverse)
        return state+base.dropout1(restored)
