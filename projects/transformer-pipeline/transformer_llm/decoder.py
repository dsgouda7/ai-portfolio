from torch import nn
from .rope_attention import RopeAttention
from .feed_forward import FeedForward

class Decoder(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(d_model) for _ in range(3))
        self.attn = RopeAttention(d_model, n_heads, dropout)
        self.cross_attn = RopeAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model)
        # switches off some numbers of each sub-layer's update before it is added to the row, only while training
        self.drop = nn.Dropout(dropout)

    def forward(self, x, encoder_out, tgt_mask=None, cross_mask=None):
        x = x + self.drop(self.attn(self.norm1(x), attn_mask=tgt_mask, is_causal=tgt_mask is None))
        x = x + self.drop(self.cross_attn(self.norm2(x), kv_input=encoder_out, attn_mask=cross_mask))
        return x + self.drop(self.ff(self.norm3(x)))