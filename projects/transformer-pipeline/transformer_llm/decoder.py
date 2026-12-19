from torch import nn
from .rope_attention import RopeAttention
from .feed_forward import FeedForward

class Decoder(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(d_model) for _ in range(3))
        self.attn = RopeAttention(d_model, n_heads)
        self.cross_attn = RopeAttention(d_model, n_heads)
        self.ff = FeedForward(d_model)

    def forward(self, x, encoder_out, tgt_mask=None, cross_mask=None):
        x = x + self.attn(self.norm1(x), attn_mask=tgt_mask, is_causal=tgt_mask is None)
        x = x + self.cross_attn(self.norm2(x), kv_input=encoder_out, attn_mask=cross_mask)
        return x + self.ff(self.norm3(x))