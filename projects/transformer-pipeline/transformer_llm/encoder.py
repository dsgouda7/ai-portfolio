from torch import nn
from .rope_attention import RopeAttention
from .feed_forward import FeedForward

class Encoder(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm1, self.norm2 = (nn.LayerNorm(d_model) for _ in range(2))
        self.self_attn = RopeAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model)
        # switches off some numbers of each sub-layer's update before it is added to the row, only while training
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        x = x + self.drop(self.self_attn(self.norm1(x), attn_mask=src_mask))
        return x + self.drop(self.ff(self.norm2(x)))