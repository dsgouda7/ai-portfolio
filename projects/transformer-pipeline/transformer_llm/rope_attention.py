from rotary_embedding_torch import RotaryEmbedding
import torch
from torch import nn
from torch.nn import functional as F

class RopeAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        # number of attention heads
        self.n_heads = n_heads
        # chance of switching off each attention weight while training (0 means never)
        self.dropout = dropout
        self.head_dim = d_model // n_heads 
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rotary_emb = RotaryEmbedding(dim=self.head_dim)

    # this implements multi-head attention with RoPE for both decoder and encoder contexts
    # x: input tensor of shape (batch_size, seq_len, d_model)
    # kv_input: key-value input tensor of shape (batch_size, seq_len, d_model), defaults to x if None
    # attn_mask: attention mask of shape (batch_size, n_heads, q_len, k_len)
    # is_causal: whether to apply causal masking for autoregressive decoding
    # returns: output tensor of shape (batch_size, seq_len, d_model)
    # for decoder self-attention, set kv_input to x and is_causal to True
    # for encoder-decoder attention, set kv_input to the encoder output and is_causal to False    
    def forward(self, x, kv_input=None, attn_mask=None, is_causal=False) -> torch.Tensor:
        if kv_input is None:
            kv_input = x

        bsz, q_len, _ = x.shape

        k_len = kv_input.size(1)
        # i.e., convert the q,k,v tensors from (batch_size, seq_len, d_model)
        # to (batch_size, seq_len, n_heads, head_dim)
        q = self.q_proj(x).view(bsz, q_len, self.n_heads, self.head_dim)
        k = self.k_proj(kv_input).view(bsz, k_len, self.n_heads, self.head_dim)
        v = self.v_proj(kv_input).view(bsz, k_len, self.n_heads, self.head_dim)

        # apply rotary positional embedding to q and k
        # but why transpose?
        # with the current shape of the tensor (batch_size, seq_len, n_heads, head_dim)
        # the dot multiplication would mean:
        # for ith batch, jth sequence position, multiply each head with every other head's embedding vector
        # However, note that each head is essentially a split of the token's embedding vector
        # which means if 2 heads have splits of the same token's embeddings, we are multiplying
        #  parts of the same token's embedding vector with each other, which makes no sense
        # what we want is an attention score of each token wrt every other token in the sequence
        # which means what we want is:
        # for ith batch, jth head, for every sequence position, multiply with every other sequence position's
        # corresponding head embedding
    
        q = self.rotary_emb.rotate_queries_or_keys(q.transpose(1,2))
        k = self.rotary_emb.rotate_queries_or_keys(k.transpose(1,2))
        v = v.transpose(1,2)

        # apply Q.K^T attention
        # dropout_p switches off a share of the attention weights, but scaled_dot_product_attention knows nothing
        # about model.eval(), so we pass the real value only while training and 0.0 otherwise
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal and attn_mask is None,
        )
        out = out.transpose(1,2).reshape(bsz, q_len, self.d_model)
        return self.out_proj(out)