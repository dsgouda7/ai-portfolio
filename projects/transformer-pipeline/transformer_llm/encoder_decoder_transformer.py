from torch import nn
from .encoder import Encoder
from .decoder import Decoder
import torch
import torch.nn.functional as F

class EncoderDecoderTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=64,
        n_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dropout=0.1,
    ):
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be at least 0 and less than 1.")
        self.encoder_layers = nn.ModuleList([Encoder(d_model, n_heads, dropout) for _ in range(num_encoder_layers)])
        self.decoder_layers = nn.ModuleList([Decoder(d_model, n_heads, dropout) for _ in range(num_decoder_layers)])
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.embed_drop = nn.Dropout(dropout)  # dropout place 1: some numbers of each word row, before the first layer
        self.final_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)  # start every Linear layer from Xavier instead of PyTorch's default

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            # the word table keeps PyTorch's own start: it is a lookup, not a layer that mixes numbers
            nn.init.xavier_uniform_(module.weight)

    def encode(self, src_ids: torch.Tensor, src_mask=None) -> torch.Tensor:
        h = self.embed_drop(self.token_emb(src_ids))
        for layer in self.encoder_layers:
            h = layer(h, src_mask)

        return h

    def decode(self, tgt_ids: torch.Tensor, encoder_output: torch.Tensor, tgt_mask=None, cross_mask=None) -> torch.Tensor:
        h = self.embed_drop(self.token_emb(tgt_ids))
        for layer in self.decoder_layers:
            h = layer(h, encoder_output, tgt_mask, cross_mask)

        return self.output_proj(self.final_norm(h))

    def forward(self, src_ids, tgt_input, src_mask=None, tgt_mask=None):
        encoder_out = self.encode(src_ids, src_mask)
        return self.decode(tgt_input, encoder_out, tgt_mask, src_mask)


# utility functions to run the actual model
def to_device(batch, device):
    # batches are built on the CPU, so move every tensor to wherever the model lives (cpu or cuda)
    return {name: tensor.to(device) for name, tensor in batch.items()}

def scores_for(model, batch):
    # the attention_mask from the batch is [bsz,seq_len] dimensional, 
    # we need to reshape it to [bsz, 1, 1, seq_len] so it plays well with the attention mechanism
    # unsqueezing twice at position 1 to get the desired shape [bsz, 1, 1, seq_len]
    src_mask = batch['attention_mask'].bool().unsqueeze(1).unsqueeze(1)
    return model(batch['input_ids'], batch['decoder_input_ids'], src_mask)

def loss_for(scores, labels, vocab_size, ignore_index):
    # cross_entropy calculates loss by comparing the predicted scores with the target labels
    # it uses this formula
    # loss = -sum(target_token_probabilities) / number_of_tokens
    return F.cross_entropy(scores.reshape(-1, vocab_size), labels.reshape(-1), ignore_index=ignore_index)
