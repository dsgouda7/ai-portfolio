import torch
from transformer_llm.encoder_decoder_transformer import EncoderDecoderTransformerLM

class TransformerInfer:
    def __init__(self, model: EncoderDecoderTransformerLM, tokenizer, bos_token_id: int | None=None, top_k: int | None=None):
        if bos_token_id is None:
            raise ValueError("A decoder start token ID is required.")
        if top_k is not None and not 1 <= top_k <= model.output_proj.out_features:
            raise ValueError("top_k must be between 1 and the vocabulary size.")
        self.model = model
        self.tokenizer = tokenizer
        self.bos_token_id = bos_token_id
        self.top_k = top_k

    def generate(self, source_ids, new_tokens):
        if not source_ids:
            raise ValueError("Source token IDs must not be empty.")
        if new_tokens < 0:
            raise ValueError("new_tokens must not be negative.")
        self.model.eval()
        device = next(self.model.parameters()).device
        source = torch.tensor([source_ids], dtype=torch.long, device=device)
        ids = [self.bos_token_id]

        with torch.no_grad():
            memory = self.model.encode(source)   
            for _ in range(new_tokens):
                decoder_input = torch.tensor([ids], dtype=torch.long, device=device)
                # pick the scores for the next token in the sequence
                scores = self.model.decode(decoder_input, memory)[0,-1]
                
                if self.top_k is not None:
                    best = scores.topk(self.top_k)
                    # torch.multinomial picks a random index based on the given probabilities
                    # the probabilities are derived from the top-k scores, i.e., the highest k scoring tokens
                    sampled = torch.multinomial(torch.softmax(best.values, dim=-1), 1).item()
                    next_id = best.indices[sampled].item()
                else:
                    next_id = scores.argmax().item()

                ids.append(next_id)
                if next_id == self.tokenizer.eos_token_id:
                    break
        return self.tokenizer.decode(ids[1:], skip_special_tokens=True)