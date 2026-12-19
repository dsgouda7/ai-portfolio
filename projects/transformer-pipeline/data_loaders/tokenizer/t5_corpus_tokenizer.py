from transformers import AutoTokenizer

class T5CorpusTokenizer:
    def __init__(self, tokenizer_name: str = "google-t5/t5-small"):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)

        self.tokenizer.padding_side = 'right'

        self.stoi: dict[str, int] = self.tokenizer.get_vocab()
        self.itos: dict[int, str] = {
            index: token for token, index in self.stoi.items()
        }
        self.vocab_size: int = len(self.tokenizer)

    def tokenize_batch(self, text: list[str]) -> list[list[int]]:
        encoded = self.tokenizer(
            text,
            padding=False,
            truncation=False,
            return_attention_mask=False,
        )
        
        return encoded['input_ids']