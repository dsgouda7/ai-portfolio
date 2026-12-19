from typing_extensions import override

from data_loaders.text_data_loader.text_dataset_builder import TextDatasetBuilder
import torch
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
    
from torch.utils.data import TensorDataset

class EncoderDecoderDatasetBuilder(TextDatasetBuilder):
    @override
    def collate_batch(self, texts: list[str]) -> dict[str, torch.Tensor]:
        features: list[dict[str, list[int]]] = []

        
        for ids in self.tokenizer.tokenize_batch(texts):
            if len(ids) < 2:
                raise ValueError("Each document must produce at least two tokens.")

            # if we can do a clean source and target split, we do it here
            # if the split is not possible we distribute the 
            # tokens evenly (divide len by 2)
            split = min(self.source_len, len(ids)//2)
            split = max(split, len(ids) - self.target_len)

            features.append({
                'input_ids': ids[:split],
                'labels': ids[split:],
            })
        
        # combine stream of features into a batch using the seq2seq collator
        # also apply padding to match source and target lengths
        # if we get a stream of 4 features i.e., 4 dictionaries with 'input_ids' and 'labels', 
        # the batch size is 4 
        batch: dict[str, torch.Tensor] = dict(
            self.seq2seq_collator(features)
        )

        source_padding = self.source_len - batch['input_ids'].size(1)
        target_padding = self.target_len - batch['labels'].size(1)

        # Source and decoder IDs share the tokenizer's padding ID. Padded label slots hold that ID too,
        # and the loss skips it (ignore_index), so no -100 is needed here.
        # Attention masks use 1 for valid positions and 0 for padding.
        # (0, source_padding) means no padding at the start, source_padding at the end
        batch['input_ids'] = F.pad(
            batch['input_ids'],
            (0, source_padding),
            value=self.pad_token_id,
        )

        batch['labels'] = F.pad(
            batch['labels'],
            (0, target_padding),
            value=self.pad_token_id,
        )

        batch['attention_mask'] = F.pad(
            batch['attention_mask'],
            (0, source_padding), 
            value=0
        )

        labels = batch['labels']
        
        start = torch.full(
            (labels.size(0), 1),
            self.pad_token_id,
            dtype=labels.dtype,
            device=labels.device,
        )

        batch['decoder_input_ids'] = torch.cat(
            [start, labels[:,:-1]], dim=1
        )

        # take the labels and create a mask where non-padding 
        # tokens are 1 and padding tokens are 0
        target_mask = labels.ne(self.pad_token_id).long()

        # the target mask has padded tokens at the end
        # but we need to shift it to align with the decoder input IDs
        # i.e., BOS token at the start of decoder input IDs
        # and the rest of the target mask shifted to the right
        # ones_like creates a tensor of ones with the same shape as the given tensor
        batch['decoder_attention_mask'] = torch.cat(
            [torch.ones_like(target_mask[:,:1]), target_mask[:,:-1]],
            dim=1,
        ) 

        return batch