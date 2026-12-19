from transformer_llm.encoder_decoder_transformer import scores_for, loss_for, to_device
import torch

def evaluate(model, loader, vocab_size, ignore_index):
    # `loader` yields the same batches as in training, so the model sees ready-made
    # input_ids, attention_mask, decoder_input_ids and labels
    model.eval()
    device = next(model.parameters()).device

    total_loss, batches = 0.0, 0
    correct, total = 0, 0

    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            scores = scores_for(model, batch)

            # get the labels, and mask out the ignore_index tokens
            labels = batch['labels']
            total_loss += loss_for(scores, labels, vocab_size, ignore_index).item()
            real = labels != ignore_index

            # for each score, find the highest predicted token and compare with the label
            predicted = scores.argmax(dim=-1)
            correct += ((predicted == labels) & real).sum().item()
            total += real.sum().item()
            batches += 1

    if batches == 0:
        raise ValueError("The evaluation loader produced no batches; use more data or a smaller batch_size.")

    # loss is the average over batches; accuracy counts every real (non-padding) target token once
    return {'loss': total_loss / batches, 'accuracy': correct / max(total, 1)}
