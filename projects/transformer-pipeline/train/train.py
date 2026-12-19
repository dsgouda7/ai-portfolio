import torch
from transformer_llm.encoder_decoder_transformer import scores_for, loss_for, to_device
from eval.eval import evaluate

class TransformerTrainer:
    def __init__(self, model, vocab_size, ignore_index, num_epochs, learning_rate=1e-3, log_every=1):
        self.model = model
        self.vocab_size = vocab_size
        self.ignore_index = ignore_index
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.log_every = log_every

    def train(self, train_loader, val_loader=None):
        device = next(self.model.parameters()).device
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)

        for epoch in range(self.num_epochs):
            self.model.train()
            for batch_num, batch in enumerate(train_loader, start=1):
                batch = to_device(batch, device)
                optimizer.zero_grad()
                scores = scores_for(self.model, batch)
                loss = loss_for(scores, batch['labels'], self.vocab_size, self.ignore_index)
                loss.backward()
                optimizer.step()

                if batch_num % self.log_every == 0:
                    print(f'Batch No: {batch_num} Epoch {epoch}, Loss: {loss.item()}')

            # after every epoch, score the held-back data so we can watch the validation loss
            if val_loader is not None:
                metrics = evaluate(self.model, val_loader, self.vocab_size, self.ignore_index)
                print(f"Epoch {epoch} validation loss: {metrics['loss']:.3f}, accuracy: {metrics['accuracy']:.1%}")
