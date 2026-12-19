import torch
from pathlib import Path
from transformer_llm.encoder_decoder_transformer import scores_for, loss_for, to_device
from eval.eval import evaluate
from train.checkpoint import load_checkpoint, save_checkpoint

class TransformerTrainer:
    def __init__(self, model, vocab_size, ignore_index, num_epochs, learning_rate=1e-3, log_every=1,
                 config=None, checkpoint_dir=None, save_every=1):
        if checkpoint_dir is not None and config is None:
            raise ValueError("A config is needed to save checkpoints, because it records the model's shape.")
        self.model = model
        self.vocab_size = vocab_size
        self.ignore_index = ignore_index
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.log_every = log_every
        self.config = config
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.save_every = save_every

    def train(self, train_loader, val_loader=None, resume=False):
        device = next(self.model.parameters()).device
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)

        # last.pt is the latest state (resumable); best.pt is the state with the lowest validation loss so far
        last_path = self.checkpoint_dir / 'last.pt' if self.checkpoint_dir else None
        best_path = self.checkpoint_dir / 'best.pt' if self.checkpoint_dir else None

        start_epoch, best_val_loss = 0, float('inf')
        if resume:
            if last_path is None or not last_path.exists():
                raise FileNotFoundError(f"Nothing to resume: {last_path} does not exist.")
            saved = load_checkpoint(last_path)
            self.model.load_state_dict(saved['model_state'])
            optimizer.load_state_dict(saved['optimizer_state'])
            start_epoch, best_val_loss = saved['epoch'], saved['best_val_loss']
            print(f'Resuming after epoch {start_epoch} of {self.num_epochs}')

        for epoch in range(start_epoch, self.num_epochs):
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

                if metrics['loss'] < best_val_loss:  # the best model so far, keep it even if later epochs get worse
                    best_val_loss = metrics['loss']
                    if best_path:
                        save_checkpoint(best_path, self.model, self.config, optimizer, epoch + 1, best_val_loss)

            finished = epoch + 1
            if last_path and (finished % self.save_every == 0 or finished == self.num_epochs):
                save_checkpoint(last_path, self.model, self.config, optimizer, finished, best_val_loss)
