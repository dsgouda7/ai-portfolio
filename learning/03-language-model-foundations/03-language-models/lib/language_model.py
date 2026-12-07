"""Shared prediction contracts, word layers, and optimizer training order."""

from abc import ABC, abstractmethod
import time

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader


class TrainingRun:
    # A plain result record keeps measured losses and time separate from the model's weights.
    def __init__(self, losses, seconds):
        self.losses = losses
        self.seconds = seconds


class TrainableLanguageModel(nn.Module, ABC):
    # Inherits PyTorch parameters/modes and requires forward; the base owns training-step order.
    """Share target alignment and optimization across language objectives."""

    @abstractmethod
    def forward(self, input_ids: torch.Tensor, target_ids: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError("A language model must define its prediction route.")

    def targets_for_loss(self, target_ids):
        # Which answers do the guesses line up with? Usually the answers exactly as
        # given. The encoder-decoder overrides this to drop its <bos> start marker.
        # Validation also calls this, to know what each guess is checked against.
        return target_ids

    @abstractmethod
    def training_loss(self, input_ids, target_ids, loss_function):
        # Each model grades its own guesses. Guesses come in different shapes
        # (one per question, or one per writing step), so each model knows best.
        raise NotImplementedError("A language model must define how its guesses are graded.")

    def configure_loss_function(self) -> nn.Module:
        return nn.CrossEntropyLoss()

    def configure_optimizer(self, learning_rate: float) -> Optimizer:
        return torch.optim.Adam(self.parameters(), lr=learning_rate)

    def train_model(
        self,
        dataloader: DataLoader,
        epochs: int,
        learning_rate: float = 0.008,
        on_epoch_end=None,
    ) -> TrainingRun:
        if epochs < 1:
            raise ValueError("Training requires at least one epoch.")
        loss_function = self.configure_loss_function()
        optimizer = self.configure_optimizer(learning_rate)
        started = time.perf_counter()
        losses = self.fit_language_model(
            dataloader, loss_function, optimizer, epochs, on_epoch_end=on_epoch_end,
        )
        return TrainingRun(losses, time.perf_counter() - started)

    def fit_language_model(
        self, dataloader, loss_function, optimizer, epochs,
        on_epoch_end=None,
    ) -> list[float]:
        if epochs < 1:
            raise ValueError("Training requires at least one epoch.")
        history = []

        for epoch in range(1, epochs + 1):
            # set the model to training mode
            self.train()
            total_loss = 0.0
            example_count = 0

            for input_batch, target_batch in dataloader:
                # initialize the gradients for this batch
                optimizer.zero_grad()
                # compute the loss for this batch
                loss = self.training_loss(input_batch, target_batch, loss_function)
                # compute the gradients for this batch
                loss.backward()
                # update the model parameters based on the gradients
                # (subtract the gradients scaled by the learning rate)
                optimizer.step()

                # loss is the AVERAGE over this batch. Times the batch size turns it
                # back into a batch TOTAL, so a short last batch (say 2 lessons
                # instead of 5) counts for 2 lessons, not as much as a full batch.
                # this math allows us to accumulate the total loss correctly even if the
                # last batch is smaller than the others.
                total_loss += loss.item() * len(input_batch)
                example_count += len(input_batch)

            if example_count == 0:
                raise ValueError("Training requires at least one example per epoch.")
            epoch_loss = total_loss / example_count
            history.append(epoch_loss)
            if on_epoch_end is not None:
                on_epoch_end(epoch, epoch_loss)

        return history


class WordEmbeddingLanguageModel(TrainableLanguageModel):
    # Inherits training and shares word layers; subclasses supply the embedding-combination rule.
    """Share lookup and prediction layers; subclasses decide whether to pool words."""

    def __init__(self, vocabulary_size: int, embedding_width: int):
        super().__init__()
        # One trainable [V, D] table belongs to this model, not to each input.
        self.embedding = nn.Embedding(vocabulary_size, embedding_width)
        self.hidden = nn.Linear(embedding_width, embedding_width // 2)
        self.activation = nn.ReLU()
        self.output = nn.Linear(embedding_width // 2, vocabulary_size)

    @abstractmethod
    def combine_embeddings(self, token_vectors: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("A word model must define how it combines its input rows.")

    def forward(self, input_ids: torch.Tensor, target_ids: torch.Tensor | None = None) -> torch.Tensor:
        # IDs select rows; only CBOW combines several rows into one context.
        token_vectors = self.embedding(input_ids)
        features = self.combine_embeddings(token_vectors)
        hidden_features = self.activation(self.hidden(features))
        return self.output(hidden_features)

    def training_loss(self, input_ids, target_ids, loss_function):
        # One guess per question: scores [B, V] already line up with answers [B].
        scores = self(input_ids)
        return loss_function(scores, target_ids)


class CBOW(WordEmbeddingLanguageModel):
    # Reuses the shared word model and averages its clue profiles.
    def combine_embeddings(self, token_vectors):
        return token_vectors.mean(dim=1)


class SkipGram(WordEmbeddingLanguageModel):
    # Reuses the shared word model with one center profile per training pair.
    def combine_embeddings(self, token_vectors):
        return token_vectors


class EncoderDecoderLM(TrainableLanguageModel):
    # Reuses training while two recurrent modules read and write through one input table.
    def __init__(self, vocabulary_size, embedding_width, hidden_width):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_width)
        self.encoder = nn.GRU(embedding_width, hidden_width, batch_first=True)
        self.decoder = nn.GRU(embedding_width, hidden_width, batch_first=True)
        self.output = nn.Linear(hidden_width, vocabulary_size)

    def encode(self, source_ids):
        _, hidden = self.encoder(self.embedding(source_ids))
        return hidden

    def decode(self, decoder_input_ids, hidden):
        decoder_states, hidden = self.decoder(
            self.embedding(decoder_input_ids),
            hidden,
        )
        return self.output(decoder_states), hidden

    def forward(self, source_ids, target_ids=None):
        if target_ids is None:
            raise ValueError("Training requires target IDs for teacher forcing.")
        hidden = self.encode(source_ids)
        logits, _ = self.decode(target_ids[:, :-1], hidden)
        return logits

    def targets_for_loss(self, target_ids):
        return target_ids[:, 1:]

    def training_loss(self, input_ids, target_ids, loss_function):
        # Guesses: [B, T, V], one row of word scores per writing step.
        scores = self(input_ids, target_ids)
        # Answers: [B, T], the correct word for each of those steps.
        answers = self.targets_for_loss(target_ids)
        # The loss function grades a flat list of guesses, one row each, so lay the
        # B x T grid out row by row: [B, T, V] -> [B*T, V] and [B, T] -> [B*T].
        # Only the indexing changes: row b*T + t is batch item b, step t.
        batch, steps, vocabulary = scores.shape
        return loss_function(
            scores.reshape(batch * steps, vocabulary),
            answers.reshape(batch * steps),
        )
