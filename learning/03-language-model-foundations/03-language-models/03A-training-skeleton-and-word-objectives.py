"""Code companion for the focused word-embedding lesson; larger comparisons run in their own optional lab."""

# %% Setup - Import the tools for one text-trained embedding model
import math
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

# Repeat the starting draw and bound this CPU lesson's parallel work.
SEED = 17
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(1)
# Measure the whole run, including any optional extensions executed with Run All.
notebook_started = time.perf_counter()

# %% 2 - Let real text supply practice questions
CHAPTER_DIRECTORY = (
    Path(__file__).resolve().parent if "__file__" in globals() else
    next(candidate for candidate in (
        Path.cwd(), Path.cwd() / "learning" / "03-language-model-foundations" / "03-language-models",
    ) if (candidate / "lib" / "real_text_embeddings.py").is_file())
)
if str(CHAPTER_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(CHAPTER_DIRECTORY))
from lib.real_text_embeddings import read_story_sentences, read_stories, story_sentences, tokenize

INTRO_STORIES = 1_000
from lib.language_data import CAT_SENTENCE, CAT_WORDS
CAT_PROBE = CAT_SENTENCE
real_documents = read_story_sentences(INTRO_STORIES)
# One independent document at the END, not copies inserted among the stories.
documents = real_documents + [tokenize(CAT_PROBE)]
print(f"Real source: first {INTRO_STORIES:,} pinned Hugging Face TinyStories stories")
print(f"Documents: {len(documents)}")
print("First tokenized document:", documents[0])
print("Last document (appended exactly once):", documents[-1])
print("Tokenized appended document:", tokenize(CAT_PROBE))

# %% 2.1 - Count, retain, and encode
items = [word for document in documents for word in document]

counts = Counter(items)
itos = ["<unk>"] + [word for word, _ in counts.most_common(1_199)]
# Rare mat still needs an address to be probed. This adds no examples or weight.
# itos => integer to string
# stoi => string to integer
# we need these lookups to convert between words and their integer IDs
# since model takes in and outputs integer IDs rather than raw strings
itos += [word for word in dict.fromkeys(tokenize(CAT_PROBE)) if word not in itos]
stoi = {word: index for index, word in enumerate(itos)}
vocabulary_size = len(itos)

# convert documents from strings to integer IDs
# i.e., each document is now a list of integer IDs
# corresponding to its words, instead of the raw strings
id_documents = [
    # stoi.get(word, stoi["<unk>"]) looks up the integer ID for each word
    # <unk> is the fallback ID for words not in the vocabulary
    [stoi.get(word, stoi["<unk>"]) for word in document]
    for document in documents
]

print(f"Tokens counted: {len(items)}")
print(f"Vocabulary size: {vocabulary_size}")
print("Cat-probe word counts (not weights):",
      {word: counts[word] for word in dict.fromkeys(tokenize(CAT_PROBE))})

# %% 2.2 - Use PyTorch's document-local sliding windows
def make_document_windows(id_documents, window_width):
    """Keep complete windows in document order; never bridge document boundaries."""
    if window_width < 1:
        raise ValueError("window_width must be at least one.")

    per_document = [
        # unfold(dimension, size, step) slides a width-sized window one token at a time:
        # a sentence of length L becomes [L - width + 1, width] windows.
        torch.tensor(document, dtype=torch.long).unfold(0, window_width, 1)
        for document in id_documents
        if len(document) >= window_width
    ]

    # If no document is long enough, return an empty [0, width] tensor.
    if not per_document:
        return torch.empty((0, window_width), dtype=torch.long)

    # Concatenate windows from each document without crossing boundaries.
    return torch.cat(per_document)

CONTEXT_RADIUS = 2
window_width = 2 * CONTEXT_RADIUS + 1
# Reuse the cutter here; each objective below chooses its own inputs and answers.
windows = make_document_windows(id_documents, window_width)

print(f"Window width: {window_width}")
print(f"All windows shape: {windows.shape}")
print(f"Unknown window slots: {windows.eq(0).float().mean():.1%}")
print("Our cat document, sliding exactly as in the opening image:")
# Print the last few windows to inspect the cat document
cat_window_count = len(id_documents[-1]) - window_width + 1
for row in windows[-cat_window_count:]:
    print([itos[index] for index in row.tolist()])

# The windows are already a tensor of word IDs, ready for the model.
window_ids = windows

# Extract the windows corresponding to the last document (the cat document)
cat_window_ids = window_ids[-cat_window_count:]

# %% 2.2 - Your turn: Change only the probe width
probe_width = 3
probe_windows = make_document_windows([id_documents[-1]], probe_width)
for start, row in enumerate(probe_windows):
    print(f"start={start}: {' '.join(itos[token_id] for token_id in row.tolist())}")
print(f"{len(probe_windows)} complete {probe_width}-word windows; training width stays {window_width}.")

# %% 2.3 - Deliver matching inputs and answers
from abc import ABC, abstractmethod
from torch.utils.data import DataLoader, Dataset, TensorDataset


def validate_window_ids(window_ids: torch.Tensor) -> None:
    # Check the windows once, before cutting them into questions and answers.
    if not isinstance(window_ids, torch.Tensor):
        raise TypeError("Word windows must be a tensor of IDs.")
    if window_ids.ndim != 2 or window_ids.shape[1] < 3 or window_ids.shape[1] % 2 == 0:
        raise ValueError("Word windows must have an odd width of at least three.")
    if window_ids.dtype != torch.long:
        raise TypeError("Word windows must use torch.long IDs.")
    if len(window_ids) == 0 or bool((window_ids < 0).any()):
        raise ValueError("Word windows must be nonempty and contain nonnegative IDs.")


class WindowDataset(Dataset, ABC):
    # A PyTorch Dataset: DataLoader only needs len(dataset) and dataset[i].
    # The base splits every window into its center word and its neighbours;
    # each subclass decides which of those are inputs and which are answers.
    """Turn word windows into aligned (input, answer) pairs."""

    def __init__(self, window_ids: torch.Tensor):
        validate_window_ids(window_ids)
        center = window_ids.shape[1] // 2
        self.center_ids = window_ids[:, center]                     # [N]
        self.neighbour_ids = torch.cat(
            [window_ids[:, :center], window_ids[:, center + 1:]], dim=1,
        )                                                           # [N, width - 1]
        # Every question and its answer, built once, one row per example.
        self.inputs, self.targets = self.make_pairs(self.center_ids, self.neighbour_ids)

    @abstractmethod
    def make_pairs(self, center_ids: torch.Tensor, neighbour_ids: torch.Tensor):
        # Return (inputs, targets), one row per training example.
        raise NotImplementedError("A word objective must define its input/answer pairs.")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]

# %% 2.3 - Remove the center answer from the clues
class CBOWDataset(WindowDataset):
    # Neighbours are the inputs; the hidden center word is the answer.
    def make_pairs(self, center_ids, neighbour_ids):
        return neighbour_ids, center_ids

cbow_data = CBOWDataset(window_ids)
# Every question at once: [N, 4] clue IDs and [N] answers.
cbow_contexts, cbow_targets = cbow_data.inputs, cbow_data.targets
# DataLoader serves shuffled batches of 512 (clues, answer) pairs;
# the seeded generator makes the shuffle the same on every run.
cbow_dataloader = DataLoader(
    cbow_data, batch_size=512, shuffle=True, generator=torch.Generator().manual_seed(SEED),
)
cbow_batch_contexts, cbow_batch_targets = next(iter(cbow_dataloader))

print("CBOW: neighbours -> middle word")
print(
    "Illustrated cat-document pair:",
    [itos[index] for index in cbow_contexts[-1].tolist()],
    "->", itos[cbow_targets[-1]],
)
print("Questions:", len(cbow_contexts))
print("Batch inputs:", tuple(cbow_batch_contexts.shape))
print("Batch answers:", tuple(cbow_batch_targets.shape))

# All later models use these same reserved stories and fixed word IDs.
from lib.real_text_embeddings import prepare_validation_windows
VALIDATION_STORIES = 200
validation_windows = prepare_validation_windows(
    stoi, INTRO_STORIES, reserved_stories=VALIDATION_STORIES, window_width=window_width,
)

# %% 3 - Define the shared training contract
from torch.optim import Optimizer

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

# %% 3 - Define the shared word-model route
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

# %% 3 - Create one embedding table inside CBOW

EMBEDDING_WIDTH = 32


class CBOW(WordEmbeddingLanguageModel):
    # Inherits the shared word-model route; averages the fetched clue rows.
    def combine_embeddings(self, token_vectors):
        # [B, C, D] -> [B, D]: average clues within a question, not across the batch.
        return token_vectors.mean(dim=1)

# %% 3.1 - Create the untrained model and check score shapes
torch.manual_seed(SEED)

# initialize the model
model = CBOW(vocabulary_size, EMBEDDING_WIDTH)

print("Trainable embedding table [V, D]:", tuple(model.embedding.weight.shape))

# run the untrained model on the CBOW contexts
untrained_logits = model(cbow_batch_contexts)

print("Input cbow_contexts:", tuple(cbow_batch_contexts.shape))
print("Vocabulary logits:", tuple(untrained_logits.shape))

# %% 3.1 - Import prediction recording helpers
from lib.language_validation import ModelProbeRecorder, word_probe

# %% 3.1 - Before training: inspect two familiar questions
cat_contexts = CBOWDataset(cat_window_ids).inputs
cbow_recorder = ModelProbeRecorder(
    model, cat_contexts, words=itos, expected_words=("sat", "on"), name="CBOW",
)
cbow_before_record = cbow_recorder.record_before(show=True)
embedding_before = cbow_before_record.embeddings
cat_contexts_before = cbow_before_record.input_ids
cat_before_logits = cbow_before_record.logits
cbow_before = cbow_before_record.probes

# %% 3.2 - Prepare validation without owning its implementation
from lib.language_validation import CBOWValidator

cbow_validator = CBOWValidator(validation_windows, words=itos)

# %% 3.3 - Train this CBOW now and watch each epoch
from lib.language_validation import CBOWEpochMonitor

# The monitor only WATCHES training. We give it the model, the reserved-story
# validator, one familiar question (cat sat ___ the mat), the vocabulary and the
# word table before training. After each epoch it prints one row:
# practice loss | reserved loss | chance of "on" and its rank | how far cat's row moved.
cbow_monitor = CBOWEpochMonitor(
    model, cbow_validator, cat_contexts[1:2], itos, embedding_before,
)
cbow_monitor.record_before(cbow_validator.record_before(model).loss)   # epoch 0 baseline

# train_model runs the real loop for 10 epochs: guess -> loss -> backward -> optimizer step.
# After each epoch it calls on_epoch_end(epoch, epoch_loss); we hand it the monitor's method.
cbow_run = model.train_model(cbow_dataloader, epochs=10, on_epoch_end=cbow_monitor.record_epoch)
cbow_learning_history = cbow_monitor.history
losses = cbow_run.losses
cbow_seconds = cbow_run.seconds

print(f"Loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
print(f"CBOW: {cbow_seconds:.1f}s on one CPU thread (10 epochs, including progress checks)")
cbow_after_record = cbow_recorder.record_after()
cbow_recorder.report_probes()
embedding_after = cbow_after_record.after.embeddings
embedding_row_shifts = cbow_after_record.row_changes
cbow_recorder.report_embeddings(("the", "cat", "sat"), features=4)
print("The learned values changed; the integer input IDs did not.")

# %% 3.3 - Compare validation before and after this run
cbow_validation_comparison = cbow_validator.compare_after(model, epochs=len(cbow_run.losses))

# %% 3.4 - Inspect the learned table
embedding_weights = model.embedding.weight.detach().cpu()
# [V, 32] -> [V, 1]: keep a singleton feature axis so division normalizes EACH word row.
embedding_norms = embedding_weights.norm(dim=1, keepdim=True).clamp_min(1e-12)
normalized_embeddings = embedding_weights / embedding_norms


def most_similar(word, top_k=4):
    if word not in stoi:
        return f"'{word}' is not in the vocabulary"

    similarities = normalized_embeddings @ normalized_embeddings[stoi[word]]
    similarities = similarities.clone()
    similarities[stoi[word]] = -1
    similarities[stoi["<unk>"]] = -1
    neighbour_ids = similarities.topk(min(top_k, vocabulary_size - 2)).indices
    return [
        (itos[index], round(similarities[index].item(), 3))
        for index in neighbour_ids.tolist()
    ]


for word in ["cat", "dog", "mat", "sat"]:
    print(f"{word:>12} -> {most_similar(word)}")

# %% 4.1 - Build center-to-neighbour pairs
class SkipGramDataset(WindowDataset):
    # The center is the input; each neighbour becomes its own answer.
    def make_pairs(self, center_ids, neighbour_ids):
        # Flatten neighbours row by row; repeat each center beside its own answers.
        # [30] and [10, 20, 40, 50] become four aligned center/answer pairs.
        inputs = center_ids.repeat_interleave(neighbour_ids.shape[1])
        return inputs, neighbour_ids.flatten()


# Same windows as CBOW; only the pairing hook above is new.
skipgram_data = SkipGramDataset(window_ids)
skipgram_inputs, skipgram_targets = skipgram_data.inputs, skipgram_data.targets
skipgram_dataloader = DataLoader(
    skipgram_data, batch_size=512, shuffle=True, generator=torch.Generator().manual_seed(SEED),
)
print(f"{len(window_ids)} windows -> {len(skipgram_data)} center/neighbour pairs")

# Reuse the same class on the familiar "on" window to see its pairs as words.
on_window_pairs = SkipGramDataset(cat_window_ids[1:2])
for center, neighbour in zip(on_window_pairs.inputs.tolist(), on_window_pairs.targets.tolist()):
    print(f"  {itos[center]} -> {itos[neighbour]}")

# %% 4.2 - Train and inspect Skip-gram
from lib.language_validation import SkipGramEpochMonitor, SkipGramValidator


class SkipGram(WordEmbeddingLanguageModel):
    # Inherits the shared word-model route; keeps its single center row unchanged.
    def combine_embeddings(self, token_vectors):
        # [B, D] stays [B, D]: one center supplies one row, so there is no average.
        return token_vectors


# Same recipe as CBOW: a fresh seeded model, a validator for reserved stories,
# and a monitor that only WATCHES (practice loss, reserved loss, top 4 near "on").
torch.manual_seed(SEED)
skipgram_model = SkipGram(vocabulary_size, EMBEDDING_WIDTH)
skipgram_validator = SkipGramValidator(validation_windows, words=itos)
skipgram_monitor = SkipGramEpochMonitor(skipgram_model, skipgram_validator, "on", itos)
skipgram_monitor.record_before(skipgram_validator.record_before(skipgram_model).loss)

skipgram_run = skipgram_model.train_model(
    skipgram_dataloader, epochs=4, on_epoch_end=skipgram_monitor.record_epoch,
)
skipgram_losses = skipgram_run.losses
skipgram_seconds = skipgram_run.seconds

# The monitor already asked "which 4 words appear near 'on'?" after the last epoch.
print(f"Skip-gram loss: {skipgram_losses[0]:.4f} -> {skipgram_losses[-1]:.4f}; "
      f"{skipgram_seconds:.1f}s (4 epochs)")
print("on ->", skipgram_monitor.history[-1]["neighbours"])

# %% 4.2 - Compare Skip-gram validation before and after this run
skipgram_validation_comparison = skipgram_validator.compare_after(
    skipgram_model, epochs=len(skipgram_run.losses),
)

# %% 5.1 - Open saved interactive controls without model setup
from pathlib import Path
from IPython.display import HTML, display

_saved_replay_name = "03a-encoder-decoder-state-flow.html"
_saved_replay_roots = (
    Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd(),
    Path.cwd() / "learning" / "03-language-model-foundations" / "03-language-models",
)
_saved_replay_path = next(
    (root / "images" / _saved_replay_name for root in _saved_replay_roots
     if (root / "images" / _saved_replay_name).is_file()),
    None,
)
if _saved_replay_path is None:
    raise FileNotFoundError("Saved replay not found. Run from the repository root or this chapter directory.")
display(HTML(_saved_replay_path.read_text(encoding="utf-8")))

# %% 5.1 - Prepare source words and continuation answers
def prepare_sequence_data(
    window_ids: torch.Tensor, bos_id: int, eos_id: int, source_width: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if source_width is None:
        validate_window_ids(window_ids)
        source_width = window_ids.shape[1] // 2 + 1
    else:
        if not isinstance(window_ids, torch.Tensor):
            raise TypeError("Word windows must be a tensor of IDs.")
        if window_ids.ndim != 2 or len(window_ids) == 0:
            raise ValueError("Sequence windows need a nonempty example and word dimension.")
        if window_ids.dtype != torch.long:
            raise TypeError("Word windows must use torch.long IDs.")
        if bool((window_ids < 0).any()):
            raise ValueError("Word windows must contain nonnegative IDs.")
        if not isinstance(source_width, int) or not 1 <= source_width < window_ids.shape[1]:
            raise ValueError("source_width must leave at least one source and one continuation word.")
    if bos_id < 0 or eos_id < 0 or bos_id == eos_id:
        raise ValueError("Start and stop markers need distinct nonnegative IDs.")
    sources = window_ids[:, :source_width]
    continuations = window_ids[:, source_width:]
    targets = torch.cat([
        torch.full((len(window_ids), 1), bos_id, dtype=torch.long, device=window_ids.device),
        continuations,
        torch.full((len(window_ids), 1), eos_id, dtype=torch.long, device=window_ids.device),
    ], dim=1)
    return sources, targets

BOS_ID = vocabulary_size
EOS_ID = vocabulary_size + 1
sequence_itos = itos + ["<bos>", "<eos>"] # add the <bos> and <eos> tokens to the vocab
sequence_vocabulary_size = len(sequence_itos)

# A separate six-word cutter preserves the same sentence boundaries and vocabulary.
sequence_window_ids = make_document_windows(id_documents, 6)
source_sequences, sequence_targets = prepare_sequence_data(
    sequence_window_ids, BOS_ID, EOS_ID, source_width=3,
)
sequence_validation_windows = prepare_validation_windows(
    stoi, INTRO_STORIES, reserved_stories=VALIDATION_STORIES, window_width=6,
)
# The reader/writer's pairs already exist as two tensors, so PyTorch's own
# TensorDataset is enough here; no Dataset subclass is needed.
sequence_dataloader = DataLoader(
    TensorDataset(source_sequences, sequence_targets),
    batch_size=512, shuffle=True, generator=torch.Generator().manual_seed(SEED),
)

print("Source shape:", tuple(source_sequences.shape))
print("Target shape:", tuple(sequence_targets.shape))
print("Source:", [sequence_itos[index] for index in source_sequences[-1].tolist()])
print("Target:", [sequence_itos[index] for index in sequence_targets[-1].tolist()])


sequence_batch_inputs, sequence_batch_targets = next(iter(sequence_dataloader))
print("Sequence batch sources:", tuple(sequence_batch_inputs.shape))
print("Sequence batch full answers:", tuple(sequence_batch_targets.shape))
print("Writer sees:", [sequence_itos[index] for index in sequence_targets[-1, :-1].tolist()])
print("Loss checks:", [sequence_itos[index] for index in sequence_targets[-1, 1:].tolist()])

# %% 5.1 - Define the reader, writer, and shared embedding
class EncoderDecoderLM(TrainableLanguageModel):
    # Inherits shared training; recurrent reader/writer layers share one embedding table.
    def __init__(self, vocabulary_size, embedding_width, hidden_width):
        super().__init__()
        # Reader and writer share one registry of input profiles.          [V, D]
        self.embedding = nn.Embedding(vocabulary_size, embedding_width)
        # The reader: walks the source left to right, updating a running note.
        self.encoder = nn.GRU(embedding_width, hidden_width, batch_first=True)
        # The writer: starts from the reader's final note and writes word by word.
        self.decoder = nn.GRU(embedding_width, hidden_width, batch_first=True)
        # Turns the writer's note at each step into a score for every word.
        self.output = nn.Linear(hidden_width, vocabulary_size)

    def encode(self, source_ids):
        # source_ids: e.g. [the, cat, sat]                          [B, 3]
        # Look up rows, read them in order. We keep only the final note
        # (the "summary card"), not the note after each word.          [1, B, H]
        # Lookup expands [B, 3] -> [B, 3, D]; GRU keeps its final state [1, B, H].
        _, hidden = self.encoder(self.embedding(source_ids))
        return hidden

    def decode(self, decoder_input_ids, hidden):
        # decoder_input_ids: the words the writer is shown, e.g. [<bos>, on, the, mat]
        # Starting from the reader's note, write one note per step.    [B, T, H]
        # Lookup [B, T] -> [B, T, D]; recurrence produces [B, T, H] states in order.
        decoder_states, hidden = self.decoder(
            self.embedding(decoder_input_ids),
            hidden,
        )
        # Projection changes [B, T, H] -> [B, T, V], retaining batch and time.
        # Score every word at every step: "what comes next?"
        return self.output(decoder_states), hidden

    def forward(self, source_ids, target_ids=None):
        if target_ids is None:
            raise ValueError("Training requires target IDs for teacher forcing.")
        # 1. Read the source into one summary note.
        hidden = self.encode(source_ids)
        # 2. Teacher forcing: show the writer the CORRECT previous words
        #    (<bos>, on, the, mat), dropping the last one, which it never needs to see.
        #    targets_for_loss() below supplies the matching answers (on, the, mat, <eos>).
        # [B, 5] -> [B, 4]: drop the last answer; keep <bos> and previous words.
        logits, _ = self.decode(target_ids[:, :-1], hidden)
        return logits

    def targets_for_loss(self, target_ids):
        # forward() fed the writer target_ids[:, :-1]  -> <bos>, on, the, mat
        # so its answers are shifted one step left    -> on, the, mat, <eos>
        # Each input word is marked against the word that should come next.
        # [B, 5] -> [B, 4]: drop <bos> to align each score with the NEXT token.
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

# %% 5.3 - Check the input-row teaching route on model copies
torch.manual_seed(SEED)
sequence_model = EncoderDecoderLM(
    sequence_vocabulary_size, embedding_width=EMBEDDING_WIDTH, hidden_width=48,
)
cat_sources = source_sequences[-1:]
cat_answers = sequence_targets[-1:]
from lib.encoder_decoder_feedback import compare_feedback_routes
embedding_feedback = compare_feedback_routes(
    sequence_model, cat_sources[:1], cat_answers[:1], sequence_itos,
)

# %% 5.4 - Train the reader/writer; keep reporting separate
from lib.language_validation import (
    EncoderDecoderEpochMonitor, EncoderDecoderProbeRecorder, EncoderDecoderValidator,
)
sequence_validator = EncoderDecoderValidator(
    sequence_validation_windows, words=sequence_itos, source_width=3,
)
sequence_validator.record_before(sequence_model)
sequence_recorder = EncoderDecoderProbeRecorder(
    sequence_model, cat_sources, cat_answers, sequence_itos,
)
sequence_before_record = sequence_recorder.record_before()
sequence_embedding_before = sequence_before_record.embeddings

# The monitor only WATCHES training: after each epoch it prints the practice loss,
# the chance that the first written word is "on", and how far the word table moved.
sequence_monitor = EncoderDecoderEpochMonitor(
    sequence_model, cat_sources, cat_answers, sequence_itos, sequence_embedding_before,
)
sequence_monitor.record_before()


# train_model runs the real loop for 6 epochs. After each epoch it calls
# on_epoch_end(epoch, epoch_loss); we hand it the monitor's method.
sequence_run = sequence_model.train_model(
    sequence_dataloader, epochs=6, on_epoch_end=sequence_monitor.record_epoch,
)
sequence_losses = sequence_run.losses
sequence_seconds = sequence_run.seconds
sequence_learning_history = sequence_monitor.history
sequence_after_record = sequence_recorder.record_after()
sequence_embedding_after = sequence_after_record.after.embeddings
sequence_embedding_shifts = sequence_after_record.row_changes
sequence_readout = sequence_recorder.report_after_training(
    source_sequences, sequence_targets, sequence_losses, sequence_seconds,
)

# %% 5.4 - Check the same reserved stories before and after
sequence_validation_comparison = sequence_validator.compare_after(
    sequence_model, epochs=len(sequence_run.losses),
)

# %% 5.5 - Measure order and inspect one uncorrected continuation
from lib.language_validation import compare_source_order, greedy_decode
order_check = compare_source_order(sequence_model, cat_sources[:1], BOS_ID)
print(f"Mean-row difference (rounding only): {order_check.mean_difference:.2e}")
print(f"Final-state difference after reversal: {order_check.hidden_difference:.6f}")
print(f"First word-score difference: {order_check.score_difference:.6f}")
generated_ids = greedy_decode(
    sequence_model, cat_sources[:1], BOS_ID, EOS_ID, max_steps=sequence_targets.shape[1] - 1,
)
generated_words = [sequence_itos[index] for index in generated_ids[0].tolist()]
print("Without correct previous words:", generated_words)
