"""The two toy tokenizers built in the 02A notebook.

FrequencySortedTokenizer: one ID per whole word; the most common word gets the smallest ID.
BPETokenizer: starts from single letters and keeps gluing the most common neighbouring pair.

02A writes both classes out inline so every line can be read; tests/test_toy_tokenizers.py
checks that those inline copies match this file, so other lessons can import them from here.
"""

from collections import Counter


class FrequencySortedTokenizer:
    def __init__(self):
        pass

    def tokenize(self, text) -> dict[str, int]:
        # Count how often each whitespace-separated word appears.
        token_counter = Counter(text.split())

        vocab: dict[str, int] = {}
        # most_common sorts by frequency in descending order (ties keep first-seen order),
        # so the most common word gets ID 1, the next one ID 2, and so on.
        for t, _ in token_counter.most_common():
            if vocab.get(t) is None:
                # IDs start at 1; ID 0 is left free, e.g. for padding or unknown words.
                vocab[t] = len(vocab) + 1
        return vocab


class BPETokenizer:
    def __init__(self, max_vocab_size=1000):
        self.max_vocab_size = max_vocab_size
        self.merges = []   # glue steps in the order learned: ((left, right), times seen)

    def merge_pair(self, word, pair):
        # Glue: walk the word's pieces left to right; wherever `pair` sits side by side,
        # replace those two pieces with one joined piece, e.g. ["c","a","t"] -> ["c","at"].
        merged_pair = ''.join(pair)
        j = len(word) - 1   # last position where a pair can start
        i = 0
        while i < j:
            if (word[i], word[i + 1]) == pair:
                word[i:i + 2] = [merged_pair]   # two pieces become one, in place
                j -= 1                          # the word is now one piece shorter
            else:
                i += 1

    def tokenize(self, text) -> dict[str, int]:
        # Start: every word as a list of letters + "</w>" (end of word), e.g. ["c","a","t","</w>"].
        words = text.split()
        word_list = [list(w) + ['</w>'] for w in words]
        base_chars = sorted({c for w in words for c in w})
        self.vocab = {c: idx for idx, c in enumerate(base_chars)}   # letters get IDs 0, 1, 2, ...
        self.vocab['</w>'] = len(self.vocab)
        self.merges = []

        while len(self.vocab) < self.max_vocab_size:   # one new piece per round
            # Count: tally every neighbouring (left, right) tuple across all words.
            pair_counter: Counter[tuple[str, str]] = Counter()
            for word in word_list:
                for i in range(len(word) - 1):
                    pair = (word[i], word[i + 1])
                    if pair in pair_counter:
                        pair_counter[pair] += 1
                    else:
                        pair_counter[pair] = 1

            if not pair_counter:   # every word is already one piece
                break

            # Winner: the most common pair; on a tie, the pair counted first.
            next_pair = pair_counter.most_common(1)[0][0]
            merged_pair = ''.join(next_pair)

            for word in word_list:   # glue the winner everywhere
                self.merge_pair(word, next_pair)

            # Remember: record the glue step and give the new piece the next free ID.
            self.merges.append((next_pair, pair_counter[next_pair]))
            if merged_pair not in self.vocab:
                self.vocab[merged_pair] = len(self.vocab)

        return self.vocab

    def encode(self, word):
        # Tokenize any word, even an unseen one: start from letters, replay the glue steps in order.
        pieces = list(word) + ['</w>']
        for pair, _ in self.merges:
            self.merge_pair(pieces, pair)
        return pieces
