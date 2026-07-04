from collections import Counter

import torch
from torch.utils.data import Dataset

PAD = "<PAD>"
UNK = "<UNK>"


class PosDataset(Dataset):
    def __init__(self, sentences, word2idx, tag2idx):
        self.samples = []

        for sent in sentences:
            words = [w for w, _ in sent]
            tags = [t for _, t in sent]

            word_ids = [word2idx.get(w.lower(), word2idx[UNK]) for w in words]
            tag_ids = [tag2idx[t] for t in tags]

            self.samples.append((word_ids, tag_ids, words))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def build_vocabs(train_sentences):
    word_counts = Counter()
    tags = set()

    for sent in train_sentences:
        for word, tag in sent:
            word_counts[word.lower()] += 1
            tags.add(tag)

    word2idx = {PAD: 0, UNK: 1}
    for word, _ in word_counts.most_common():
        word2idx[word] = len(word2idx)

    tag2idx = {PAD: 0}
    for tag in sorted(tags):
        tag2idx[tag] = len(tag2idx)

    idx2tag = {idx: tag for tag, idx in tag2idx.items()}

    return word2idx, tag2idx, idx2tag


def collate_batch(batch):
    word_ids, tag_ids, raw_words = zip(*batch)

    lengths = torch.tensor([len(x) for x in word_ids], dtype=torch.long)
    max_len = max(lengths).item()

    padded_words = []
    padded_tags = []

    for words, tags in zip(word_ids, tag_ids):
        pad_len = max_len - len(words)
        padded_words.append(words + [0] * pad_len)
        padded_tags.append(tags + [0] * pad_len)

    return (
        torch.tensor(padded_words, dtype=torch.long),
        torch.tensor(padded_tags, dtype=torch.long),
        lengths,
        raw_words,
    )