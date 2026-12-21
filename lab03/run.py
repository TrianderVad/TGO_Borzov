"""Обучение декодера на «Войне и мире». Запуск: python lab03/run.py [--fast]."""
import argparse
import csv
import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
BPE = HERE.parent / "lab02" / "artifacts" / "bpe.json"
sys.path.insert(0, str(HERE.parent))
from lab02.run import corpus, encode, words

PROMPT = "князь андрей"
CONTEXT = 128
SEED = 42


class Tokenizer:
    def __init__(self, path):
        merges = json.loads(path.read_text(encoding="utf-8"))["merges"]
        self.ranks = {tuple(pair): i for i, pair in enumerate(merges)}
        alphabet = set("абвгдежзийклмнопрстуфхцчшщъыьэюя-") | {"</w>"}
        self.vocab = sorted(alphabet | {a + b for a, b in merges})
        self.ids = {part: i for i, part in enumerate(self.vocab)}

    @lru_cache(maxsize=100000)
    def word_ids(self, word):
        return tuple(self.ids[part] for part in encode(word, self.ranks))

    def stream(self, tokens):
        return [i for word in tokens for i in self.word_ids(word)]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids).replace("</w>", " ").strip()


def split_data(tok, device):
    tokens = words(corpus())
    cut = len(tokens) * 9 // 10
    return tuple(torch.tensor(tok.stream(part), device=device)
                 for part in (tokens[:cut], tokens[cut:]))


def windows(data, count, rng):
    starts = torch.randint(len(data) - CONTEXT, (count, 1), generator=rng)
    indices = starts + torch.arange(CONTEXT + 1)
    block = data[indices.to(data.device)]
    return block[:, :-1], block[:, 1:]


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.depth = width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        future = torch.ones(CONTEXT, CONTEXT, dtype=torch.bool).triu(1)
        self.register_buffer("future", future)

    def forward(self, x):
        batch, length, width = x.shape

        def project(layer):
            return layer(x).view(batch, length, self.heads, self.depth).transpose(1, 2)

        q, k, v = project(self.query), project(self.key), project(self.value)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.depth)
        scores = scores.masked_fill(self.future[:length, :length], -torch.inf)
        mixed = F.softmax(scores, dim=-1) @ v
        return self.out(mixed.transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.ff(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff):
        super().__init__()
        self.token = nn.Embedding(vocab_size, d_model)
        self.position = nn.Embedding(CONTEXT, d_model)
        self.blocks = nn.Sequential(*(Block(d_model, n_heads, d_ff) for _ in range(n_layers)))
        self.output = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, vocab_size))

    def forward(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(pos)
        return self.output(self.blocks(x))


def loss(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())
