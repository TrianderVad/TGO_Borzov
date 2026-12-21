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
