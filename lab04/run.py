"""Сравнение трёх способов предсказать оценку отзыва GeoReview."""
import argparse
import csv
import json
import os
import random
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
ADAPTER = ARTIFACTS / "adapter"
MODEL = "Qwen/Qwen3-0.6B"
DATASET = "mteb/GeoreviewClassification"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
SEED = 42
STARS = range(1, 6)
SYSTEM = ("Определи, какую оценку автор поставил организации в отзыве. "
          "Шкала от 1 (очень плохо) до 5 (отлично). Ответь одной цифрой от 1 до 5.")


def data(path=None):
    path = path or os.getenv("LAB_DATA")
    return load_from_disk(path) if path else load_dataset(DATASET)


def balanced(split, per_class):
    rng = random.Random(SEED)
    groups = [[] for _ in STARS]
    for i, label in enumerate(split["label"][:]):
        groups[label].append(i)
    indices = [i for group in groups for i in rng.sample(group, per_class)]
    rng.shuffle(indices)
    selected = split[indices]
    return [dict(text=t, label=y) for t, y in zip(selected["text"], selected["label"])]


def prompt(tok, text, examples=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for item in examples:
        messages.extend([{"role": "user", "content": item["text"]},
                         {"role": "assistant", "content": str(item["label"] + 1)}])
    messages.append({"role": "user", "content": text})
    return tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                   enable_thinking=False, return_dict=False)


def parse(answer):
    match = re.search(r"(?<!\d)[1-5](?!\d)", answer)
    return int(match.group()) if match else None


def load_model():
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE).to(DEVICE)


def write_json(name, obj):
    (ARTIFACTS / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                                  encoding="utf-8")
