"""Вопросы по курсу: без поиска, с поиском и с повторной проверкой."""
import argparse
import csv
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
DATA = HERE / "data"
URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/"
ENCODER = "intfloat/multilingual-e5-small"
MODEL = "Qwen/Qwen3-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
K = 5
REFUSAL = "нет данных"


def read_data(name, directory=None):
    path = (Path(directory) if directory else DATA) / name
    if not directory and not path.exists():
        DATA.mkdir(exist_ok=True)
        with urlopen(URL + name, timeout=60) as response:
            payload = response.read()
        result = json.loads(payload)
        path.write_bytes(payload)
        return result
    return json.loads(path.read_text(encoding="utf-8"))


def save(name, value):
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")


def split_documents(documents):
    chunks = []
    for doc in documents:
        heading, text = "", ""
        for block in re.split(r"\n[ \t]*\n+", doc["text"].replace("\r\n", "\n")) + [None]:
            block = block.strip() if block is not None else None
            if block == "":
                continue
            boundary = block is None or block.startswith("#")
            if text and (boundary or len(text.split()) + len(block.split()) > 120):
                chunks.append(dict(id=len(chunks), doc=doc["doc"], heading=heading, text=text))
                text = ""
            if boundary:
                heading = (block or "").lstrip("#").strip()
            else:
                text = (text + "\n\n" + block).strip()
    return chunks
