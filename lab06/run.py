"""Сравнение трёх форматов Qwen3 через локальный llama-server."""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Thread
from urllib.error import URLError
from urllib.request import Request, urlopen

import psutil

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
DATA = HERE / "data"
MODELS = HERE / "models"
LOG = ARTIFACTS / "requests.jsonl"
METRICS = ARTIFACTS / "metrics.json"
VARIANTS = ("bf16", "q8_0", "q4_k_m")
CTX = 4096
HOST = "http://127.0.0.1:8090"
sys.path.insert(0, str(HERE.parent))
from lab05 import run as rag


def load_data(name, directory):
    if directory:
        return rag.read_data(name, directory)
    local = DATA / name
    if not local.exists():
        DATA.mkdir(exist_ok=True)
        with urlopen(rag.URL + name, timeout=60) as response:
            payload = response.read()
        json.loads(payload)
        local.write_bytes(payload)
    return rag.read_data(name, DATA)


class PromptBuilder(rag.Reader):
    """Используем тот же шаблон, но веса загружает отдельный процесс."""
    def __init__(self):
        self.tok = rag.AutoTokenizer.from_pretrained(rag.MODEL)


def prepare(questions, directory, builder):
    docs = load_data("corpus.json", directory)["documents"]
    chunks = rag.split_documents(docs)
    index = rag.SearchIndex(chunks)
    requests = []
    for q in questions:
        top, scores = index.search(q["question"], rag.K)
        context = {n: chunks[i] for n, i in enumerate(top, 1)}
        prompt = builder.render(q["question"], context)
        count = builder.count_tokens(prompt)
        if count + 64 > CTX:
            raise ValueError(f"Вопрос {q['id']} не помещается в контекст")
        requests.append((prompt, dict(id=q["id"], top=top, scores=scores, prompt_tokens=count)))
    return requests
