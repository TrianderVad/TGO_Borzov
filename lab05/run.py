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


def passage(chunk):
    return (chunk["heading"] + "\n" + chunk["text"]).strip()


class SearchIndex:
    def __init__(self, chunks):
        self.tok = AutoTokenizer.from_pretrained(ENCODER)
        self.model = AutoModel.from_pretrained(ENCODER).to(DEVICE).eval()
        self.index = self.embed(["passage: " + passage(c) for c in chunks])

    @torch.inference_mode()
    def embed(self, texts):
        vectors = []
        for i in range(0, len(texts), 8):
            inputs = self.tok(texts[i:i+8], truncation=True, max_length=512,
                              padding=True, return_tensors="pt").to(DEVICE)
            mask = inputs.attention_mask.unsqueeze(-1)
            hidden = self.model(**inputs).last_hidden_state
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            vectors.append(torch.nn.functional.normalize(pooled))
        return torch.cat(vectors)

    def search(self, query, k=K):
        vector = self.embed(["query: " + query])[0]
        scores, ids = (self.index @ vector).topk(k)
        return ids.tolist(), scores.tolist()


def retrieve(chunks, questions):
    index = SearchIndex(chunks)
    results, hits = [], []
    for q in questions:
        top, scores = index.search(q["question"])
        hit = None
        if q["answerable"]:
            phrase = "".join(q["evidence"].split())
            hit = any(phrase in "".join(chunks[i]["text"].split()) for i in top)
            hits.append(hit)
        results.append(dict(id=q["id"], top=top, scores=scores, hit=hit))
    save("retrieval.json", dict(encoder=ENCODER, k=K, questions=results,
                                hit_rate=sum(hits)/len(hits)))
    return results
