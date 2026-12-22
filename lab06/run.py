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


@contextmanager
def serve(server, path, stats):
    args = [server, "--model", str(path), "--host", "127.0.0.1", "--port", "8090",
            "--ctx-size", str(CTX), "--parallel", "1", "--cache-ram", "0"]
    proc = subprocess.Popen(args, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    done = Event()
    try:
        process = psutil.Process(proc.pid)
        deadline = time.monotonic() + 180
        while proc.poll() is None:
            try:
                with urlopen(HOST + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except (URLError, TimeoutError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("Сервер не готов через 180 секунд")
            time.sleep(0.25)
        else:
            raise RuntimeError(f"llama-server завершился с кодом {proc.returncode}")

        def sample():
            while not done.is_set():
                try:
                    rss = process.memory_info().rss
                except psutil.NoSuchProcess:
                    return
                stats["rss_bytes"] = max(stats.get("rss_bytes", 0), rss)
                done.wait(0.02)

        monitor = Thread(target=sample, daemon=True)
        monitor.start()
        try:
            yield
        finally:
            done.set()
            monitor.join()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def completion(prompt):
    body = dict(prompt=prompt, n_predict=64, temperature=0, stream=True, cache_prompt=False)
    request = Request(HOST + "/completion", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    pieces = []
    first = None
    started = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("content"):
                if first is None:
                    first = time.perf_counter() - start
                pieces.append(event["content"])
    elapsed = time.perf_counter() - start
    if first is None:
        raise ValueError("Сервер не вернул текст")
    return dict(started=started, ttft_sec=first, total_sec=elapsed, raw="".join(pieces))
