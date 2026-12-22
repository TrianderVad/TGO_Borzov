"""Сравнение трёх форматов Qwen3 через локальный llama-server."""
import argparse
import json
import math
import os
import re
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
    proc = subprocess.Popen(args, stderr=sys.stderr, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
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


def record(variant, warmup, item, builder):
    prompt, fields = item
    result = completion(prompt)
    text = result["raw"]
    # В журнале lab06 граница записи — первая закрывающая скобка.
    fragment = re.search(r"\{.*?\}", text, re.DOTALL)
    answer, source = rag.parse(fragment.group() if fragment else "")
    if not answer or type(json.loads(fragment.group()).get("source")) is not int:
        source = None
    return dict(variant=variant, warmup=warmup, **fields, **result,
                output_tokens=builder.count_tokens(text), answer=answer or None, source=source)


def benchmark(server, questions, directory):
    executable = shutil.which(server)
    if not executable:
        raise SystemExit(f"Сервер {server} не найден. Укажите --server или LAB_SERVER.")
    paths = {v: MODELS / f"qwen3-0.6b-{v}.gguf" for v in VARIANTS}
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f"Не найден файл весов {path}")
    version = subprocess.run([executable, "--version"], check=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors="replace").stdout
    version = next(line for line in version.splitlines() if "version:" in line)
    builder = PromptBuilder()
    items = prepare(questions, directory, builder)
    stats = {}
    temporary = LOG.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        for variant, path in paths.items():
            info = dict(file=path.name, file_bytes=path.stat().st_size)
            with serve(executable, path, info):
                for i, item in enumerate([items[0], *items]):
                    row = record(variant, i == 0, item, builder)
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    file.flush()
            stats[variant] = info
            print(variant, info, flush=True)
    temporary.replace(LOG)
    return dict(model=rag.MODEL, encoder=rag.ENCODER, server=version, k=rag.K,
                ctx_size=CTX, n_questions=len(questions), variants=stats)


def summarize(rows, questions):
    n = len(rows)
    times = sorted(r["total_sec"] for r in rows)
    first = sum(r["ttft_sec"] for r in rows)
    output = sum(r["output_tokens"] for r in rows)
    available = sum(questions[r["id"]]["answerable"] for r in rows)
    counts = Counter(rag.outcome(questions[r["id"]], r["answer"] or "") for r in rows)
    return dict(n_requests=n, ttft_mean=first/n, total_mean=sum(times)/n,
                total_p95=times[math.ceil(0.95*n)-1],
                tokens_per_second=output/(sum(times)-first),
                prompt_tokens_mean=sum(r["prompt_tokens"] for r in rows)/n,
                output_tokens_total=output,
                refusal_rate=(counts["refusal_correct"]+counts["refusal_wrong"])/n,
                correct=counts["correct"]/available, fabricated=counts["fabricated"]/n,
                refusal_correct=counts["refusal_correct"]/(n-available),
                refusal_wrong=counts["refusal_wrong"]/available,
                invalid=sum(r["answer"] is None for r in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="пересчитать журнал без сервера")
    parser.add_argument("--data", default=os.getenv("LAB_DATA"))
    parser.add_argument("--server", default=os.getenv("LAB_SERVER", "llama-server"))
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    directory = args.data
    snapshot = HERE.parent / "assignments" / "05" / "data"
    if args.fast and not directory and (snapshot / "questions.json").is_file():
        directory = snapshot
    questions = load_data("questions.json", directory)
    if args.fast:
        if not LOG.exists() or not METRICS.exists():
            parser.error("Нужны журнал и данные о сервере из полного прогона")
        metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    else:
        metrics = benchmark(args.server, questions, directory)

    by_id = {q["id"]: q for q in questions}
    journal = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()]
    for variant in VARIANTS:
        rows = [r for r in journal if r["variant"] == variant and not r["warmup"]]
        if sorted(r["id"] for r in rows) != sorted(by_id):
            raise ValueError(f"{variant}: неполный журнал или дубликаты вопросов")
        metrics["variants"][variant].update(summarize(rows, by_id))
    METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
