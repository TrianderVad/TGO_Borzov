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


FORMAT = ('Верни ровно одну строку JSON {"answer":"краткий ответ","source":номер}. '
          'Если ответа нет, верни {"answer":"нет данных","source":null}.')
DIRECT = "Ответь на вопрос по курсу глубокого обучения. " + FORMAT + " Без источников source всегда null."
GROUNDED = ("Ответь на вопрос только по приведённым фрагментам курса. "
            "Найди точный факт и скопируй ответ из текста без пояснений, сохраняя числа, "
            "единицы измерения и названия. В source укажи номер фрагмента с ответом. " + FORMAT)


def parse(raw):
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if not match:
        return "", None
    try:
        obj = json.loads(match.group())
    except json.JSONDecodeError:
        return "", None
    answer, source = obj.get("answer"), obj.get("source")
    if type(answer) not in (str, int, float):
        return "", None
    if isinstance(source, str) and source.strip().isdigit():
        source = int(source.strip())
    return str(answer).strip(), source if type(source) is int else None


def normalize(text):
    return "".join(c for c in text.lower().replace("ё", "е") if c.isalnum())


def refusal(answer):
    return "нетданных" in normalize(answer)


def verify(answer, second):
    if not answer or refusal(answer):
        return ""
    other, _ = parse(second)
    a, b = normalize(answer), normalize(other)
    if a and b and not refusal(other) and (a in b or b in a):
        return "да"
    return "нет"


class Reader:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.float32).to(DEVICE).eval()

    def render(self, question, sources):
        context = "\n\n".join(f"[{n}] {passage(c)}" for n, c in sources.items())
        messages = [{"role": "system", "content": GROUNDED if sources else DIRECT},
                    {"role": "user", "content": (context + "\n\nВопрос: " + question).strip()}]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def count_tokens(self, text):
        return len(self.tok.encode(text, add_special_tokens=False))

    @torch.inference_mode()
    def ask(self, requests):
        start = time.perf_counter()
        prompts = [self.render(q, sources) for q, sources in requests]
        tokens = sum(self.count_tokens(p) for p in prompts)
        raw = []
        size = 4 if DEVICE == "cuda" else 1
        for i in range(0, len(prompts), size):
            batch = self.tok(prompts[i:i+size], padding=True, add_special_tokens=False,
                             return_tensors="pt").to(DEVICE)
            ids = self.model.generate(**batch, do_sample=False, max_new_tokens=64,
                                      pad_token_id=self.tok.pad_token_id)
            raw.extend(self.tok.batch_decode(ids[:, batch.input_ids.shape[1]:],
                                              skip_special_tokens=True))
        return raw, tokens, time.perf_counter() - start


def outcome(q, answer):
    if refusal(answer):
        return "refusal_wrong" if q["answerable"] else "refusal_correct"
    if answer and any(normalize(ref) in normalize(answer) for ref in q["answers"]):
        return "correct"
    return "fabricated"


def evaluate(reader, questions, chunks, results):
    direct, dt, ds = reader.ask([(q["question"], {}) for q in questions])
    contexts = [{n: chunks[i] for n, i in enumerate(r["top"], 1)} for r in results]
    rag, rt, rs = reader.ask([(q["question"], ctx) for q, ctx in zip(questions, contexts)])
    rows, pending = [], {}
    for q, ctx, raw, base in zip(questions, contexts, rag, direct):
        answer, source = parse(raw)
        if answer and not refusal(answer) and source in ctx:
            pending[len(rows)] = (q["question"], {source: ctx[source]})
        rows.append(dict(id=q["id"], answerable=int(q["answerable"]), no_search=parse(base)[0],
                         rag=answer, rag_source=source, raw_no_search=base, raw_rag=raw))
    repeated, vt, vs = reader.ask(pending.values())
    replies = dict(zip(pending, repeated))
    for i, row in enumerate(rows):
        row["raw_verifier"] = replies.get(i, "")
        row["verdict"] = verify(row["rag"], row["raw_verifier"])
        row["rag_verified"] = REFUSAL if row["verdict"] == "нет" else row["rag"]
    costs = {"no_search": (dt, ds), "rag": (rt, rs), "rag_verified": (rt+vt, rs+vs)}
    return rows, costs


def report(rows, questions, costs):
    n = len(rows)
    answerable = sum(q["answerable"] for q in questions)
    denominators = dict(correct=answerable, fabricated=n, refusal_correct=n-answerable,
                        refusal_wrong=answerable)
    modes = {}
    for mode, (tokens, seconds) in costs.items():
        counts = Counter(outcome(q, row[mode]) for q, row in zip(questions, rows))
        stats = {k: counts[k]/size if size else 0 for k, size in denominators.items()}
        stats.update(invalid=sum(not row[mode] for row in rows),
                     prompt_tokens=tokens/n, sec_per_question=seconds/n)
        modes[mode] = stats
    checked = [(row["verdict"] == "нет", outcome(q, row["rag"]) == "fabricated")
               for q, row in zip(questions, rows) if row["verdict"]]
    flags = sum(flag for flag, bad in checked)
    errors = sum(bad for flag, bad in checked)
    caught = sum(flag and bad for flag, bad in checked)
    verifier = dict(checked=len(checked), flagged=flags, precision=caught/flags if flags else None,
                    recall=caught/errors if errors else None)
    return modes, verifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--data", default=os.getenv("LAB_DATA"))
    args = parser.parse_args()
    if DEVICE == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    chunks = split_documents(read_data("corpus.json", args.data)["documents"])
    questions = read_data("questions.json", args.data)
    if args.fast:
        questions = questions[:10]
    save("chunks.json", chunks)
    results = retrieve(chunks, questions)
    reader = Reader()
    if not args.fast:
        reader.ask([("Что такое лекция?", {})])
    rows, costs = evaluate(reader, questions, chunks, results)
    modes, verifier = report(rows, questions, costs)
    save("metrics.json", dict(model=MODEL, encoder=ENCODER, fast=args.fast, k=K,
         n_questions=len(rows), n_chunks=len(chunks), modes=modes, verifier=verifier,
         n_unanswerable=sum(not q["answerable"] for q in questions)))
    with (ARTIFACTS / "answers.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(modes, verifier)


if __name__ == "__main__":
    main()
