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


def scores(labels, predictions):
    f1 = {}
    for c in STARS:
        hits = sum(y == p == c for y, p in zip(labels, predictions))
        denom = labels.count(c) + predictions.count(c)
        f1[str(c)] = 2 * hits / denom if denom else 0
    errors = [abs(y-p) for y, p in zip(labels, predictions) if p is not None]
    invalid = len(labels) - len(errors)
    return dict(accuracy=errors.count(0)/len(labels), f1_macro=sum(f1.values())/5,
                f1_per_class=f1, invalid=invalid, invalid_rate=invalid/len(labels),
                mae_stars=sum(errors)/len(errors) if errors else None)


@torch.inference_mode()
def predict(model, tok, texts, demos):
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    prompts = [prompt(tok, text, demos) for text in texts]
    indices = sorted(range(len(texts)), key=lambda i: len(prompts[i]))
    answers = [None] * len(texts)
    batch_size = 8 if DEVICE == "cuda" else 2
    for start_idx in range(0, len(indices), batch_size):
        batch = indices[start_idx:start_idx+batch_size]
        inputs = tok.pad({"input_ids": [prompts[i] for i in batch]},
                         padding=True, return_tensors="pt", return_attention_mask=True).to(DEVICE)
        output = model.generate(**inputs, max_new_tokens=3, do_sample=False,
                                pad_token_id=tok.pad_token_id)
        new = output[:, inputs.input_ids.shape[1]:]
        for i, answer in zip(batch, tok.batch_decode(new, skip_special_tokens=True)):
            answers[i] = answer
    stats = dict(sec_per_example=(time.perf_counter()-start)/len(texts),
                 prompt_tokens=sum(map(len, prompts))/len(texts),
                 peak_memory_gb=torch.cuda.max_memory_allocated()/1e9 if DEVICE == "cuda" else None)
    return answers, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--data")
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    if DEVICE == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    ds = data(args.data)
    demos = balanced(ds["validation"], 1)
    test = ds["test"][:24 if args.fast else 1000]
    labels = [v + 1 for v in test["label"]]
    rows = [dict(idx=i, label=y) for i, y in enumerate(labels)]
    metrics = dict(model=MODEL, dataset=DATASET, n_test=len(rows), fast=args.fast,
                   class_counts={str(c): labels.count(c) for c in STARS}, modes={})
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = load_model().eval()
    for mode in ("zero_shot", "few_shot", "adapter"):
        if mode == "adapter":
            if not (ADAPTER / "adapter_config.json").exists():
                metrics["adapter_missing"] = True
                break
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ADAPTER).eval()
        examples = demos if mode == "few_shot" else []
        if not args.fast:
            predict(model, tok, ["Отзыв для прогрева."], examples)
        raw, timing = predict(model, tok, test["text"], examples)
        preds = [parse(answer) for answer in raw]
        for row, answer, pred in zip(rows, raw, preds):
            row[mode] = pred
            row["raw_" + mode] = answer
        metrics["modes"][mode] = dict(**scores(labels, preds), **timing)
        print(mode, metrics["modes"][mode], flush=True)

    write_json("metrics.json", metrics)
    with (ARTIFACTS / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
