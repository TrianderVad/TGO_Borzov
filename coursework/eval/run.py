"""Сравнить две инструкции на одной выборке через HTTP и экспортировать MLflow."""
import csv
import json
import os
from pathlib import Path
from statistics import mean

import httpx
import mlflow
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def evaluate(client: httpx.Client, data: list[dict], mode: str) -> dict:
    """Эталон остаётся у клиента. Ошибкой считается несовпадение первой метки."""
    rows = []
    for case in data:
        result = client.post("/api/reviews", json=dict(text=case["text"], mode=mode,
                                                        scope="eval")).raise_for_status().json()
        rows.append(dict(case=case["id"], expected=case["label"], predicted=result["label"],
                         second=result["check_label"], confidence=result["confidence"],
                         reason=result["reason"], seconds=result["seconds"],
                         tokens=result["input_tokens"], correct=int(case["label"]==result["label"])))
    path = OUT / f"{mode}.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    auto = [r for r in rows if r["reason"]=="accepted"]
    metrics = dict(accuracy=mean(r["correct"] for r in rows),
                   macro_f1=f1_score([r["expected"] for r in rows],
                                     [r["predicted"] for r in rows], average="macro"),
                   review_rate=1-len(auto)/len(rows), automatic=len(auto),
                   mean_seconds=mean(r["seconds"] for r in rows),
                   max_seconds=max(r["seconds"] for r in rows),
                   mean_tokens=mean(r["tokens"] for r in rows))
    if auto:
        metrics["auto_accuracy"] = mean(r["correct"] for r in auto)
    with mlflow.start_run(run_name="words-"+mode) as run:
        mlflow.log_params(dict(labels="words", mode=mode, examples=3 if mode=="few" else 0,
                               model="Qwen/Qwen3-0.6B", threshold=0.70, n=len(data), device="cpu"))
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(path))
        key = run.info.run_id
    recorded = mlflow.get_run(key)
    return dict(id=key, status=recorded.info.status, params=recorded.data.params,
                metrics=recorded.data.metrics)


def main() -> None:
    """Запустить обе конфигурации и сохранить фактические данные двух запусков."""
    OUT.mkdir(exist_ok=True)
    data = json.loads((ROOT/"reviews.json").read_text(encoding="utf-8"))
    mlflow.set_experiment("GeoReview")
    with httpx.Client(base_url=os.getenv("API_URL","http://127.0.0.1:8000"), timeout=120) as client:
        runs = [evaluate(client,data,m) for m in ("zero","few")]
    (OUT/"mlflow.json").write_text(json.dumps(runs, indent=2)+"\n", encoding="utf-8")
    print(runs)


if __name__ == "__main__":
    main()
