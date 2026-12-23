"""Воспроизведение контрольной выборки из GeoReview (нужен datasets)."""
import json
import re
import sys
from pathlib import Path
from collections import Counter
from datasets import load_dataset, load_from_disk


def sample(offset: int = 0) -> list[dict]:
    """По 15 первых коротких отзывов каждого класса без цифр и ссылок."""
    data = load_from_disk(sys.argv[1]) if len(sys.argv)>1 else load_dataset(
        "mteb/GeoreviewClassification", split="test", revision="fb29d6137c54550329411023aee45a8ff29f0c62")
    counts = Counter()
    rows = []
    for i, item in enumerate(data):
        if i < offset:
            continue
        text = " ".join(item["text"].split())
        stars = item["label"] + 1
        label = "negative" if stars < 3 else "positive" if stars > 3 else "mixed"
        if counts[label] >= 15 or not 45 <= len(text) <= 165 or re.search(r"[0-9@/]|http", text):
            continue
        rows.append(dict(id=i, text=text, stars=stars, label=label))
        counts[label] += 1
        if len(rows) == 45:
            break
    return rows


if __name__ == "__main__":
    for name, start in [("reviews.json",0),("holdout.json",1000)]:
        Path(__file__).with_name(name).write_text(
            json.dumps(sample(start), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
