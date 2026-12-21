"""Запуск: python lab02/run.py [--fast]."""
import argparse
from functools import lru_cache

from transformers import AutoTokenizer
import json
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
WORD = re.compile(r"[а-я]+(?:-[а-я]+)*")


def corpus():
    path = HERE / "corpus.txt"
    if not path.exists():
        with urlopen(URL, timeout=90) as response:
            path.write_bytes(response.read())
    return path.read_text(encoding="utf-8-sig")


def words(text):
    return WORD.findall(text.lower().replace("ё", "е"))


def save(name, data):
    (ARTIFACTS / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def train_bpe(counts, steps):
    # Пробел разделяет символы, границы нужны для точного совпадения пары.
    vocab = {" ".join([*w, "</w>"]): n for w, n in counts.items() if n >= 20}
    merges = []
    for _ in range(steps):
        pairs = Counter()
        for word, freq in vocab.items():
            parts = word.split()
            for pair in zip(parts, parts[1:]):
                pairs[pair] += freq
        a, b = max(pairs, key=pairs.get)
        merges.append((a, b))
        pattern = re.compile(r"(?<!\S)" + re.escape(a + " " + b) + r"(?!\S)")
        vocab = {pattern.sub(a + b, w): n for w, n in vocab.items()}
    return merges


def encode(word, ranks):
    parts = [*word, "</w>"]
    while True:
        candidates = ((ranks[p], i) for i, p in enumerate(zip(parts, parts[1:])) if p in ranks)
        best = min(candidates, default=None)
        if best is None:
            return parts
        _, i = best
        parts[i:i+2] = [parts[i] + parts[i+1]]


def bpe_report(tokens, steps):
    counts = Counter(tokens)
    merges = train_bpe(counts, steps)
    ranks = {p: i for i, p in enumerate(merges)}
    total = sum(len(encode(w, ranks)) * n for w, n in counts.items())
    chars = sum(map(len, tokens))
    vocab = set("".join(counts)) | {"</w>"} | {a + b for a, b in merges}
    save("bpe.json", dict(num_merges=len(merges), vocab_size=len(vocab), merges=merges,
         stats=dict(chars=chars, words=len(tokens), tokens_bpe=total,
                    tokens_per_word=total/len(tokens), compression_vs_chars=chars/total),
         examples={w: encode(w, ranks) for w in ("наполеон", "сказала", "неудовольствие")}))


QWEN = "Qwen/Qwen3-0.6B-Base"
ENGLISH = "The prince had been talking for almost an hour, and the guests were growing tired. Anna looked at the clock, then at the window, then at the clock again. Nobody dared to leave before the host, and the host did not seem to notice the time at all. A servant brought tea, and the conversation turned, as it always did in that house, to the war and to the emperor."


@lru_cache(maxsize=1)
def tokenizer():
    return AutoTokenizer.from_pretrained(QWEN)


def count_tokens(text):
    return len(tokenizer().encode(text, add_special_tokens=False))


def token_report(tokens):
    ru = " ".join(tokens[500:600])
    tok = tokenizer()

    def budget(text):
        n = len(text.split())
        size = count_tokens(text)
        return dict(words=n, tokens=size, tokens_per_word=size/n, words_in_context=4096*n//size)

    save("tokens_per_word.json", dict(tokenizer=QWEN, vocab_size=tok.vocab_size,
         ru=budget(ru), en=budget(ENGLISH), context_tokens=4096,
         example_ru=tok.tokenize(ru)[:20]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    fast = parser.parse_args().fast
    ARTIFACTS.mkdir(exist_ok=True)
    text = corpus()
    tokens = words(text)
    bpe_report(tokens, 200 if fast else 1500)
    token_report(tokens)


if __name__ == "__main__":
    main()
