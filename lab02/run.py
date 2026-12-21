"""Запуск: python lab02/run.py [--fast]."""
import argparse
import csv
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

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
         example_ru=[tok.decode([i]) for i in tok.encode(ru)[:20]]))


E5 = "intfloat/multilingual-e5-small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
QUERIES = [
    ("Хозяйка вечера несколько дней болела гриппом и утром разослала приглашения",
     "кашляла несколько дней"),
    ("Отец говорит, что оба его сына дураки, только один спокойный, а другой беспокойный",
     "покойный дурак"),
    ("Богатый и скупой старый князь живет в деревне, его прозвали прусским королем",
     "прозванный прусским королем"),
    ("Гости по очереди здоровались с никому не нужной тетушкой",
     "никому не интересной и не нужной тетушки"),
    ("Брат удивительно похож на сестру-красавицу, но при этом очень некрасив",
     "поразительно дурен собой"),
    ("В гостиную входит невысокий молодой князь с усталым и скучающим взглядом",
     "усталого, скучающего взгляда"),
    ("Обедневшая княгиня приехала просить, чтобы ее сына перевели в гвардию",
     "выхлопотать определение в гвардию"),
    ("Спор о революции: народ отдал Бонапарту власть, чтобы избавиться от Бурбонов",
     "избавил его от Бурбонов"),
    ("Неуклюжий толстый гость по рассеянности взял чужую генеральскую шляпу",
     "треугольную шляпу с генеральским плюмажем"),
    ("Мальчика десяти лет отправили за границу с гувернером-аббатом",
     "гувернером-аббатом за границу"),
    ("Совет другу: не женись, пока не сделал всего, что мог",
     "не женись до тех пор"),
    ("Светлая петербургская ночь, второй час, он едет домой и не может заснуть",
     "бессумрачная ночь"),
]


def paragraphs(text, limit):
    selected = []
    for line in text.splitlines():
        if 40 <= len(words(line)) <= 120:
            selected.append(line.strip())
            if len(selected) == limit:
                break
    return selected


def load_model(name):
    dtype = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    return AutoModel.from_pretrained(name, dtype=dtype,
                                     attn_implementation="sdpa").to(DEVICE).eval()


@torch.inference_mode()
def vectors(model, tok, texts, e5=False):
    batches = {"e5": []} if e5 else {"static": [], "contextual": []}
    for start in range(0, len(texts), 8):
        batch = tok(texts[start:start+8], padding=True, return_tensors="pt").to(DEVICE)
        mask = batch.attention_mask.unsqueeze(-1)

        def pool(hidden):
            mean = (hidden.float() * mask).sum(1) / mask.sum(1)
            return F.normalize(mean).cpu()

        if e5:
            batches["e5"].append(pool(model(**batch).last_hidden_state))
        else:
            inputs = model.get_input_embeddings()(batch.input_ids)
            batches["static"].append(pool(inputs))
            out = model(**batch, use_cache=False, output_hidden_states=True)
            batches["contextual"].append(pool(out.hidden_states[-1]))
    return {name: torch.cat(parts) for name, parts in batches.items()}


class SearchIndex:
    def __init__(self, passages, qwen):
        self.qwen = qwen
        self.encoder = load_model(E5)
        self.tok = AutoTokenizer.from_pretrained(E5)
        self.index = self.embed(passages, "passage")

    def embed(self, texts, prefix):
        result = vectors(self.qwen, tokenizer(), texts)
        labeled = [f"{prefix}: {s}" for s in texts]
        result.update(vectors(self.encoder, self.tok, labeled, e5=True))
        return result

    def search(self, query, k=5):
        """Идентификаторы ближайших абзацев для каждого способа."""
        query_vectors = self.embed([query], "query")
        return {key: (matrix @ query_vectors[key][0]).topk(k).indices.tolist()
                for key, matrix in self.index.items()}


def search_report(passages, model):
    save("paragraphs.json", [dict(id=i, text=p) for i, p in enumerate(passages)])
    index = SearchIndex(passages, model)
    results = []
    for query, phrase in QUERIES:
        answer = next(i for i, p in enumerate(passages) if phrase in p)
        results.append(dict(query=query, answer_phrase=phrase, answer_id=answer,
                            top=index.search(query)))
    recall = {key: sum(row["answer_id"] in row["top"][key] for row in results) / len(results)
              for key in index.index}
    save("search.json", dict(k=5, n_paragraphs=len(passages), queries=results, recall_at_k=recall))


SENTENCE = "Врач осмотрел пациента и сказал, что его анализы готовы."
INSTRUCTION = "Отвечай только по-русски и в конце каждого ответа ставь слово КОНЕЦ."


@torch.inference_mode()
def attention_rows(model, ids, position):
    inputs = torch.tensor([ids], device=DEVICE)
    output = model(inputs, output_attentions=True, use_cache=False)
    return torch.stack([layer[0, :, position, :] for layer in output.attentions]).float().cpu()


def attention_map(model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    encoded = tokenizer()(SENTENCE, return_offsets_mapping=True, add_special_tokens=False)
    offsets = encoded.offset_mapping
    labels = [SENTENCE[a:b] for a, b in offsets]

    def positions(word):
        start = SENTENCE.index(word)
        return [i for i, (a, b) in enumerate(offsets) if a < start + len(word) and b > start]

    pronoun = positions("его")
    target = positions("пациента")
    rows = attention_rows(model, encoded.input_ids, pronoun[-1])
    shares = rows[:, :, target].sum(-1)
    layer, head = divmod(shares.argmax().item(), shares.size(1))
    weights = rows[layer, head].tolist()
    save("attention_map.json", dict(sentence=SENTENCE, tokens=labels, pronoun_pos=pronoun,
         antecedent_pos=target, best_layer=layer, best_head=head, weights=weights,
         share_on_antecedent=shares[layer, head].item()))

    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    colors = ["#00786b" if i in target else "#8799b5" for i in range(len(labels))]
    ax.bar(range(len(labels)), weights, color=colors)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_title(f"Внимание «его» к «пациента» — {shares[layer, head]:.1%}   ·   Слой {layer}, голова {head}")
    ax.set_ylabel("Вес внимания")
    fig.savefig(ARTIFACTS / "attention_map.png", dpi=160)
    plt.close(fig)


def dilution(model, text, lengths):
    tok = tokenizer()
    # Усредняем пять разных фрагментов, чтобы снизить зависимость от последнего слова.
    prompts = []
    for line in paragraphs(text, 5):
        start = text.index(line)
        filler = " ".join(text[start:start+10000].split())
        prompt = tok(INSTRUCTION + "\n" + filler, return_offsets_mapping=True, add_special_tokens=False)
        # Точка и перевод строки могут оказаться одним токеном.
        end = sum(a < len(INSTRUCTION) for a, _ in prompt.offset_mapping)
        prompts.append((prompt.input_ids, end))
    assert len({end for _, end in prompts}) == 1
    with (ARTIFACTS / "dilution.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["context_len", "instruction_len", "share_on_instruction",
                         "sink_share", "uniform_share"])
        n = prompts[0][1] - 1
        for length in lengths:
            rows = []
            for ids, _ in prompts:
                assert len(ids) >= length
                rows.append(attention_rows(model, ids[:length], -1).mean((0, 1)))
            mean = torch.stack(rows).mean(0)
            writer.writerow([length, n, mean[1:n+1].sum().item(), mean[0].item(), n/length])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    fast = parser.parse_args().fast
    ARTIFACTS.mkdir(exist_ok=True)
    text = corpus()
    tokens = words(text)
    bpe_report(tokens, 200 if fast else 1500)
    token_report(tokens)
    model = load_model(QWEN)
    search_report(paragraphs(text, 60 if fast else 500), model)
    del model
    model = AutoModel.from_pretrained(QWEN, attn_implementation="eager",
                                      dtype=torch.float32).to(DEVICE).eval()
    attention_map(model)
    dilution(model, text, (64, 256, 768) if fast else (128, 512, 1024))


if __name__ == "__main__":
    main()
