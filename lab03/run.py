"""Обучение декодера на «Войне и мире». Запуск: python lab03/run.py [--fast]."""
import argparse
import csv
import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
BPE = HERE.parent / "lab02" / "artifacts" / "bpe.json"
sys.path.insert(0, str(HERE.parent))
from lab02.run import corpus, encode, words

PROMPT = "князь андрей"
CONTEXT = 128
SEED = 42


class Tokenizer:
    def __init__(self, path):
        merges = json.loads(path.read_text(encoding="utf-8"))["merges"]
        self.ranks = {tuple(pair): i for i, pair in enumerate(merges)}
        alphabet = set("абвгдежзийклмнопрстуфхцчшщъыьэюя-") | {"</w>"}
        self.vocab = sorted(alphabet | {a + b for a, b in merges})
        self.ids = {part: i for i, part in enumerate(self.vocab)}

    @lru_cache(maxsize=100000)
    def word_ids(self, word):
        return tuple(self.ids[part] for part in encode(word, self.ranks))

    def stream(self, tokens):
        return [i for word in tokens for i in self.word_ids(word)]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids).replace("</w>", " ").strip()


def split_data(tok, device):
    tokens = words(corpus())
    cut = len(tokens) * 9 // 10
    return tuple(torch.tensor(tok.stream(part), device=device)
                 for part in (tokens[:cut], tokens[cut:]))


def windows(data, count, rng):
    starts = torch.randint(len(data) - CONTEXT, (count, 1), generator=rng)
    indices = starts + torch.arange(CONTEXT + 1)
    block = data[indices.to(data.device)]
    return block[:, :-1], block[:, 1:]


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.depth = width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        future = torch.ones(CONTEXT, CONTEXT, dtype=torch.bool).triu(1)
        self.register_buffer("future", future)

    def forward(self, x):
        batch, length, width = x.shape

        def project(layer):
            return layer(x).view(batch, length, self.heads, self.depth).transpose(1, 2)

        q, k, v = project(self.query), project(self.key), project(self.value)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.depth)
        scores = scores.masked_fill(self.future[:length, :length], -torch.inf)
        mixed = F.softmax(scores, dim=-1) @ v
        return self.out(mixed.transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.ff(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff):
        super().__init__()
        self.token = nn.Embedding(vocab_size, d_model)
        self.position = nn.Embedding(CONTEXT, d_model)
        self.blocks = nn.Sequential(*(Block(d_model, n_heads, d_ff) for _ in range(n_layers)))
        self.output = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, vocab_size))

    def forward(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(pos)
        return self.output(self.blocks(x))


def loss(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def pick(logits, temperature, top_p, rng):
    if temperature == 0:
        return logits.argmax()
    scores = logits / temperature
    if top_p is None:
        return torch.multinomial(scores.softmax(0), 1, generator=rng)[0]
    scores, order = scores.sort(descending=True)
    # Оставляем и первый токен, на котором накопленная масса достигла p.
    cumulative = scores.softmax(0).cumsum(0)
    scores[1:] = scores[1:].masked_fill(cumulative[:-1] >= top_p, -torch.inf)
    return order[torch.multinomial(scores.softmax(0), 1, generator=rng)[0]]


def first_repeat(ids):
    seen = set()
    for i in range(len(ids) - 3):
        group = tuple(ids[i:i+4])
        if group in seen:
            return i
        seen.add(group)
    return None


class Generator:
    def __init__(self, model, tok):
        self.model = model
        self.tok = tok

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens, temperature=1.0, top_p=None):
        if temperature < 0 or (top_p is not None and not 0 < top_p <= 1):
            raise ValueError("Нужны T >= 0 и 0 < top_p <= 1")
        prefix = self.tok.stream(words(prompt))
        if not prefix:
            raise ValueError("В затравке нет русских слов")
        device = next(self.model.parameters()).device
        rng = torch.Generator(device=device).manual_seed(SEED)
        ids = torch.tensor(prefix, device=device)
        self.model.eval()
        for _ in range(max_new_tokens):
            logits = self.model(ids[-CONTEXT:].unsqueeze(0))[0, -1]
            token = pick(logits, temperature, top_p, rng)
            ids = torch.cat((ids, token.view(1)))
        result = ids.tolist()
        return self.tok.decode(result), result[len(prefix):]


def generation_report(generator, length):
    runs = []
    modes = [("greedy", 0, None), ("t0.7", 0.7, None),
             ("t1.5", 1.5, None), ("top_p0.9", 1.0, 0.9)]
    for name, temperature, top_p in modes:
        text, ids = generator.generate(PROMPT, length, temperature, top_p)
        row = dict(name=name, temperature=temperature, top_p=top_p,
                   text=text, ids=ids, n_tokens=len(ids))
        if name == "greedy":
            row["loop_start"] = first_repeat(ids)
        runs.append(row)
    return dict(model="tiny", prompt=PROMPT, max_new_tokens=length, runs=runs)


def save(name, data):
    (ARTIFACTS / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def train(model, tok, train_data, val_data, config, fast, primary=True):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    rng = torch.Generator().manual_seed(SEED)
    val = windows(val_data, 20, torch.Generator().manual_seed(SEED + 1))
    steps = config["steps"]
    interval = 25 if fast else 100
    checkpoints = {0, 50, 100, steps} if fast else {0, 100, 500, steps}
    generator = Generator(model, tok)
    samples = []
    running = []
    start = time.perf_counter()
    filename = "train_curve.csv" if primary else f"curve_{config['d_model']}.csv"
    with (ARTIFACTS / filename).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["step", "train_loss", "val_loss"])
        for step in range(steps + 1):
            batch = windows(train_data, config["batch"], rng)
            if step == 0:
                with torch.no_grad():
                    running.append(loss(model, *batch))
            else:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                value = loss(model, *batch)
                value.backward()
                optimizer.step()
                running.append(value.detach())

            if step % interval == 0:
                model.eval()
                with torch.no_grad():
                    train_loss = torch.stack(running).mean().item()
                    val_loss = loss(model, *val).item()
                running.clear()
                writer.writerow([step, train_loss, val_loss])
                file.flush()
                print(f"{step:4d}  train={train_loss:.4f}  val={val_loss:.4f}", flush=True)
            if primary and step in checkpoints:
                text, _ = generator.generate(PROMPT, 60, temperature=0.8)
                samples.append(dict(step=step, text=text))

    config["train_minutes"] = (time.perf_counter() - start) / 60
    if not primary:
        return
    save("tiny_config.json", config)
    save("samples.json", dict(prompt=PROMPT, temperature=0.8, samples=samples))
    save("generation.json", generation_report(generator, 40 if fast else 80))


def plot_scaling(widths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for width, color in zip(widths, ("#b9501d", "#245cb2", "#007667")):
        name = "train_curve.csv" if width == 128 else f"curve_{width}.csv"
        with (ARTIFACTS / name).open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        steps = [int(r["step"]) for r in rows]
        values = [float(r["val_loss"]) for r in rows]
        ax.plot(steps, values, ".-", label=f"d = {width}", color=color)
        ax.annotate(f"{values[-1]:.2f}", (steps[-1], values[-1]),
                    xytext=(6, -6 if width == 256 else 4), va="center",
                    textcoords="offset points", color=color)
    ax.set(title="Потери на 20 фиксированных окнах романа", xlabel="Шаг AdamW",
           ylabel="Кросс-энтропия, нат на токен", xlim=(0, steps[-1] * 1.09))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(ARTIFACTS / "scaling.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--bpe", type=Path, default=BPE)
    parser.add_argument("--scaling", action="store_true", help="сравнить ширины 64, 128, 256")
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    else:
        torch.set_float32_matmul_precision("high")
    tok = Tokenizer(args.bpe)
    train_data, val_data = split_data(tok, device)
    widths = (64, 128, 256) if args.scaling else (128,)
    for width in widths:
        torch.manual_seed(SEED)
        shape = dict(vocab_size=len(tok.vocab), d_model=width, n_layers=4, n_heads=4, d_ff=4*width)
        model = Decoder(**shape).to(device)
        config = dict(**shape, context=CONTEXT, n_params=sum(p.numel() for p in model.parameters()),
                      steps=200 if args.fast else 2000, batch=16 if args.fast else 32,
                      lr=0.001, seed=SEED, train_tokens=len(train_data), val_tokens=len(val_data),
                      bpe_merges=len(tok.ranks), device=device)
        print(f"width={width}, parameters={config['n_params']}", flush=True)
        train(model, tok, train_data, val_data, config, args.fast, primary=width == 128)
    if args.scaling:
        plot_scaling(widths)


if __name__ == "__main__":
    main()
