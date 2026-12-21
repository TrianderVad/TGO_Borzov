"""Проверки механики декодера без скачивания корпуса и обучения."""
import torch

from lab03.run import BPE, CONTEXT, Decoder, Generator, Tokenizer, first_repeat, pick, windows


def test_bpe_round_trip():
    tok = Tokenizer(BPE)
    text = "князь андрей что-нибудь неудовольствие"
    assert tok.decode(tok.stream(text.split())) == text


def test_next_token_targets():
    x, y = windows(torch.arange(500), 8, torch.Generator().manual_seed(7))
    assert x.shape == (8, CONTEXT)
    assert torch.equal(x + 1, y)


def test_no_future_information():
    torch.manual_seed(17)
    model = Decoder(30, 16, 2, 2, 64).eval()
    ids = torch.randint(30, (2, 16))
    changed = ids.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % 30
    before, after = model(ids), model(changed)
    torch.testing.assert_close(before[:, :8], after[:, :8])
    assert not torch.equal(before[:, 8:], after[:, 8:])


def test_nucleus_keeps_crossing_token():
    logits = torch.tensor([0.1, 0.6, 0.3]).log()
    rng = torch.Generator().manual_seed(42)
    assert pick(logits, 0, None, rng).item() == 1
    assert {pick(logits, 1, 0.8, rng).item() for _ in range(100)} == {1, 2}
    assert {pick(logits, 1, 0.5, rng).item() for _ in range(20)} == {1}


def test_overlapping_repeats():
    assert first_repeat([3, 3, 3, 3]) is None
    assert first_repeat([3, 3, 3, 3, 3]) == 1
    assert first_repeat([1, 2, 3, 4, 5, 1, 2, 3, 4]) == 5


def test_generation_crops_context_and_returns_only_new_ids():
    tok = Tokenizer(BPE)
    model = Decoder(len(tok.vocab), 16, 2, 2, 64)
    generator = Generator(model, tok)
    prompt = "мир " * (CONTEXT + 1)
    text, ids = generator.generate(prompt, 3, temperature=0)
    assert text.startswith(prompt.strip())
    assert len(ids) == 3
