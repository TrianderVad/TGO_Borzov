"""Два независимых прочтения отзыва одной моделью."""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
LABELS = ("negative", "mixed", "positive")
TASK = ("Classify the sentiment of a Russian customer review. Answer with one word: "
        "positive, negative, or neutral.")
EXAMPLES = [("Ужасный сервис.", "negative"), ("Неплохо, но есть и минусы.", "neutral"),
            ("Спасибо, всё прекрасно!", "positive")]
CHECK = ("Judge the customer's overall experience. Complaints are negative, praise is positive, "
         "balanced opinions or descriptions are neutral.\n"
         "Review: Очереди, персонал грубит.\nSentiment: negative\n"
         "Review: Всё отлично!\nSentiment: positive\n"
         "Review: Обычное кафе, есть плюсы и минусы.\nSentiment: neutral\n")


class Classifier:
    """CPU-инференс с ограниченным словарём ответа."""

    def __init__(self) -> None:
        torch.set_num_threads(int(os.getenv("CPU_THREADS", "4")))
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
                                                         dtype=torch.float32).eval()
        self.ids = []
        for prefix in ("", " "):
            codes = [self.tok.encode(prefix+w, add_special_tokens=False)
                     for w in ("negative", "neutral", "positive")]
            assert all(len(code)==1 for code in codes)
            self.ids.append([code[0] for code in codes])

    @torch.inference_mode()
    def classify(self, text: str, mode: str) -> dict:
        """Сравнить ответ в диалоге с независимым продолжением текста."""
        chat = [dict(role="system", content=TASK)]
        if mode == "few":
            for example, word in EXAMPLES:
                chat.extend([dict(role="user", content=example),
                             dict(role="assistant", content=word)])
        chat.append(dict(role="user", content=text))
        prompts = [self.tok.apply_chat_template(chat, tokenize=False,
                   add_generation_prompt=True, enable_thinking=False),
                   CHECK + "Review: " + text + "\nSentiment:"]
        if mode == "plain":
            prompts[0] = (TASK + "\n" + "".join(f"Review: {a}\nSentiment: {b}\n"
                          for a, b in EXAMPLES) + "Review: " + text + "\nSentiment:")
        batch = self.tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
        logits = self.model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1]
        # В продолжении слово начинается с пробела, в диалоге — без него.
        probs = logits.gather(1, torch.tensor(self.ids if mode != "plain" else [self.ids[1]]*2)).softmax(-1)
        first, second = probs.argmax(-1).tolist()
        confidence = min(probs[0, first].item(), probs[1, second].item())
        label, check = LABELS[first], LABELS[second]
        reason = "disagree" if label != check else "uncertain" if confidence < 0.70 else "accepted"
        return dict(label=label, check_label=check, confidence=confidence, reason=reason,
                    input_tokens=int(batch.attention_mask.sum()), output_tokens=2)
