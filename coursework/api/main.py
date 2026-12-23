"""HTTP API разметки и ручной проверки."""
import logging
from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter
from typing import AsyncIterator, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from . import store
from .model import Classifier

Scope = Literal["live", "eval"]
lock = Lock()


class Review(BaseModel):
    """Текст без эталона и параметры эксперимента."""
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(min_length=3, max_length=1000)
    mode: Literal["zero", "few", "plain"] = "few"
    scope: Scope = "live"


class Decision(BaseModel):
    """Выбранная оператором метка."""
    label: Literal["negative", "mixed", "positive"]


@asynccontextmanager
async def startup(app: FastAPI) -> AsyncIterator[None]:
    """Держать одну копию весов на весь процесс."""
    store.init()
    app.state.model = Classifier()
    yield


app = FastAPI(title="Отметка", lifespan=startup)


@app.post("/api/reviews")
def classify(item: Review) -> dict:
    """Сохранить прогноз или технический отказ."""
    start = perf_counter()
    try:
        with lock:
            result = app.state.model.classify(item.text, item.mode)
    except Exception:
        logging.exception("Ошибка инференса")
        result = dict(label=None, check_label=None, reason="error", confidence=0,
                      input_tokens=0, output_tokens=0)
    row = store.save(dict(**item.model_dump(), **result, seconds=perf_counter()-start))
    if row["reason"] == "error":
        raise HTTPException(503, "Модель недоступна")
    return row


@app.get("/api/reviews")
def history(pending: bool = False, before: int = 2**62) -> list[dict]:
    """Последние записи или только спорные отзывы."""
    with store.db() as c:
        return [dict(row) for row in c.execute("""SELECT * FROM reviews
            WHERE scope='live' AND id < ? AND
            (?=0 OR (final IS NULL AND reason!='error')) ORDER BY id DESC LIMIT 50""",
            (before, pending))]


@app.patch("/api/reviews/{key}")
def decide(key: int, decision: Decision) -> dict:
    """Принять ровно одно решение по открытому отзыву."""
    with store.db() as c:
        updated = c.execute("""UPDATE reviews SET final=?, reviewed=CURRENT_TIMESTAMP
          WHERE id=? AND scope='live' AND final IS NULL AND reason!='error'""",
          (decision.label, key))
        if not updated.rowcount:
            raise HTTPException(409, "Запись не найдена или уже закрыта")
    return dict(id=key, final=decision.label)


@app.get("/api/metrics")
def metrics(scope: Scope = "live") -> dict:
    """Разделить мониторинг пользователей и тестовых запросов."""
    return store.metrics(scope)
