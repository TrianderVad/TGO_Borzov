"""SQLite: результаты обеих моделей, итоговые метки и телеметрия."""
import math
import os
import sqlite3
from contextlib import contextmanager, closing
from pathlib import Path
from typing import Iterator


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    """Своя транзакция на каждый запрос."""
    path = Path(os.getenv("DB_PATH", "/data/reviews.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as conn, conn:
        conn.row_factory = sqlite3.Row
        yield conn


def init() -> None:
    """Создать журнал при первом запуске."""
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS reviews(
          id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP,
          text TEXT, mode TEXT, scope TEXT, label TEXT, check_label TEXT,
          confidence REAL, reason TEXT, final TEXT, reviewed TEXT,
          input_tokens INTEGER, output_tokens INTEGER, seconds REAL)""")


def save(row: dict) -> dict:
    """Зафиксировать результат, не подменяя спорные метки автоматическими."""
    row["final"] = row["label"] if row["reason"] == "accepted" else None
    with db() as c:
        key = c.execute("""INSERT INTO reviews
          (text,mode,scope,label,check_label,confidence,reason,final,input_tokens,output_tokens,seconds)
          VALUES (:text,:mode,:scope,:label,:check_label,:confidence,:reason,:final,
                  :input_tokens,:output_tokens,:seconds)""", row).lastrowid
    return dict(id=key, **row)


def metrics(scope: str) -> dict:
    """Сводка с эмпирическим p95 по правилу ближайшего ранга."""
    with db() as c:
        rows = c.execute("SELECT * FROM reviews WHERE scope=? ORDER BY seconds",(scope,)).fetchall()
    n = len(rows)
    return dict(count=n, pending=sum(r["final"] is None and r["reason"]!="error" for r in rows),
                manual=sum(bool(r["reviewed"]) for r in rows),
                refusal_rate=sum(r["reason"]=="error" for r in rows)/(n or 1),
                review_rate=sum(r["reason"] in ("disagree","uncertain") for r in rows)/(n or 1),
                mean=sum(r["seconds"] for r in rows)/(n or 1),
                p95=rows[math.ceil(.95*n)-1]["seconds"] if n else 0,
                input_tokens=sum(r["input_tokens"] for r in rows),
                output_tokens=sum(r["output_tokens"] for r in rows))
