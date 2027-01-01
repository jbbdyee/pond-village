"""상황 3 작은 난이도 확인: 가짜 답 96개로 묻기·기록·수준 결정을 시험한다 (유료 호출 없음)."""

import json
import threading
from collections import Counter
from types import SimpleNamespace

import pytest
from openai import APIConnectionError

from pondvillage import llm, s3_ask, s3_levels as s3
from pondvillage.logger import open_db
from test_ledger import BOOK, NAMES

ASKED = s3.questions(BOOK)
BY_TEXT = {json.dumps(s3.messages(q, NAMES), ensure_ascii=False): q for q in ASKED}
GOOD = {"line": 0, "pass": True}
CUT = "{길이 상한에서 잘린 답"


def truth(q, model):
    return {"line": q.book.answer, "pass": False} if q.wrong else GOOD


class Fake:
    """answer(질문, 모델)이 준 답을 돌려준다. 글이면 그대로, 예외면 던진다. 호출마다 0.0001 USD쯤 든다."""

    by_text = BY_TEXT

    def __init__(self, answer=truth, tokens=1000):
        self.calls, self.answer, self.tokens, self.lock = [], answer, tokens, threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        with self.lock:
            self.calls.append(kw)
        a = self.answer(self.by_text[json.dumps(kw["messages"][:2], ensure_ascii=False)], kw["model"])
        if isinstance(a, Exception):
            raise a
        message = SimpleNamespace(content=a if isinstance(a, str) else json.dumps(a))
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="length" if a == CUT else "stop")],
                               usage=SimpleNamespace(prompt_tokens=self.tokens, completion_tokens=0))


@pytest.fixture
def conn(tmp_path):
    c = open_db(tmp_path / "s3.db")
    yield c
    c.close()


def ask(conn, fake, budget=1.0):
    return s3_ask.ask_all(conn, ASKED, NAMES, budget, client=fake)


def test_96번을_묻고_기록만_읽어_채점한다(conn):
    fake = Fake(lambda q, m: GOOD if q.book.level == "hard" and q.seed == 2 else truth(q, m))
    assert ask(conn, fake) is None
    sent = Counter(c["model"] for c in fake.calls)
    assert sent == dict.fromkeys(s3_ask.MODELS, 32)
    texts = {m: {json.dumps(c["messages"]) for c in fake.calls if c["model"] == m} for m in s3_ask.MODELS}
    assert len(set(map(frozenset, texts.values()))) == 1  # 세 모델이 같은 글을 받는다
    assert all(c["extra_body"] == {"reasoning": {"effort": "low"}} and c["max_tokens"] == 8192 for c in fake.calls)
    t = s3_ask.tally(conn, ASKED, NAMES)
    assert t["normal", True] == {s3.CAUGHT: 24} and t["hard", True] == {s3.CAUGHT: 12, s3.MISSED: 12}
    text = s3.report(t)
    assert "결정: 어려움 수준" in text and not any(w in text for w in ("haiku", "luna", "gemini"))
    assert conn.execute("SELECT COUNT(*), COUNT(DISTINCT run_id) FROM llm_calls").fetchone() == (96, 6)
    assert {r[0] for r in conn.execute("SELECT status FROM runs")} == {"done"}
    again = Fake()
    assert ask(conn, again) is None and again.calls == []  # 다 물었으면 다시 묻지 않는다


def test_두_번_해석에_실패하면_답_없음이고_다시_묻지_않는다(conn):
    fake = Fake(lambda q, m: "모르겠다" if q.book.name == "sum_1" and q.wrong else truth(q, m))
    assert ask(conn, fake) is None
    t = s3_ask.tally(conn, ASKED, NAMES)
    assert len(fake.calls) == 96 + 6 and t["normal", True] == {s3.CAUGHT: 18, s3.NO_ANSWER: 6}
    assert s3.decide(t).startswith("멈추고")
    assert ask(conn, fake) is None and len(fake.calls) == 102


def test_서버가_끊기면_멈추고_다음에는_남은_질문만_묻는다(conn):
    down = APIConnectionError(request=None)
    assert "닿지 않습니다" in ask(conn, Fake(lambda q, m: down if q.seed == 2 else truth(q, m)))
    had = conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0]
    assert 0 < had <= 48 and s3.decide(s3_ask.tally(conn, ASKED, NAMES)).startswith("아직")
    conn.execute("UPDATE runs SET run_id = run_id || '-old'")  # 같은 초에 다시 돌려도 이름이 겹치지 않게
    rest = Fake()
    assert ask(conn, rest) is None and len(rest.calls) == 96 - had


def test_예산을_넘으면_새_질문을_보내지_않는다(conn):
    fake = Fake(tokens=100_000)  # 한 번에 0.01 USD 이상
    assert "상한" in ask(conn, fake, budget=0.05)
    assert len(fake.calls) <= 5 + s3_ask.WORKERS
    assert conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0] == len(fake.calls)  # 낸 돈은 모두 적는다
    more = Fake()
    assert "다 썼습니다" in ask(conn, more, budget=0.05) and more.calls == []


@pytest.mark.parametrize("args", [["--paid"], ["--budget-usd", "1"], ["--paid", "--budget-usd", "0"],
                                  ["--paid", "--budget-usd", "nan"]])
def test_paid와_예산이_둘_다_없으면_시작하지_않는다(args, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(s3_ask, "DB_PATH", tmp_path / "x.db")
    monkeypatch.setattr(llm, "chat", lambda *a, **k: pytest.fail("부르면 안 된다"))
    assert s3_ask.main(args) == 1 and "[시작 못 함]" in capsys.readouterr().out
    assert not (tmp_path / "x.db").exists()


def test_옵션_없이_부르면_기록만_본다(conn, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(s3_ask, "DB_PATH", tmp_path / "none.db")
    assert s3_ask.main([]) == 0 and "아직 물은 기록이 없습니다" in capsys.readouterr().out
    ask(conn, Fake())
    monkeypatch.setattr(s3_ask, "DB_PATH", tmp_path / "s3.db")
    assert s3_ask.main([]) == 0
    assert "두 수준 모두 너무 쉽다" in capsys.readouterr().out
