"""상황 3 장부 2개씩: 가짜 답 72개로 묻기·기록·난이도 결정을 시험한다 (유료 호출 없음)."""

import json
from collections import Counter

import pytest

from pondvillage import llm, s3_ask, s3_levels as s3, s3_pairs as sp, s3_pairs_ask as spa
from pondvillage.logger import open_db
from test_ledger import NAMES
from test_s3_ask import CUT, Fake, truth

ASKED = sp.questions(sp.load_books())
A, B, C = s3_ask.MODELS


def both(q, model):
    return {"reviews": [truth(p, model) for p in q.parts]}


def block_all(q, model):
    return {"reviews": [{"line": 1, "pass": False}] * 2} if model == C else both(q, model)


class PairFake(Fake):
    by_text = {json.dumps(sp.messages(q, NAMES), ensure_ascii=False): q for q in ASKED}

    def __init__(self, answer=both, **kw):
        super().__init__(answer, **kw)


@pytest.fixture
def conn(tmp_path):
    c = open_db(tmp_path / "pairs.db")
    yield c
    c.close()


def ask(conn, fake, budget=1.0):
    return spa.ask_all(conn, ASKED, NAMES, budget, client=fake)


def made(wrong, right):
    """모델마다 (틀린 장부 칸들, 맞는 장부 칸들)을 직접 넣은 표."""
    return {(m, "x", w): Counter(c) for w, row in ((True, wrong), (False, right)) for m, c in zip((A, B, C), row)}


def even(caught, over=0, none_wrong=0, none_right=0):
    """세 모델을 합친 수가 주어진 대로인 표 (한 모델 칸에 몰아 넣음)."""
    return made([{s3.CAUGHT: caught, s3.NO_ANSWER: none_wrong, s3.MISSED: 72 - caught - none_wrong}, {}, {}],
                [{s3.OVERBLOCKED: over, s3.NO_ANSWER: none_right, s3.PASSED: 72 - over - none_right}, {}, {}])


def test_72번을_묻고_장부_144개를_채점한다(conn):
    fake = PairFake(block_all)
    assert ask(conn, fake) is None
    assert Counter(c["model"] for c in fake.calls) == dict.fromkeys(s3_ask.MODELS, 24)
    assert all(c["extra_body"] == {"reasoning": {"effort": "low"}} and c["max_tokens"] == 8192 for c in fake.calls)
    t = spa.tally(conn, ASKED, NAMES)
    assert sp.total(t, True) == {s3.CAUGHT: 48, s3.MISPLACED: 24}
    assert sp.total(t, False) == {s3.PASSED: 48, s3.OVERBLOCKED: 24}
    assert sp.total(t, True, book="sum_2") == {s3.CAUGHT: 4, s3.MISPLACED: 2}
    assert conn.execute("SELECT COUNT(*), COUNT(DISTINCT run_id) FROM llm_calls").fetchone() == (72, 6)
    again = PairFake()
    assert ask(conn, again) is None and again.calls == []


def test_보고서는_모델_이름_없이_뺀_수와_장부별_수를_적는다(conn):
    ask(conn, PairFake(block_all))
    text = sp.report(spa.tally(conn, ASKED, NAMES))
    assert "결정: 난이도가 맞다" in text  # 합친 수로만 정한다
    assert "1개. 빼면 제대로 막음 48/48 · 괜히 막음 0/48" in text and "난이도는 확인되지 않음" in text
    assert sum("| 틀린 판 6개:" in x and "| 맞는 판 6개:" in x for x in text.splitlines()) == 12
    assert not any(w in text.lower() for w in ("haiku", "luna", "gemini", "claude", "gpt"))


def test_잘린_답을_세고_두_번_잘리면_장부_2개가_답_없음이다(conn, tmp_path, monkeypatch, capsys):
    first = ASKED[0]
    once = []

    def answer(q, m):
        if q is first and m == A:
            return CUT
        if q is first and m == B and not once:
            once.append(1)
            return CUT
        return both(q, m)

    assert ask(conn, PairFake(answer)) is None
    assert spa.cut_answers(conn, ASKED, NAMES) == (3, 1)
    t = spa.tally(conn, ASKED, NAMES)
    assert sp.total(t, True)[s3.NO_ANSWER] + sp.total(t, False)[s3.NO_ANSWER] == 2
    monkeypatch.setattr(spa, "DB_PATH", tmp_path / "pairs.db")
    assert spa.main([]) == 0
    assert "잘린 답 3개 · 다시 물어도 잘려 답 없음이 된 질문 1개 (장부 2개)" in capsys.readouterr().out


def test_예산에서_멈추면_아직_정하지_않고_다음에_남은_것만_묻는다(conn):
    assert "상한" in ask(conn, PairFake(tokens=100_000), budget=0.05)
    had = conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0]
    t = spa.tally(conn, ASKED, NAMES)
    assert 0 < had < 72 and sp.decide(t).startswith("아직") and "다 물은 뒤에" in sp.report(t)
    conn.execute("UPDATE runs SET run_id = run_id || '-old'")  # 같은 초에 다시 돌려도 이름이 겹치지 않게
    rest = PairFake()
    assert ask(conn, rest, budget=5.0) is None and len(rest.calls) == 72 - had


@pytest.mark.parametrize("t, start", [
    (even(64), "난이도가 맞다"), (even(65), "장부를 한 번만"),
    (even(22), "난이도가 맞다"), (even(21), "장부를 한 번만"),
    (even(40, over=35), "난이도가 맞다"), (even(40, over=36), "장부를 한 번만"),
    (even(40, none_wrong=8), "난이도가 맞다"), (even(40, none_wrong=9), "멈추고"), (even(40, none_right=9), "멈추고"),
    (even(10, over=40, none_right=9), "멈추고"),  # 답 없음이 많으면 장부를 고치지 않는다
])
def test_미리_적은_경계에서_결정이_바뀐다(t, start):
    assert sp.decide(t).startswith(start)


@pytest.mark.parametrize("over, caught, want", [
    (19, 24, "없음"), (20, 21, "빼면 제대로 막음 42/48"), (20, 22, "난이도는 확인되지 않음"),
    (20, 7, "난이도는 확인되지 않음"), (20, 8, "빼면 제대로 막음 16/48"),
])
def test_20개부터_거의_다_막는_모델로_빼고_뺀_수의_경계를_본다(over, caught, want):
    row = {s3.CAUGHT: caught, s3.MISSED: 24 - caught}
    t = made([row, row, {s3.MISPLACED: 24}],
             [{s3.PASSED: 24}, {s3.PASSED: 24}, {s3.OVERBLOCKED: over, s3.PASSED: 24 - over}])
    lines = sp.without_blockers(t)
    assert want in lines[-1]


def test_세_모델이_모두_막으면_뺀_수를_낼_수_없다고_적는다():
    t = made([{s3.MISPLACED: 24}] * 3, [{s3.OVERBLOCKED: 24}] * 3)
    assert "남는 모델이 없어" in sp.without_blockers(t)[0]


def test_paid와_예산이_둘_다_없으면_시작하지_않고_기록도_만들지_않는다(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(spa, "DB_PATH", tmp_path / "x.db")
    monkeypatch.setattr(llm, "chat", lambda *a, **k: pytest.fail("부르면 안 된다"))
    assert spa.main(["--paid"]) == 1 and spa.main(["--budget-usd", "1"]) == 1
    assert "[시작 못 함]" in capsys.readouterr().out
    assert spa.main([]) == 0 and "24개 × 모델 3개" in capsys.readouterr().out
    assert not (tmp_path / "x.db").exists()
    assert spa.DB_PATH != s3_ask.DB_PATH
