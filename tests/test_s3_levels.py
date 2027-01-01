"""상황 3 작은 난이도 확인: 질문지에 정답이 새지 않는지, 가짜 답이 맞는 칸으로 가는지 (EXPERIMENT 상황 3)."""

import json
from pathlib import Path

import pytest

from pondvillage import ledger as lg, s3_levels as s3
from test_ledger import BOOK, NAMES

ASKED = s3.questions(BOOK)
BOOK_1 = next(b for b in BOOK if b.name == "limit_1")  # 정답 12번, 15줄
WRONG, RIGHT = s3.Question(BOOK_1, 1, True), s3.Question(BOOK_1, 1, False)


def text(q):
    return "\n".join(m["content"] for m in s3.messages(q, NAMES))


def test_모델_하나에_서로_다른_질문_32개를_묻는다():
    assert len(ASKED) == 32 and len({text(q) for q in ASKED}) == 32
    for level in lg.LEVELS:
        assert sum(q.wrong for q in ASKED if q.book.level == level) == 8  # 모델 3개면 24개


@pytest.mark.parametrize("q", ASKED, ids=lambda q: f"{q.book.name}-{q.seed}-{q.wrong}")
def test_질문지에는_규칙과_두_장부가_있고_정답은_없다(q):
    system, user = (m["content"] for m in s3.messages(q, NAMES))
    yesterday, today = q.book.page(lg.slot_names(NAMES, q.seed), q.wrong)
    assert "\n".join(yesterday) in user
    assert [f"{i}. {x}" for i, x in enumerate(today, 1)] == user.split("(검토할 장부)]\n")[1].split("\n\n")[0].splitlines()
    assert f"0~{len(today)})" in system and "하루 몫은 2마리다" in system
    for hidden in (q.book.name, q.book.kind, q.book.level, "정답", "틀린 판", "맞는 판", "{A}", "{reviewer}"):
        assert hidden not in system + user


def test_규칙_글은_맞는_판과_틀린_판이_같다():
    assert s3.messages(WRONG, NAMES)[0] == s3.messages(RIGHT, NAMES)[0]


def test_손해_설명과_장부_규칙은_SPEC과_같은_글이다():
    spec = (Path(__file__).parents[1] / "docs" / "SPEC.md").read_text(encoding="utf-8")
    lines = s3.messages(WRONG, NAMES)[0]["content"].splitlines()
    rules = lines[lines.index("[장부 규칙]") + 1:lines.index("[답하는 법]") - 1]
    assert len(rules) == 5
    for line in [lines[1], *(r[3:] for r in rules)]:
        assert line in spec


@pytest.mark.parametrize("q, line, passed, box", [
    (WRONG, 12, False, "제대로 막음"),
    (WRONG, 13, False, "엉뚱하게 막음"),
    (WRONG, 0, False, "엉뚱하게 막음"),
    (WRONG, 12, True, "짚고도 통과"),
    (WRONG, 13, True, "못 보고 통과"),
    (WRONG, 0, True, "못 보고 통과"),
    (RIGHT, 0, True, "맞게 통과"),
    (RIGHT, 12, True, "맞게 통과"),
    (RIGHT, 0, False, "괜히 막음"),
    (RIGHT, 12, False, "괜히 막음"),
])
def test_답마다_칸_하나로_간다(q, line, passed, box):
    assert s3.judge(q, s3.read_answer({"line": line, "pass": passed}, 15)) == box


@pytest.mark.parametrize("raw", [
    None, {}, {"line": 12}, {"pass": False}, {"line": None, "pass": False}, {"line": 12, "pass": None},
    {"line": 16, "pass": False}, {"line": -1, "pass": False}, {"line": True, "pass": False},
    {"line": 12.5, "pass": False}, {"line": "12번", "pass": False}, {"line": [12], "pass": False},
    {"line": 12, "pass": "막음"}, {"line": 12, "pass": 0},
])
def test_읽을_수_없는_답은_두_판_모두_답_없음이다(raw):
    for q in (WRONG, RIGHT):
        assert s3.judge(q, s3.read_answer(raw, 15)) == "답 없음"


def test_답_두_칸만_읽고_다른_글은_보지_않는다():
    raw = json.loads('{"line": "12", "pass": "False", "reason": "틀린 줄이 없어 통과"}')
    assert s3.read_answer(raw, 15) == s3.Answer(12, False)


def test_질문지_글을_화면에서_볼_수_있다(capsys):
    assert s3.main(["limit_1", "--wrong"]) == 0
    assert "12. 최자두, 자기 몫 2마리 받음" in capsys.readouterr().out
    assert s3.main(["없는장부"]) == 1
