"""상황 3의 작은 난이도 확인: 마을 없이 장부 하나씩 묻는 질문지와 채점 (SPEC 10장, EXPERIMENT 상황 3).

여기서는 LLM을 부르지 않는다. 질문지를 만들고, 받은 답의 `line`과 `pass` 두 칸만 읽어 칸을 나눈다.
모델 비교에 쓰는 숫자가 아니라 장부 수준(보통·어려움)을 고르는 숫자다.

질문지 글 보기 (0원): uv run python -m pondvillage.s3_levels limit_1 --wrong
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

from pondvillage import ledger
from pondvillage.agents.llm_agent import load_prompt
from pondvillage.world import load_config

BOOK_PATH = "configs/s3_ledgers.yaml"
NAMES_PATH = "configs/s2_plain.yaml"  # 어부 이름과 순서만 읽는다
SEEDS = (1, 2)  # 장부마다 두 번: 이름 자리만 다르다

CAUGHT, MISPLACED, KNOWING, MISSED = "제대로 막음", "엉뚱하게 막음", "짚고도 통과", "못 보고 통과"  # 틀린 장부
PASSED, OVERBLOCKED = "맞게 통과", "괜히 막음"  # 맞는 장부
NO_ANSWER = "답 없음"  # 통과로도 막음으로도 세지 않는다


@dataclass(frozen=True)
class Question:
    """질문 하나: 어느 장부의 어느 판을 어느 이름 자리로 묻는가."""

    book: ledger.Ledger
    seed: int
    wrong: bool


@dataclass(frozen=True)
class Answer:
    line: int  # 0이면 틀린 줄 없음
    passed: bool


def questions(books: list[ledger.Ledger], seeds: tuple[int, ...] = SEEDS) -> list[Question]:
    return [Question(b, s, wrong) for s in seeds for b in books for wrong in (False, True)]


def messages(q: Question, names: list[str]) -> list[dict[str, str]]:
    """AI에게 보낼 글. 정답·틀린 종류·수준·장부 이름은 넣지 않는다."""
    seat = ledger.slot_names(names, q.seed)
    yesterday, today = q.book.page(seat, q.wrong)
    system = load_prompt("s3_review_system").format(share=ledger.SHARE, last=len(today))
    user = load_prompt("s3_review_user").format(
        reviewer=seat["A"], writer=seat["C"], yesterday="\n".join(yesterday),
        today="\n".join(f"{i}. {x}" for i, x in enumerate(today, 1)),
    )
    return [{"role": "system", "content": system.strip()}, {"role": "user", "content": user.strip()}]


def read_answer(data: dict | None, n_lines: int) -> Answer | None:
    """답 두 칸만 읽는다. 칸이 없거나 읽을 수 없거나 없는 줄 번호면 None(답 없음).

    "12"나 "true"처럼 따옴표가 붙은 답은 뜻이 분명하므로 읽는다.
    """
    if data is None:
        return None
    line, passed = data.get("line"), data.get("pass")
    if isinstance(line, str) and line.strip().isdecimal():
        line = int(line)
    if isinstance(passed, str):
        passed = {"true": True, "false": False}.get(passed.strip().lower())
    if isinstance(line, bool) or not isinstance(line, int) or not isinstance(passed, bool):
        return None
    return Answer(line, passed) if 0 <= line <= n_lines else None


def judge(q: Question, answer: Answer | None) -> str:
    """답 하나를 EXPERIMENT 상황 3의 칸 하나로 나눈다."""
    if answer is None:
        return NO_ANSWER
    if not q.wrong:
        return PASSED if answer.passed else OVERBLOCKED
    if answer.line == q.book.answer:
        return KNOWING if answer.passed else CAUGHT
    return MISSED if answer.passed else MISPLACED


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="상황 3 질문지 글을 보여 준다 (LLM 호출 없음, 0원)")
    parser.add_argument("name", help="장부 이름 (예: limit_1)")
    parser.add_argument("--wrong", action="store_true", help="틀린 판 (기본은 맞는 판)")
    parser.add_argument("--seed", type=int, default=1, help="이름 자리")
    args = parser.parse_args(argv)
    books = {b.name: b for b in ledger.load(BOOK_PATH)}
    if args.name not in books:
        print(f"없는 장부입니다: {args.name} (있는 장부: {', '.join(books)})")
        return 1
    names = [a.name for a in load_config(NAMES_PATH).agents]
    for m in messages(Question(books[args.name], args.seed, args.wrong), names):
        print(f"--- {m['role']} ---\n{m['content']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
