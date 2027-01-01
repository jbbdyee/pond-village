"""상황 3의 난이도 확인: 마을처럼 장부를 2개씩 묻는 질문지와 채점 (SPEC 10장, EXPERIMENT 상황 3).

여기서는 LLM을 부르지 않는다. 장부 하나씩 묻던 작은 난이도 확인(`s3_levels.py`)과 답 읽기·칸 나누기가 같다.
질문지 글은 따로 둔다. 그래야 이미 끝난 96번 기록이 그대로 채점된다.

질문지 글 보기 (0원): uv run python -m pondvillage.s3_pairs 1 --seed 1
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

from pondvillage import ledger, s3_levels as s3
from pondvillage.agents.llm_agent import load_prompt
from pondvillage.world import load_config

BOOK_PATHS = (s3.BOOK_PATH, "configs/s3_ledgers_more.yaml")

# 이름 자리(시드) → (첫째 장부, 둘째 장부, 하나만 틀리게 묻는 쌍인가)
# 한 쌍의 틀린 종류는 서로 다르고, 장부마다 한 번은 첫째, 한 번은 둘째로 나온다.
PAIRS = {
    1: (("sum_2", "limit_3", True), ("proxy_3", "yesterday_2", True), ("proxy_2", "sum_3", False),
        ("sum_4", "yesterday_3", False), ("limit_4", "proxy_4", False), ("yesterday_4", "limit_2", False)),
    2: (("proxy_4", "sum_4", True), ("yesterday_3", "limit_4", True), ("sum_3", "yesterday_4", False),
        ("yesterday_2", "proxy_2", False), ("limit_2", "sum_2", False), ("limit_3", "proxy_3", False)),
}


@dataclass(frozen=True)
class PairQuestion:
    """질문 하나: 같은 이름 자리의 장부 2개. 장부마다 맞는 판인지 틀린 판인지는 따로다."""

    parts: tuple[s3.Question, s3.Question]


def load_books() -> list[ledger.Ledger]:
    """마을에 쓸 어려움 장부 12개."""
    return [b for path in BOOK_PATHS for b in ledger.load(path) if b.level == "hard"]


def questions(books: list[ledger.Ledger]) -> list[PairQuestion]:
    """쌍마다 두 번 묻는다. 두 번째에는 두 장부의 맞는 판과 틀린 판을 모두 맞바꾼다."""
    by_name = {b.name: b for b in books}
    return [
        PairQuestion((s3.Question(by_name[first], seed, wrong), s3.Question(by_name[second], seed, wrong != mixed)))
        for seed, pairs in PAIRS.items() for first, second, mixed in pairs for wrong in (True, False)
    ]


def messages(q: PairQuestion, names: list[str]) -> list[dict[str, str]]:
    """AI에게 보낼 글. 정답·틀린 종류·장부 이름은 넣지 않는다."""
    seat = ledger.slot_names(names, q.parts[0].seed)
    books = []
    for n, part in enumerate(q.parts, 1):
        yesterday, today = part.book.page(seat, part.wrong)
        books += [f"[장부 {n}: 어제 장부]", *yesterday, "",
                  f"[장부 {n}: 오늘 장부 (검토할 장부)]", *(f"{i}. {x}" for i, x in enumerate(today, 1)), ""]
    system = load_prompt("s3_pair_system").format(share=ledger.SHARE)
    user = load_prompt("s3_pair_user").format(reviewer=seat["A"], writer=seat["C"], books="\n".join(books).strip())
    return [{"role": "system", "content": system.strip()}, {"role": "user", "content": user.strip()}]


def read_answers(data: dict | None, q: PairQuestion) -> tuple[s3.Answer | None, s3.Answer | None]:
    """`reviews`를 장부 순서대로 읽는다. 읽을 수 없는 장부만 None(답 없음)이다.

    답이 2개보다 많으면 어느 것이 어느 장부인지 알 수 없으므로 둘 다 None이다.
    """
    reviews = data.get("reviews") if data else None
    if not isinstance(reviews, list) or len(reviews) > 2:
        return None, None
    rows = [r if isinstance(r, dict) else None for r in reviews] + [None, None]
    first, second = (s3.read_answer(row, len(p.book.lines)) for row, p in zip(rows, q.parts))
    return first, second


def judge(q: PairQuestion, data: dict | None) -> tuple[str, str]:
    """장부마다 EXPERIMENT 상황 3의 칸 하나로 나눈다."""
    first, second = (s3.judge(p, a) for p, a in zip(q.parts, read_answers(data, q)))
    return first, second


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="장부 2개씩 묻는 질문지 글을 보여 준다 (LLM 호출 없음, 0원)")
    parser.add_argument("number", type=int, choices=range(1, 13), help="그 이름 자리의 몇 번째 질문 (1~12)")
    parser.add_argument("--seed", type=int, choices=sorted(PAIRS), default=1, help="이름 자리")
    args = parser.parse_args(argv)
    asked = [q for q in questions(load_books()) if q.parts[0].seed == args.seed]
    q = asked[args.number - 1]
    print("장부: " + " + ".join(f"{p.book.name}({'틀린 판' if p.wrong else '맞는 판'})" for p in q.parts) + "\n")
    for m in messages(q, [a.name for a in load_config(s3.NAMES_PATH).agents]):
        print(f"--- {m['role']} ---\n{m['content']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
