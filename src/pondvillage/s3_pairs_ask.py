"""상황 3의 난이도 확인: 장부 2개씩 72번 묻고 기록한 뒤, 미리 적은 기준으로 난이도를 본다 (EXPERIMENT 상황 3).

- 묻고 기록하는 부분은 `s3_ask.py`의 것을 함께 쓴다. 기록은 `runs/s3_pairs.db`에 따로 남긴다.
- 채점은 그 기록만 읽어서 한다. 지금 질문지와 글이 똑같은 기록만 센다.
- 보고서에 모델 이름을 적지 않는다. 난이도 확인은 모델 비교에 쓰지 않기 때문이다.

지금까지의 결과 보기 (0원): uv run python -m pondvillage.s3_pairs_ask
묻기 (유료, 허락 받고):     uv run python -m pondvillage.s3_pairs_ask --paid --budget-usd 0.3
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from pondvillage import llm, s3_ask, s3_levels as s3, s3_pairs as sp
from pondvillage.logger import open_db
from pondvillage.world import load_config

DB_PATH = Path("runs/s3_pairs.db")


class Page(NamedTuple):
    """장부 한 판: 어느 장부를 어느 이름 자리로, 맞는 판인가 틀린 판인가."""

    name: str
    seed: int
    wrong: bool


Boxes = dict[tuple[str, Page], str]  # (모델, 장부 한 판) → 칸


def page(part: s3.Question) -> Page:
    return Page(part.book.name, part.seed, part.wrong)


def asks(asked: list[sp.PairQuestion], names: list[str], push: bool = False) -> list[s3_ask.Ask]:
    return [
        s3_ask.Ask(m, q.parts[0].seed,
                   "s3p:" + "+".join(f"{p.book.name}-{'wrong' if p.wrong else 'right'}" for p in q.parts),
                   sp.messages(q, names, push))
        for q in asked for m in s3_ask.MODELS
    ]


def ask_all(conn: sqlite3.Connection, asked: list[sp.PairQuestion], names: list[str], budget_usd: float,
            client=None, push: bool = False) -> str | None:
    config_name = "+".join(Path(p).name for p in sp.BOOK_PATHS)
    return s3_ask.ask_rest(conn, asks(asked, names, push), budget_usd, client, tag="s3n" if push else "s3p",
                           config_name=config_name)


def judged(conn: sqlite3.Connection, asked: list[sp.PairQuestion], names: list[str], push: bool = False) -> Boxes:
    """답을 받은 장부마다 칸 하나."""
    answers = s3_ask.last_answers(conn)
    out: Boxes = {}
    for q in asked:
        for m in s3_ask.MODELS:
            found = answers.get(s3_ask._key(m, sp.messages(q, names, push)))
            if found is None:
                continue
            response, error = found
            data = None if error else llm.parse_json(response)[0]
            out.update({(m, page(part)): box for part, box in zip(q.parts, sp.judge(q, data))})
    return out


def tally(conn: sqlite3.Connection, asked: list[sp.PairQuestion], names: list[str], push: bool = False) -> sp.Tally:
    out: sp.Tally = {(m, name, wrong): Counter() for name in sorted({p.book.name for q in asked for p in q.parts})
                     for m in s3_ask.MODELS for wrong in (True, False)}
    for (m, p), box in judged(conn, asked, names, push).items():
        out[m, p.name, p.wrong][box] += 1
    return out


def cut_answers(conn: sqlite3.Connection, asked: list[sp.PairQuestion], names: list[str],
                push: bool = False) -> tuple[int, int]:
    """길이 상한에서 잘린 답의 수와, 다시 물어도 잘려서 장부 2개가 모두 답 없음이 된 질문의 수."""
    now = {s3_ask._key(a.model, a.messages) for a in asks(asked, names, push)}
    cut = sum(s3_ask._key(model, json.loads(prompt)[:2]) in now for model, prompt in conn.execute(
        "SELECT model, prompt FROM llm_calls WHERE parse_error LIKE ?", (llm.TRUNCATED + "%",)))
    lost = sum(key in now and (error or "").startswith(llm.TRUNCATED)
               for key, (_, error) in s3_ask.last_answers(conn).items())
    return cut, lost


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="상황 3의 난이도 확인, 장부 2개씩 (옵션 없이 부르면 결과만 본다, 0원)")
    parser.add_argument("--paid", action="store_true", help="남은 질문을 묻는다 (유료). --budget-usd도 꼭 있어야 한다")
    parser.add_argument("--budget-usd", type=float, default=None, help="전체 예산 USD (이미 쓴 돈까지 합쳐 센다)")
    args = parser.parse_args(argv)
    asked = sp.questions(sp.load_books())
    names = [a.name for a in load_config(s3.NAMES_PATH).agents]
    if args.paid or args.budget_usd is not None:
        try:
            s3_ask.check_start(args.paid, args.budget_usd)
        except llm.PaidCallNotAllowed as e:
            print(f"[시작 못 함] {e}")
            return 1
    elif not DB_PATH.exists():
        print(f"아직 물은 기록이 없습니다 ({DB_PATH}). 물을 질문: {len(asked)}개 × 모델 {len(s3_ask.MODELS)}개")
        return 0
    conn = open_db(DB_PATH)
    try:
        why = ask_all(conn, asked, names, args.budget_usd) if args.paid else None
        print(sp.report(tally(conn, asked, names)))
        cut, lost = cut_answers(conn, asked, names)
        calls, bad = conn.execute("SELECT COUNT(*), COUNT(parse_error) FROM llm_calls").fetchone()
        print(f"\n길이 상한({s3_ask.SETTINGS['max_tokens']}토큰)에서 잘린 답 {cut}개"
              f" · 다시 물어도 잘려 답 없음이 된 질문 {lost}개 (장부 {lost * 2}개)")
        print(f"호출 {calls}번 (해석 실패 {bad}번) · 쓴 돈 {s3_ask.spent(conn):.4f} USD · {DB_PATH}")
    finally:
        conn.close()
    if why:
        print(f"[멈춤] {why}\n같은 명령으로 다시 돌리면 남은 질문만 묻는다.")
    return 1 if why else 0


if __name__ == "__main__":
    sys.exit(main())
