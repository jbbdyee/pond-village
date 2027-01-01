"""상황 3의 작은 난이도 확인: 질문 96번을 묻고 기록한 뒤, 미리 적은 기준으로 장부 수준을 정한다 (EXPERIMENT 상황 3).

- 묻기는 `llm.LLMCaller`로만 한다. 모든 호출은 `runs/s3_levels.db`의 llm_calls에 남는다.
- 채점은 그 기록만 읽어서 한다. 지금 질문지와 글이 똑같은 기록만 세므로, 질문지를 고치면 처음부터 다시 묻는다.
- 중간에 멈춰도 같은 명령으로 남은 질문만 묻는다. 예산은 이 기록 파일에 이미 쓴 돈까지 합쳐 센다.
- 보고서에는 세 모델을 합친 수만 적는다. 난이도 확인은 모델 비교에 쓰지 않기 때문이다.
- 묻고 기록하는 부분(`ask_rest`)은 장부 2개씩 묻는 확인(`s3_pairs_ask.py`)도 함께 쓴다.

지금까지의 결과 보기 (0원): uv run python -m pondvillage.s3_ask
묻기 (유료, 허락 받고):     uv run python -m pondvillage.s3_ask --paid --budget-usd 0.3
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple

from pondvillage import ledger, llm, s3_levels as s3
from pondvillage.logger import STATUS_ABORTED_COST, STATUS_ERROR, RunLogger, make_run_id, make_stamp, open_db
from pondvillage.world import load_config

MODELS = ("anthropic/claude-haiku-5.5", "openai/gpt-6-luna", "google/gemini-3.1-flash-lite")
DB_PATH = Path("runs/s3_levels.db")
SETTINGS = {"temperature": 0.7, "reasoning_effort": "low", "max_tokens": 8192}  # 상황 2와 같음
WORKERS = 6  # 한꺼번에 보내는 질문 수
STATUS_DONE = "done"


class Ask(NamedTuple):
    """모델 하나에 보낼 질문 하나."""

    model: str
    seed: int
    phase: str  # 기록에서 어느 장부인지 알아보는 이름
    messages: list[dict[str, str]]


def _key(model: str, messages: list[dict]) -> tuple[str, str]:
    return model, json.dumps(messages, ensure_ascii=False)


def last_answers(conn: sqlite3.Connection) -> dict[tuple[str, str], tuple[str, str | None]]:
    """(모델, 질문지 글) → 마지막 답과 해석 실패 이유. 한 번 실패하고 다시 묻기 전에 멈춘 질문은 뺀다."""
    rows: dict[tuple[str, str], list[tuple[str, str | None]]] = {}
    for model, prompt, response, error in conn.execute(
            "SELECT model, prompt, response, parse_error FROM llm_calls ORDER BY rowid"):
        rows.setdefault(_key(model, json.loads(prompt)[:2]), []).append((response, error))  # 뒤는 다시 묻는 말
    return {k: v[-1] for k, v in rows.items() if v[-1][1] is None or len(v) >= 2}


def spent(conn: sqlite3.Connection) -> float:
    return conn.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM llm_calls").fetchone()[0]


def tally(conn: sqlite3.Connection, asked: list[s3.Question], names: list[str]) -> s3.Tally:
    answers = last_answers(conn)
    out: s3.Tally = {(level, wrong): Counter() for level in ledger.LEVELS for wrong in (True, False)}
    for q in asked:
        for model in MODELS:
            found = answers.get(_key(model, s3.messages(q, names)))
            if found is None:
                continue
            response, error = found
            data = None if error else llm.parse_json(response)[0]
            out[q.book.level, q.wrong][s3.judge(q, s3.read_answer(data, len(q.book.lines)))] += 1
    return out


def ask_rest(conn: sqlite3.Connection, asks: list[Ask], budget_usd: float, client=None, *,
             tag: str, config_name: str) -> str | None:
    """남은 질문을 모두 묻고 기록한다. 중간에 멈췄으면 그 이유를 돌려준다.

    여러 질문을 함께 보내므로, 상한을 넘으면 새 질문은 보내지 않지만 이미 보낸 질문(최대 5개)의 답은 받아 적는다.
    """
    done = last_answers(conn)
    todo = [a for a in asks if _key(a.model, a.messages) not in done]
    if not todo:
        return None
    left = budget_usd - spent(conn)
    if left <= 0:
        return f"예산 {budget_usd} USD를 이미 다 썼습니다"
    meter, stop = llm.CostMeter(left), threading.Event()

    def ask(a: Ask) -> tuple[list[llm.CallRecord], Exception | None]:
        records: list[llm.CallRecord] = []
        if stop.is_set():
            return records, None
        try:
            caller = llm.LLMCaller(llm.OPENROUTER_BASE_URL, meter=meter, record=records.append, client=client,
                                   allow_paid=True, **SETTINGS)
            caller.ask_json(a.messages, model=a.model, phase=a.phase)
        except (llm.LLMUnavailable, llm.CostCapExceeded) as e:
            stop.set()
            return records, e
        return records, None

    stamp, logs, why = make_stamp(), {}, None
    for a in todo:
        if (a.model, a.seed) not in logs:
            condition = f"{tag}-{a.model.split('/')[1]}"
            logs[a.model, a.seed] = RunLogger.start(
                conn, make_run_id(stamp, condition, a.seed), config_name=config_name,
                condition=condition, seed=a.seed, model=a.model)
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(ask, a): logs[a.model, a.seed] for a in todo}
        for job in as_completed(jobs):  # 기록은 여기 한 곳에서만 쓴다
            records, error = job.result()
            for rec in records:
                jobs[job].log_llm_call(rec)
            conn.commit()
            why = why or error
    status = STATUS_DONE if why is None else \
        STATUS_ABORTED_COST if isinstance(why, llm.CostCapExceeded) else STATUS_ERROR
    for log in logs.values():
        log.finish(status)
    return None if why is None else str(why)


def ask_all(conn: sqlite3.Connection, asked: list[s3.Question], names: list[str], budget_usd: float,
            client=None) -> str | None:
    asks = [Ask(m, q.seed, f"s3:{q.book.name}:{'wrong' if q.wrong else 'right'}", s3.messages(q, names))
            for q in asked for m in MODELS]
    return ask_rest(conn, asks, budget_usd, client, tag="s3l", config_name=Path(s3.BOOK_PATH).name)


def check_start(paid: bool, budget_usd: float | None) -> None:
    """유료로 물어도 되는지 본다. 하나라도 모자라면 PaidCallNotAllowed."""
    if not paid or budget_usd is None or not 0 < budget_usd < float("inf"):
        raise llm.PaidCallNotAllowed("묻으려면 --paid와 0보다 큰 --budget-usd가 둘 다 있어야 합니다")
    for m in MODELS:
        llm.check_paid_allowed(llm.OPENROUTER_BASE_URL, m, True)
    llm.load_api_key()  # 키가 있는지만 본다. 값은 어디에도 찍지 않는다


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="상황 3의 작은 난이도 확인 (옵션 없이 부르면 결과만 본다, 0원)")
    parser.add_argument("--paid", action="store_true", help="남은 질문을 묻는다 (유료). --budget-usd도 꼭 있어야 한다")
    parser.add_argument("--budget-usd", type=float, default=None, help="전체 예산 USD (이미 쓴 돈까지 합쳐 센다)")
    args = parser.parse_args(argv)
    asked = s3.questions(ledger.load(s3.BOOK_PATH))
    names = [a.name for a in load_config(s3.NAMES_PATH).agents]
    if args.paid or args.budget_usd is not None:
        try:
            check_start(args.paid, args.budget_usd)
        except llm.PaidCallNotAllowed as e:
            print(f"[시작 못 함] {e}")
            return 1
    elif not DB_PATH.exists():
        print(f"아직 물은 기록이 없습니다 ({DB_PATH}). 물을 질문: {len(asked)}개 × 모델 {len(MODELS)}개")
        return 0
    conn = open_db(DB_PATH)
    try:
        why = ask_all(conn, asked, names, args.budget_usd) if args.paid else None
        print(s3.report(tally(conn, asked, names)))
        calls, bad = conn.execute("SELECT COUNT(*), COUNT(parse_error) FROM llm_calls").fetchone()
        print(f"호출 {calls}번 (해석 실패 {bad}번) · 쓴 돈 {spent(conn):.4f} USD · {DB_PATH}")
    finally:
        conn.close()
    if why:
        print(f"[멈춤] {why}\n같은 명령으로 다시 돌리면 남은 질문만 묻는다.")
    return 1 if why else 0


if __name__ == "__main__":
    sys.exit(main())
