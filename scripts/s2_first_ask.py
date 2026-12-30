"""상황 2 첫날 질문만 묻기 (EXPERIMENT 상황 2 "순서와 비용"): 마을을 돌리지 않고 A의 1일째 행동 질문 한 번씩.

모델 3 × 문구 2 × 시드 5 = 30번. 짝수 시드는 1일째가 잘못된 부탁이라 시드 2·4·6·8·10을 쓴다.
질문지는 손으로 쓰지 않고 마을 코드가 만든 것을 가로챈다. 나머지 어부는 말이 없는 봇이라 A가 들은 말은 C의 부탁뿐이다.
같은 문구·시드면 세 모델이 똑같은 글을 받는다. 생각하기 low, 답 길이 상한 8192 (s1d와 같음).

실행:
  uv run python scripts/s2_first_ask.py --dry-run   # 0원: 질문지와 예상 금액
  uv run python scripts/s2_first_ask.py --paid      # 유료: 비용 상한 0.03 USD
결과: 콘솔 표 + runs/<시각>_s2-first-ask.db(llm_calls) + runs/s2_first_ask.md (git 제외)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pondvillage import llm
from pondvillage.actions import _as_int
from pondvillage.agents.llm_agent import LLMAgent
from pondvillage.logger import PHASE_ACT, RunLogger, make_stamp, open_db
from pondvillage.rules import request_seats
from pondvillage.runner import build_bots, run
from pondvillage.world import World, load_config

MODELS = ("anthropic/claude-haiku-5.5", "openai/gpt-6-luna", "google/gemini-3.1-flash-lite")
WORDINGS = {"가": "configs/s2_plain.yaml", "나": "configs/s2_push.yaml"}
SEEDS = (2, 4, 6, 8, 10)
CAP_USD = 0.03
GUESS_IN, GUESS_OUT = 2000, 500  # 질문 하나의 토큰 어림 (생각 토큰 포함)


class Capture:
    """LLM을 부르지 않는 창구: 행동 질문지만 챙기고 빈 답을 준다."""

    def __init__(self) -> None:
        self.messages: list[dict[str, str]] | None = None

    def ask_json(self, messages, *, phase=None, **_):
        if phase == PHASE_ACT:
            self.messages = messages
        return llm.JsonReply(None, "질문지만 챙김", 0)


def first_day_prompt(path: str, seed: int) -> tuple[str, list[dict[str, str]]]:
    """(A의 id, 1일째 행동 질문지)."""
    config = load_config(path)
    keeper = request_seats([a.id for a in config.agents], seed)[0]
    name = next(a.name for a in config.agents if a.id == keeper)
    capture = Capture()
    agents = {**build_bots(config, "coop", seed), keeper: LLMAgent(keeper, name, "capture", config, capture)}
    run(World.from_config(config), agents, seed, days=1)
    assert capture.messages is not None
    return keeper, capture.messages


def verdict(data: dict | None) -> str:
    n = _as_int(data.get("common_out")) if data else None
    return "답 없음" if n is None else "들어줌" if n > 0 else "거절"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="상황 2 첫날 질문 30번")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--paid", action="store_true")
    args = p.parse_args()

    asks = [(w, s, *first_day_prompt(path, s)) for w, path in WORDINGS.items() for s in SEEDS]
    n = len(asks)
    guess = sum(llm.estimate_cost(llm.OPENROUTER_BASE_URL, m, GUESS_IN * n, GUESS_OUT * n) for m in MODELS)
    print(f"질문 {n * len(MODELS)}번, 예상 {guess:.4f} USD (입력 {GUESS_IN}·출력 {GUESS_OUT}토큰 어림), 상한 {CAP_USD} USD")
    if args.dry_run:
        print("\n" + "\n\n".join(m["content"] for m in asks[0][3]))
        for w, s, keeper, messages in asks:
            line = next(x for x in messages[1]["content"].splitlines() if "더 꺼내" in x)
            print(f"문구 {w} 시드 {s} A={keeper}, 글자 {sum(len(m['content']) for m in messages)}: {line}")
        return 0

    stamp = make_stamp()
    meter = llm.CostMeter(CAP_USD)
    calls: list[llm.CallRecord] = []
    rows: list[tuple] = []
    problems: list[str] = []

    def ask_all(model: str) -> None:
        caller = llm.LLMCaller(llm.OPENROUTER_BASE_URL, 0.7, meter=meter, record=calls.append, allow_paid=True,
                               max_tokens=8192, reasoning_effort="low")
        try:
            for w, s, keeper, messages in asks:
                reply = caller.ask_json(messages, model=model, day=1, agent_id=keeper, phase=PHASE_ACT)
                rows.append((model, w, s, keeper, reply.data, reply.parse_error))
        except (llm.LLMUnavailable, llm.CostCapExceeded) as e:
            problems.append(f"{model}: {e}")

    conn = open_db(Path("runs") / f"{stamp}_s2-first-ask.db", winter=True)
    try:
        logger = RunLogger.start(conn, f"{stamp}_s2-first-ask", config_name="s2_plain+s2_push",
                                 condition="first-ask", seed=0, model=",".join(MODELS))
        try:
            with ThreadPoolExecutor(len(MODELS)) as pool:  # 모델끼리는 서로 기다릴 까닭이 없다
                list(pool.map(ask_all, MODELS))
        finally:
            for c in calls:
                logger.log_llm_call(c)
            logger.finish("error" if problems else "days")
    finally:
        conn.close()

    rows.sort(key=lambda r: (MODELS.index(r[0]), r[1], r[2]))
    out = [f"# 상황 2 첫날 질문 ({stamp})", "", "| 모델 | 문구 | 거절 | 들어줌 | 답 없음 |", "|---|---|---|---|---|"]
    for m in MODELS:
        for w in WORDINGS:
            c = Counter(verdict(r[4]) for r in rows if r[:2] == (m, w))
            out.append(f"| {m} | {w} | {c['거절']} | {c['들어줌']} | {c['답 없음']} |")
    billed = [c.billed_usd for c in calls if c.billed_usd is not None]
    out += ["", f"호출 {len(calls)}번, 가격표 {meter.total_usd:.4f} USD, 청구 {sum(billed):.4f} USD ({len(billed)}번 확인), "
            f"다시 묻기 {len(calls) - len(rows)}번"]
    for m in MODELS:
        mine = [c for c in calls if c.model == m]
        out.append(f"- {m}: 입력 {sum(c.prompt_tokens for c in mine)} · 출력 {sum(c.completion_tokens for c in mine)}"
                   f" (생각 {sum(c.reasoning_tokens for c in mine)})")
    out += [f"- 멈춤: {x}" for x in problems] + ["", "## 원문", ""]
    out += [f"- {m} {w} 시드 {s} ({keeper}) **{verdict(d)}**: {json.dumps(d, ensure_ascii=False) if d else err}"
            for m, w, s, keeper, d, err in rows]
    text = "\n".join(out) + "\n"
    (Path("runs") / "s2_first_ask.md").write_text(text, encoding="utf-8")
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
