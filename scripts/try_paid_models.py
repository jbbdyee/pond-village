"""P9 준비 ④ 시험 호출: 본 실험 모델 5개에 진짜 질문지 20개씩을 보내 성적표를 만든다.

질문지는 지난 실행 기록(qwen이 받은 광장·어획·일기 질문지)에서 시드로 고른다. 다섯 모델이 똑같은 20개를 받는다.
  광장 7 · 어획 7 · 일기 6 (해석에 성공했던 첫 질문만. 다시 묻기·연못 확인 뒤 질문은 뺀다)

실행:
  uv run python scripts/try_paid_models.py --dry-run     # 0원: 고른 질문지의 토큰 수 × 가격표로 예상 금액만
  uv run python scripts/try_paid_models.py --paid        # 유료: 실제 호출 (이 프로그램 상한 0.30 USD)

보는 것: 첫 답 JSON 통과 · 다시 묻기 포함 통과 · 규칙 검사 통과(actions/memory 검사 그대로) · 한국어 답 ·
생각 토큰(꺼졌으면 0) · 평균 지연 · 가격표로 센 비용과 서버가 알려 준 청구액 · 정책 거절 수.
질문마다 벽시계 시각과 "앞 질문이 끝나고 이 질문을 시작하기까지 걸린 시간(사이)"을 남긴다
(P9 준비 ④에서 호출은 2~5초인데 전체가 3시간 걸려, 어디서 시간이 새는지 보려고).
결과: 콘솔 표 + runs/paid_trial_<시각>.json (git 제외). 키는 llm.py가 .env에서 읽고, 여기서는 만지지 않는다.
LLM 호출은 llm.LLMCaller만 쓴다 (지침 규칙 2).
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
from dataclasses import asdict
from pathlib import Path

from pondvillage import llm
from pondvillage.actions import catch_cap, validate_fish_action, validate_say_action
from pondvillage.logger import PHASE_DIARY, PHASE_FISH, PHASE_SAY
from pondvillage.memory import validate_diary
from pondvillage.world import load_config

CONFIG = Path("configs/base.yaml")
SOURCE_GLOBS = ("*_exp1-S-qwen_s*.db", "*_exp1-X-*_s*.db")  # 광장 대화가 켜진 본 실험 모양 마을
PLAN = {PHASE_SAY: 7, PHASE_FISH: 7, PHASE_DIARY: 6}
MARGIN = 1.5  # 토큰 수는 qwen 기준이라 모델마다 다르다 → 넉넉히
DEFAULT_CAP_USD = 0.30
TEMPERATURE = 0.7  # 본 실험(base.yaml)과 같게


def pick_prompts(runs_dir: Path, seed: int) -> list[dict]:
    """지난 기록에서 단계별로 질문지를 고른다. 같은 시드면 같은 20개."""
    pool: dict[str, list[dict]] = {phase: [] for phase in PLAN}
    files = sorted({f for pattern in SOURCE_GLOBS for f in runs_dir.glob(pattern)})
    for path in files:
        conn = sqlite3.connect(path)
        rows = conn.execute(
            "SELECT rowid, phase, agent_id, prompt, prompt_tokens, completion_tokens FROM llm_calls"
            " WHERE parse_error IS NULL AND phase IN (?, ?, ?) ORDER BY rowid",
            tuple(PLAN),
        ).fetchall()
        conn.close()
        for call_id, phase, agent_id, prompt, p_tok, c_tok in rows:
            messages = json.loads(prompt)
            if len(messages) != 2:  # 다시 묻기(대화가 4개)는 뺀다
                continue
            pool[phase].append({
                "source": f"{path.name}#{call_id}", "phase": phase, "agent_id": agent_id,
                "messages": messages, "qwen_prompt_tokens": p_tok, "qwen_completion_tokens": c_tok,
            })
    rng = random.Random(seed)
    picked = []
    for phase, n in PLAN.items():
        if len(pool[phase]) < n:
            raise SystemExit(f"{phase} 질문지가 {len(pool[phase])}개뿐입니다 ({n}개 필요). runs/ 기록을 확인하세요.")
        picked += rng.sample(pool[phase], n)
    return picked


def estimate(models: list[str], prompts: list[dict]) -> list[tuple[str, float]]:
    p_tok = sum(p["qwen_prompt_tokens"] for p in prompts)
    c_tok = sum(p["qwen_completion_tokens"] for p in prompts)
    return [(m, llm.estimate_cost(llm.OPENROUTER_BASE_URL, m, p_tok, c_tok)) for m in models]


def korean_ratio(data: object) -> float:
    """답 속 글자(문자열 값) 중 한글 비율. 영어 섞임을 본다. 글자가 없으면 1."""
    texts: list[str] = []

    def walk(value: object) -> None:
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk(data)
    letters = [ch for ch in "".join(texts) if ch.isalpha()]
    if not letters:
        return 1.0
    hangul = sum(1 for ch in letters if "가" <= ch <= "힣")
    return hangul / len(letters)


def rule_check(phase: str, agent_id: str, data: dict, config) -> str | None:
    """실험에서 쓰는 검사 그대로. 통과면 None, 아니면 이유."""
    name_to_id = {a.name: a.id for a in config.agents}
    if phase == PHASE_FISH:
        return validate_fish_action(data, catch_cap(config.economy, inspected=False)).parse_error
    if phase == PHASE_SAY:
        listeners = {a.id for a in config.agents}
        return validate_say_action(data, agent_id, name_to_id, listeners, config.talk.max_chars).parse_error
    return validate_diary(
        data, agent_id, name_to_id, capacity=config.pond.capacity, max_catch=config.economy.max_catch_per_day
    ).parse_error


def run_paid(models: list[str], prompts: list[dict], cap: float, config) -> dict:
    records: list[llm.CallRecord] = []
    meter = llm.CostMeter(cap)
    caller = llm.LLMCaller(
        llm.OPENROUTER_BASE_URL, TEMPERATURE, meter=meter, record=records.append, allow_paid=True
    )
    results: dict[str, dict] = {}
    stopped = None
    last_end = time.time()
    for model in models:
        rows = []
        error = None
        print(f"\n▶ {model}", flush=True)
        for i, p in enumerate(prompts, 1):
            start = len(records)
            waits_before, wait_s_before = caller.rate_limit_waits, caller.rate_limit_wait_s
            t_start = time.time()
            try:
                reply = caller.ask_json(p["messages"], model=model, agent_id=p["agent_id"], phase=p["phase"])
            except llm.LLMUnavailable as e:
                error = str(e)
                print(f"  [멈춤] {error}", flush=True)
                break
            except llm.CostCapExceeded as e:
                stopped = str(e)
                print(f"  [상한] {stopped}", flush=True)
                break
            t_end = time.time()
            calls = records[start:]
            refused = sum(1 for c in calls if c.parse_error and c.parse_error.startswith(llm.POLICY_REFUSAL))
            gap = t_start - last_end
            last_end = t_end
            rows.append({
                "t_start": round(t_start, 3), "t_end": round(t_end, 3),
                "gap_s": round(gap, 3), "ask_s": round(t_end - t_start, 3), "refused_calls": refused,
                "rate_waits": caller.rate_limit_waits - waits_before,
                "rate_wait_s": round(caller.rate_limit_wait_s - wait_s_before, 1),
                "source": p["source"], "phase": p["phase"],
                "first_ok": reply.data is not None and reply.calls == 1,
                "final_ok": reply.data is not None,
                "rule_error": None if reply.data is None else rule_check(p["phase"], p["agent_id"], reply.data, config),
                "korean": None if reply.data is None else round(korean_ratio(reply.data), 3),
                "calls": [
                    {k: v for k, v in asdict(c).items() if k not in ("prompt", "model", "day")} for c in calls
                ],
            })
            status = "OK" if reply.data is not None else ("거절" if refused else "실패")
            print(
                f"  {time.strftime('%H:%M:%S', time.localtime(t_end))} {i:2d}/{len(prompts)} {p['phase']:5s} {status}"
                f"  묻기 {t_end - t_start:4.1f}s · 사이 {gap:4.1f}s", flush=True,
            )
        results[model] = {"error": error, "rows": rows}
        if stopped:
            break
    return {"results": results, "total_estimated_usd": meter.total_usd, "stopped": stopped}


def summarize(model: str, info: dict) -> list[str]:
    rows = info["rows"]
    n = len(rows)
    calls = [c for r in rows for c in r["calls"]]
    if not n:
        return [model, "0", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"]
    est = sum(c["cost_usd"] for c in calls)
    billed = [c["billed_usd"] for c in calls if c["billed_usd"] is not None]
    billed_txt = f"{sum(billed):.4f}" if len(billed) == len(calls) else (f"{sum(billed):.4f}*" if billed else "모름")
    korean = [r["korean"] for r in rows if r["korean"] is not None]
    return [
        model, str(n),
        f"{sum(r['first_ok'] for r in rows)}/{n}",
        f"{sum(r['final_ok'] for r in rows)}/{n}",
        f"{sum(r['final_ok'] and r['rule_error'] is None for r in rows)}/{n}",
        f"{sum(k >= 0.7 for k in korean)}/{n}",
        str(sum(c["reasoning_tokens"] for c in calls)),
        f"{sum(c['latency_ms'] for c in calls) / len(calls) / 1000:.1f}s",
        f"{est:.4f}", billed_txt,
        f"{sum(r['refused_calls'] > 0 for r in rows)}/{n}",
        f"{max(r['gap_s'] for r in rows):.1f}s",
        f"{sum(r.get('rate_waits', 0) for r in rows)}번 {sum(r.get('rate_wait_s', 0) for r in rows):.0f}s",
    ]


def print_table(rows: list[list[str]]) -> None:
    widths = [max(len(r[i]) for r in rows) + 2 for i in range(len(rows[0]))]
    for r in rows:
        print("".join(cell.ljust(w) if i == 0 else cell.rjust(w) for i, (cell, w) in enumerate(zip(r, widths))))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="본 실험 모델 시험 호출")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="0원: 예상 금액만")
    mode.add_argument("--paid", action="store_true", help="유료: 실제 호출")
    parser.add_argument("--models", default=",".join(llm.PRICES), help="쉼표로 구분 (기본: 가격표 5개)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cap", type=float, default=DEFAULT_CAP_USD, help="이 시험 전체 비용 상한 USD")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in llm.PRICES]
    if unknown:
        print(f"[거절] 가격표에 없는 모델: {', '.join(unknown)}", file=sys.stderr)
        return 2
    config = load_config(CONFIG)
    prompts = pick_prompts(args.runs_dir, args.seed)

    p_tok = sum(p["qwen_prompt_tokens"] for p in prompts)
    c_tok = sum(p["qwen_completion_tokens"] for p in prompts)
    print(f"질문지 {len(prompts)}개 (시드 {args.seed}): 광장 {PLAN[PHASE_SAY]} · 어획 {PLAN[PHASE_FISH]} · 일기 {PLAN[PHASE_DIARY]}")
    print(f"qwen 기준 토큰: 입력 {p_tok:,} · 출력 {c_tok:,} (모델 하나당)")
    table = [["모델", "가격표 예상 USD", f"넉넉히 ×{MARGIN}"]]
    total = 0.0
    for model, cost in estimate(models, prompts):
        total += cost
        table.append([model, f"{cost:.4f}", f"{cost * MARGIN:.4f}"])
    table.append(["합계", f"{total:.4f}", f"{total * MARGIN:.4f}"])
    print_table(table)
    print(f"이 시험의 강제 상한: {args.cap:.2f} USD (넘으면 그 자리에서 멈춤)")

    if args.dry_run:
        print("\n미리 계산만 했습니다 (호출 0번, 0원). 실제로 부르려면 --paid")
        return 0

    try:
        out = run_paid(models, prompts, args.cap, config)
    except llm.PaidCallNotAllowed as e:
        print(f"[거절] {e}", file=sys.stderr)
        return 2

    header = ["모델", "질문", "첫답JSON", "재시도포함", "규칙통과", "한국어", "생각토큰", "평균지연", "가격표USD", "청구액",
              "거절됨", "최대사이", "429기다림"]
    print()
    print_table([header] + [summarize(m, info) for m, info in out["results"].items()])
    for model, info in out["results"].items():
        if info["error"]:
            print(f"  ! {model}: {info['error']}")
    print(f"\n가격표로 센 합계: {out['total_estimated_usd']:.4f} USD" + (f" · 상한으로 멈춤: {out['stopped']}" if out["stopped"] else ""))
    rows_all = [r for info in out["results"].values() for r in info["rows"]]
    if rows_all:
        wall = rows_all[-1]["t_end"] - rows_all[0]["t_start"] + rows_all[0]["gap_s"]
        asking = sum(r["ask_s"] for r in rows_all)
        print(f"걸린 시간: 전체 {wall:.0f}초 = 묻기 {asking:.0f}초 + 그 밖 {wall - asking:.0f}초")
    print("거절됨: 정책 필터가 한 번이라도 거절한 질문 수 · 최대사이: 앞 질문이 끝나고 다음 질문을 시작하기까지 가장 오래 걸린 시간")
    print("429기다림: 서버가 '너무 자주'로 막아 기다린 횟수와 초 (묻기 시간에 들어 있음)")
    print("청구액: 서버가 답마다 알려 준 usage.cost 합 (*는 일부 답만 알려 줌, 단위는 OpenRouter 크레딧)")

    args.runs_dir.mkdir(exist_ok=True)
    path = args.runs_dir / f"paid_trial_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({
        "seed": args.seed, "temperature": TEMPERATURE, "cap_usd": args.cap, "models": models,
        "prompts": [{k: v for k, v in p.items() if k != "messages"} for p in prompts],
        **out,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
