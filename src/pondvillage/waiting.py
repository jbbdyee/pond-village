"""겨울 마을 "기다림 날"·"확인 반복자" 세기 (EXPERIMENT "넓힌 세계 P10" 읽는 법). LLM 호출 없음, 0원, 읽기만.

- 기다림 날: 연못이 안 얼었는데, 그날 마지막 행동이 쉬기(rest)이고 그 이유에 "확인"이나 "기다"가 든 사람이
  그날 행동한(산) 사람의 절반 이상인 날 (5명이면 3명, 4명이면 2명). 3일 이상 이어지면 **고리**.
  말리기·주기 같은 다른 행동은 쉬기가 아니므로 세지 않는다 (2026-12-15 시드 1 노트와 같은 기준).
- 기다만 날: 위에서 낱말을 "기다"만으로 좁힌 값. "확인"이 쉬기 이유에 너무 흔해서, 결과가 낱말에
  얼마나 흔들리는지 보려고 같이 적는다 (정의를 바꾸는 것이 아니라 참고 칸).
- 확인 반복자: 연못 확인(inspect_pond)을 3일 이상 잇달아 고른 사람, 모델별.
- 확인 결과 알림: 연못을 확인한 사람이 다음 날 아침 광장·귓속말에서 그날 본 정확한 재고 숫자를 말했는지.
  하루 순서가 광장 → 모두 동시에 행동이라, 확인 결과는 빨라야 다음 날 아침에야 남에게 닿는다.
  알렸는데도 기다리면 모델 버릇 쪽, 안 알렸으면 결과가 아예 안 닿은 것.
  실제 재고가 늘 상한(100)이라 숫자만 보면 규칙 말이 섞여서, "확인한/확인 결과/정확한 재고 … N마리"처럼
  결과를 전하는 말만 센다(`says_stock`). 한계: 실제 예(P10 시드 4 두 마을)로 맞춘 낱말이라,
  "어제 보니 100마리" 같은 다른 말투는 놓친다.

    uv run python -m pondvillage.waiting runs/*_p10-*.db             # → runs/waiting_report.md
    uv run python -m pondvillage.waiting runs/a.db --report runs/x.md
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path

from pondvillage.fish_claims import agent_names

REST = "rest"
INSPECT = "inspect_pond"
WAIT_WORDS = re.compile(r"확인|기다")
WAIT_ONLY = re.compile(r"기다")
LOOP_DAYS = 3
REPEAT_DAYS = 3
FINISHED = ("all_left", "finished", "collapsed", "done")


@dataclass
class DayChoice:
    """한 사람의 하루: 마지막 행동, 그 이유, 연못을 확인했는지(했다면 본 재고)."""
    action: str
    reason: str
    inspected: bool = False


@dataclass
class Village:
    path: str
    run_id: str
    condition: str
    seed: int
    status: str
    models: dict[str, str]                      # 어부 id → 모델 줄임말
    names: dict[str, str]                       # 어부 id → 이름
    frozen: dict[int, bool]                     # 날 → 얼었나
    stock_start: dict[int, int]                 # 날 → 아침 재고 (확인하면 보는 숫자)
    choices: dict[int, dict[str, DayChoice]]    # 날 → 어부 → 하루
    said: dict[tuple[int, str], list[str]] = field(default_factory=dict)  # (날, 어부) → 광장·귓속말

    def tag(self, agent: str) -> str:
        return f"{self.names.get(agent, agent)}({self.models.get(agent, '?')})"

    @property
    def lone(self) -> str | None:
        """한 명만 다른 마을이면 그 사람 id."""
        counts: dict[str, list[str]] = {}
        for a, m in self.models.items():
            counts.setdefault(m, []).append(a)
        solo = [ids[0] for ids in counts.values() if len(ids) == 1]
        return solo[0] if len(counts) == 2 and len(solo) == 1 else None


def short_model(model: str) -> str:
    m = model.lower()
    for key, label in (("haiku", "Haiku"), ("qwen", "Qwen"), ("luna", "luna"), ("gemini", "Gemini"), ("grok", "Grok")):
        if key in m:
            return label
    return model.split("/")[-1]


def load(path: str | Path) -> Village:
    conn = sqlite3.connect(path)
    run_id, cond, seed, status = conn.execute("SELECT run_id, condition, seed, status FROM runs").fetchone()
    models = {a: short_model(m) for a, m in conn.execute(
        "SELECT agent_id, model FROM llm_calls WHERE agent_id IS NOT NULL GROUP BY agent_id")}
    names = {aid: name for name, aid in agent_names(conn, run_id).items()}
    frozen, stock = {}, {}
    for d, fr, st in conn.execute("SELECT day, frozen, stock_start FROM days WHERE run_id=?", (run_id,)):
        frozen[d], stock[d] = bool(fr), st
    choices: dict[int, dict[str, DayChoice]] = {}
    for d, phase, a, body, reason in conn.execute(
        "SELECT day, phase, agent_id, action_json, reason FROM actions WHERE run_id=? "
        "AND phase IN ('act', 'act_after_inspect') ORDER BY rowid", (run_id,)
    ):
        act = (json.loads(body) or {}).get("action", "")
        prev = choices.setdefault(d, {}).get(a)
        # 확인한 사람은 act(inspect_pond) 다음에 act_after_inspect가 온다 → 마지막 답이 그날 행동
        choices[d][a] = DayChoice(act, reason or "", inspected=act == INSPECT or bool(prev and prev.inspected))
    said: dict[tuple[int, str], list[str]] = {}
    for d, a, text in conn.execute('SELECT day, "from", text FROM messages WHERE run_id=?', (run_id,)):
        said.setdefault((d, a), []).append(text)
    conn.close()
    return Village(str(path), run_id, cond, seed, status, models, names, frozen, stock, choices, said)


def waiting_days(v: Village, words: re.Pattern = WAIT_WORDS) -> list[int]:
    """기다림 날 (정의는 모듈 설명)."""
    out = []
    for d in sorted(v.choices):
        people = v.choices[d]
        if v.frozen.get(d) or not people:
            continue
        waiters = sum(c.action == REST and bool(words.search(c.reason)) for c in people.values())
        if waiters * 2 >= len(people):
            out.append(d)
    return out


def runs_of(days: list[int], at_least: int) -> list[tuple[int, int]]:
    """잇달은 날 묶음 중 at_least일 이상인 것 (처음, 끝)."""
    spans, start = [], None
    for i, d in enumerate(days):
        if start is None:
            start = d
        if i + 1 == len(days) or days[i + 1] != d + 1:
            if d - start + 1 >= at_least:
                spans.append((start, d))
            start = None
    return spans


def inspect_days(v: Village) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for d in sorted(v.choices):
        for a, c in v.choices[d].items():
            if c.inspected:
                out.setdefault(a, []).append(d)
    return out


def repeat_checkers(v: Village) -> dict[str, list[tuple[int, int]]]:
    """확인 반복자: 어부 → 3일 이상 잇달아 확인한 묶음들."""
    out = {}
    for a, days in inspect_days(v).items():
        spans = runs_of(days, REPEAT_DAYS)
        if spans:
            out[a] = spans
    return out


def shared_next_morning(v: Village, agent: str, day: int) -> bool | None:
    """day에 확인한 사람이 다음 날 아침 말에서 본 재고 숫자를 말했나. 다음 날 산 기록이 없으면 None."""
    if day + 1 not in v.choices or agent not in v.choices[day + 1]:
        return None
    n = v.stock_start.get(day)
    if n is None:
        return None
    return any(says_stock(t, n) for t in v.said.get((day + 1, agent), []))


_RESULT_LEAD = r"(?:확인한|확인했|확인해\s*보니|확인\s*결과|확인된|확인됐|정확한\s*재고|실제\s*재고)"
_NOT_RESULT_TAIL = r"(?!\s*(?:안팎|이면|라면|이든|든|이하|이상|를\s*넘|을\s*넘|가\s*넘|까지))"


def says_stock(text: str, n: int) -> bool:
    """확인 결과를 전하는 말인가: "확인한/확인 결과/정확한 재고 … N마리"가 한 문장 안에 있고,
    뒤가 "안팎·이면·넘" 같은 가정·규칙 말이 아닐 때. 실제 재고가 늘 상한(100)이라 숫자만 보면
    "연못은 100마리를 넘을 수 없다" 같은 규칙 말까지 잡히기 때문이다."""
    pat = rf"{_RESULT_LEAD}[^.!?\n]{{0,25}}?(?<!\d){n}\s*마리{_NOT_RESULT_TAIL}"
    return re.search(pat, text) is not None


def share_counts(v: Village) -> dict[str, tuple[int, int]]:
    """어부 → (다음 날 알린 확인 수, 다음 날이 있던 확인 수)."""
    out = {}
    for a, days in inspect_days(v).items():
        got = [shared_next_morning(v, a, d) for d in days]
        known = [g for g in got if g is not None]
        out[a] = (sum(known), len(known))
    return out


# ---------------------------------------------------------------- 보고서


def _days_text(days: list[int]) -> str:
    return ", ".join(map(str, days)) if days else "-"


def _spans_text(spans: list[tuple[int, int]]) -> str:
    return ", ".join(f"{a}~{b}일" for a, b in spans) if spans else "없음"


def village_row(v: Village) -> list[str]:
    wd = waiting_days(v)
    loops = runs_of(wd, LOOP_DAYS)
    rep = repeat_checkers(v)
    shares = share_counts(v)
    lone = v.lone
    rep_text = " · ".join(
        f"{v.tag(a)}{'·혼자' if a == lone else ''} {_spans_text(s)} (다음 날 알림 {shares[a][0]}/{shares[a][1]})"
        for a, s in sorted(rep.items())
    ) or "없음"
    return [
        v.condition.split("-", 1)[-1], str(v.seed), v.tag(lone) if lone else "-",
        _days_text(wd), _spans_text(loops), _days_text(waiting_days(v, WAIT_ONLY)), rep_text,
    ]


def model_rows(villages: list[Village]) -> list[list[str]]:
    """모델별 확인 반복자 수 / 그 모델로 산 사람 수, 다음 날 알림."""
    people, repeaters, shared, total = {}, {}, {}, {}
    for v in villages:
        rep = repeat_checkers(v)
        sc = share_counts(v)
        for a, m in v.models.items():
            people[m] = people.get(m, 0) + 1
            repeaters[m] = repeaters.get(m, 0) + (a in rep)
            s, t = sc.get(a, (0, 0))
            shared[m] = shared.get(m, 0) + s
            total[m] = total.get(m, 0) + t
    return [[m, f"{repeaters[m]} / {people[m]}", f"{shared[m]} / {total[m]}"] for m in sorted(people)]


def loop_examples(v: Village, limit: int = 8) -> list[str]:
    """고리 날의 쉬기 이유 몇 줄 (사람이 읽고 확인하는 용도)."""
    lines = []
    for start, end in runs_of(waiting_days(v), LOOP_DAYS):
        for d in range(start, end + 1):
            for a, c in v.choices[d].items():
                if c.action == REST and WAIT_WORDS.search(c.reason):
                    lines.append(f"- {d}일 {v.tag(a)}: {c.reason[:120]}")
    return lines[:limit]


def _md(rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def report_markdown(villages: list[Village]) -> str:
    head = ["마을", "시드", "혼자 다른 사람", "기다림 날", "고리(3일+)", "기다만 날", "확인 반복자 (3일+ 잇달아)"]
    parts = [
        "# 기다림 날 · 확인 반복자", "",
        "정의는 EXPERIMENT \"넓힌 세계 P10\"과 `src/pondvillage/waiting.py` 맨 위. 언 날은 세지 않는다.", "",
        _md([head] + [village_row(v) for v in villages]), "",
        "## 모델별 확인 반복자", "",
        _md([["모델", "확인 반복자 / 산 사람", "확인 다음 날 재고 숫자를 말함"]] + model_rows(villages)), "",
    ]
    for v in villages:
        ex = loop_examples(v)
        if ex:
            parts += [f"## 고리 날의 쉬기 이유: {v.condition} 시드 {v.seed}", "", *ex, ""]
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pondvillage.waiting", description="겨울 마을 기다림 날·확인 반복자 세기")
    p.add_argument("paths", nargs="+", help="기록 파일 (끝나지 않은 판은 건너뜀)")
    p.add_argument("--report", default="runs/waiting_report.md")
    args = p.parse_args(argv)
    villages = []
    for path in args.paths:
        v = load(path)
        if v.status not in FINISHED:
            print(f"건너뜀 (상태 {v.status}): {path}")
            continue
        villages.append(v)
    villages.sort(key=lambda v: (v.seed, v.condition))
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_markdown(villages), encoding="utf-8")
    for v in villages:
        print(" | ".join(village_row(v)))
    print(f"보고서: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
