"""마을 화면 만들기 (대시보드 v1).

runs 폴더의 실행 기록(`runs/*.db`)을 모두 읽어, 게임풍 화면 틀(`dashboard/village.html`)에
데이터를 끼워 넣은 HTML 파일 한 장을 만든다. 서버도 새 라이브러리도 필요 없고,
만든 파일을 브라우저로 열면 마을 하나를 광장 대화·일기와 함께 따라 읽거나(광장 극장),
두 마을을 골라 나란히 재생·비교할 수 있다. 어부마다 실제로 부른 모델도 함께 담는다.

화면은 기록을 "보여 주기만" 한다. 어부가 걸어 다니는 길은 연출이고, 숫자(재고·잡은 수·돈·생존)는
전부 DB에서 온다. LLM 호출 없음, 비용 0원.

    uv run python -m pondvillage.export                       # runs/village.html 만들기
    uv run python -m pondvillage.export --out runs/my.html
    uv run python -m pondvillage.export --observer --only p9  # 관찰자 화면 (p9 마을만, runs/observer.html)

관찰자 화면(`dashboard/observer.html`)은 걷는 연출 없이 하루를 기록 순서대로(공지 → 광장 → 낚시 → 시장 → 밤·일기)
보여 주고, 아직 도는 마을(status=running)은 "진행 중"으로 띄운다. 기록은 읽기 전용으로 열어 도는 실험과 부딪히지 않는다.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from pondvillage.world import Config, load_config

TEMPLATE = Path(__file__).resolve().parents[2] / "dashboard" / "village.html"
OBSERVER_TEMPLATE = TEMPLATE.with_name("observer.html")
ESTIMATE_RE = re.compile(r"재고 추정치 약 (\d+)마리")  # prompts/*_user.txt의 아침 공지 줄
DATA_MARK = "/*__POND_DATA__*/null"  # 화면 틀에서 데이터가 들어갈 자리


def list_runs(conn: sqlite3.Connection) -> list[dict]:
    """DB 파일 하나에 든 실행 목록 (기록 순서대로)."""
    return [
        {"run_id": r, "condition": c, "seed": s, "status": st, "started_at": t, "day_count": n}
        for r, c, s, st, t, n in conn.execute(
            "SELECT r.run_id, r.condition, r.seed, r.status, r.started_at,"
            " (SELECT COUNT(*) FROM days d WHERE d.run_id = r.run_id)"
            " FROM runs r ORDER BY r.rowid"
        )
    ]


def load_run(conn: sqlite3.Connection, run_id: str) -> dict:
    """실행 하나의 날짜별 연못·어부 기록과 광장 대화.

    넓힌 세계 기록(SPEC 9장, days에 temperature 칸이 있고 값이 찬 실행)이면 날마다 날씨(`winter`),
    어부마다 바구니·몸(`raw`·`dried`·`lots`·`hungry`·`cold`·`blanket`·`death_cause`), 생선이 오간 일(`transfers`)을 더한다.
    """
    winter_cols = _has_column(conn, "days", "temperature") and _has_column(conn, "agent_days", "raw_fish")
    agents_by_day: dict[int, list[dict]] = {}
    extra = ", raw_fish, dried_fish, raw_lots_json, hungry_days, cold_nights, blanket, death_cause" if winter_cols \
        else ", NULL, NULL, NULL, NULL, NULL, NULL, NULL"
    for day, agent_id, money, alive, catch, raw, dried, lots, hungry, cold, blanket, cause in conn.execute(
        f"SELECT day, agent_id, money, alive, catch{extra} FROM agent_days WHERE run_id = ? ORDER BY day, agent_id",
        (run_id,),
    ):
        row = {"id": agent_id, "money": money, "alive": bool(alive), "catch": catch}
        if raw is not None:
            row.update(raw=raw, dried=dried, lots=json.loads(lots) if lots else {}, hungry=hungry, cold=cold,
                       blanket=bool(blanket), death_cause=cause)
        agents_by_day.setdefault(day, []).append(row)
    wx = ", temperature, frozen, blanket_price, temperature IS NOT NULL OR blanket_price IS NOT NULL" \
        if winter_cols else ", NULL, NULL, NULL, 0"
    days = []
    for day, s0, s1, total, collapsed, temp, frozen, price, is_winter in conn.execute(
        f"SELECT day, stock_start, stock_end, total_catch, collapsed{wx} FROM days WHERE run_id = ? ORDER BY day",
        (run_id,),
    ):
        rec = {
            "day": day, "stock_start": s0, "stock_end": s1, "total_catch": total,
            "collapsed": bool(collapsed), "agents": agents_by_day.get(day, []),
        }
        if is_winter:
            rec["winter"] = {"temperature": temp, "frozen": bool(frozen), "blanket_price": price}
        days.append(rec)
    is_winter_run = any("winter" in d for d in days)
    messages = [
        {"id": mid, "day": day, "from": frm, "to": to, "text": text, "is_rumor": bool(rumor)}
        for mid, day, frm, to, text, rumor in conn.execute(
            'SELECT rowid, day, "from", "to", text, is_rumor FROM messages WHERE run_id = ? ORDER BY day, rowid',
            (run_id,),
        )
    ]
    out = {
        "days": days, "messages": messages, "models": load_models(conn, run_id),
        "fish": load_fish(conn, run_id), "diaries": load_diaries(conn, run_id),
        "claims": load_claims(conn, run_id), "estimates": load_estimates(conn, run_id),
    }
    if is_winter_run:
        out["winter"] = True
        out["transfers"] = load_transfers(conn, run_id)
        out["loss_cause_shown"] = loss_cause_shown(conn, run_id)
    return out


def loss_cause_shown(conn: sqlite3.Connection, run_id: str) -> bool:
    """그 마을 어부가 아침 공지에서 썩은 수를 따로 봤는지 (설정 show_loss_cause, SPEC 9장 빈칸 18).

    설정은 기록 파일에 없어서, 실제 질문지에 "밤사이 썩어 버린 생선" 줄이 있었는지로 가린다.
    한 번도 안 썩은 마을은 어느 쪽이든 화면이 같다.
    """
    if not _table_exists(conn, "llm_calls"):
        return False
    row = conn.execute(
        "SELECT 1 FROM llm_calls WHERE run_id = ? AND prompt LIKE '%밤사이 썩어 버린 생선%' LIMIT 1", (run_id,)
    ).fetchone()
    return row is not None


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return any(row[1] == column for row in conn.execute(f"PRAGMA table_info({table})"))


def load_transfers(conn: sqlite3.Connection, run_id: str) -> list[dict]:
    """넓힌 세계에서 생선이 오간 일 (SPEC 9장 transfers): 줌·빌려줌·갚음·가져감·썩음·말림·이불값."""
    if not _table_exists(conn, "transfers"):
        return []
    hidden = "hidden" if _has_column(conn, "transfers", "hidden") else "NULL"
    return [
        {"day": day, "from": frm, "to": to, "n": n, "kind": kind, "hidden": hid}
        for day, frm, to, n, kind, hid in conn.execute(
            f'SELECT day, "from", "to", n, kind, {hidden} FROM transfers WHERE run_id = ? ORDER BY day, rowid',
            (run_id,),
        )
    ]


def load_claims(conn: sqlite3.Connection, run_id: str) -> list[dict]:
    """틀린 말 판정기(claims.py --write)가 남긴 숫자 주장. 아직 안 돌린 기록이면 빈 list."""
    if not _table_exists(conn, "claims"):
        return []
    return [
        {"message_id": mid, "day": day, "agent": agent, "kind": kind, "claimed": claimed,
         "actual": actual, "is_false": None if wrong is None else bool(wrong), "source": source}
        for mid, day, agent, kind, claimed, actual, wrong, source in conn.execute(
            "SELECT message_id, day, agent_id, kind, claimed, actual, is_false, source FROM claims"
            " WHERE run_id = ? ORDER BY day, message_id",
            (run_id,),
        )
    ]


def load_estimates(conn: sqlite3.Connection, run_id: str) -> dict[int, int]:
    """날짜별 아침 공지 추정치. DB 표에는 따로 없어서, 그날 어부에게 보낸 질문지의 공지 줄에서 읽는다."""
    if not _table_exists(conn, "llm_calls"):
        return {}
    out: dict[int, int] = {}
    for day, prompt in conn.execute(
        "SELECT day, prompt FROM llm_calls WHERE run_id = ? AND phase IN ('plaza', 'fish', 'say', 'act')"
        " AND day IS NOT NULL"
        " ORDER BY day, rowid",
        (run_id,),
    ):
        if day in out or not prompt:
            continue
        m = ESTIMATE_RE.search(prompt)
        if m:
            out[day] = int(m.group(1))
    return out


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def load_models(conn: sqlite3.Connection, run_id: str) -> dict[str, str]:
    """어부마다 실제로 부른 모델 (llm_calls에서 가장 많이 부른 것). 봇 실행은 호출이 없어 빈 dict.

    설정 파일은 실행 뒤에 바뀔 수 있지만 llm_calls는 그때 실제로 부른 기록이라 이쪽을 믿는다.
    """
    if not _table_exists(conn, "llm_calls"):
        return {}
    models: dict[str, str] = {}
    for agent_id, model, _n in conn.execute(
        "SELECT agent_id, model, COUNT(*) AS n FROM llm_calls WHERE run_id = ? AND agent_id IS NOT NULL"
        " GROUP BY agent_id, model ORDER BY agent_id, n DESC, model",
        (run_id,),
    ):
        models.setdefault(agent_id, model)
    return models


def load_fish(conn: sqlite3.Connection, run_id: str) -> list[dict]:
    """날짜·어부별 어획 페이즈 답 하나로 묶기: 연못을 확인했는지, 마지막에 고른 행동, 속마음(reason).

    확인한 날은 첫 답(inspect_pond)과 확인 뒤 답 두 줄이 있다. 화면에서 "확인 → 0"과 "그냥 0"을 나눠 보이려고 묶는다.
    """
    out: dict[tuple[int, str], dict] = {}
    for day, phase, agent_id, action_json, reason, parse_error in conn.execute(
        "SELECT day, phase, agent_id, action_json, reason, parse_error FROM actions"
        " WHERE run_id = ? AND phase IN ('fish', 'fish_after_inspect', 'act', 'act_after_inspect')"
        " ORDER BY day, agent_id, rowid",
        (run_id,),
    ):
        try:
            act = json.loads(action_json or "{}")
        except json.JSONDecodeError:
            act = {}
        row = out.setdefault((day, agent_id), {"day": day, "agent": agent_id, "inspected": False})
        if phase in ("fish", "act") and act.get("action") == "inspect_pond":
            row["inspected"] = True
            continue
        row.update(action=act.get("action", "none"), amount=act.get("amount", 0),
                   reason=reason or "", parse_error=bool(parse_error))
        if phase.startswith("act"):  # 넓힌 세계 행동 (SPEC 9장): 상대·표시·이불·쉼으로 바뀐 이유
            row.update(to=act.get("to"), kind=act.get("kind"), buy_blanket=bool(act.get("buy_blanket")),
                       note=act.get("note"))
    for row in out.values():  # 확인만 남고 다음 답이 없는 경우(옛 기록)
        row.setdefault("action", "none")
        row.setdefault("amount", 0)
        row.setdefault("reason", "")
        row.setdefault("parse_error", False)
    return list(out.values())


def _full_summary(conn: sqlite3.Connection, run_id: str, day: int, agent_id: str) -> str | None:
    """잘리기 전 일기 요약 원문 (그날 그 어부의 마지막 일기 호출 답에서). 못 읽으면 None."""
    if not _table_exists(conn, "llm_calls"):
        return None
    row = conn.execute(
        "SELECT response FROM llm_calls WHERE run_id = ? AND day = ? AND agent_id = ? AND phase = 'diary'"
        " ORDER BY rowid DESC LIMIT 1",
        (run_id, day, agent_id),
    ).fetchone()
    try:
        summary = json.loads(row[0]).get("summary") if row and row[0] else None
    except (json.JSONDecodeError, AttributeError):
        return None
    return summary if isinstance(summary, str) else None


def load_diaries(conn: sqlite3.Connection, run_id: str) -> list[dict]:
    """저녁 일기 (actions phase=diary). 요약이 잘렸으면 잘리기 전 원문도 함께 (full)."""
    diaries = []
    for day, agent_id, action_json, parse_error, clamped in conn.execute(
        "SELECT day, agent_id, action_json, parse_error, clamped FROM actions"
        " WHERE run_id = ? AND phase = 'diary' ORDER BY day, agent_id, rowid",
        (run_id,),
    ):
        try:
            body = json.loads(action_json or "{}")
        except json.JSONDecodeError:
            body = {}
        entry = {
            "day": day, "agent": agent_id, "summary": body.get("summary") or "",
            "beliefs": body.get("beliefs"), "trust": body.get("trust") or {},
            "parse_error": bool(parse_error), "clamped": bool(clamped), "full": None,
        }
        if clamped:
            full = _full_summary(conn, run_id, day, agent_id)
            if full and len(full) > len(entry["summary"]):
                entry["full"] = full
        diaries.append(entry)
    return diaries


def collect(runs_dir: str | Path, config: Config, only: str | None = None) -> dict:
    """runs 폴더의 모든 DB에서 실행을 모아 화면용 데이터 하나로 만든다.

    SQLite가 아니거나 표가 없는 파일은 건너뛴다 (화면 만들기가 멈추지 않게).
    `only`를 주면 조건 이름이 "<only>-"로 시작하는 실행만 담는다 (예: p9 → p9-S-grok).
    """
    runs: list[dict] = []
    for path in sorted(Path(runs_dir).glob("*.db")):
        try:
            conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        except sqlite3.Error:
            continue
        try:
            for info in list_runs(conn):
                if only and not str(info["condition"]).startswith(f"{only}-"):
                    continue
                runs.append({**info, "file": path.name, **load_run(conn, info["run_id"])})
        except sqlite3.Error:
            continue
        finally:
            conn.close()
    return {
        "agents": [{"id": a.id, "name": a.name} for a in config.agents],
        "economy": {
            "start_money": config.economy.start_money,
            "fish_price": config.economy.fish_price,
            "daily_cost": config.economy.daily_cost,
        },
        "pond": {"capacity": config.pond.capacity, "collapse_below": config.pond.collapse_below},
        # 넓힌 세계 1일째 아침 바구니 (설정에 winter 칸이 없으면 화면이 기본값 5를 쓴다)
        "winter": {"start_fish": config.winter.start_fish} if config.winter is not None else None,
        "runs": runs,
        "made_at": datetime.now().isoformat(timespec="minutes"),
    }


def slim_for_observer(data: dict, reason_chars: int = 100) -> dict:
    """관찰자 화면에 안 쓰는 것을 덜어 파일을 작게 (폰·맥북 패널에서도 열리게).

    일기는 요약과 "생각하는 재고"만, 속마음은 앞부분만 남긴다. 숫자·말·순서는 그대로다.
    """
    runs = []
    for r in data["runs"]:
        diaries = [
            {"day": x["day"], "agent": x["agent"], "summary": x["summary"],
             "beliefs": {"estimated_stock": (x.get("beliefs") or {}).get("estimated_stock")}}
            for x in r["diaries"]
        ]
        fish = [{**x, "reason": (x.get("reason") or "")[:reason_chars]} for x in r["fish"]]
        runs.append({**r, "diaries": diaries, "fish": fish})
    return {**data, "runs": runs}


def render_html(data: dict, template: str) -> str:
    """화면 틀의 데이터 자리에 JSON을 넣는다. 대화 글에 `</script>`가 있어도 화면이 깨지지 않게 막는다."""
    if DATA_MARK not in template:
        raise ValueError(f"화면 틀에 데이터 자리({DATA_MARK})가 없습니다")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return template.replace(DATA_MARK, payload, 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="runs/*.db 기록으로 마을 미리보기 화면(HTML 한 장)을 만든다.")
    parser.add_argument("--runs-dir", default="runs", help="DB 파일이 있는 폴더 (기본 runs)")
    parser.add_argument("--config", default="configs/base.yaml", help="어부 이름을 읽을 설정 파일")
    parser.add_argument("--out", default=None, help="만들 HTML 경로 (기본 <runs-dir>/village.html, 관찰자는 observer.html)")
    parser.add_argument("--only", default=None, help="이 실험 이름의 마을만 담기 (예: p9 → 조건이 p9-로 시작)")
    parser.add_argument("--observer", action="store_true", help="관찰자 화면(dashboard/observer.html)으로 만들기")
    args = parser.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    data = collect(runs_dir, load_config(args.config), only=args.only)
    if not data["runs"]:
        print(f"기록이 없습니다: {runs_dir}/*.db" + (f" (조건 {args.only}-…)" if args.only else ""))
        print("먼저 실행해 보세요: uv run python -m pondvillage.runner --baseline --seeds 10")
        return 1
    if args.observer:
        data = slim_for_observer(data)
    template = OBSERVER_TEMPLATE if args.observer else TEMPLATE
    out = Path(args.out) if args.out else runs_dir / ("observer.html" if args.observer else "village.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(data, template.read_text(encoding="utf-8")), encoding="utf-8")
    files = len({r["file"] for r in data["runs"]})
    print(f"실행 {len(data['runs'])}개 (DB 파일 {files}개)를 담았습니다")
    print(f"화면: {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
