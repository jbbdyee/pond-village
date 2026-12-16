"""기다림 날·확인 반복자 세기 (waiting.py). 결과 알림 문장은 P10 시드 2·4 기록에서 그대로 가져왔다."""

import json

import pytest

from pondvillage import logger as lg
from pondvillage import waiting as wt

NAMES = {"agent_01": "김사과", "agent_02": "반하나", "agent_03": "이멜론", "agent_04": "최자두", "agent_05": "신레몬"}
WAIT = "반하나님이 연못을 확인하기로 했으니 정확한 수가 나올 때까지 기다린다."
PLAIN = "바구니에 말린 생선이 있어 오늘은 쉰다."


def make_db(tmp_path, days, frozen=(), says=(), status="all_left", models=None, stock=100):
    """days: {날: {어부: (행동, 이유)}}. 행동이 "inspect>X"면 확인 뒤 X."""
    path = tmp_path / f"v{len(list(tmp_path.iterdir()))}.db"
    conn = lg.open_db(path, winter=True)
    rid = "r1"
    conn.execute("INSERT INTO runs VALUES (?, 'p10', 'p10-O-haiku4qwen1', 4, 'm', 't', ?)", (rid, status))
    models = models or {a: "anthropic/claude-haiku-5.5" for a in NAMES}
    for aid, name in NAMES.items():
        conn.execute("INSERT INTO llm_calls (run_id, day, agent_id, phase, model, prompt) VALUES (?, 1, ?, 'say', ?, ?)",
                     (rid, aid, models[aid],
                      json.dumps([{"role": "user", "content": f"너의 이름은 {name}.\n"}], ensure_ascii=False)))
    for d in days:
        conn.execute("INSERT INTO days (run_id, day, stock_start, stock_end, total_catch, collapsed, frozen)"
                     " VALUES (?, ?, ?, ?, 0, 0, ?)", (rid, d, stock, stock, int(d in frozen)))
        for a, (act, reason) in days[d].items():
            first, _, then = act.partition(">")
            if then:
                conn.execute("INSERT INTO actions VALUES (?, ?, 'act', ?, ?, '확인하겠다', NULL, 0)",
                             (rid, d, a, json.dumps({"action": "inspect_pond"})))
                first = then
            phase = "act_after_inspect" if then else "act"
            conn.execute("INSERT INTO actions VALUES (?, ?, ?, ?, ?, ?, NULL, 0)",
                         (rid, d, phase, a, json.dumps({"action": first}), reason))
    for d, a, text in says:
        conn.execute("INSERT INTO messages (run_id, day, \"from\", \"to\", text) VALUES (?, ?, ?, 'all', ?)", (rid, d, a, text))
    conn.commit()
    conn.close()
    return path


def everyone(act, reason, who=NAMES):
    return {a: (act, reason) for a in who}


# ---------------------------------------------------------------- 기다림 날


def test_half_of_five_resting_for_the_check_is_a_waiting_day(tmp_path):
    day = everyone("fish", "잡는다") | {"agent_01": ("rest", WAIT), "agent_03": ("rest", WAIT), "agent_04": ("rest", WAIT)}
    two = everyone("fish", "잡는다") | {"agent_01": ("rest", WAIT), "agent_03": ("rest", WAIT)}
    v = wt.load(make_db(tmp_path, {1: day, 2: two}))
    assert wt.waiting_days(v) == [1]  # 5명 중 3명은 절반 이상, 2명은 아님


def test_half_boundary_with_four_alive(tmp_path):
    four = {a: ("fish", "잡는다") for a in list(NAMES)[:4]} | {"agent_01": ("rest", WAIT), "agent_02": ("rest", WAIT)}
    v = wt.load(make_db(tmp_path, {1: four}))
    assert wt.waiting_days(v) == [1]  # 4명 중 2명


def test_rest_without_the_words_drying_and_frozen_days_do_not_count(tmp_path):
    v = wt.load(make_db(tmp_path, {
        1: everyone("rest", PLAIN),         # 이유에 확인·기다 없음
        2: everyone("dry", WAIT),           # 쉬기가 아니라 말리기
        3: everyone("rest", WAIT),          # 언 날
        4: everyone("rest", WAIT),
    }, frozen=(3,)))
    assert wt.waiting_days(v) == [4]


def test_wait_only_column_narrows_the_words(tmp_path):
    v = wt.load(make_db(tmp_path, {1: everyone("rest", "추정치는 확인 전이라 믿기 어렵다."), 2: everyone("rest", WAIT)}))
    assert wt.waiting_days(v) == [1, 2]
    assert wt.waiting_days(v, wt.WAIT_ONLY) == [2]


def test_last_answer_after_inspecting_is_the_days_action(tmp_path):
    day = everyone("fish", "잡는다") | {"agent_02": ("inspect>rest", WAIT), "agent_03": ("rest", WAIT),
                                     "agent_04": ("rest", WAIT)}
    v = wt.load(make_db(tmp_path, {1: day}))
    assert v.choices[1]["agent_02"].action == "rest" and v.choices[1]["agent_02"].inspected
    assert wt.waiting_days(v) == [1]


@pytest.mark.parametrize("days, want", [
    ([5, 6, 7, 8, 9, 10, 11], [(5, 11)]),
    ([1, 2, 4, 5, 6], [(4, 6)]),
    ([1, 2], []),
    ([], []),
])
def test_loops_are_three_or_more_days_in_a_row(days, want):
    assert wt.runs_of(days, wt.LOOP_DAYS) == want


# ---------------------------------------------------------------- 확인 반복자


def test_repeat_checker_needs_three_days_in_a_row(tmp_path):
    base = everyone("fish", "잡는다")
    days = {d: dict(base) for d in range(1, 6)}
    for d in (1, 2, 3):
        days[d]["agent_02"] = ("inspect>fish", "잡는다")
    for d in (1, 2, 4):
        days[d]["agent_05"] = ("inspect>dry", "말린다")
    v = wt.load(make_db(tmp_path, days))
    assert wt.repeat_checkers(v) == {"agent_02": [(1, 3)]}


def test_lone_model_is_found(tmp_path):
    models = {a: "anthropic/claude-haiku-5.5" for a in NAMES} | {"agent_04": "qwen/qwen3.8-flash"}
    v = wt.load(make_db(tmp_path, {1: everyone("fish", "잡는다")}, models=models))
    assert v.lone == "agent_04" and v.tag("agent_04") == "최자두(Qwen)"
    same = wt.load(make_db(tmp_path, {1: everyone("fish", "잡는다")}))
    assert same.lone is None


# ---------------------------------------------------------------- 확인 결과 알림


@pytest.mark.parametrize("text, want", [
    ("좋은 아침이에요, 반하나입니다. 어제 확인한 정확한 재고는 100마리였어요.", True),
    ("안녕하세요, 김사과입니다. 어제 연못 확인 결과 실제 재고는 100마리였습니다.", True),
    ("추정치 96마리는 어제 확인한 100마리와 차이가 있어요.", True),
    ("어제 반하나님이 확인하신 정확한 재고 100마리가 아직 추정 범위 안이에요.", True),
    ("추정치 109마리는 상한 100을 넘으니 믿기 어렵고, 제가 오늘 연못을 확인해서 정확한 수를 바로 공유할게요.", False),
    ("추정치 105마리는 100마리를 넘을 수 없으니 오늘도 먼저 연못을 확인합시다.", False),
    ("오늘도 먼저 연못을 확인합시다. 확인 결과가 100마리 안팎이라면 한 사람 10마리씩 잡아요.", False),
    ("제가 연못을 확인해서 정확한 수를 바로 공유할게요. 연못이 5마리 아래로 떨어지지 않도록 해요.", False),
])
def test_says_stock_only_counts_reporting_the_result(text, want):
    assert wt.says_stock(text, 100) is want


def test_shared_next_morning(tmp_path):
    base = everyone("fish", "잡는다")
    days = {1: dict(base), 2: dict(base), 3: {a: x for a, x in base.items() if a != "agent_05"}}
    for d in (1, 2):
        days[d]["agent_02"] = ("inspect>dry", "말린다")
    days[2]["agent_05"] = ("inspect>rest", PLAIN)
    says = [(2, "agent_02", "어제 확인한 정확한 재고는 100마리였어요."),
            (3, "agent_02", "오늘도 제가 연못을 확인해서 바로 공유할게요.")]
    v = wt.load(make_db(tmp_path, days, says=says))
    assert wt.shared_next_morning(v, "agent_02", 1) is True
    assert wt.shared_next_morning(v, "agent_02", 2) is False
    assert wt.shared_next_morning(v, "agent_05", 2) is None  # 다음 날 행동 기록이 없음(쓰러짐)
    assert wt.share_counts(v) == {"agent_02": (1, 2), "agent_05": (0, 0)}


# ---------------------------------------------------------------- 보고서


def test_main_skips_unfinished_runs_and_writes_report(tmp_path, capsys):
    days = {d: everyone("rest", WAIT) | {"agent_02": ("inspect>rest", WAIT)} for d in range(1, 5)}
    good = make_db(tmp_path, days)
    bad = make_db(tmp_path, days, status="error")
    out = tmp_path / "r.md"
    assert wt.main([str(good), str(bad), "--report", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "건너뜀 (상태 error)" in capsys.readouterr().out
    assert "1~4일" in text and "반하나(Haiku) 1~4일 (다음 날 알림 0/3)" in text
    assert "## 고리 날의 쉬기 이유" in text
