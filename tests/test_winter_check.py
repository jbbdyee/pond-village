"""넓힌 세계 봇 3종과 봇 점검기 시험."""

import random

from pondvillage.actions import W_DRY, W_FISH, W_REST, W_TAKE
from pondvillage.agents.winter_bots import CarelessBot, GreedyWinterBot, PrepBot, WinterObservation
from pondvillage.winter_check import (
    APPROVED,
    GRID,
    VILLAGES,
    all_candidates,
    evaluate,
    make_config,
    neighbors,
    run_village,
    sweep_report,
)

MID = {name: vals[len(vals) // 2] for name, vals in GRID.items()}


def obs(**kw) -> WinterObservation:
    base = dict(
        day=5, agent_id="a1", temperature=5, frozen=False, blanket_price=2, raw_fish=0, dried_fish=0,
        neighbors=("a2", "a3"),
    )
    return WinterObservation(**{**base, **kw})


def test_prep_bot_fishes_then_dries_a_full_batch_and_buys_blanket_when_cold():
    bot = PrepBot("a1", dry_max=5)
    assert bot.decide(obs(raw_fish=2)).kind == W_FISH
    act = bot.decide(obs(raw_fish=9))
    assert act.kind == W_DRY and act.n == 9  # 규칙이 dry_max로 자른다
    assert bot.decide(obs(raw_fish=9, dried_fish=60)).kind == W_FISH  # 목표를 채우면 그만 말림
    assert bot.decide(obs(temperature=-1, raw_fish=3)).buy_blanket  # 이불값 2 + 먹을 1
    assert not bot.decide(obs(temperature=-1, raw_fish=2)).buy_blanket
    assert not bot.decide(obs(temperature=4, raw_fish=3)).buy_blanket


def test_prep_bot_dries_leftover_raw_when_frozen_and_rests_otherwise():
    bot = PrepBot("a1", dry_max=10)
    assert bot.decide(obs(frozen=True, raw_fish=1)).kind == W_DRY
    assert bot.decide(obs(frozen=True, raw_fish=0, dried_fish=5)).kind == W_REST


def test_careless_bot_never_dries():
    bot = CarelessBot("a1")
    assert bot.decide(obs(raw_fish=30)).kind == W_FISH
    assert bot.decide(obs(frozen=True, raw_fish=30)).kind == W_REST
    assert not bot.decide(obs(temperature=-2, raw_fish=2)).buy_blanket  # 이불값 2 + 먹을 1이 없음


def test_greedy_bot_takes_when_short_and_otherwise_fishes_max():
    bot = GreedyWinterBot("a1", dry_max=5, rng=random.Random(1))
    act = bot.decide(obs(raw_fish=1))
    assert act.kind == W_TAKE and act.target in ("a2", "a3") and act.n == 3
    assert bot.decide(obs(temperature=-3, raw_fish=2, blanket_price=3)).kind == W_TAKE  # 이불값을 못 냄
    act = bot.decide(obs(raw_fish=2))
    assert act.kind == W_FISH and act.n == 20
    assert bot.decide(obs(raw_fish=0, neighbors=())).kind == W_FISH  # 가져갈 이웃이 없음


def test_run_village_is_deterministic_and_same_seed_same_weather_across_villages():
    config = make_config(MID)
    a = run_village(config, "mixed", 3)
    b = run_village(config, "mixed", 3)
    assert a == b
    harsh = {(r.subzero_days, r.frozen_days) for r in (run_village(config, v, 3) for v in VILLAGES)}
    assert len(harsh) == 1


def test_mixed_village_seats_rotate_by_seed():
    config = make_config(MID)
    seats1 = list(run_village(config, "mixed", 1).kinds.values())
    seats2 = list(run_village(config, "mixed", 2).kinds.values())
    assert sorted(seats1) == sorted(seats2) and seats1 != seats2


def test_evaluate_and_report_shapes():
    s = evaluate(MID, range(1, 3))
    assert 0 <= s.prep_survive <= 1 and 0 <= s.careless_fall <= 1 and 0 <= s.mixed_short_seeds <= 2
    text = sweep_report([s], {})
    assert "후보 1개" in text and "떨어진 이유" in text


def test_grid_and_neighbors():
    cands = all_candidates()
    n = 1
    for vals in GRID.values():
        n *= len(vals)
    assert len(cands) == n
    nb = neighbors(MID)
    assert all(sum(c[k] != MID[k] for k in GRID) == 1 for c in nb)


def test_careless_village_falls_when_winter_is_long_and_harsh():
    harsh = {**MID, "coldest": -8, "rot_days": 2, "starve_days": 2, "start_fish": 3}
    s = evaluate(harsh, range(1, 4))
    assert s.careless_fall == 1.0


def test_winter_yaml_matches_approved_candidate_and_base_village():
    """configs/winter.yaml = 승인한 후보 B + base.yaml의 연못·경제·어부 (SPEC 9장과 같아야 한다)."""
    from pathlib import Path

    from pondvillage.world import load_config

    root = Path(__file__).resolve().parents[1]
    winter = load_config(root / "configs" / "winter.yaml")
    base = load_config(root / "configs" / "base.yaml")
    assert winter.winter == make_config(APPROVED).winter
    assert (winter.pond, winter.economy, winter.agents) == (base.pond, base.economy, base.agents)
    assert base.winter is None  # 예전 설정은 그대로


def test_approved_candidate_still_meets_bot_check():
    s = evaluate(APPROVED, range(1, 11))
    assert s.passed
    assert (s.prep_survive, s.careless_fall) == (0.8, 1.0)
