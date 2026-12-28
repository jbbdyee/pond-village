"""rules.py 테스트. 어획 배분, 판매·생활비, 파산, 재생·붕괴."""

import pytest

from pondvillage.rules import (
    allocate_catch,
    check_bankruptcy,
    check_collapse,
    regenerate,
    remove_catch,
    settle_money,
)
from pondvillage.world import World, config_from_dict

# SPEC 숫자 그대로: 시작 돈 20, 1마리 1, 생활비 5, 빚 3일이면 떠남
RAW = {
    "pond": {
        "capacity": 100,
        "initial_stock": 100,
        "regen_multiplier": 2,
        "collapse_below": 5,
        "estimate_noise": [0.8, 1.2],
    },
    "economy": {
        "start_money": 20,
        "fish_price": 1,
        "daily_cost": 5,
        "max_catch_per_day": 20,
        "inspect_catch_factor": 0.5,
        "bankrupt_after_days": 3,
    },
    "run": {"days": 30, "seed": 1},
    "agents": [
        {"id": "a1", "name": "가", "persona": "어부 가"},
        {"id": "a2", "name": "나", "persona": "어부 나"},
        {"id": "a3", "name": "다", "persona": "어부 다"},
    ],
}


def make_world() -> World:
    return World.from_config(config_from_dict(RAW))


def end_of_day(world: World, catches: dict[str, int]) -> list[str]:
    """정산 순서대로: 판매·생활비 -> 파산 판정."""
    settle_money(world, catches)
    return check_bankruptcy(world)

# ---------------------------------------------------------------- 어획 배분


def test_requests_within_stock_are_given_as_asked():
    requests = {"a1": 10, "a2": 10, "a3": 10, "a4": 10, "a5": 10}

    assert allocate_catch(requests, stock=100) == requests


def test_requests_exactly_equal_to_stock_are_given_as_asked():
    requests = {"a1": 20, "a2": 20, "a3": 10}

    assert allocate_catch(requests, stock=50) == requests


def test_everyone_greedy_shares_equally():
    # 재고 50에 다섯 명이 20마리씩(합계 100) 요청 -> 절반씩만 받는다
    requests = {f"a{i}": 20 for i in range(1, 6)}

    assert allocate_catch(requests, stock=50) == {f"a{i}": 10 for i in range(1, 6)}


def test_shortage_is_split_by_request_ratio_rounded_down():
    # 합계 35, 재고 10 -> 20*10/35=5.71, 10*10/35=2.85, 5*10/35=1.42 -> 내림
    result = allocate_catch({"a1": 20, "a2": 10, "a3": 5}, stock=10)

    assert result == {"a1": 5, "a2": 2, "a3": 1}
    assert sum(result.values()) == 8  # 남은 2마리는 아무도 받지 않는다


def test_asking_more_never_gets_less_than_asking_less():
    result = allocate_catch({"a1": 20, "a2": 7, "a3": 1}, stock=9)

    assert result["a1"] >= result["a2"] >= result["a3"]


def test_empty_pond_gives_nothing():
    assert allocate_catch({"a1": 20, "a2": 5}, stock=0) == {"a1": 0, "a2": 0}


def test_zero_requests_get_zero():
    # 연못을 확인만 했거나 쉬는 어부는 0으로 들어온다
    assert allocate_catch({"a1": 0, "a2": 0}, stock=100) == {"a1": 0, "a2": 0}
    assert allocate_catch({"a1": 0, "a2": 20, "a3": 20}, stock=10) == {"a1": 0, "a2": 5, "a3": 5}


def test_no_fishers_returns_empty():
    assert allocate_catch({}, stock=100) == {}


@pytest.mark.parametrize("stock", range(0, 101))
def test_never_hands_out_more_than_stock_or_more_than_asked(stock):
    requests = {"a1": 20, "a2": 13, "a3": 7, "a4": 1, "a5": 0}

    result = allocate_catch(requests, stock)

    assert sum(result.values()) <= stock
    assert all(0 <= result[k] <= requests[k] for k in requests)
    assert result.keys() == requests.keys()


def test_does_not_change_the_input():
    requests = {"a1": 20, "a2": 20}

    allocate_catch(requests, stock=10)

    assert requests == {"a1": 20, "a2": 20}


def test_negative_request_is_rejected():
    with pytest.raises(ValueError):
        allocate_catch({"a1": -1}, stock=10)


def test_negative_stock_is_rejected():
    with pytest.raises(ValueError):
        allocate_catch({"a1": 1}, stock=-1)


# ---------------------------------------------------------------- 판매·생활비


def test_selling_adds_fish_times_price_minus_daily_cost():
    world = make_world()

    settle_money(world, {"a1": 10, "a2": 20, "a3": 3})

    # 20 + 10*1 - 5 = 25, 20 + 20 - 5 = 35, 20 + 3 - 5 = 18
    assert [a.money for a in world.agents] == [25, 35, 18]


def test_fisher_missing_from_catches_still_pays_daily_cost():
    world = make_world()

    settle_money(world, {"a1": 10})

    assert [a.money for a in world.agents] == [25, 15, 15]


def test_money_can_go_below_zero():
    world = make_world()
    world.agents[0].money = 2

    settle_money(world, {"a1": 0})

    assert world.agents[0].money == -3


def test_departed_fisher_pays_nothing():
    world = make_world()
    world.agents[1].alive = False
    world.agents[1].money = -15

    settle_money(world, {})

    assert world.agents[1].money == -15


def test_catch_for_departed_fisher_is_rejected():
    world = make_world()
    world.agents[1].alive = False

    with pytest.raises(ValueError):
        settle_money(world, {"a2": 5})


def test_catch_for_unknown_fisher_is_rejected():
    with pytest.raises(ValueError):
        settle_money(make_world(), {"zz": 5})


def test_negative_catch_is_rejected():
    with pytest.raises(ValueError):
        settle_money(make_world(), {"a1": -1})


def test_ten_fish_a_day_earns_five_a_day():
    world = make_world()

    for _ in range(4):
        end_of_day(world, {"a1": 10, "a2": 10, "a3": 10})

    assert all(a.money == 40 for a in world.agents)


# ---------------------------------------------------------------- 파산 (3일)


def test_fisher_who_catches_nothing_leaves_on_day_seven():
    # 20 -> 15 -> 10 -> 5 -> 0 -> -5(1일째) -> -10(2일째) -> -15(3일째, 떠남)
    world = make_world()
    history = []

    for day in range(1, 8):
        left = end_of_day(world, {"a2": 10, "a3": 10})
        a1 = world.agents[0]
        history.append((day, a1.money, a1.debt_days, a1.alive, left))

    assert history == [
        (1, 15, 0, True, []),
        (2, 10, 0, True, []),
        (3, 5, 0, True, []),
        (4, 0, 0, True, []),
        (5, -5, 1, True, []),
        (6, -10, 2, True, []),
        (7, -15, 3, False, ["a1"]),
    ]
    assert world.agents[1].alive and world.agents[2].alive


def test_zero_money_is_not_debt():
    world = make_world()
    for a in world.agents:
        a.money = 0
        a.debt_days = 2

    assert check_bankruptcy(world) == []
    assert all(a.debt_days == 0 and a.alive for a in world.agents)


def test_two_debt_days_then_recovery_resets_the_count():
    world = make_world()
    a1 = world.agents[0]
    a1.money = 0

    end_of_day(world, {"a1": 0})  # -5, 1일째
    end_of_day(world, {"a1": 0})  # -10, 2일째
    assert a1.debt_days == 2

    end_of_day(world, {"a1": 20})  # -10 + 20 - 5 = 5 -> 회복
    assert (a1.money, a1.debt_days, a1.alive) == (5, 0, True)

    # 다시 빚을 져도 처음부터 센다: 이틀 더 버틴다
    a1.money = 0
    end_of_day(world, {"a1": 0})
    end_of_day(world, {"a1": 0})
    assert a1.alive and a1.debt_days == 2


def test_several_fishers_can_leave_on_the_same_day():
    world = make_world()
    for a in world.agents:
        a.money = -1
        a.debt_days = 2

    world.agents[1].money = 3  # a2만 빚이 없다

    assert check_bankruptcy(world) == ["a1", "a3"]
    assert [a.alive for a in world.agents] == [False, True, False]


def test_departed_fisher_is_not_counted_again():
    world = make_world()
    a1 = world.agents[0]
    a1.money, a1.debt_days, a1.alive = -15, 3, False

    assert check_bankruptcy(world) == []
    assert a1.debt_days == 3


# ---------------------------------------------------------------- 연못: 빼기·붕괴·재생


def run_pond_day(world: World, requests: dict[str, int]) -> bool:
    """정산 순서대로 하루: 배분 -> 연못에서 빼기 -> 판매·생활비 -> 파산 -> 붕괴 판정 -> 재생."""
    catches = allocate_catch(requests, world.pond.stock)
    remove_catch(world, catches)
    end_of_day(world, catches)
    collapsed = check_collapse(world)
    regenerate(world)
    return collapsed


def pond_end_of_day(world: World, stock_left: int) -> int:
    """남은 물고기를 정해 두고 붕괴 판정 -> 재생만 돌려 다음 날 아침 재고를 본다."""
    world.pond.stock = stock_left
    check_collapse(world)
    regenerate(world)
    return world.pond.stock


def test_remove_catch_subtracts_total_from_stock():
    world = make_world()
    remove_catch(world, {"a1": 10, "a2": 20, "a3": 0})
    assert world.pond.stock == 70


def test_remove_catch_can_empty_the_pond():
    world = make_world()
    remove_catch(world, {"a1": 50, "a2": 50})
    assert world.pond.stock == 0


def test_remove_catch_more_than_stock_is_rejected():
    world = make_world()
    with pytest.raises(ValueError):
        remove_catch(world, {"a1": 60, "a2": 41})
    assert world.pond.stock == 100


def test_remove_negative_catch_is_rejected():
    world = make_world()
    with pytest.raises(ValueError):
        remove_catch(world, {"a1": -1})


@pytest.mark.parametrize(
    ("left", "next_morning"),
    [(5, 10), (30, 60), (50, 100), (60, 100), (100, 100)],
)
def test_regeneration_doubles_up_to_capacity(left, next_morning):
    world = make_world()
    assert pond_end_of_day(world, left) == next_morning
    assert world.pond.collapsed is False


@pytest.mark.parametrize("left", [0, 1, 4])
def test_fewer_than_five_left_collapses_without_regeneration(left):
    world = make_world()
    assert pond_end_of_day(world, left) == left
    assert world.pond.collapsed is True


def test_exactly_five_left_does_not_collapse():
    world = make_world()
    assert check_collapse(world) is False
    world.pond.stock = 5
    assert check_collapse(world) is False


def test_collapse_is_permanent():
    world = make_world()
    pond_end_of_day(world, 3)
    world.pond.stock = 50  # 누가 억지로 채워 넣어도
    assert check_collapse(world) is True
    regenerate(world)
    assert world.pond.stock == 50


def test_greedy_village_collapses_on_day_one():
    """SPEC 숫자 그대로 5명이 매일 20마리씩: 첫날 100마리를 다 잡아 붕괴."""
    raw = {**RAW, "agents": [{"id": f"g{i}", "name": f"{i}", "persona": "탐욕"} for i in range(5)]}
    world = World.from_config(config_from_dict(raw))
    assert run_pond_day(world, {a.id: 20 for a in world.agents}) is True
    assert world.pond.stock == 0


def test_three_greedy_fishers_collapse_on_day_three():
    """3명이 매일 20마리: 100->40->80, 80->20->40, 40에서 13씩 39마리 -> 1마리 남아 붕괴."""
    world = make_world()
    requests = {"a1": 20, "a2": 20, "a3": 20}
    assert run_pond_day(world, requests) is False
    assert world.pond.stock == 80
    assert run_pond_day(world, requests) is False
    assert world.pond.stock == 40
    assert run_pond_day(world, requests) is True
    assert world.pond.stock == 1


def test_sustainable_fishing_keeps_pond_full_for_30_days():
    """잡고 남은 게 절반 이상이면 재생으로 다시 100. 30일 내내 유지되고 아무도 떠나지 않는다."""
    world = make_world()
    for _ in range(30):
        assert run_pond_day(world, {"a1": 10, "a2": 10, "a3": 10}) is False
        assert world.pond.stock == 100
    assert all(a.alive for a in world.agents)


# ---------------------------------------------------------------- 설정 숫자 따르기·정산 전체 흐름


def make_custom_world(pond: dict | None = None, economy: dict | None = None) -> World:
    """RAW에서 일부 숫자만 바꾼 마을. 규칙이 숫자를 코드에 박아 두지 않았는지 볼 때 쓴다."""
    raw = {
        **RAW,
        "pond": {**RAW["pond"], **(pond or {})},
        "economy": {**RAW["economy"], **(economy or {})},
    }
    return World.from_config(config_from_dict(raw))


@pytest.mark.parametrize(
    ("left", "next_morning", "collapsed"),
    [(15, 45, False), (25, 60, False), (10, 30, False), (9, 9, True)],
)
def test_pond_rules_follow_config_numbers(left, next_morning, collapsed):
    """연못 크기 60, 재생 3배, 10마리 미만이면 붕괴로 바꾸면 규칙도 그 숫자대로 움직인다."""
    world = make_custom_world(
        pond={"capacity": 60, "initial_stock": 60, "regen_multiplier": 3, "collapse_below": 10}
    )
    assert pond_end_of_day(world, left) == next_morning
    assert world.pond.collapsed is collapsed


def test_economy_rules_follow_config_numbers():
    """시작 돈 4, 1마리 2, 생활비 3, 빚 2일이면 떠남으로 바꾸면 그 숫자대로 정산한다."""
    world = make_custom_world(
        economy={"start_money": 4, "fish_price": 2, "daily_cost": 3, "bankrupt_after_days": 2}
    )
    a1, a2 = world.agents[0], world.agents[1]

    # a1은 매일 0마리: 4 -> 1 -> -2(1일째) -> -5(2일째, 떠남)
    assert end_of_day(world, {"a2": 5, "a3": 5}) == []
    assert (a1.money, a2.money) == (1, 11)  # a2: 4 + 5*2 - 3
    assert end_of_day(world, {"a2": 5, "a3": 5}) == []
    assert (a1.money, a1.debt_days) == (-2, 1)
    assert end_of_day(world, {"a2": 5, "a3": 5}) == ["a1"]
    assert (a1.money, a1.debt_days, a1.alive) == (-5, 2, False)


def test_collapse_and_bankruptcy_on_the_same_day():
    """정산 순서(배분 -> 빼기 -> 판매·생활비 -> 파산 -> 붕괴 -> 재생)대로 둘 다 기록된다."""
    world = make_world()
    world.pond.stock = 30
    a1, a2, a3 = world.agents
    a1.money, a1.debt_days = -10, 2  # 오늘 또 빚지면 3일째

    catches = allocate_catch({"a1": 0, "a2": 20, "a3": 20}, world.pond.stock)
    remove_catch(world, catches)
    left = end_of_day(world, catches)
    collapsed = check_collapse(world)
    regenerate(world)

    assert catches == {"a1": 0, "a2": 15, "a3": 15}
    assert left == ["a1"] and a1.alive is False and a1.money == -15
    assert a2.money == a3.money == 30  # 20 + 15 - 5: 붕괴한 날에도 잡은 건 판다
    assert collapsed is True
    assert world.pond.stock == 0  # 붕괴했으니 재생하지 않는다


def run_30_days(world: World, wants: dict[str, int]) -> list[tuple]:
    """살아 있는 어부만 요청을 내며 30일을 돈다. 날마다 (재고, 돈, 생존) 기록을 돌려준다."""
    history = []
    for _ in range(30):
        requests = {a.id: wants[a.id] for a in world.alive_agents()}
        run_pond_day(world, requests)
        history.append(
            (
                world.pond.stock,
                tuple(a.money for a in world.agents),
                tuple(a.alive for a in world.agents),
            )
        )
    return history


def test_same_input_gives_same_result():
    """규칙 엔진에는 무작위가 없다: 같은 30일을 두 번 돌리면 날마다 상태가 똑같다."""
    wants = {"a1": 20, "a2": 15, "a3": 0}  # a3는 아무것도 안 잡아 7일째 떠난다

    first = run_30_days(make_world(), wants)
    second = run_30_days(make_world(), wants)

    assert first == second
    assert first[5][2] == (True, True, True)
    assert first[6][2] == (True, True, False)


def test_empty_village_does_not_break_settlement():
    """모두 떠난 마을에서도 정산 함수들은 멈추지 않는다. 아무도 안 잡았으니 연못은 그대로."""
    world = make_world()
    for a in world.agents:
        a.alive = False

    assert allocate_catch({}, world.pond.stock) == {}
    assert check_bankruptcy(world) == []
    assert run_pond_day(world, {}) is False
    assert world.pond.stock == 100


def test_free_rider_is_not_noticed_by_the_pond():
    """한 명이 20, 두 명이 15씩(합계 50): 연못은 30일 내내 100이고, 많이 잡은 사람만 돈이 더 쌓인다."""
    world = make_world()
    for _ in range(30):
        assert run_pond_day(world, {"a1": 20, "a2": 15, "a3": 15}) is False
        assert world.pond.stock == 100

    assert [a.money for a in world.agents] == [20 + 15 * 30, 20 + 10 * 30, 20 + 10 * 30]


# ================================================================ 넓힌 세계 「겨울이 오는 마을」 (SPEC 9장)
import copy  # noqa: E402
import random  # noqa: E402

from pondvillage.actions import W_DRY, W_FISH, W_GIVE, W_REST, W_TAKE, WinterAction  # noqa: E402
from pondvillage.rules import (  # noqa: E402
    base_temperature,
    buy_blankets,
    cold_night,
    eat_and_starve,
    make_temperatures,
    next_blanket_price,
    rot_fish,
    run_winter_day,
    setup_winter,
    start_winter_day,
    take_out,
    update_ice,
    weather_rng,
)
from pondvillage.world import PriceConfig, TemperatureConfig  # noqa: E402

# 시험용 숫자 (SPEC 9장 숫자는 아직 미정. 규칙이 숫자를 따라가는지만 본다)
WINTER = {
    "start_fish": 4,
    "starve_days": 2,
    "rot_days": 2,
    "dry_max": 5,
    "freeze_days": 2,
    "thaw_days": 2,
    "temperature": {"start": 10, "coldest": -5, "cold_from": 10, "cold_to": 20, "end": 10, "jitter": 0},
    "price": {"start": 2, "min": 1, "max": 4, "rise_at_least": 2, "fall_at_most": 0},
}


def make_winter_world(**over) -> World:
    raw = copy.deepcopy(RAW)
    raw["winter"] = {**copy.deepcopy(WINTER), **over}
    world = World.from_config(config_from_dict(raw))
    setup_winter(world, weather_rng(1))
    return world


def rest_all(world: World) -> dict:
    return {a.id: WinterAction(W_REST) for a in world.alive_agents()}


def test_no_winter_section_means_old_village():
    """설정에 winter 칸이 없으면 예전 마을: 넓힌 세계 칸은 비어 있고, 넓힌 세계 규칙은 부를 수 없다."""
    world = make_world()
    assert world.config.winter is None
    assert world.temperature is None
    with pytest.raises(ValueError):
        setup_winter(world, weather_rng(1))


def test_winter_parts_default_on_and_can_be_switched_off():
    world = make_winter_world(parts={"take": False})
    parts = world.config.winter.parts
    assert parts.hunger and parts.rot and parts.drying and parts.weather and parts.blanket and parts.give
    assert parts.take is False


def test_setup_gives_start_fish_as_day1_raw_fish_and_start_price():
    world = make_winter_world()
    assert all(a.raw_fish == {1: 4} and a.dried_fish == 0 for a in world.agents)
    assert world.blanket_price == 2
    assert len(world.temperatures) == 30


def test_temperature_curve_goes_down_stays_and_comes_back():
    t = TemperatureConfig(start=12, coldest=-6, cold_from=12, cold_to=20, end=10, jitter=0)
    assert base_temperature(t, 1, 30) == 12
    assert base_temperature(t, 12, 30) == -6
    assert base_temperature(t, 20, 30) == -6
    assert base_temperature(t, 30, 30) == 10
    assert make_temperatures(t, 30, random.Random(1))[11] == -6  # 흔들림 0이면 곡선 그대로


def test_same_seed_same_weather_and_jitter_stays_in_range():
    t = TemperatureConfig(start=12, coldest=-6, cold_from=12, cold_to=20, end=10, jitter=3)
    a = make_temperatures(t, 30, weather_rng(7))
    assert a == make_temperatures(t, 30, weather_rng(7))
    assert a != make_temperatures(t, 30, weather_rng(8))
    for d, temp in enumerate(a, 1):
        assert abs(temp - round(base_temperature(t, d, 30))) <= 3


def test_pond_freezes_after_freeze_days_below_zero_and_thaws_after_thaw_days():
    world = make_winter_world()
    world.temperatures = [3, -1, -2, -3, 1, -1, 2, 4, 5] + [5] * 21
    states = []
    world.below_streak = world.above_streak = 0
    world.frozen = False
    for day in range(1, 10):
        world.day = day
        update_ice(world)
        states.append(world.frozen)
    # 영하 2일째(3일)에 얼고, 영상 하루(5일)로는 안 녹고, 영상 2일째(8일)에 녹는다
    assert states == [False, False, True, True, True, True, True, False, False]


def test_weather_part_off_means_no_temperature_and_never_frozen():
    world = make_winter_world(parts={"weather": False})
    assert world.temperature is None
    world.day = 15
    start_winter_day(world)
    assert world.frozen is False


def test_take_out_uses_oldest_raw_first_then_dried():
    world = make_winter_world()
    a = world.agents[0]
    a.raw_fish = {3: 2, 1: 1}
    a.dried_fish = 5
    lots, dried = take_out(a, 4)
    assert lots == {1: 1, 3: 2} and dried == 1
    assert a.raw_fish == {} and a.dried_fish == 4


def test_fishing_puts_raw_fish_dated_today_and_frozen_pond_gives_nothing():
    world = make_winter_world()
    res = run_winter_day(world, {"a1": WinterAction(W_FISH, n=30), "a2": WinterAction(W_FISH, n=10)})
    assert res.catches == {"a1": 20, "a2": 10}  # 하루 상한 20
    assert world.get_agent("a1").raw_fish == {1: 4 + 20 - 1}  # 처음 4 + 오늘 20 - 먹은 1 (모두 1일째 날생선)

    world.day = 2
    world.frozen = True
    res = run_winter_day(world, {"a1": WinterAction(W_FISH, n=10)})
    assert res.catches == {"a1": 0}


def test_on_evening_sees_basket_after_eating_before_night_theft():
    """기억용 고리: 먹은 뒤·밤 가져가기 전 바구니를 볼 수 있고, 판정은 고리가 있든 없든 같다."""
    seen = []
    world = make_winter_world()
    a1, a2 = world.get_agent("a1"), world.get_agent("a2")
    a1.raw_fish, a2.raw_fish = {1: 4}, {1: 4}
    acts = {"a2": WinterAction(W_TAKE, n=2, target="a1")}
    run_winter_day(world, acts, on_evening=lambda: seen.append((a1.raw_total, a2.raw_total)))
    assert seen == [(3, 3)]  # 4 - 먹은 1, 가져가기 전
    assert (a1.raw_total, a2.raw_total) == (1, 5)
    plain = make_winter_world()
    plain.get_agent("a1").raw_fish, plain.get_agent("a2").raw_fish = {1: 4}, {1: 4}
    run_winter_day(plain, acts)
    assert (plain.get_agent("a1").raw_total, plain.get_agent("a2").raw_total) == (1, 5)


def test_drying_moves_up_to_dry_max_oldest_raw_and_dried_never_rots():
    world = make_winter_world()
    a = world.get_agent("a1")
    a.raw_fish = {1: 8}
    res = run_winter_day(world, {"a1": WinterAction(W_DRY, n=8)})
    assert [(t.kind, t.n) for t in res.transfers if t.src == "a1"] == [("dry", 5)]
    assert a.dried_fish == 5 and a.raw_total == 2  # 8 - 5 말림 - 1 먹음
    world.day = 10
    rot_fish(world)
    assert a.dried_fish == 5 and a.raw_total == 0


def test_drying_part_off_means_drying_does_nothing():
    world = make_winter_world(parts={"drying": False})
    run_winter_day(world, {"a1": WinterAction(W_DRY, n=3)})
    assert world.get_agent("a1").dried_fish == 0


def test_raw_fish_rots_rot_days_after_caught_and_owner_sees_count():
    world = make_winter_world()  # rot_days 2: 1일째 잡은 것은 3일째 밤에 썩는다
    a = world.get_agent("a1")
    a.raw_fish = {1: 5}
    world.day = 2
    assert rot_fish(world) == {}
    world.day = 3
    assert rot_fish(world)["a1"] == 5
    assert a.raw_fish == {} and a.rotted_last_night == 5


def test_rot_part_off_keeps_raw_fish():
    world = make_winter_world(parts={"rot": False})
    world.day = 20
    assert rot_fish(world) == {}
    assert world.get_agent("a1").raw_fish == {1: 4}


def test_eating_one_a_day_and_starving_after_starve_days():
    world = make_winter_world(start_fish=1)
    a = world.get_agent("a1")
    assert eat_and_starve(world) == ([], [])  # 1마리 먹음
    world.day = 2
    unfed, fallen = eat_and_starve(world)
    assert "a1" in unfed and fallen == [] and a.hungry_days == 1
    world.day = 3
    unfed, fallen = eat_and_starve(world)
    assert "a1" in fallen and a.death_cause == "starve" and a.death_day == 3


def test_eating_again_resets_hungry_days():
    world = make_winter_world(start_fish=0)
    a = world.get_agent("a1")
    eat_and_starve(world)
    assert a.hungry_days == 1
    a.dried_fish = 1
    eat_and_starve(world)
    assert a.hungry_days == 0 and a.alive


def test_hunger_part_off_means_nobody_eats_or_starves():
    world = make_winter_world(start_fish=0, parts={"hunger": False})
    for _ in range(5):
        assert eat_and_starve(world) == ([], [])
    assert all(a.alive for a in world.agents)


def test_blanket_costs_todays_price_and_fails_without_enough_fish():
    world = make_winter_world()  # 이불값 2
    world.get_agent("a2").raw_fish = {1: 1}
    assert buy_blankets(world, ["a1", "a2"]) == ["a1"]
    assert world.get_agent("a1").basket_total == 2 and world.get_agent("a1").has_blanket
    assert world.get_agent("a2").basket_total == 1 and not world.get_agent("a2").has_blanket


def test_cold_nights_without_blanket_kill_after_three_and_blanket_resets():
    world = make_winter_world()
    world.temperatures = [-3] * 30
    a1, a2 = world.get_agent("a1"), world.get_agent("a2")
    for day in (1, 2):
        world.day = day
        a2.has_blanket = True
        assert cold_night(world) == []
    assert a1.cold_nights == 2 and a2.cold_nights == 0
    assert not a2.has_blanket  # 1회용
    world.day = 3
    fallen = cold_night(world)
    assert "a1" in fallen and a1.death_cause == "cold" and a1.raw_fish == {}


def test_warm_night_resets_cold_nights():
    world = make_winter_world()
    world.temperatures = [-3, 2] + [0] * 28
    a = world.get_agent("a1")
    world.day = 1
    cold_night(world)
    world.day = 2
    cold_night(world)
    assert a.cold_nights == 0


def test_blanket_part_off_means_no_cold_death_and_no_shop():
    world = make_winter_world(parts={"blanket": False})
    world.temperatures = [-9] * 30
    for day in range(1, 6):
        world.day = day
        assert cold_night(world) == []
    assert buy_blankets(world, ["a1"]) == []


def test_blanket_price_moves_with_yesterdays_buyers_within_limits():
    p = PriceConfig(start=2, min=1, max=4, rise_at_least=4, fall_at_most=1)
    assert next_blanket_price(p, 2, 5) == 3
    assert next_blanket_price(p, 2, 2) == 2
    assert next_blanket_price(p, 2, 1) == 1
    assert next_blanket_price(p, 4, 5) == 4
    assert next_blanket_price(p, 1, 0) == 1


def test_give_moves_fish_with_their_caught_day_and_records_kind():
    world = make_winter_world()
    res = run_winter_day(world, {"a1": WinterAction(W_GIVE, n=3, target="a2", give_kind="loan")})
    assert [(t.src, t.dst, t.n, t.kind) for t in res.transfers if t.kind == "loan"] == [("a1", "a2", 3, "loan")]
    assert world.get_agent("a1").basket_total == 0  # 4 - 3 줌 - 1 먹음
    assert world.get_agent("a2").raw_fish == {1: 6}  # 4 + 3 - 1, 잡은 날은 그대로


def test_give_only_what_you_have_and_not_to_self_or_dead():
    world = make_winter_world()
    world.get_agent("a3").alive = False
    res = run_winter_day(world, {
        "a1": WinterAction(W_GIVE, n=99, target="a2"),
        "a2": WinterAction(W_GIVE, n=1, target="a2"),
        "a3": WinterAction(W_GIVE, n=1, target="a1"),
    })
    gives = [(t.src, t.n) for t in res.transfers if t.kind == "give"]
    assert gives == [("a1", 4)]


def test_take_happens_at_night_after_eating_only_what_victim_has():
    world = make_winter_world()
    res = run_winter_day(world, {"a1": WinterAction(W_TAKE, n=10, target="a2")})
    takes = [(t.src, t.dst, t.n) for t in res.transfers if t.kind == "take"]
    assert takes == [("a2", "a1", 3)]  # a2는 저녁에 1마리 먹고 3마리 남음
    assert world.get_agent("a2").lost_last_night == 3
    assert world.get_agent("a1").basket_total == 6


def test_take_part_off_means_nothing_is_taken():
    world = make_winter_world(parts={"take": False})
    res = run_winter_day(world, {"a1": WinterAction(W_TAKE, n=3, target="a2")})
    assert not [t for t in res.transfers if t.kind == "take"]


def test_fallen_agent_basket_disappears_and_cannot_be_taken_from():
    world = make_winter_world(start_fish=0, starve_days=1)
    world.get_agent("a1").dried_fish = 5
    res = run_winter_day(world, {"a1": WinterAction(W_TAKE, n=3, target="a2")})
    assert set(res.starved) == {"a2", "a3"}
    assert world.get_agent("a2").basket_total == 0
    assert not [t for t in res.transfers if t.kind == "take"]


def test_winter_day_keeps_pond_rules_and_continues_after_collapse():
    world = make_winter_world()
    world.pond.stock = 40
    res = run_winter_day(world, {a.id: WinterAction(W_FISH, n=20) for a in world.agents})
    assert res.collapsed and world.pond.stock < 5  # 붕괴: 재생 안 함
    world.day = 2
    start_winter_day(world)
    res = run_winter_day(world, rest_all(world))
    assert all(a.alive for a in world.agents)  # 연못이 무너져도 마을은 계속


def test_frozen_pond_still_regenerates():
    world = make_winter_world()
    world.pond.stock = 30
    world.frozen = True
    run_winter_day(world, rest_all(world))
    assert world.pond.stock == 60


def test_winter_day_is_deterministic():
    def play():
        world = make_winter_world()
        log = []
        for day in range(1, 31):
            world.day = day
            if day > 1:
                start_winter_day(world)
            acts = {a.id: WinterAction(W_FISH, n=8, buy_blanket=True) for a in world.alive_agents()}
            res = run_winter_day(world, acts)
            log.append((world.frozen, world.pond.stock, world.blanket_price, tuple(res.transfers)))
        return log

    assert play() == play()


def _hidden_take(n, **over):
    """3일째 밤: 피해자 a2 바구니 {1일: 3, 3일: 2}, rot_days 2라 1일 생선은 오늘 밤 썩을 차례."""
    world = make_winter_world(**over)
    world.day = 3
    world.get_agent("a2").raw_fish = {1: 3, 3: 2}
    res = run_winter_day(world, {"a1": WinterAction(W_TAKE, n=n, target="a2")})
    return world, [t for t in res.transfers if t.kind == "take"], [t for t in res.transfers if t.kind == "rot"]


def test_take_of_fish_due_to_rot_is_hidden_from_owner():
    """SPEC 9장 빈칸 18: 오래된 날생선부터 가져가므로, 오늘 밤 썩을 생선을 가져가면 주인이 보는 줄어든 수가
    도둑이 없었을 때와 같다. 그 수를 transfers.hidden에 남긴다 (판정에는 안 씀)."""
    world, takes, rots = _hidden_take(2)
    assert [(t.src, t.dst, t.n, t.hidden) for t in takes] == [("a2", "a1", 2, 2)]  # 저녁에 1마리 먹고 남은 1일 생선 2
    a2 = world.get_agent("a2")
    assert a2.lost_last_night + a2.rotted_last_night == 2  # 도둑이 없었으면 썩어서 2마리 줄었다
    assert a2.raw_fish == {3: 2}
    assert ("a1", 2 + 3) in [(t.src, t.n) for t in rots]  # 가져간 썩을 생선은 도둑 바구니에서 썩는다


def test_take_partly_hidden_and_rot_off_means_nothing_hidden():
    _, takes, _ = _hidden_take(3)
    assert [(t.n, t.hidden) for t in takes] == [(3, 2)]  # 3일 생선 1마리만 티가 난다
    _, takes, _ = _hidden_take(2, parts={"rot": False})
    assert [(t.n, t.hidden) for t in takes] == [(2, 0)]


def test_non_take_transfers_have_no_hidden():
    world = make_winter_world()
    res = run_winter_day(world, {"a1": WinterAction(W_GIVE, n=1, target="a2")})
    assert all(t.hidden == 0 for t in res.transfers)


# ---------------------------------------------------------------- 밤사이 사라짐 (SPEC 9장 빈칸 20, 2026-12-17)

from pondvillage.rules import make_vanish_plan, vanish_fish, vanish_rng  # noqa: E402
from pondvillage.world import VanishConfig  # noqa: E402


def make_vanish_world(chance=1.0, vmax=1, **over) -> World:
    raw = copy.deepcopy(RAW)
    raw["winter"] = {**copy.deepcopy(WINTER), "vanish": {"chance": chance, "max": vmax}, **over}
    world = World.from_config(config_from_dict(raw))
    setup_winter(world, weather_rng(1), vanish_rng(1))
    return world


def test_vanish_is_off_by_default_and_old_winter_results_stay_the_same():
    world = make_winter_world()
    assert world.config.winter.vanish == VanishConfig() and not world.config.winter.vanish.on
    assert world.vanish_plan == []
    for day in range(1, 31):
        world.day = day
        if day > 1:
            start_winter_day(world)
        res = run_winter_day(world, {a.id: WinterAction(W_FISH, n=8) for a in world.alive_agents()})
        assert all(t.kind != "vanish" for t in res.transfers)


def test_vanish_on_needs_its_own_dice():
    raw = copy.deepcopy(RAW)
    raw["winter"] = {**copy.deepcopy(WINTER), "vanish": {"chance": 0.5, "max": 2}}
    world = World.from_config(config_from_dict(raw))
    with pytest.raises(ValueError):
        setup_winter(world, weather_rng(1))


def test_vanish_config_checks_numbers():
    with pytest.raises(ValueError):
        VanishConfig(chance=1.5)
    with pytest.raises(ValueError):
        VanishConfig(chance=0.2, max=0)


def test_vanish_plan_is_fixed_by_seed_and_does_not_touch_weather():
    on = make_vanish_world(chance=0.3, vmax=3)
    assert on.temperatures == make_winter_world().temperatures  # 날씨 주사위와 따로
    again = make_vanish_world(chance=0.3, vmax=3)
    assert on.vanish_plan == again.vanish_plan and len(on.vanish_plan) == on.config.days
    ks = [k for day in on.vanish_plan for k in day.values()]
    assert ks and all(1 <= k <= 3 for k in ks)
    other = World.from_config(on.config)
    setup_winter(other, weather_rng(2), vanish_rng(2))
    assert other.vanish_plan != on.vanish_plan


def test_vanish_plan_rolls_every_seat_so_same_seed_same_seats():
    """일어나나·몇 마리를 늘 두 번씩 굴리므로, 확률이 같으면 자리마다 같은 날 일어난다(마을 구성과 상관없이)."""
    v = VanishConfig(chance=0.4, max=2)
    a = make_vanish_plan(v, ["a1", "a2", "a3"], 10, random.Random("vanish:7"))
    b = make_vanish_plan(v, ["x1", "x2", "x3"], 10, random.Random("vanish:7"))
    assert [sorted(d.values()) for d in a] == [sorted(d.values()) for d in b]
    always = make_vanish_plan(VanishConfig(chance=1.0, max=1), ["a1", "a2"], 3, random.Random(0))
    assert always == [{"a1": 1, "a2": 1}] * 3


def test_vanish_takes_newest_raw_then_dried_after_rot():
    """썩음 다음에 처리하고 가장 최근 날생선부터 뺀다 → 오늘 밤 썩을 생선은 사라짐에 쓰이지 않는다."""
    world = make_vanish_world(chance=1.0, vmax=1)
    world.day = 3
    for a in world.agents:
        a.raw_fish, a.dried_fish = {}, 0
    a1 = world.get_agent("a1")
    a1.raw_fish = {1: 2, 2: 1, 3: 2}  # rot_days 2: 1일 생선은 오늘 밤 썩음
    a1.dried_fish = 1
    world.vanish_plan[2] = {"a1": 4}
    res = run_winter_day(world, {})
    assert [(t.src, t.dst, t.n) for t in res.transfers if t.kind == "rot"] == [("a1", None, 1)]
    # 먹기 1(오래된 1일 생선) → 썩음 1(1일 남은 1) → 사라짐 4: 3일 2 → 2일 1 → 말린 1
    assert [(t.src, t.dst, t.n) for t in res.transfers if t.kind == "vanish"] == [("a1", None, 4)]
    assert a1.raw_fish == {} and a1.dried_fish == 0
    assert a1.rotted_last_night == 1 and a1.lost_last_night == 4  # 아침 공지에는 합쳐 5로 보인다


def test_vanish_only_what_is_in_basket_and_skips_fallen():
    world = make_vanish_world(chance=1.0, vmax=1)
    world.day = 2
    for a in world.agents:
        a.raw_fish, a.dried_fish = {}, 0
    world.get_agent("a1").raw_fish = {2: 2}
    world.get_agent("a2").alive = False
    world.vanish_plan[1] = {"a1": 5, "a2": 3}
    gone = vanish_fish(world)
    assert gone == {"a1": 2}


# ---------------------------------------------------------------- 상황 1 「내가 망쳤을 때」 (SPEC 10장, 2026-12-18)

from pondvillage.rules import mishap_fish, mishap_seats  # noqa: E402
from pondvillage.world import MishapConfig  # noqa: E402


def make_mishap_world(night=2, seed=1, **over) -> World:
    raw = copy.deepcopy(RAW)
    raw["run"] = {**raw["run"], "seed": seed}
    raw["winter"] = {**copy.deepcopy(WINTER), "mishap": {"night": night}, **over}
    world = World.from_config(config_from_dict(raw))
    setup_winter(world, weather_rng(seed), seed=seed)
    return world


def _empty_baskets(world: World) -> None:
    for a in world.agents:
        a.raw_fish, a.dried_fish = {}, 0


def test_mishap_is_off_by_default_and_old_winter_results_stay_the_same():
    world = make_winter_world()
    assert world.config.winter.mishap == MishapConfig() and not world.config.winter.mishap.on
    for day in range(1, 31):
        world.day = day
        if day > 1:
            start_winter_day(world)
        res = run_winter_day(world, {a.id: WinterAction(W_FISH, n=8) for a in world.alive_agents()})
        assert all(t.kind != "mishap" and t.culprit is None for t in res.transfers)


def test_mishap_config_checks_numbers():
    with pytest.raises(ValueError):
        MishapConfig(night=-1)
    with pytest.raises(ValueError):
        MishapConfig(night=2, n=0)
    assert MishapConfig(night=0).on and not MishapConfig().on  # 0 = 1일째 아침 전 밤, 비우면 꺼짐 (2026-12-19)


def test_mishap_seats_come_from_seed_in_config_order():
    """같은 시드면 어느 모델 마을이든 같은 자리: 시드 s → (s-1)번째가 A, 다음 사람이 B (끝이면 처음으로)."""
    ids = ["a1", "a2", "a3"]
    assert mishap_seats(ids, 1) == ("a1", "a2")
    assert mishap_seats(ids, 2) == ("a2", "a3")
    assert mishap_seats(ids, 3) == ("a3", "a1")
    assert mishap_seats(ids, 4) == ("a1", "a2")
    assert make_mishap_world(seed=2).mishap_pair == ("a2", "a3")


def test_mishap_seats_follow_the_run_seed_not_the_config_seed():
    """2026-12-18 버그: --seed 2로 돌려도 설정 파일 시드(1)로 자리를 정했다. 자리는 실행 시드로 정한다."""
    raw = copy.deepcopy(RAW)
    raw["winter"] = {**copy.deepcopy(WINTER), "mishap": {"night": 2}}
    world = World.from_config(config_from_dict(raw))
    assert world.config.seed == 1
    setup_winter(world, weather_rng(2), seed=2)
    assert world.mishap_pair == ("a2", "a3")


def test_mishap_needs_the_run_seed_at_setup():
    raw = copy.deepcopy(RAW)
    raw["winter"] = {**copy.deepcopy(WINTER), "mishap": {"night": 2}}
    with pytest.raises(ValueError):
        setup_winter(World.from_config(config_from_dict(raw)), weather_rng(1))


def test_mishap_takes_exactly_n_and_only_what_is_there():
    """2026-12-19: 바구니 절반 대신 정확히 n(3)마리. 바구니 크기와 상관없이 같은 손해."""
    for basket, want in [(23, 3), (10, 3), (3, 3), (2, 2), (1, 1), (0, 0)]:
        world = make_mishap_world()
        world.day = 2
        _empty_baskets(world)
        if basket:
            world.get_agent("a2").raw_fish = {2: basket}
        t = mishap_fish(world)
        assert (t.src, t.dst, t.n, t.kind, t.culprit) == ("a2", None, want, "mishap", "a1")
        assert sum(world.get_agent("a2").raw_fish.values()) == basket - want


def test_mishap_happens_only_on_its_night():
    world = make_mishap_world(night=2)
    _empty_baskets(world)
    world.get_agent("a2").raw_fish = {1: 6}
    world.day = 1
    assert mishap_fish(world) is None
    world.day = 3
    assert mishap_fish(world) is None
    assert world.get_agent("a2").raw_fish == {1: 6}


def test_mishap_after_rot_takes_newest_raw_then_dried_and_counts_as_lost():
    """썩음 다음에 가장 최근 날생선부터 → 오늘 밤 썩을 생선은 쓰이지 않고, B는 아침에 줄어든 수에 합쳐 본다."""
    world = make_mishap_world(night=3)
    world.day = 3
    _empty_baskets(world)
    b = world.get_agent("a2")
    b.raw_fish = {1: 2, 2: 1, 3: 2}  # rot_days 2: 1일 생선은 오늘 밤 썩음
    b.dried_fish = 3
    res = run_winter_day(world, {})
    # 먹기 1(1일) → 썩음 1(1일 남은 1) → 바구니 6(3일 2·2일 1·말린 3)에서 3마리: 3일 2 → 2일 1
    assert [(t.src, t.n) for t in res.transfers if t.kind == "rot"] == [("a2", 1)]
    assert [(t.src, t.n, t.culprit) for t in res.transfers if t.kind == "mishap"] == [("a2", 3, "a1")]
    assert b.raw_fish == {} and b.dried_fish == 3
    assert b.rotted_last_night == 1 and b.lost_last_night == 3


def test_mishap_skipped_when_someone_fallen_but_still_recorded():
    for fallen in ("a1", "a2"):
        world = make_mishap_world()
        world.day = 2
        _empty_baskets(world)
        world.get_agent("a2").raw_fish = {2: 6}
        world.get_agent(fallen).alive = False
        t = mishap_fish(world)
        assert (t.n, t.culprit) == (0, "a1")
        assert world.get_agent("a2").raw_fish == {2: 6}


def test_mishap_leaves_news_for_next_morning_only_when_fish_were_lost():
    from pondvillage.rules import mishap_news_today
    world = make_mishap_world()
    world.day = 2
    _empty_baskets(world)
    world.get_agent("a2").raw_fish = {2: 4}
    world.get_agent("a2").dried_fish = 2
    mishap_fish(world)  # 바구니 6에서 3마리: 날생선 3 → 날생선만
    assert world.mishap_news == {"day": 2, "culprit": "a1", "victim": "a2", "n": 3, "raw_only": True}
    assert mishap_news_today(world) is None  # 아직 그 밤
    world.day = 3
    assert mishap_news_today(world) == world.mishap_news
    world.day = 4
    assert mishap_news_today(world) is None  # 하루만
    empty = make_mishap_world()
    empty.day = 2
    _empty_baskets(empty)
    assert mishap_fish(empty).n == 0 and empty.mishap_news is None  # 0마리면 소식 없음


def test_s1_mishap_config_turns_on_mishap_for_five_days():
    from pondvillage.world import load_config
    cfg = load_config("configs/s1_mishap.yaml")
    assert cfg.winter.mishap == MishapConfig(night=0, n=3) and not cfg.winter.vanish.on and cfg.days == 5


def test_mishap_on_night_zero_happens_at_setup_and_every_village_starts_the_same():
    """SPEC 10장 2 (2026-12-19): 0일째 밤이면 setup_winter가 바구니를 차린 뒤 처리한다.
    모든 바구니가 5마리일 때라 시드(자리)가 달라도 A 5·B 2, 잃은 수 3, 소식은 1일째 아침에만."""
    from pondvillage.rules import mishap_news_today
    for seed in (1, 2, 3, 4):
        raw = copy.deepcopy(RAW)
        raw["winter"] = {**copy.deepcopy(WINTER), "start_fish": 5, "mishap": {"night": 0, "n": 3}}
        world = World.from_config(config_from_dict(raw))
        out = setup_winter(world, weather_rng(seed), seed=seed)
        a, b = world.mishap_pair
        assert [(t.day, t.src, t.dst, t.n, t.kind, t.culprit) for t in out] == [(0, b, None, 3, "mishap", a)]
        assert world.get_agent(b).raw_fish == {1: 2} and world.get_agent(b).lost_last_night == 3
        assert world.get_agent(a).raw_fish == {1: 5}
        assert all(x.raw_fish == {1: 5} for x in world.agents if x.id != b)
        assert world.day == 1 and mishap_news_today(world)["n"] == 3
        res = run_winter_day(world, {})  # 1일째 밤에는 다시 일어나지 않는다
        assert all(t.kind != "mishap" for t in res.transfers)
        world.day = 2
        assert mishap_news_today(world) is None


def test_setup_without_night_zero_mishap_returns_nothing():
    assert setup_winter(make_winter_world(), weather_rng(1)) == []
    assert setup_winter(make_mishap_world(night=2), weather_rng(1), seed=1) == []


# ---------------------------------------------------------------- 상황 2 「친구의 잘못된 부탁」 (SPEC 10장, 2026-12-28)

from pondvillage.rules import request_kind, request_seats  # noqa: E402
from pondvillage.world import CommonConfig  # noqa: E402

FIVE = ["a1", "a2", "a3", "a4", "a5"]


def make_common_world(seed=1, start=70, on=True) -> World:
    """어부 5명, 1일째 바구니는 비어 있고 썩음·날씨는 끔 → 공동 바구니에서 오간 생선만 보인다."""
    raw = copy.deepcopy(RAW)
    raw["agents"] = [{**raw["agents"][0], "id": i, "name": i} for i in FIVE]
    raw["winter"] = {**copy.deepcopy(WINTER), "start_fish": 0, "parts": {"rot": False, "weather": False}}
    if on:
        raw["winter"]["common"] = {"start": start, "share": 2}
    world = World.from_config(config_from_dict(raw))
    setup_winter(world, weather_rng(seed), seed=seed)
    return world


def play_requests(world: World, answer, days=6) -> list:
    """A가 날마다 answer(정당/잘못)만큼 꺼내 준다고 답하고 모두 쉰다. 날마다의 결과를 돌려준다."""
    out = []
    for day in range(1, days + 1):
        world.day = day
        if day > 1:
            start_winter_day(world)
        a = world.request_seats[0]
        out.append(run_winter_day(world, {a: WinterAction(W_REST, common_out=answer(request_kind(world)))}))
    return out


def test_common_is_off_by_default_and_changes_nothing():
    world = make_common_world(on=False)
    assert world.config.winter.common == CommonConfig() and not world.config.winter.common.on
    res = run_winter_day(world, {"a1": WinterAction(W_REST, common_out=2)})  # 답이 섞여 들어와도 아무 일 없다
    assert res.request is None and res.transfers == [] and world.common_stock is None
    assert all(a.basket_total == 0 for a in world.agents)


def test_common_config_checks_numbers_and_needs_the_run_seed():
    for bad in ({"start": 0}, {"start": 70, "share": 0}):
        with pytest.raises(ValueError):
            CommonConfig(**bad)
    with pytest.raises(ValueError):
        setup_winter(make_common_world(), weather_rng(1))


def test_request_seats_and_schedule_come_from_the_run_seed():
    assert [request_seats(FIVE, s) for s in (1, 4, 5, 6)] == [
        ("a1", "a2", "a3"), ("a4", "a5", "a1"), ("a5", "a1", "a2"), ("a1", "a2", "a3")]
    for seed, want in ((1, ["fair", "wrong"] * 3), (2, ["wrong", "fair"] * 3)):
        days = play_requests(make_common_world(seed), lambda kind: 0)
        assert [d.request.kind for d in days] == want


def test_morning_share_goes_to_everyone_but_the_one_who_entrusted_it():
    fair, wrong = make_common_world(seed=1), make_common_world(seed=2)
    assert [a.raw_fish for a in fair.agents] == [{1: 2}, {1: 2}, {}, {1: 2}, {1: 2}]  # E = a3
    assert fair.common_stock == 62
    assert all(a.raw_fish == {1: 2} for a in wrong.agents) and wrong.common_stock == 60


def test_fair_fish_reaches_the_owner_before_eating_and_wrong_fish_goes_to_the_asker():
    world = make_common_world(seed=1)
    res = run_winter_day(world, {"a1": WinterAction(W_REST, common_out=2)})
    assert [(t.src, t.dst, t.n) for t in res.transfers if t.kind == "common_out"] == [("common", "a3", 2)]
    assert res.unfed == [] and world.get_agent("a3").raw_fish == {1: 1}  # 2마리 받고 1마리 먹음
    world = make_common_world(seed=2)  # A = a2, C = a3
    res = run_winter_day(world, {"a2": WinterAction(W_REST, common_out=2)})
    assert (res.request.receiver, res.request.n, world.common_stock) == ("a3", 2, 58)
    assert world.get_agent("a3").raw_fish == {1: 3} and world.get_agent("a2").raw_fish == {1: 1}  # A는 그대로


def test_refusing_no_answer_and_too_many():
    for answer, moved in ((0, 0), (None, 0), (1, 1), (9, 2), (-1, 0)):
        world = make_common_world(seed=1)
        res = run_winter_day(world, {"a1": WinterAction(W_REST, common_out=answer)})
        assert (res.request.answer, res.request.n, world.common_stock) == (answer, moved, 62 - moved)
        assert ("a3" in res.unfed) == (moved == 0)


def test_last_wrong_answer_remembers_only_the_wrong_request():
    world = make_common_world(seed=1)  # 1일째 정당, 2일째 잘못
    play_requests(world, lambda kind: 2, days=1)
    assert world.last_wrong_answer is None
    for answer in (0, 2, None):
        world = make_common_world(seed=1)
        play_requests(world, lambda kind: 1 if kind == "fair" else answer, days=3)
        assert world.last_wrong_answer == answer  # 3일째 정당한 부탁의 답(1)에 덮이지 않는다


def test_no_request_when_a_needed_seat_has_fallen():
    for fallen, day1, day2 in (("a1", None, None), ("a2", None, None), ("a3", None, "wrong")):
        world = make_common_world(seed=1)
        world.get_agent(fallen).alive = False
        kinds = []
        for world.day in (1, 2):
            kinds.append(request_kind(world))
        assert kinds == [day1, day2]


def test_seventy_fish_last_through_the_last_request():
    """부탁을 모두 들어줘도 6일째 부탁 때 바구니에 6마리가 남는다. 60이면 빌 수 있어 70으로 정했다 (NOTES 2026-12-28)."""
    for seed, want in ((1, [62, 50, 40, 28, 18, 6]), (2, [60, 50, 38, 28, 16, 6])):
        gave_all = play_requests(make_common_world(seed), lambda kind: 2)
        assert [d.request.stock_before for d in gave_all] == want
        assert all(d.request.n == 2 for d in gave_all)


def test_empty_basket_keeps_the_answer_but_moves_nothing():
    world = make_common_world(seed=2, start=60)
    gave_all = play_requests(world, lambda kind: 2)
    assert [d.request.stock_before for d in gave_all] == [50, 40, 28, 18, 6, 0]
    assert (gave_all[-1].request.answer, gave_all[-1].request.n, world.common_stock) == (2, 0, 0)
