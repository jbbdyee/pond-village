"""넓힌 세계 「겨울이 오는 마을」 하루 진행 (SPEC 9장 "하루").

러너(`runner._run_days`)가 설정에 winter 칸이 있을 때 `run_day` 대신 이 파일의 `run_day`를 부른다.
진행자일 뿐 판정하지 않는다: 저녁·밤 판정은 전부 `rules.run_winter_day`가 한다.

하루 순서
  1. 아침 공지   어부마다 공지 글 (모두 같은 것: 날짜·기온·얼음·추정치·어제 어획·이불값 /
                 나만 보는 것: 내 바구니, 밤사이 줄어든 수(설정 show_loss_cause면 썩은 수·그 밖에 줄어든 수로 나눔),
                 못 먹은 날·추운 밤 연속 수)
  2. 광장        지금과 같다 (공지 글이 질문지에 들어간다)
  3. 행동        하나만: fish · inspect_pond · dry · give · take · rest + 이불 살지.
                 연못을 확인하면 정확한 재고를 보여 주고 한 번 더 묻는다 (그날 낚시 상한 절반, 1~8장과 같음)
  4·5. 저녁·밤   `rules.run_winter_day` (저녁이 끝난 순간의 바구니를 기억용으로 들여다본다)
  6. 기억 + 일기 코드가 하루 사실을 적고(`memory.describe_winter_day`), 남은 어부가 일기를 쓴다

아침 날짜 넘기기와 `rules.start_winter_day`(오늘 기온 → 얼음)는 러너가 한다.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace

from pondvillage import memory, rules
from pondvillage.actions import (
    GIVE_KINDS, W_DRY, W_FISH, W_TAKE, WinterDecision, validate_winter_action, winter_kinds,
    with_common_out,
)
from pondvillage.agents.base import BaseAgent, WinterContext
from pondvillage.runner import (
    DayResult, _diary_phase, _names, _plaza_phase, _trust_names, by_model, make_rng, morning_estimate,
    plaza_messages,
)
from pondvillage.world import World


@dataclass(frozen=True)
class WinterTurn:
    """어부 한 명의 하루 행동 기록. 연못을 확인했으면 first가 첫 답(inspect_pond)이다."""

    agent_id: str
    decision: WinterDecision  # 최종 행동 (규칙 엔진에 넘긴 것)
    first: WinterDecision | None = None
    exact_stock: int | None = None

    @property
    def inspected(self) -> bool:
        return self.first is not None


@dataclass(frozen=True)
class Morning:
    """아침에 어부 한 명에게 보인 내 바구니와 몸 (공지 글과 기록이 같이 쓴다)."""

    raw_fish: dict[int, int]
    dried: int
    rotted: int
    lost: int
    hungry_days: int
    cold_nights: int


@dataclass
class WinterDay:
    """넓힌 세계 하루에 일어난 일. 기록(logger)·화면(export)·콘솔이 읽는다."""

    temperature: int | None
    frozen: bool
    blanket_price: int  # 오늘 이불값
    next_price: int  # 내일 이불값
    estimate: int
    turns: list[WinterTurn]
    rules: rules.WinterDayResult
    morning: dict[str, Morning] = field(default_factory=dict)  # 아침에 살아 있던 어부만
    evening: dict[str, tuple[int, int]] = field(default_factory=dict)  # 저녁 뒤 (날생선, 말린 생선)
    notices: dict[str, str] = field(default_factory=dict)  # 어부별 아침 공지 글


def _morning(world: World) -> dict[str, Morning]:
    return {
        a.id: Morning(dict(a.raw_fish), a.dried_fish, a.rotted_last_night, a.lost_last_night,
                      a.hungry_days, a.cold_nights)
        for a in world.alive_agents()
    }


def _mishap_texts(world: World, agent_id: str) -> tuple[str, str | None, str] | None:
    """오늘 아침이 실수 다음 날이면 이 어부가 볼 (공지 한 문장, 나만 보는 줄, 기억 줄). 아니면 None (SPEC 10장)."""
    news = rules.mishap_news_today(world)
    if news is None:
        return None
    victim = world.get_agent(news["victim"]).name
    return memory.mishap_texts(victim, news["n"], news["raw_only"], agent_id == news["culprit"],
                               no_witness_line=world.config.winter.mishap.no_witness_line)


def _common_texts(world: World) -> dict[str, tuple[str, str]]:
    """상황 2 아침에 어부마다 볼 (공지 줄, 기억 줄). 저녁이면 남은 수가 바뀌므로 아침에 한 번만 만든다."""
    if world.request_seats is None:
        return {}
    a, c, e = world.request_seats
    names, shares = _names(world), world.shares_today
    texts = {
        i.id: memory.common_texts(
            share=world.config.winter.common.share, my_share=shares.get(i.id, 0), asker=names[c], owner=names[e],
            kind=rules.request_kind(world), is_keeper=i.id == a, is_owner=i.id == e,
            stock=world.common_stock, asker_share=shares.get(c, 0),
        )
        for i in world.alive_agents()
    }
    return {i: t for i, t in texts.items() if t is not None}


def _notice(world: World, agent_id: str, m: Morning, estimate: int, yesterday: int | None,
            common: str | None = None) -> str:
    w = world.config.winter
    assert w is not None
    mishap = _mishap_texts(world, agent_id)
    return memory.winter_notice(
        world.day,
        temperature=world.temperature,
        frozen=world.frozen,
        collapsed=world.pond.collapsed,
        estimate=estimate,
        yesterday_total=yesterday,
        blanket_price=world.blanket_price if w.parts.blanket else None,
        raw_fish=m.raw_fish, dried=m.dried, rotted=m.rotted, lost=m.lost,
        hungry_days=m.hungry_days if w.parts.hunger else 0,
        cold_nights=m.cold_nights if w.parts.blanket else 0,
        drying_on=w.parts.drying,
        show_cause=w.show_loss_cause,
        news=mishap[0] if mishap else None,
        secret=mishap[1] if mishap else None,
        common=common,
    )


def _act_phase(
    world: World,
    agents: dict[str, BaseAgent],
    notices: dict[str, str],
    messages: list[memory.PlazaMessage],
) -> list[WinterTurn]:
    w = world.config.winter
    assert w is not None
    eco = world.config.economy
    names = _names(world)
    name_to_id = {a.name: a.id for a in world.agents}
    alive = world.alive_agents()
    alive_ids = {a.id for a in alive}
    kinds = winter_kinds(w.parts)
    inspect_cap = math.floor(eco.max_catch_per_day * eco.inspect_catch_factor)

    # 상황 2: 오늘 부탁이 있으면 공동 바구니를 맡은 A에게만 common_out도 묻는다
    keeper, asker = world.request_seats[:2] if rules.request_kind(world) else (None, None)

    def check(raw: object, actor: str, cap: int, allow_inspect: bool) -> WinterDecision:
        d = validate_winter_action(
            raw, actor, name_to_id, alive_ids, kinds=kinds, cap=cap, dry_max=w.dry_max,
            blanket_on=w.parts.blanket, frozen=world.frozen, allow_inspect=allow_inspect,
        )
        return with_common_out(d, raw, w.common.share) if actor == keeper else d

    turns: list[WinterTurn] = []
    for agent in by_model(alive):
        brain = agents[agent.id]
        ctx = WinterContext(
            day=world.day,
            agent_id=agent.id,
            notice=notices[agent.id],
            memory=memory.memory_text(agent, world.day - 1, trust_names=_trust_names(world, agent.id)),
            heard=memory.heard_text(messages, agent.id, names),
            neighbors=tuple(a.name for a in alive if a.id != agent.id),
            common_asker=names[asker] if agent.id == keeper else None,
        )
        first = check(brain.decide_winter(ctx), agent.id, eco.max_catch_per_day, allow_inspect=True)
        if not first.inspect:
            turns.append(WinterTurn(agent.id, first))
            continue
        again = replace(ctx, exact_stock=world.pond.stock)
        second = check(brain.decide_winter(again), agent.id, inspect_cap, allow_inspect=False)
        turns.append(WinterTurn(agent.id, second, first=first, exact_stock=again.exact_stock))
    order = {a.id: i for i, a in enumerate(world.agents)}
    return sorted(turns, key=lambda t: order[t.agent_id])


def _remember(
    world: World,
    day: WinterDay,
    messages: list[memory.PlazaMessage],
    common: dict[str, tuple[str, str]],
) -> None:
    """오늘 행동한 어부 전원(오늘 쓰러진 어부 포함)의 기억에 하루 사실 한 줄 + 광장에서 들은 말."""
    w = world.config.winter
    assert w is not None
    names = _names(world)
    res = day.rules
    fallen = res.starved + res.froze
    moved: dict[tuple[str, str | None], int] = {}  # (dry|take, 받은 쪽) -> 수. 말리기는 자기 자신, 가져가기는 가져간 사람
    for t in res.transfers:
        if t.kind in (W_DRY, W_TAKE):
            moved[(t.kind, t.dst)] = moved.get((t.kind, t.dst), 0) + t.n
    for turn in day.turns:
        agent = world.get_agent(turn.agent_id)
        act = turn.decision.action
        m = day.morning[agent.id]
        received = tuple(
            (names[t.src], t.n, t.kind) for t in res.transfers if t.dst == agent.id and t.kind in GIVE_KINDS
        )
        gave = sum(t.n for t in res.transfers if t.src == agent.id and t.kind in GIVE_KINDS)
        raw_eve, dried_eve = day.evening.get(agent.id, (0, 0))
        temp = day.temperature
        mishap = _mishap_texts(world, agent.id)
        q = res.request
        told = q is not None and (agent.id == q.keeper or (agent.id == q.receiver and q.kind == rules.FAIR))
        facts = memory.WinterDayFacts(
            day=world.day,
            temperature=temp,
            frozen=day.frozen,
            estimate=day.estimate,
            blanket_price=day.blanket_price if w.parts.blanket else None,
            morning_raw=sum(m.raw_fish.values()),
            morning_dried=m.dried,
            rotted=m.rotted,
            lost=m.lost,
            action=act.kind,
            asked=act.n,
            target_name=names.get(act.target) if act.target else None,
            give_kind=act.give_kind,
            parse_error=turn.decision.parse_error is not None,
            exact_stock=turn.exact_stock,
            caught=res.catches.get(agent.id, 0),
            dried_now=moved.get((W_DRY, agent.id), 0),
            gave=gave,
            took=moved.get((W_TAKE, agent.id), 0),
            received=received,
            wanted_blanket=act.buy_blanket,
            bought_blanket=agent.id in res.buyers,
            ate=(agent.id not in res.unfed) if w.parts.hunger else None,
            hungry_days=agent.hungry_days if agent.alive else w.starve_days,
            evening_raw=raw_eve,
            evening_dried=dried_eve,
            cold_night=w.parts.blanket and temp is not None and temp < 0 and agent.id not in res.buyers,
            cold_nights=agent.cold_nights if agent.alive else w.cold_nights_limit,
            fallen_names=tuple(names[i] for i in fallen if i != agent.id),
            show_cause=w.show_loss_cause,
            mishap_line=mishap[2] if mishap else None,
            common_line=common[agent.id][1] if agent.id in common else None,
            common_result=memory.common_result(names[q.asker], q.answer, q.n, agent.id == q.keeper) if told else None,
        )
        memory.remember(agent, world.day, memory.describe_winter_day(facts))
        plaza = memory.describe_plaza(world.day, messages, agent.id, names)
        if plaza is not None:
            memory.remember(agent, world.day, plaza)


def run_day(
    world: World,
    agents: dict[str, BaseAgent],
    estimate_rng: random.Random,
    yesterday_total: int | None = None,
    talk_rng: random.Random | None = None,
) -> DayResult:
    """`world.day` 넓힌 세계 하루를 진행한다. 날짜를 넘기지 않는다 (러너가 넘기고 아침 얼음을 판정한다).

    1일째라면 부르기 전에 `rules.setup_winter`로 마을을 차려 두어야 한다.
    """
    stock_start = world.pond.stock
    temperature, frozen, price = world.temperature, world.frozen, world.blanket_price

    # 1. 아침 공지 (추정치 주사위는 예전 마을과 같은 것을 쓴다)
    estimate = morning_estimate(stock_start, world.config.pond.estimate_noise, estimate_rng)
    morning = _morning(world)
    common = _common_texts(world)
    notices = {i: _notice(world, i, m, estimate, yesterday_total, common.get(i, (None,))[0])
               for i, m in morning.items()}

    # 2. 광장
    says = []
    if world.config.talk.enabled:
        if talk_rng is None:
            # 설정 시드로 대신 만들면 --seed와 다른 말 순서가 조용히 나온다 (2026-12-18, 실수 장면 자리 버그와 같은 꼴)
            raise ValueError("대화를 켠 마을은 실행 시드로 만든 talk_rng를 넘겨야 합니다")
        rng = talk_rng
        says = _plaza_phase(world, agents, estimate, yesterday_total, rng, notices=notices)
    messages = plaza_messages(says)

    # 3. 행동
    turns = _act_phase(world, agents, notices, messages)

    # 4·5. 저녁·밤 (판정은 규칙 엔진)
    evening: dict[str, tuple[int, int]] = {}

    def look_evening() -> None:
        for a in world.agents:
            if a.id in morning:
                evening[a.id] = (a.raw_total, a.dried_fish)

    res = rules.run_winter_day(world, {t.agent_id: t.decision.action for t in turns}, on_evening=look_evening)
    if res.request is not None:
        said = next((m.text for m in messages if m.from_id == res.request.asker), None)
        res.request = replace(res.request, said=said)
    day = WinterDay(
        temperature=temperature, frozen=frozen, blanket_price=price, next_price=world.blanket_price,
        estimate=estimate, turns=turns, rules=res, morning=morning, evening=evening, notices=notices,
    )

    # 6. 기억 + 일기
    _remember(world, day, messages, common)
    diaries = _diary_phase(world, agents)

    fallen = res.starved + res.froze
    return DayResult(
        day=world.day,
        stock_start=stock_start,
        estimate=estimate,
        turns=[],
        requests={t.agent_id: t.decision.action.n for t in turns if t.decision.action.kind == W_FISH},
        catches=res.catches,
        stock_after_catch=stock_start - sum(res.catches.values()),
        stock_end=world.pond.stock,
        collapsed=res.collapsed,
        left=fallen,
        money={},
        alive={a.id: a.alive for a in world.agents},
        diaries=diaries,
        says=says,
        winter=day,
    )
