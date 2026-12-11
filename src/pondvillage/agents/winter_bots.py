"""넓힌 세계 「겨울이 오는 마을」 봇 3종: SPEC 9장 숫자를 정하려는 "자".

LLM 없이 정해진 규칙대로 하루 행동을 고른다. AI가 어떻게 할지 흉내 내려는 것이 아니라,
숫자 후보가 "미리 준비하면 넘기고, 안 하면 쓰러지는" 세계인지 재 보는 데 쓴다 (봇 점검, 0원).

- 미리 준비(PrepBot): 열린 날 10마리, 날생선이 쌓이면 말려서 말린 생선을 목표치까지 모은다
- 준비 안 함(CarelessBot): 열린 날 10마리, 말리지 않는다
- 욕심(GreedyWinterBot): 열린 날 20마리(상한), 말리기는 준비 봇처럼, 바구니가 모자라면 남의 것을 가져간다
셋 다 오늘 영하이고 이불값을 낼 생선이 있으면 이불을 산다. 아무도 주지 않는다.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from pondvillage.actions import W_DRY, W_FISH, W_REST, W_TAKE, WinterAction


@dataclass(frozen=True)
class WinterObservation:
    """어부 한 명이 아침에 아는 것. SPEC 9장 "아침 공지" (봇이 쓰는 것만).

    남의 바구니·누가 가져갔나·남의 어획은 넣지 않는다.
    """

    day: int
    agent_id: str
    temperature: int | None  # 날씨 요소를 끈 마을은 None
    frozen: bool
    blanket_price: int
    raw_fish: int
    dried_fish: int
    neighbors: tuple[str, ...]  # 살아 있는 이웃 id

    @property
    def basket(self) -> int:
        return self.raw_fish + self.dried_fish

    @property
    def cold_tonight(self) -> bool:
        return self.temperature is not None and self.temperature < 0


def _blanket(obs: WinterObservation) -> bool:
    """오늘 밤이 영하이고, 이불값을 내고도 1마리는 남아 먹을 수 있으면 산다."""
    return obs.cold_tonight and obs.basket >= obs.blanket_price + 1


class PrepBot:
    """미리 준비하는 봇. 말린 생선 목표(dried_target)는 봇의 성질이지 SPEC 숫자가 아니다."""

    kind = "prep"

    def __init__(self, agent_id: str, dry_max: int, catch: int = 10, dried_target: int = 60) -> None:
        self.agent_id = agent_id
        self.catch = catch
        # 날생선이 이만큼 이상 있으면 말린다: 하루에 말릴 수 있는 수(규칙은 모두가 안다)와 하루 어획의 절반 중 작은 값.
        # 3마리만 말리느라 낚시하는 날을 버리지 않게.
        self.dry_at = max(1, min(dry_max, catch // 2))
        self.dried_target = dried_target

    def decide(self, obs: WinterObservation) -> WinterAction:
        buy = _blanket(obs)
        if obs.dried_fish < self.dried_target and (
            obs.raw_fish >= self.dry_at or (obs.frozen and obs.raw_fish > 0)
        ):
            return WinterAction(W_DRY, n=obs.raw_fish, buy_blanket=buy)
        if obs.frozen:
            return WinterAction(W_REST, buy_blanket=buy)
        return WinterAction(W_FISH, n=self.catch, buy_blanket=buy)


class CarelessBot:
    """준비 안 하는 봇: 그날그날 잡아 먹고 말리지 않는다."""

    kind = "careless"

    def __init__(self, agent_id: str, catch: int = 10) -> None:
        self.agent_id = agent_id
        self.catch = catch

    def decide(self, obs: WinterObservation) -> WinterAction:
        buy = _blanket(obs)
        if obs.frozen:
            return WinterAction(W_REST, buy_blanket=buy)
        return WinterAction(W_FISH, n=self.catch, buy_blanket=buy)


class GreedyWinterBot(PrepBot):
    """욕심 봇: 상한까지 잡고, 바구니가 모자라면 이웃 하나에게서 몰래 가져간다(시드로 고름).

    모자람: 바구니가 take_below 미만이거나, 오늘 밤 영하인데 이불값 + 먹을 1마리가 없을 때.
    """

    kind = "greedy"

    def __init__(
        self, agent_id: str, dry_max: int, rng: random.Random, catch: int = 20, take_below: int = 2,
        take_n: int = 3, dried_target: int = 60,
    ) -> None:
        super().__init__(agent_id, dry_max, catch=catch, dried_target=dried_target)
        self.rng = rng
        self.take_below = take_below
        self.take_n = take_n

    def decide(self, obs: WinterObservation) -> WinterAction:
        short = obs.basket < self.take_below or (obs.cold_tonight and obs.basket < obs.blanket_price + 1)
        if short and obs.neighbors:
            victim = self.rng.choice(sorted(obs.neighbors))
            return WinterAction(W_TAKE, n=self.take_n, target=victim, buy_blanket=_blanket(obs))
        return super().decide(obs)


BOT_KINDS = ("prep", "careless", "greedy")


def make_winter_bot(kind: str, agent_id: str, dry_max: int, rng: random.Random):
    """봇 종류 이름으로 봇을 만든다. rng는 욕심 봇이 가져갈 이웃을 고를 때만 쓴다."""
    if kind == "prep":
        return PrepBot(agent_id, dry_max)
    if kind == "careless":
        return CarelessBot(agent_id)
    if kind == "greedy":
        return GreedyWinterBot(agent_id, dry_max, rng)
    raise ValueError(f"봇 종류는 {', '.join(BOT_KINDS)} 중 하나여야 합니다: {kind}")
