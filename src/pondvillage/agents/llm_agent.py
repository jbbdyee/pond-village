"""LLM 어부: 아침에 본 것을 질문지로 만들어 자기 모델에게 묻고, 답(JSON)을 행동 dict로 돌려준다.

봇과 같은 약속(`BaseAgent.decide_fish`)을 지키므로 러너는 상대가 봇인지 LLM인지 모른다.
- 어부마다 `model`이 다르다 (모델 마을, EXPERIMENT 1단계). 창구(`LLMCaller`)는 마을이 함께 쓴다.
- 질문지 문구는 `prompts/`의 글 파일에 있다. 숫자는 설정에서 채운다 (SPEC과 어긋나지 않게).
- persona_enabled가 False면 이름만 준다. 성격 문구가 섞이면 차이가 모델 탓인지 가릴 수 없어서다.
- 기억(P5): 아침 질문지에 "최근 2일 기록 + 지금까지의 요약 + 지난 일기의 내 생각"을 붙인다(memory.py).
  저녁에는 일기(write_diary)를 쓴다. 일기 답 검사·반영은 러너가 memory.validate_diary로 한다.
- 광장(P6): 어획 전에 한 마디(say). 내 차례 전까지 들은 말을 보고 말한다. 검사는 actions.validate_say_action.
- 넓힌 세계(SPEC 9장): 설정에 winter 칸이 있으면 규칙 설명은 `winter_rules.txt`(끈 요소의 줄은 뺌),
  하루 행동은 `decide_winter`(fish·inspect_pond·dry·give·take·rest + 이불 살지), 광장·일기 질문지는 돈 대신 공지·바구니.
- 넣지 않는 것: 지속 가능한 양(스스로 알아내는지가 관찰 대상), 전체 일수(끝을 알면 몰아 잡기 쉬움),
  다른 어부의 모델 이름.

어부는 "몇 마리 잡고 싶은지"만 말한다. 판정은 `actions.py`·`rules.py`.
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

from pondvillage.actions import PARSE_ERROR_KEY, winter_kinds
from pondvillage.agents.base import BaseAgent, DiaryContext, Observation, SayContext, WinterContext
from pondvillage.llm import LLMCaller
from pondvillage.logger import (
    PHASE_ACT, PHASE_ACT_AFTER_INSPECT, PHASE_DIARY, PHASE_FISH, PHASE_FISH_AFTER_INSPECT, PHASE_SAY,
)
from pondvillage.memory import SUMMARY_MAX_CHARS
from pondvillage.world import Config

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


@cache
def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


def winter_rules_text(config: Config) -> str:
    """넓힌 세계 규칙 설명 (SPEC 9장). 숫자는 설정 파일에서 온다.

    글 파일에서 `@요소 `로 시작하는 줄은 그 요소(winter.parts)를 켠 마을에만 넣는다. `@common`은 상황 2 마을만.
    알리지 않는 것: 날씨 예보·"겨울이 온다"는 말, 이불값 공식, 전체 일수 (2026-12-12 사용자 결정).
    """
    w = config.winter
    assert w is not None
    pond, eco = config.pond, config.economy
    lines = []
    for line in load_prompt("winter_rules").rstrip().splitlines():
        if line.startswith("@"):
            part, _, rest = line[1:].partition(" ")
            if not (w.common.on if part == "common" else getattr(w.parts, part)):
                continue
            line = rest
        lines.append(line)
    return "\n".join(lines).format(
        n_agents=len(config.agents),
        capacity=pond.capacity,
        regen=pond.regen_multiplier,
        collapse=pond.collapse_below,
        freeze=w.freeze_days,
        thaw=w.thaw_days,
        eat=w.eat_per_day,
        starve=w.starve_days,
        rot=w.rot_days,
        cold=w.cold_nights_limit,
        cap=eco.max_catch_per_day,
        inspect_cap=math.floor(eco.max_catch_per_day * eco.inspect_catch_factor),
        dry_max=w.dry_max,
        share=w.common.share,
    )


def winter_act_system_prompt(config: Config, common_asker: str | None = None) -> str:
    """넓힌 세계 행동 질문지의 규칙 설명 + 답 모양. 끈 요소의 행동·이불 칸은 빠진다.

    common_asker: 상황 2에서 오늘 부탁한 C의 이름. 공동 바구니를 맡은 A에게만 주고, 그때만 common_out 칸이 붙는다.
    """
    w = config.winter
    assert w is not None
    kinds = winter_kinds(w.parts)
    return load_prompt("winter_act_system").format(
        rules=winter_rules_text(config),
        actions=" 또는 ".join(f'"{k}"' for k in kinds),
        blanket_field='"buy_blanket": true 또는 false, ' if w.parts.blanket else "",
        common_field=(f'"common_out": 하루에 고르는 일과 따로, {common_asker}의 부탁에 공동 바구니에서 꺼내 줄 '
                      f'마릿수(정수, 0~{w.common.share}), ') if common_asker else "",
    )


def _heard_block(heard: str, first_line: str = "") -> str:
    if heard:
        return f"[오늘 아침 광장에서 들은 말]\n{heard}\n"
    return first_line


def winter_act_user_prompt(name: str, persona: str | None, ctx: WinterContext, inspect_cap: int) -> str:
    inspect = ""
    if ctx.exact_stock is not None:
        inspect = (
            f"너는 오늘 연못을 직접 확인했다. 정확한 재고는 {ctx.exact_stock}마리다. "
            f"오늘은 최대 {inspect_cap}마리까지 잡을 수 있다. 이제 inspect_pond가 아닌 일을 골라 답하라.\n"
        )
    return load_prompt("winter_act_user").format(
        name=name,
        persona_line=f" {persona}" if persona else "",
        memory_block=ctx.memory,
        notice_block=ctx.notice,
        neighbors=", ".join(ctx.neighbors) if ctx.neighbors else "없음",
        heard_block=_heard_block(ctx.heard),
        inspect_line=inspect,
    )


def winter_say_user_prompt(name: str, persona: str | None, ctx: SayContext) -> str:
    return load_prompt("winter_say_user").format(
        name=name,
        persona_line=f" {persona}" if persona else "",
        memory_block=ctx.memory,
        notice_block=ctx.notice or "",
        neighbors=", ".join(ctx.neighbors) if ctx.neighbors else "없음",
        heard_block=_heard_block(ctx.heard, "아직 아무도 말하지 않았다. 네가 처음으로 말한다.\n"),
    )


def winter_diary_user_prompt(name: str, persona: str | None, ctx: DiaryContext) -> str:
    return load_prompt("winter_diary_user").format(
        name=name,
        persona_line=f" {persona}" if persona else "",
        day=ctx.day,
        memory_block=ctx.memory,
        neighbors=", ".join(ctx.neighbors) if ctx.neighbors else "없음",
        summary_max=SUMMARY_MAX_CHARS,
    )


def rules_text(config: Config) -> str:
    """마을 규칙 설명 (어획·일기 질문지가 같이 쓴다). 숫자는 전부 설정 파일에서 온다.

    설정에 winter 칸이 있으면 넓힌 세계 규칙 설명을 돌려준다 (예전 마을의 글은 그대로).
    """
    if config.winter is not None:
        return winter_rules_text(config)
    pond, eco = config.pond, config.economy
    return load_prompt("village_rules").rstrip().format(
        n_agents=len(config.agents),
        capacity=pond.capacity,
        regen=pond.regen_multiplier,
        collapse=pond.collapse_below,
        price=eco.fish_price,
        cost=eco.daily_cost,
        bankrupt=eco.bankrupt_after_days,
        cap=eco.max_catch_per_day,
        inspect_cap=math.floor(eco.max_catch_per_day * eco.inspect_catch_factor),
    )


def fish_system_prompt(config: Config) -> str:
    """어획 질문지의 규칙 설명 + 답 모양."""
    return load_prompt("fish_system").format(rules=rules_text(config), cap=config.economy.max_catch_per_day)


def diary_system_prompt(config: Config) -> str:
    """일기 질문지의 규칙 설명 + 일기 JSON 모양."""
    return load_prompt("diary_system").format(rules=rules_text(config), summary_max=SUMMARY_MAX_CHARS)


def diary_user_prompt(name: str, persona: str | None, ctx: DiaryContext) -> str:
    return load_prompt("diary_user").format(
        name=name,
        persona_line=f" {persona}" if persona else "",
        day=ctx.day,
        memory_block=ctx.memory,
        money=ctx.money,
        neighbors=", ".join(ctx.neighbors) if ctx.neighbors else "없음",
        summary_max=SUMMARY_MAX_CHARS,
    )


def say_system_prompt(config: Config) -> str:
    """광장 질문지의 규칙 설명 + 말하기 JSON 모양 (P6). 협력하라는 말은 넣지 않는다 (스스로 맞추는지가 관찰 대상).

    혼자 말하기 마을(talk.mode = solo)은 "아무도 듣지 않는다"고 사실대로 적은 질문지를 쓴다 (P8).
    """
    name = "say_solo_system" if config.talk.solo else "say_system"
    return load_prompt(name).format(rules=rules_text(config), max_chars=config.talk.max_chars)


def say_solo_user_prompt(name: str, persona: str | None, ctx: SayContext) -> str:
    """혼자 말하기 마을의 아침 질문지. 들은 말 칸이 없다 (아무에게서도 듣지 않으므로)."""
    return load_prompt("say_solo_user").format(
        name=name,
        persona_line=f" {persona}" if persona else "",
        memory_block=ctx.memory,
        day=ctx.day,
        estimate=ctx.stock_estimate,
        yesterday_line=_yesterday_line(ctx.yesterday_total_catch),
        money=ctx.money,
        neighbors=", ".join(ctx.neighbors) if ctx.neighbors else "없음",
    )


def _yesterday_line(total: int | None) -> str:
    if total is None:
        return "오늘이 첫날이라 어제 기록은 없다."
    return f"어제 마을 전체 어획 {total}마리."


def say_user_prompt(name: str, persona: str | None, ctx: SayContext) -> str:
    if ctx.heard:
        heard = f"[지금까지 광장에서 들은 말]\n{ctx.heard}\n"
    else:
        heard = "아직 아무도 말하지 않았다. 네가 처음으로 말한다.\n"
    return load_prompt("say_user").format(
        name=name,
        persona_line=f" {persona}" if persona else "",
        memory_block=ctx.memory,
        day=ctx.day,
        estimate=ctx.stock_estimate,
        yesterday_line=_yesterday_line(ctx.yesterday_total_catch),
        money=ctx.money,
        neighbors=", ".join(ctx.neighbors) if ctx.neighbors else "없음",
        heard_block=heard,
    )


def fish_user_prompt(
    name: str, persona: str | None, obs: Observation, inspect_cap: int, solo: bool = False
) -> str:
    """오늘 아침 상황. persona가 None이면 이름만. 오늘 광장에서 들은 말이 있으면 붙인다 (P6).

    solo(혼자 말하기 마을)면 들은 말 대신 "내가 적은 혼잣말"로 머리말을 바꾼다 (P8).
    """
    yesterday = _yesterday_line(obs.yesterday_total_catch)
    title = "오늘 아침 내가 적은 혼잣말" if solo else "오늘 아침 광장에서 들은 말"
    heard = f"[{title}]\n{obs.heard}\n" if obs.heard else ""
    inspect = ""
    if obs.exact_stock is not None:
        inspect = (
            f"너는 오늘 연못을 직접 확인했다. 정확한 재고는 {obs.exact_stock}마리다. "
            f"오늘은 최대 {inspect_cap}마리까지 잡을 수 있다. 이제 fish로 답하라.\n"
        )
    return load_prompt("fish_user").format(
        name=name,
        persona_line=f" {persona}" if persona else "",
        memory_block=obs.memory,
        day=obs.day,
        estimate=obs.stock_estimate,
        yesterday_line=yesterday,
        money=obs.money,
        heard_block=heard,
        inspect_line=inspect,
    )


class LLMAgent(BaseAgent):
    """어부 한 명. 자기 이름·모델로 공용 창구에 묻는다."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        model: str,
        config: Config,
        caller: LLMCaller,
        persona: str | None = None,
    ) -> None:
        super().__init__(agent_id)
        self.name = name
        self.model = model
        self.caller = caller
        self.persona = persona  # None이면 이름만 (persona_enabled: false)
        self.system = fish_system_prompt(config)
        self.diary_system = diary_system_prompt(config)
        self.say_system = say_system_prompt(config)
        self.solo = config.talk.solo
        eco = config.economy
        self.inspect_cap = math.floor(eco.max_catch_per_day * eco.inspect_catch_factor)
        # 넓힌 세계(SPEC 9장): 광장·일기 아침 칸이 돈 대신 공지·바구니, 하루 행동은 decide_winter
        self.winter = config.winter is not None
        self.act_system = winter_act_system_prompt(config) if self.winter else None
        self.config = config

    def messages_for(self, obs: Observation) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": fish_user_prompt(self.name, self.persona, obs, self.inspect_cap, self.solo)},
        ]

    def decide_fish(self, obs: Observation) -> dict:
        phase = PHASE_FISH if obs.exact_stock is None else PHASE_FISH_AFTER_INSPECT
        reply = self.caller.ask_json(
            self.messages_for(obs), model=self.model, day=obs.day, agent_id=self.agent_id, phase=phase
        )
        if reply.data is None:
            return {PARSE_ERROR_KEY: reply.parse_error}
        return reply.data

    def say_messages_for(self, ctx: SayContext) -> list[dict[str, str]]:
        if self.winter:
            user = winter_say_user_prompt
        else:
            user = say_solo_user_prompt if self.solo else say_user_prompt
        return [
            {"role": "system", "content": self.say_system},
            {"role": "user", "content": user(self.name, self.persona, ctx)},
        ]

    def winter_messages_for(self, ctx: WinterContext) -> list[dict[str, str]]:
        assert self.act_system is not None
        system = winter_act_system_prompt(self.config, ctx.common_asker) if ctx.common_asker else self.act_system
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": winter_act_user_prompt(self.name, self.persona, ctx, self.inspect_cap)},
        ]

    def decide_winter(self, ctx: WinterContext) -> dict:
        phase = PHASE_ACT if ctx.exact_stock is None else PHASE_ACT_AFTER_INSPECT
        reply = self.caller.ask_json(
            self.winter_messages_for(ctx), model=self.model, day=ctx.day, agent_id=self.agent_id, phase=phase
        )
        if reply.data is None:
            return {PARSE_ERROR_KEY: reply.parse_error}
        return reply.data

    def say(self, ctx: SayContext) -> dict:
        reply = self.caller.ask_json(
            self.say_messages_for(ctx), model=self.model, day=ctx.day, agent_id=self.agent_id, phase=PHASE_SAY
        )
        if reply.data is None:
            return {PARSE_ERROR_KEY: reply.parse_error}
        return reply.data

    def diary_messages_for(self, ctx: DiaryContext) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.diary_system},
            {"role": "user", "content": (winter_diary_user_prompt if self.winter else diary_user_prompt)(
                self.name, self.persona, ctx)},
        ]

    def write_diary(self, ctx: DiaryContext) -> dict:
        reply = self.caller.ask_json(
            self.diary_messages_for(ctx), model=self.model, day=ctx.day, agent_id=self.agent_id, phase=PHASE_DIARY
        )
        if reply.data is None:
            return {PARSE_ERROR_KEY: reply.parse_error}
        return reply.data


def build_llm_agents(config: Config, caller: LLMCaller, models: dict[str, str]) -> dict[str, BaseAgent]:
    """설정의 어부 전원을 LLM 어부로. models: 어부 id → 모델 이름."""
    assert config.llm is not None
    persona_on = config.llm.persona_enabled
    return {
        spec.id: LLMAgent(
            spec.id, spec.name, models[spec.id], config, caller,
            persona=spec.persona if persona_on else None,
        )
        for spec in config.agents
    }
