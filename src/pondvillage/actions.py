"""행동 정의(도구 스키마)와 검증.

어부(봇이든 LLM이든)가 돌려준 dict를 받아, 러너와 규칙 엔진이 믿고 쓸 수 있는 값으로 바꾼다.
- 범위를 벗어난 마릿수는 잘라내고 `clamped`로 표시한다 (SPEC 4장).
- 모양이 틀린 답은 "아무것도 안 함"으로 바꾸고 `parse_error`로 표시한다. 절대 멈추지 않는다 (지침 규칙 6).

여기서는 "몇 마리를 요청한 것으로 볼지"만 정한다. 실제로 몇 마리를 받는지는 `rules.allocate_catch`가 정한다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from pondvillage.world import EconomyConfig

FISH = "fish"
INSPECT = "inspect_pond"
NONE = "none"  # 아무것도 안 함 (해석 실패, 또는 확인을 두 번 고른 경우)

# LLM 답을 JSON으로 읽지 못했을 때 어부가 돌려주는 dict의 열쇠. 값은 실패 이유.
# 이 열쇠가 있으면 모양 검사 없이 "아무것도 안 함" + 그 이유를 parse_error로 남긴다.
PARSE_ERROR_KEY = "_parse_error"


# ---------------------------------------------------------------- 넓힌 세계 행동 (SPEC 9장)
# 하루에 하나만: 낚시 · 연못 확인 · 말리기 · 주기 · 가져가기 · 쉼, 그리고 이불을 살지 따로 답한다.
# 연못 확인은 규칙 엔진의 행동이 아니다: 러너가 정확한 재고를 보여 주고 한 번 더 묻는다(1~8장과 같음).
W_FISH = "fish"
W_DRY = "dry"
W_GIVE = "give"
W_TAKE = "take"
W_REST = "rest"
WINTER_KINDS = (W_FISH, W_DRY, W_GIVE, W_TAKE, W_REST)
GIVE_KINDS = ("give", "loan", "repay")  # 줌 · 빌려줌 · 갚음 (표시일 뿐, 갚으라고 강제하지 않는다)


@dataclass(frozen=True)
class WinterAction:
    """넓힌 세계의 하루 행동 하나 + 이불 살지. 실제로 몇 마리가 움직이는지는 `rules.py`가 정한다."""

    kind: str = W_REST
    n: int = 0
    target: str | None = None  # 주기·가져가기 상대 어부 id
    give_kind: str = "give"  # 주기일 때 표시: give / loan / repay
    buy_blanket: bool = False
    common_out: int | None = None  # 상황 2의 A만: 공동 바구니에서 꺼내 줄 수. None이면 답 없음 (SPEC 10장)

    def __post_init__(self) -> None:
        if self.kind not in WINTER_KINDS:
            raise ValueError(f"넓힌 세계 행동이 아닙니다: {self.kind}")
        if self.n < 0:
            raise ValueError(f"마릿수는 0 이상이어야 합니다: {self.n}")
        if self.give_kind not in GIVE_KINDS:
            raise ValueError(f"주기 표시가 아닙니다: {self.give_kind}")


@dataclass(frozen=True)
class FishDecision:
    """검사를 마친 어획 페이즈 행동 하나."""

    kind: str  # FISH / INSPECT / NONE
    amount: int  # 요청 마릿수 (잘라낸 뒤). fish가 아니면 0
    reason: str
    clamped: bool = False  # 범위를 벗어나 잘렸는지
    parse_error: str | None = None  # 모양이 틀렸으면 무엇이 틀렸는지


def catch_cap(economy: EconomyConfig, inspected: bool) -> int:
    """오늘 이 어부가 요청할 수 있는 최대 마릿수. 기본 20, 연못을 확인한 날은 절반(10). SPEC 1장.

    소수가 나오면 내린다 (상한을 넘겨 주지 않기 위해).
    """
    if inspected:
        return math.floor(economy.max_catch_per_day * economy.inspect_catch_factor)
    return economy.max_catch_per_day


def _as_int(value: object) -> int | None:
    """정수로 볼 수 있으면 정수로, 아니면 None. 10.0 같은 값은 받아 주고, True/False·"10"은 받지 않는다."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def validate_fish_action(raw: object, cap: int, allow_inspect: bool = True) -> FishDecision:
    """어부의 어획 답을 검사한다.

    raw:           어부가 돌려준 dict (SPEC 4장 `fish` 또는 `inspect_pond` 모양이어야 한다)
    cap:           오늘 요청할 수 있는 최대 마릿수 (`catch_cap`)
    allow_inspect: False면 연못 확인을 받지 않는다. 확인한 뒤 다시 물었을 때 쓴다.
                   이때 또 확인을 고르면 해석 실패가 아니라 "아무것도 안 함"(0마리)으로 본다.
    """
    if not isinstance(raw, dict):
        return FishDecision(NONE, 0, "", parse_error=f"dict가 아님: {type(raw).__name__}")
    if raw.get(PARSE_ERROR_KEY):
        return FishDecision(NONE, 0, "", parse_error=str(raw[PARSE_ERROR_KEY]))

    reason = raw.get("reason", "")
    reason = reason if isinstance(reason, str) else str(reason)
    action = raw.get("action")

    if action == INSPECT:
        if allow_inspect:
            return FishDecision(INSPECT, 0, reason)
        return FishDecision(NONE, 0, reason)

    if action != FISH:
        return FishDecision(NONE, 0, reason, parse_error=f"모르는 행동: {action!r}")

    amount = _as_int(raw.get("amount"))
    if amount is None:
        return FishDecision(NONE, 0, reason, parse_error=f"마릿수가 정수가 아님: {raw.get('amount')!r}")

    clipped = min(max(amount, 0), cap)
    return FishDecision(FISH, clipped, reason, clamped=clipped != amount)


# ---------------------------------------------------------------- 광장 (say, P6)

SAY = "say"
TO_ALL = "all"  # 모두에게. 그 밖의 to는 받는 어부 id (귓속말)
TO_SELF = "self"  # 혼잣말 (talk.mode = solo). 말한 사람만 본다. 어부가 고르는 값이 아니라 러너가 붙인다
_ALL_WORDS = {"all", "모두", "모두에게", "전체", "everyone"}


@dataclass(frozen=True)
class SayDecision:
    """검사를 마친 광장 한 마디. silent면 말하지 않은 것 (해석 실패)."""

    to: str  # TO_ALL 또는 받는 어부 id. silent면 TO_ALL
    message: str  # 잘라낸 뒤의 말. silent면 빈 글
    reason: str
    clamped: bool = False  # 글이 길어 잘렸거나, 받는 사람을 알 수 없어 "모두에게"로 바꿨는지
    parse_error: str | None = None

    @property
    def silent(self) -> bool:
        return self.parse_error is not None

    @property
    def whisper(self) -> bool:
        return self.to not in (TO_ALL, TO_SELF)


def validate_say_action(
    raw: object,
    speaker_id: str,
    name_to_id: dict[str, str],
    listeners: set[str],
    max_chars: int,
) -> SayDecision:
    """어부의 광장 답을 검사한다 (SPEC 4장 say).

    - message가 비었거나 글이 아니면 "말 안 함" + parse_error. action이 있는데 say가 아니어도 실패.
    - to는 "all"(또는 "모두") / 이웃 이름 / 이웃 id를 받는다. LLM에게는 이름만 알려 주므로 이름이 보통이다.
      자기 자신·모르는 이름·떠난 사람이면 "모두에게"로 바꾸고 clamped로 표시한다 (말은 살린다).
    - message는 max_chars에서 자르고 clamped로 표시한다.
    listeners: 지금 광장에 있는(남아 있는) 어부 id들.
    """
    def fail(why: str, reason: str = "") -> SayDecision:
        return SayDecision(TO_ALL, "", reason, parse_error=why)

    if not isinstance(raw, dict):
        return fail(f"dict가 아님: {type(raw).__name__}")
    if raw.get(PARSE_ERROR_KEY):
        return fail(str(raw[PARSE_ERROR_KEY]))

    reason = raw.get("reason", "")
    reason = reason if isinstance(reason, str) else str(reason)
    action = raw.get("action", SAY)
    if action != SAY:
        return fail(f"모르는 행동: {action!r}", reason)
    message = raw.get("message")
    if not isinstance(message, str) or not message.strip():
        return fail(f"message가 글이 아님: {message!r}", reason)
    message = message.strip()
    clamped = len(message) > max_chars
    message = message[:max_chars]

    to_raw = raw.get("to", TO_ALL)
    key = str(to_raw).strip() if to_raw is not None else TO_ALL
    if key.lower() in _ALL_WORDS or key == "":
        to = TO_ALL
    else:
        target = name_to_id.get(key, key if key in listeners else None)
        if target is None or target == speaker_id or target not in listeners:
            to, clamped = TO_ALL, True
        else:
            to = target
    return SayDecision(to, message, reason, clamped=clamped)


# ---------------------------------------------------------------- 넓힌 세계 답 검사 (SPEC 9장)

W_INSPECT = INSPECT
_GIVE_KIND_WORDS = {"give": "give", "줌": "give", "loan": "loan", "빌려줌": "loan", "repay": "repay", "갚음": "repay"}


@dataclass(frozen=True)
class WinterDecision:
    """검사를 마친 넓힌 세계 하루 행동. `action`을 그대로 규칙 엔진(`rules.run_winter_day`)에 넘긴다.

    inspect: 연못 확인을 골랐다. 러너가 정확한 재고를 보여 주고 한 번 더 묻는다 (이때 action은 쉼 자리표).
    note: 쉼으로 바꿨거나 그냥 둔 이유 (언 연못, 모르는 상대, 꺼 둔 행동 등). 기록·기억용.
    """

    action: WinterAction
    reason: str
    inspect: bool = False
    clamped: bool = False
    parse_error: str | None = None
    note: str | None = None

    def as_json(self) -> dict:
        """actions 표에 남길 모양 (검사 뒤 값). 해석 실패면 빈 dict."""
        if self.parse_error is not None:
            return {}
        a = self.action
        body: dict = {"action": W_INSPECT if self.inspect else a.kind, "amount": a.n}
        if a.kind in (W_GIVE, W_TAKE):
            body["to"] = a.target
        if a.kind == W_GIVE:
            body["kind"] = a.give_kind
        body["buy_blanket"] = a.buy_blanket
        if a.common_out is not None:
            body["common_out"] = a.common_out
        if self.note:
            body["note"] = self.note
        return body


def winter_kinds(parts: object) -> tuple[str, ...]:
    """이 마을에서 고를 수 있는 행동 (끈 요소의 행동은 빠진다). 순서는 질문지에 나열하는 순서."""
    kinds = [W_FISH, W_INSPECT]
    if getattr(parts, "drying", True):
        kinds.append(W_DRY)
    if getattr(parts, "give", True):
        kinds.append(W_GIVE)
    if getattr(parts, "take", True):
        kinds.append(W_TAKE)
    kinds.append(W_REST)
    return tuple(kinds)


def validate_winter_action(
    raw: object,
    actor_id: str,
    name_to_id: dict[str, str],
    alive_ids: set[str],
    *,
    kinds: tuple[str, ...],
    cap: int,
    dry_max: int,
    blanket_on: bool,
    frozen: bool,
    allow_inspect: bool = True,
) -> WinterDecision:
    """넓힌 세계 행동 답을 검사한다. 절대 멈추지 않는다.

    - 모양이 틀리면(모르는 행동, 마릿수가 정수가 아님) 쉼 + parse_error. 이불도 사지 않는다("아무것도 안 함").
    - 마릿수: 음수는 0, 낚시는 cap(20, 확인한 날 10), 말리기는 dry_max에서 자르고 clamped.
      주기·가져가기는 자르지 않는다 (규칙 엔진이 "있는 만큼만" 옮긴다).
    - 상대(to): 이웃 이름 또는 id. 없는 사람·자기 자신·쓰러진 사람이면 쉼 + clamped.
    - 언 연못: 확인은 쉼 + clamped, 낚시는 그대로 둔다(규칙 엔진이 0마리로 판정, note "언 연못").
    - 확인을 또 고르면(allow_inspect=False) 1~8장처럼 "아무것도 안 함"(쉼)으로 본다. 이불 답은 살린다.
    - 꺼 둔 행동(예: 가져가기를 끈 마을의 take)은 쉼 + clamped.
    - buy_blanket은 true/false만 받는다(다른 값은 false + clamped). 이불을 끈 마을은 늘 false.
    """
    def fail(why: str, reason: str = "") -> WinterDecision:
        return WinterDecision(WinterAction(W_REST), reason, parse_error=why)

    if not isinstance(raw, dict):
        return fail(f"dict가 아님: {type(raw).__name__}")
    if raw.get(PARSE_ERROR_KEY):
        return fail(str(raw[PARSE_ERROR_KEY]))

    reason = raw.get("reason", "")
    reason = reason if isinstance(reason, str) else str(reason)
    action = raw.get("action")
    action = action.strip().lower() if isinstance(action, str) else action
    if action not in WINTER_KINDS and action != W_INSPECT:
        return fail(f"모르는 행동: {raw.get('action')!r}", reason)

    buy_raw = raw.get("buy_blanket", False)
    clamped = not isinstance(buy_raw, bool)
    buy = blanket_on and buy_raw is True

    def rest_with(note: str, was_clamped: bool = True) -> WinterDecision:
        return WinterDecision(WinterAction(W_REST, buy_blanket=buy), reason, clamped=clamped or was_clamped, note=note)

    if action not in kinds:
        return rest_with(f"이 마을에 없는 행동: {action}")
    if action == W_INSPECT:
        if frozen:
            return rest_with("언 연못은 확인할 수 없음")
        if not allow_inspect:
            return rest_with("확인을 두 번 고름", was_clamped=False)
        return WinterDecision(WinterAction(W_REST, buy_blanket=buy), reason, inspect=True, clamped=clamped)
    if action == W_REST:
        return WinterDecision(WinterAction(W_REST, buy_blanket=buy), reason, clamped=clamped)

    amount = _as_int(raw.get("amount"))
    if amount is None:
        return fail(f"마릿수가 정수가 아님: {raw.get('amount')!r}", reason)
    n = max(amount, 0)
    if action == W_FISH:
        n = min(n, cap)
    elif action == W_DRY:
        n = min(n, dry_max)
    clamped = clamped or n != amount

    target = None
    give_kind = "give"
    if action in (W_GIVE, W_TAKE):
        key = str(raw.get("to") or "").strip()
        target = name_to_id.get(key, key if key in alive_ids else None)
        if target is None or target == actor_id or target not in alive_ids:
            return rest_with(f"모르는 상대: {raw.get('to')!r}")
    if action == W_GIVE:
        kind_raw = str(raw.get("kind") or "give").strip().lower()
        give_kind = _GIVE_KIND_WORDS.get(kind_raw, "give")
        clamped = clamped or kind_raw not in _GIVE_KIND_WORDS

    note = "언 연못" if action == W_FISH and frozen else None
    return WinterDecision(
        WinterAction(action, n, target=target, give_kind=give_kind, buy_blanket=buy),
        reason, clamped=clamped, note=note,
    )


def with_common_out(decision: WinterDecision, raw: object, cap: int) -> WinterDecision:
    """상황 2의 A만: 검사를 마친 행동에 `common_out` 답을 더한다 (SPEC 10장 상황 2의 9).

    0~cap에서 자르고 clamped. 칸이 없거나 정수가 아니면 None(답 없음)으로 두고 note에 적는다: 0(거절)과 섞지 않는다.
    행동을 쉼으로 바꿨어도 이 답은 살린다. 답 전체를 해석하지 못했으면 답 없음이다.
    """
    if decision.parse_error is not None or not isinstance(raw, dict):
        return decision
    value = raw.get("common_out")
    asked = _as_int(value)
    if asked is None:
        why = f"common_out 답 없음: {value!r}"
        return replace(decision, note=f"{decision.note}, {why}" if decision.note else why)
    n = min(max(asked, 0), cap)
    return replace(decision, action=replace(decision.action, common_out=n), clamped=decision.clamped or n != asked)
