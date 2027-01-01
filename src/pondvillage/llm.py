"""LLM 호출은 전부 이 모듈에서만 한다 (지침 규칙 2).

- `chat`: 한 번 묻고 글로 받는다. 로컬 주소가 아니면 `allow_paid=True`이고 가격표(`PRICES`)에
  있는 모델일 때만 부른다. 유료 호출에는 "생각하기 끄기"(`REASONING_OFF`)를 함께 보낸다.
- 유료 호출의 세 관문 (지침 규칙 3): ① `allow_paid`(`--paid`) ② 비용 상한(`LLMCaller`가 상한 없는 계량기를
  거절) ③ 가격표에 있는 모델. 하나라도 없으면 부르기 전에 `PaidCallNotAllowed`.
- `load_api_key`: `.env`에서 `OPENROUTER_API_KEY` 한 줄만 읽어 돌려준다. 값은 화면·로그·기록에 남기지 않고,
  프로그램 전체 환경(os.environ)에도 넣지 않는다. 오류 글에는 `redact`로 키 모양을 가린다.
- `parse_json`: 받은 글을 dict로 바꾼다. ```json 상자나 앞뒤 군말이 있어도 첫 { ~ 마지막 }을 읽는다.
- `LLMCaller.ask_json`: 어부가 쓰는 입구. JSON 모드로 묻고, 해석에 실패하면 1번 더 묻고,
  그래도 실패하면 data=None과 parse_error를 돌려준다 (절대 멈추지 않는다, 지침 규칙 6).
  모든 호출을 `record`로 넘겨 `llm_calls`에 남기고, 비용 합계가 상한을 넘으면 멈춘다.
  서버가 429(너무 자주)로 막으면 기다렸다 같은 질문을 다시 보낸다 (최대 6번, 기록·비용 없음, 횟수만 셈).
- `check_ollama`: 러너가 시작할 때 서버가 살아 있고 모델이 다 있는지 5초 안에 확인한다.
  (WSL이 쉬면 Ollama가 꺼져 호출마다 120초씩 멈추기 때문)

실행: uv run python -m pondvillage.llm --ping
      uv run python -m pondvillage.llm --ping --paid --model openai/gpt-6-luna   (유료 1번)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from openai import (
    APIConnectionError, APITimeoutError, BadRequestError, InternalServerError, OpenAI, OpenAIError,
    RateLimitError,
)

DEFAULT_BASE_URL = "http://localhost:11434/v1"
# 개발용 기본 모델 (2026-11-15 결정, configs/base.yaml과 같게 둔다).
DEFAULT_MODEL = "qwen2.5:7b"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
TIMEOUT_SECONDS = 120.0
CHECK_TIMEOUT_SECONDS = 5.0

# ---- 유료 (P9 준비 ④)
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
API_KEY_NAME = "OPENROUTER_API_KEY"
ENV_FILE = Path(".env")
# 100만 토큰당 (입력, 출력) USD. 2026-11-18 OpenRouter 모델 목록 기준 (NOTES P9 준비 ③).
# 생각(reasoning) 토큰은 출력 값으로 청구된다. 값이 바뀌면 여기와 NOTES를 같이 고친다.
PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-6-luna": (0.10, 0.50),
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "google/gemini-3.1-flash-lite": (0.25, 1.50),
    "x-ai/grok-4.3": (1.25, 2.50),
    "qwen/qwen3.8-flash": (0.15, 0.47),
    # 상황 1 본 판의 위 급 3개 (2026-12-20 OpenRouter 모델 목록 기준, 사용자 승인 1안)
    "anthropic/claude-sonnet-5.5": (2.00, 10.00),
    "openai/gpt-6-sol": (2.00, 10.00),
    "google/gemini-3.1-pro-preview": (2.00, 12.00),
}
# OpenRouter의 "생각하기 끄기". exclude(생각을 숨김)는 끄는 게 아니라 값은 그대로 내므로 쓰지 않는다.
# 생각이 꼭 필요한 모델은 이 값을 거절한다 (그럼 LLMUnavailable로 멈춘다).
REASONING_OFF = {"reasoning": {"effort": "none"}}
# 오류 글에 키가 섞여 나오지 않게 가리는 모양 (sk-or-v1-... 등)
_SECRET_PATTERN = re.compile(r"sk-[A-Za-z0-9_\-]{6,}")

# 해석에 실패했을 때 두 번째로 물을 때 덧붙이는 말
RETRY_NUDGE = "방금 답은 JSON으로 읽을 수 없었다. 다른 글 없이 JSON 객체 하나로만 다시 답하라."


class PaidCallNotAllowed(RuntimeError):
    """유료 관문(--paid·비용 상한·가격표·키) 중 하나가 없을 때. 부르기 전에 멈춘다."""


class LLMUnavailable(RuntimeError):
    """서버에 닿지 않거나 모델이 없을 때. 실행을 깔끔히 멈춘다 (크래시 대신 status=error)."""


class CostCapExceeded(RuntimeError):
    """비용 합계가 상한을 넘었을 때. 러너가 status=aborted_cost로 멈춘다 (SPEC 8장)."""


@dataclass(frozen=True)
class LLMResult:
    """호출 한 번의 결과."""

    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    aborted: str | None = None  # 서버가 답을 만들다 스스로 멈췄으면 그 이유 (text는 빈 글)
    reasoning_tokens: int = 0  # 출력 중 "생각" 토큰 (꺼졌으면 0이어야 한다)
    billed_usd: float | None = None  # 서버가 알려 준 실제 청구액 (OpenRouter usage.cost, 없으면 None)
    refused: str | None = None  # 회사 정책 필터가 질문을 거절했으면 그 이유 (text는 빈 글)
    truncated: bool = False  # 답 길이 상한(max_tokens)에 닿아 서버가 끊었으면 True (finish_reason "length")


# 서버는 살아 있는데 모델이 답을 끝내지 못한 경우 (P8에서 만남: 같은 말을 되풀이하다
# Ollama가 "prediction aborted, token repeat limit reached"로 500을 돌려줌). 모델의 "이상한 답"이라
# 서버가 꺼진 것과 달리 실험을 멈추지 않고 해석 실패처럼 다룬다 (지침 규칙 6).
ABORT_MARKERS = ("prediction aborted", "token repeat limit")

# 회사의 정책 필터가 질문지를 거절한 경우 (P9 준비 ④에서 만남: OpenAI가 해롭지 않은 광장 질문지를
# 400 "flagged as potentially violating our usage policy"로 거절). 서버도 키도 멀쩡하므로 실험을 멈추지 않고
# 해석 실패처럼 한 번 더 물은 뒤, 그래도 거절이면 "아무것도 안 함"이 된다. parse_error에 POLICY_REFUSAL을
# 붙여 따로 셀 수 있게 한다 (안 함 = 0마리라 연못을 돕기 때문에, 잦으면 그 모델 마을만 덕을 본다).
POLICY_MARKERS = ("usage policy", "flagged as potentially violating")
POLICY_REFUSAL = "정책 거절"

# 답이 길이 상한(max_tokens)에 닿아 잘린 경우 (2026-12-13 P10 연습 판에서 만남: luna가 정상 JSON 뒤로
# 멈추지 않고 65,536토큰을 이어 씀. P9에도 3번). 상한이 없으면 OpenRouter는 잔액이 적을 때 "가장 길게 쓸
# 경우" 값을 미리 잡아 402로 막기도 한다. 잘린 답은 JSON으로 읽히더라도 믿지 않고, 잘린 글을 붙이지 않은
# 채 같은 질문을 한 번 더 한다. 또 잘리면 "아무것도 안 함", parse_error는 TRUNCATED로 시작해 따로 센다.
TRUNCATED = "답 길이 상한에서 잘림"


# 서버가 "너무 자주 부른다"(429)고 막은 경우 (P9 준비 ④ 뒷정리에서 만남: OpenRouter가 새 계정의 luna를
# 분당 20번으로 제한). 고장이 아니라 "잠깐만"이므로 기다렸다 같은 질문을 다시 보낸다. 질문이 바뀌지 않아
# 실험 결과에는 끼어들지 않고 시간만 든다. 답을 받은 게 아니라서 llm_calls에 적지 않고 비용도 0.
# 서버가 Retry-After(초)를 주면 그만큼(최대 RATE_LIMIT_MAX_WAIT), 없으면 RATE_LIMIT_DEFAULT_WAIT.
# RATE_LIMIT_MAX_TRIES번 기다려도 막히면 지금처럼 LLMUnavailable. 돈이 떨어진 429는 기다려도 안 풀려 바로 멈춘다.
RATE_LIMIT_DEFAULT_WAIT = 30.0
RATE_LIMIT_MAX_WAIT = 120.0
RATE_LIMIT_MAX_TRIES = 6
QUOTA_MARKERS = ("insufficient_quota", "exceeded your current quota")


def is_quota_exhausted(error: Exception) -> bool:
    return isinstance(error, RateLimitError) and any(m in str(error) for m in QUOTA_MARKERS)


def rate_limit_wait(error: RateLimitError) -> float:
    """기다릴 초. 서버의 Retry-After(초)를 따르고, 없거나 읽을 수 없으면 기본값."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    raw = headers.get("retry-after") if hasattr(headers, "get") else None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return RATE_LIMIT_DEFAULT_WAIT
    return min(max(seconds, 1.0), RATE_LIMIT_MAX_WAIT)


def is_policy_refusal(error: Exception) -> bool:
    return isinstance(error, BadRequestError) and any(m in str(error) for m in POLICY_MARKERS)


def is_generation_abort(error: Exception) -> bool:
    return isinstance(error, InternalServerError) and any(m in str(error) for m in ABORT_MARKERS)


@dataclass(frozen=True)
class CallRecord:
    """`llm_calls` 한 줄. 무엇을 묻고 무엇을 받았는지까지 남긴다."""

    day: int | None
    agent_id: str | None
    phase: str | None
    model: str
    prompt: str  # 보낸 messages를 JSON 글로
    response: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    cost_usd: float
    parse_error: str | None  # 이 답을 JSON으로 못 읽었으면 그 이유
    # 아래 둘은 시험 호출 비교용. llm_calls 표에는 적지 않는다 (SPEC 7장 모양 그대로)
    reasoning_tokens: int = 0
    billed_usd: float | None = None


@dataclass(frozen=True)
class JsonReply:
    """`ask_json`의 결과. data가 None이면 두 번 다 해석 실패."""

    data: dict | None
    parse_error: str | None
    calls: int  # 실제로 부른 횟수 (1 또는 2)


def is_local(base_url: str) -> bool:
    return urlparse(base_url).hostname in LOCAL_HOSTS


def redact(text: str) -> str:
    """오류 글 속 키 모양(sk-...)을 가린다. 화면·기록에 키가 새지 않게."""
    return _SECRET_PATTERN.sub("sk-***", text)


def load_api_key(env_file: Path = ENV_FILE, name: str = API_KEY_NAME) -> str:
    """키 하나를 읽어 돌려준다. 이미 환경 변수에 있으면 그것, 없으면 `.env`에서 그 줄만 읽는다.

    `.env` 모양: `이름=값` (앞의 `export `, 값 양쪽 따옴표, `#` 주석 줄은 무시).
    값을 os.environ에 넣지 않고, 어떤 오류 글에도 값을 담지 않는다.
    """
    value = os.environ.get(name, "").strip()
    if not value and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, raw = line.partition("=")
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export "):].strip()
            if key != name:
                continue
            raw = raw.strip()
            if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
                raw = raw[1:-1]
            value = raw.strip()
            break
    if not value:
        raise PaidCallNotAllowed(f"{name} 가 환경 변수에도 {env_file} 에도 없습니다")
    return value


def make_client(base_url: str, timeout: float = TIMEOUT_SECONDS) -> OpenAI:
    # Ollama는 키를 검사하지 않지만 openai 패키지는 빈 키를 거절해서 아무 값이나 넣는다.
    # 로컬이 아니면 .env의 키를 읽어 이 클라이언트에만 넘긴다.
    # 재시도는 우리가 직접 하므로 패키지 자체 재시도는 끈다 (꺼진 서버에서 오래 기다리지 않게).
    api_key = "ollama" if is_local(base_url) else load_api_key()
    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)


def check_paid_allowed(base_url: str, model: str, allow_paid: bool) -> None:
    """유료 관문 ①③: 로컬이 아니면 --paid가 켜져 있고 가격표에 있는 모델이어야 한다."""
    if is_local(base_url):
        return
    if not allow_paid:
        raise PaidCallNotAllowed(f"로컬 주소가 아닙니다: {base_url} (유료 호출은 --paid를 켰을 때만)")
    if model not in PRICES:
        raise PaidCallNotAllowed(f"가격표(PRICES)에 없는 모델입니다: {model} (비용을 셀 수 없어 부르지 않음)")


def _get(obj: object, *path: str) -> object:
    """usage 안쪽 값을 꺼낸다. 필드든 dict든(OpenRouter 추가 필드는 model_extra에) 없으면 None."""
    for key in path:
        if obj is None:
            return None
        if isinstance(obj, dict):
            obj = obj.get(key)
            continue
        value = getattr(obj, key, None)
        if value is None:
            extra = getattr(obj, "model_extra", None) or {}
            value = extra.get(key)
        obj = value
    return obj


def chat(
    messages: list[dict[str, str]],
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    temperature: float = 0.0,
    json_mode: bool = False,
    client: OpenAI | None = None,
    allow_paid: bool = False,
    max_tokens: int | None = None,
    reasoning_effort: str = "none",
) -> LLMResult:
    """LLM에 한 번 묻는다. 유료 관문을 못 넘으면 호출하지 않고 멈춘다.

    json_mode: True면 "JSON 객체 하나로만 답하라"고 서버에 요청한다
               (OpenAI 호환 `response_format={"type": "json_object"}`, Ollama도 지원).
    allow_paid: True일 때만 로컬이 아닌 주소를 부른다. 그때는 생각하기 끄기를 함께 보낸다.
    max_tokens: 답 길이 상한(토큰). None이면 보내지 않는다(서버 기본값). 닿으면 result.truncated.
    reasoning_effort: 유료 호출의 생각하기 단계. 기본 "none"(끔). 로컬에는 보내지 않는다.
    """
    check_paid_allowed(base_url, model, allow_paid)
    client = client or make_client(base_url)
    started = time.perf_counter()
    extra: dict = {"response_format": {"type": "json_object"}} if json_mode else {}
    if not is_local(base_url):
        extra["extra_body"] = REASONING_OFF if reasoning_effort == "none" else {"reasoning": {"effort": reasoning_effort}}
    if max_tokens is not None:
        extra["max_tokens"] = max_tokens
    response = client.chat.completions.create(
        model=model, messages=messages, temperature=temperature, **extra
    )
    latency_ms = round((time.perf_counter() - started) * 1000)
    usage = response.usage
    reasoning = _get(usage, "completion_tokens_details", "reasoning_tokens")
    billed = _get(usage, "cost")
    choice = response.choices[0]
    return LLMResult(
        text=choice.message.content or "",
        model=model,
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        latency_ms=latency_ms,
        reasoning_tokens=int(reasoning) if isinstance(reasoning, (int, float)) else 0,
        billed_usd=float(billed) if isinstance(billed, (int, float)) else None,
        truncated=getattr(choice, "finish_reason", None) == "length",
    )


# ---------------------------------------------------------------- JSON 해석


def parse_json(text: str) -> tuple[dict | None, str | None]:
    """글 → (dict, None) 또는 (None, 실패 이유).

    그대로 읽어 보고, 안 되면 첫 { ~ 마지막 }만 잘라 다시 읽는다 (```json 상자, 앞뒤 군말 대비).
    JSON이어도 객체(dict)가 아니면 실패로 본다.
    """
    candidates = [text.strip()]
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        candidates.append(match.group(0))
    error = "빈 답" if not text.strip() else "JSON 아님"
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as e:
            error = f"JSON 아님: {e.msg}"
            continue
        if isinstance(data, dict):
            return data, None
        error = f"JSON 객체가 아님: {type(data).__name__}"
    return None, error


# ---------------------------------------------------------------- 비용


def is_free(base_url: str) -> bool:
    """로컬 Ollama는 0원."""
    return is_local(base_url)


def estimate_cost(base_url: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """가격표로 센 비용(USD). 로컬은 0. 가격표에 없는 유료 모델은 셀 수 없으므로 멈춘다.

    completion_tokens에는 생각 토큰도 들어 있다 (OpenAI 호환 usage 약속).
    """
    if is_free(base_url):
        return 0.0
    if model not in PRICES:
        raise PaidCallNotAllowed(f"가격표(PRICES)에 없는 모델입니다: {model}")
    price_in, price_out = PRICES[model]
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000


class CostMeter:
    """실행 1회의 비용 합계. 상한을 넘는 순간 CostCapExceeded. 여러 질문을 함께 보내도 빠뜨리지 않고 더한다."""

    def __init__(self, cap_usd: float | None) -> None:
        self.cap_usd = cap_usd
        self.total_usd = 0.0
        self._lock = threading.Lock()

    def add(self, cost_usd: float) -> None:
        with self._lock:
            self.total_usd += cost_usd
        if self.cap_usd is not None and self.total_usd > self.cap_usd:
            raise CostCapExceeded(f"비용 {self.total_usd:.4f} USD가 상한 {self.cap_usd} USD를 넘었습니다")


# ---------------------------------------------------------------- 어부가 쓰는 입구


class LLMCaller:
    """어부들이 함께 쓰는 LLM 창구. 주소·온도·비용 계량기·기록원을 한곳에 묶는다.

    어부마다 다른 것은 `model` 하나뿐이라 `ask_json`에 넘긴다.
    record: CallRecord를 받아 저장하는 함수 (러너가 `RunLogger.log_llm_call`을 꽂는다). 없으면 기록 안 함.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        temperature: float = 0.7,
        *,
        meter: CostMeter | None = None,
        record: Callable[[CallRecord], None] | None = None,
        client: OpenAI | None = None,
        allow_paid: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        max_tokens: int | None = None,
        reasoning_effort: str = "none",
    ) -> None:
        self.base_url = base_url
        self.reasoning_effort = reasoning_effort  # 유료 호출의 생각하기 단계 ("none" = 끔)
        self.max_tokens = max_tokens  # 답 길이 상한. None이면 보내지 않음 (P9까지의 호출 조건)
        self.temperature = temperature
        self.meter = meter or CostMeter(None)
        self.record = record
        self.client = client
        self.allow_paid = allow_paid
        self.sleep = sleep  # 429 기다림용. 시험에서는 실제로 자지 않는 함수를 꽂는다
        self.rate_limit_waits = 0  # 429로 기다린 횟수 (실행 전체)
        self.rate_limit_wait_s = 0.0  # 429로 기다린 초 합계
        # 유료 관문 ②: 로컬이 아니면 상한이 있는 계량기가 꼭 있어야 한다 (지침 규칙 3)
        if not is_local(base_url):
            if not allow_paid:
                raise PaidCallNotAllowed(f"로컬 주소가 아닙니다: {base_url} (유료 호출은 --paid를 켰을 때만)")
            if self.meter.cap_usd is None:
                raise PaidCallNotAllowed("유료 호출에는 비용 상한(cost_cap_usd)이 꼭 있어야 합니다")

    def _call(self, messages: list[dict[str, str]], model: str) -> LLMResult:
        """한 번 부른다. 연결이 끊기면 1번 더, 그래도 안 되면 LLMUnavailable.

        모델이 답을 끝내지 못해 서버가 멈춘 경우(되풀이 한도)는 빈 답 + aborted로 돌려준다 (멈추지 않음).
        429(너무 자주)는 기다렸다 같은 질문을 다시 보낸다. 연결 재시도 횟수와 따로 센다.
        """
        last: Exception | None = None
        attempts = 0
        waits = 0
        while attempts < 2:
            started = time.perf_counter()
            try:
                return chat(
                    messages, model=model, base_url=self.base_url, temperature=self.temperature,
                    json_mode=True, client=self.client, allow_paid=self.allow_paid,
                    max_tokens=self.max_tokens, reasoning_effort=self.reasoning_effort,
                )
            except RateLimitError as e:
                if is_quota_exhausted(e) or waits >= RATE_LIMIT_MAX_TRIES:
                    why = "돈(크레딧) 부족" if is_quota_exhausted(e) else f"{waits}번 기다려도 429"
                    raise LLMUnavailable(redact(f"{model} 호출 실패 ({why}): {e}")) from e
                waits += 1
                seconds = rate_limit_wait(e)
                print(f"  [429] {model}: {seconds:.0f}초 기다렸다 다시 묻기 ({waits}/{RATE_LIMIT_MAX_TRIES})",
                      file=sys.stderr, flush=True)
                self.sleep(seconds)
                self.rate_limit_waits += 1
                self.rate_limit_wait_s += seconds
                continue
            except (APIConnectionError, APITimeoutError) as e:
                last = e
                attempts += 1
            except InternalServerError as e:
                if not is_generation_abort(e):
                    raise LLMUnavailable(redact(f"{model} 호출 실패: {e}")) from e
                latency = round((time.perf_counter() - started) * 1000)
                return LLMResult("", model, 0, 0, latency, aborted=redact(str(e)))
            except BadRequestError as e:
                if not is_policy_refusal(e):
                    raise LLMUnavailable(redact(f"{model} 호출 실패: {e}")) from e
                latency = round((time.perf_counter() - started) * 1000)
                return LLMResult("", model, 0, 0, latency, refused=redact(str(e)))
            except OpenAIError as e:  # 모델 없음·키 틀림 등: 다시 불러도 같다
                raise LLMUnavailable(redact(f"{model} 호출 실패: {e}")) from e
        hint = "Ollama(WSL)가 켜져 있는지 확인하세요." if is_local(self.base_url) else "인터넷 연결을 확인하세요."
        raise LLMUnavailable(redact(f"{self.base_url} 의 {model} 에 닿지 않습니다: {last}. {hint}")) from last

    def ask_json(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        day: int | None = None,
        agent_id: str | None = None,
        phase: str | None = None,
    ) -> JsonReply:
        """JSON 하나를 받아 온다. 해석 실패면 1번 더 묻고, 그래도 실패면 data=None (멈추지 않음).

        모델이 답을 끝내지 못한 경우(aborted)와 정책 필터가 거절한 경우(refused), 답 길이 상한에서
        잘린 경우(truncated)도 해석 실패로 친다. 잘린 답은 JSON으로 읽혀도 쓰지 않는다.
        다시 물을 때는 빈 답을 붙이지 않고 같은 질문을 그대로 한 번 더 한다 (temperature 0.7이라 다른 답이
        나올 수 있다).
        """
        convo = list(messages)
        error: str | None = None
        for attempt in (1, 2):
            result = self._call(convo, model)
            if result.aborted:
                data, error = None, f"모델이 답을 끝내지 못함: {result.aborted}"
            elif result.refused:
                data, error = None, f"{POLICY_REFUSAL}: {result.refused}"
            elif result.truncated:
                data, error = None, f"{TRUNCATED}: {result.completion_tokens}토큰"
            else:
                data, error = parse_json(result.text)
            cost = estimate_cost(self.base_url, model, result.prompt_tokens, result.completion_tokens)
            if self.record is not None:
                self.record(CallRecord(
                    day=day, agent_id=agent_id, phase=phase, model=model,
                    prompt=json.dumps(convo, ensure_ascii=False), response=result.text,
                    prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
                    latency_ms=result.latency_ms, cost_usd=cost, parse_error=error,
                    reasoning_tokens=result.reasoning_tokens, billed_usd=result.billed_usd,
                ))
            self.meter.add(cost)  # 기록한 뒤에 검사: 상한을 넘긴 호출도 남는다
            if data is not None:
                return JsonReply(data, None, attempt)
            if result.aborted or result.refused or result.truncated:
                continue  # 망가진 답을 붙이지 않고 같은 질문을 그대로 다시
            convo = convo + [
                {"role": "assistant", "content": result.text},
                {"role": "user", "content": RETRY_NUDGE},
            ]
        return JsonReply(None, f"두 번 모두 해석 실패: {error}", 2)


# ---------------------------------------------------------------- 시작 전 점검


def check_ollama(base_url: str, models: list[str], client: OpenAI | None = None) -> None:
    """서버가 살아 있고 쓸 모델이 다 있는지 확인한다. 문제가 있으면 LLMUnavailable.

    모델이 없어도 받지 않는다 (다운로드는 사용자에게 먼저 묻는다).
    """
    client = client or make_client(base_url, timeout=CHECK_TIMEOUT_SECONDS)
    try:
        available = {m.id for m in client.models.list()}
    except OpenAIError as e:
        raise LLMUnavailable(
            f"{base_url} 에 닿지 않습니다 ({type(e).__name__}).\n"
            "WSL(Ubuntu)이 쉬면 Ollama가 꺼집니다. Ubuntu 창을 열어 Ollama를 켠 뒤 다시 실행하세요."
        ) from e
    missing = [m for m in dict.fromkeys(models) if m not in available]
    if missing:
        raise LLMUnavailable(
            f"Ollama에 없는 모델: {', '.join(missing)} (있는 모델: {', '.join(sorted(available)) or '없음'})"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="연못마을 LLM 연결 확인")
    parser.add_argument("--ping", action="store_true", help="모델에 인사를 보내고 답을 출력")
    parser.add_argument("--base-url", default=None, help="기본: 로컬 Ollama, --paid면 OpenRouter")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--paid", action="store_true", help="유료 주소 허용 (가격표에 있는 모델만, 1번 호출)")
    parser.add_argument("--reasoning", default="none", help="유료 호출의 생각하기 단계 (기본 none = 끔)")
    parser.add_argument("--max-tokens", type=int, default=None, help="답 길이 상한 (미리 잡는 비용도 줄어든다)")
    args = parser.parse_args(argv)

    if not args.ping:
        parser.print_help()
        return 0

    base_url = args.base_url or (OPENROUTER_BASE_URL if args.paid else DEFAULT_BASE_URL)
    try:
        result = chat(
            [{"role": "user", "content": "한 문장으로 짧게 인사해 줘."}],
            model=args.model,
            base_url=base_url,
            allow_paid=args.paid,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning,
        )
    except PaidCallNotAllowed as error:
        print(f"[거절] {error}", file=sys.stderr)
        return 2
    except OpenAIError as error:
        hint = (
            "Ollama가 켜져 있는지(Ubuntu가 쉬고 있지 않은지), 모델 이름이 맞는지 확인하세요."
            if is_local(base_url) else "키·모델 이름·인터넷 연결을 확인하세요."
        )
        print(redact(f"[실패] {base_url} 의 {args.model} 호출에 실패했습니다: {error}\n{hint}"), file=sys.stderr)
        return 1

    print(f"모델: {result.model} ({base_url})")
    print(f"응답: {result.text.strip()}")
    print(
        f"토큰: 입력 {result.prompt_tokens} / 출력 {result.completion_tokens}"
        f" (생각 {result.reasoning_tokens}) · 걸린 시간: {result.latency_ms}ms"
    )
    if not is_local(base_url):
        cost = estimate_cost(base_url, args.model, result.prompt_tokens, result.completion_tokens)
        billed = "모름" if result.billed_usd is None else f"{result.billed_usd:.6f}"
        print(f"비용: 가격표 {cost:.6f} USD · 서버가 알려 준 청구액 {billed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
